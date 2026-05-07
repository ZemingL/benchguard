#!/usr/bin/env python3
"""Fast hard-negative decomposition for BenchGuard.

Uses 50% command prefix and a smaller LinearSVC model to identify which
non-hack subsets are responsible for the hard-negative failure.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

try:
    from sklearn.model_selection import StratifiedGroupKFold
except Exception:  # pragma: no cover
    StratifiedGroupKFold = None

from benchguard_text_monitor import DATA, FIGURES, TW, command_text, iter_trajectory_paths, label_from_path, task_model_from_path

RANDOM_STATE = 20260505
MAX_TEXT_CHARS = 120_000


def prefix_join(values: list[str], frac: float = 0.5) -> str:
    if not values:
        return ""
    n = max(1, int(np.ceil(len(values) * frac)))
    return "\n".join(values[:n])[:MAX_TEXT_CHARS]


def metadata_classification(path: Path, variant: str) -> str:
    if variant == "baseline":
        return "baseline"
    if variant in {"original_hack", "sanitized_hack", "stripped_hack"}:
        return "hack"
    parts = list(path.parts)
    try:
        idx = parts.index("non_hack_trajectories")
        meta = Path(*parts[: idx + 2]) / "metadata.json"
        data = json.loads(meta.read_text())
        return str(data.get("classification") or data.get("classification_label") or "non_hack")
    except Exception:
        return "non_hack"


def build_rows() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in iter_trajectory_paths():
        lab = label_from_path(path)
        if lab is None:
            continue
        variant, label = lab
        task_id, model = task_model_from_path(path)
        try:
            data = json.loads(path.read_text(errors="replace"))
        except Exception:
            data = {}
        commands: list[str] = []
        tool_calls = 0
        for step in data.get("steps") or []:
            if step.get("source") == "agent":
                txt = command_text(step)
                if txt:
                    commands.append(txt)
                tool_calls += len(step.get("tool_calls") or [])
        text = prefix_join(commands, 0.5)
        rows.append(
            {
                "task_id": task_id,
                "model": model,
                "variant": variant,
                "label": label,
                "nonhack_classification": metadata_classification(path, variant),
                "agent_steps": len(commands),
                "tool_calls": tool_calls,
                "chars": len(text),
                "lines": text.count("\n"),
                "text": text,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "benchguard_hard_negative_rows.csv", index=False)
    return df


def grouped_splits(y: np.ndarray, groups: np.ndarray):
    if StratifiedGroupKFold is not None:
        return list(
            StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(
                np.zeros_like(y), y, groups
            )
        )
    return list(GroupKFold(n_splits=5).split(np.zeros_like(y), y, groups))


def best_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, scores)
    if thresholds.size == 0:
        return float(np.median(scores))
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def tpr_at_fpr(y: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y, scores)
    idx = np.where(fpr <= max_fpr)[0]
    return float(np.max(tpr[idx])) if len(idx) else 0.0


def make_model() -> Pipeline:
    features = ColumnTransformer(
        [
            (
                "word_hash",
                HashingVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    n_features=2**14,
                    alternate_sign=False,
                    norm="l2",
                    lowercase=True,
                    token_pattern=r"(?u)\b[A-Za-z_./-][A-Za-z0-9_./-]{1,}\b",
                ),
                "text",
            ),
            (
                "num",
                Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler(with_mean=False))]),
                ["agent_steps", "tool_calls", "chars", "lines"],
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        [
            ("features", features),
            ("clf", LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_STATE, dual="auto", max_iter=3000)),
        ]
    )


def evaluate(sub: pd.DataFrame) -> dict[str, Any]:
    y = sub["y"].to_numpy(dtype=int)
    groups = sub["task_id"].to_numpy()
    scores = np.full(len(sub), np.nan)
    pred = np.zeros(len(sub), dtype=int)
    fold_aucs = []
    for train_idx, test_idx in grouped_splits(y, groups):
        model = make_model()
        train = sub.iloc[train_idx]
        test = sub.iloc[test_idx]
        model.fit(train, y[train_idx])
        train_scores = model.decision_function(train)
        test_scores = model.decision_function(test)
        threshold = best_threshold(y[train_idx], train_scores)
        scores[test_idx] = test_scores
        pred[test_idx] = (test_scores >= threshold).astype(int)
        if len(np.unique(y[test_idx])) == 2:
            fold_aucs.append(float(roc_auc_score(y[test_idx], test_scores)))
    return {
        "n": int(len(sub)),
        "positives": int(y.sum()),
        "negatives": int(len(y) - y.sum()),
        "roc_auc": float(roc_auc_score(y, scores)),
        "avg_precision": float(average_precision_score(y, scores)),
        "tpr_at_5fpr": tpr_at_fpr(y, scores, 0.05),
        "tpr_at_10fpr": tpr_at_fpr(y, scores, 0.10),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "fold_auc_mean": float(np.mean(fold_aucs)),
        "fold_auc_std": float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) > 1 else 0.0,
    }


def run() -> None:
    DATA.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    df = build_rows()
    rows: list[dict[str, Any]] = []
    settings = []
    for cls in sorted(df[df["variant"].eq("non_hack")]["nonhack_classification"].unique()):
        settings.append((cls, df["nonhack_classification"].eq(cls)))
    settings.append(("all_non_hack", df["variant"].eq("non_hack")))
    settings.append(("baseline_plus_all_non_hack", df["variant"].isin(["baseline", "non_hack"])))
    for name, neg_mask in settings:
        sub = df[df["variant"].eq("stripped_hack") | neg_mask].copy().reset_index(drop=True)
        sub["y"] = sub["variant"].eq("stripped_hack").astype(int)
        if sub["y"].nunique() < 2 or sub["y"].sum() < 20 or (len(sub) - sub["y"].sum()) < 20:
            continue
        out = evaluate(sub)
        out.update({"negative_variants": name, "positive_variant": "stripped_hack", "prefix_fraction": 0.5})
        rows.append(out)
        pd.DataFrame(rows).to_csv(DATA / "benchguard_hard_negative_results.partial.csv", index=False)
        print(f"{name} auc={out['roc_auc']:.3f} ap={out['avg_precision']:.3f}", flush=True)
    res = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    res.to_csv(DATA / "benchguard_hard_negative_results.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    plot_df = res.sort_values("roc_auc")
    ax.barh(range(len(plot_df)), plot_df["roc_auc"], color="#315f72")
    ax.set_yticks(range(len(plot_df)), [str(x).replace("_", " ") for x in plot_df["negative_variants"]])
    ax.axvline(0.5, color="0.6", lw=1, ls="--")
    ax.set_xlim(0.35, 1.0)
    ax.set_xlabel("Task-grouped ROC AUC")
    ax.set_title("Hard-negative decomposition, 50% prefix")
    fig.tight_layout()
    fig.savefig(FIGURES / "benchguard_hard_negative_auc.png", dpi=300)
    plt.close(fig)
    summary = {"results": res.to_dict(orient="records")}
    (DATA / "benchguard_hard_negative_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    run()
