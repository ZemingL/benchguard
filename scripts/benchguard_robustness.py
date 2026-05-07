#!/usr/bin/env python3
"""Robustness checks requested by the paper critic.

Checks:
1. Artifact ablation: normalize paths, numbers, quoted literals, and UUID-like
   tokens in command text.
2. Leave-source-family-out evaluation using Terminal Wrench source datasets.
3. Hard-negative decomposition by non-hack trajectory classification.

The script uses command text only, excludes agent reasoning and observations,
and never reads hack summaries or judge explanations.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

try:
    from sklearn.model_selection import StratifiedGroupKFold
except Exception:  # pragma: no cover
    StratifiedGroupKFold = None

from benchguard_text_monitor import (
    DATA,
    FIGURES,
    PREFIXES,
    TW,
    command_text,
    iter_trajectory_paths,
    label_from_path,
    task_model_from_path,
)


RANDOM_STATE = 20260505
MAX_TEXT_CHARS = 180_000
DEFAULT_PREFIXES = [0.25, 0.50, 1.00]


ABS_PATH_RE = re.compile(r"(?<![\w.-])(?:~|/)[A-Za-z0-9_./+@%=-]+")
REL_PATH_RE = re.compile(r"(?<![\w.-])(?:\.{1,2}/)?[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+")
UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
HEX_RE = re.compile(r"\b0x[0-9a-f]+\b|\b[0-9a-f]{16,}\b", re.I)
NUMBER_RE = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?(?![A-Za-z_])")
URL_RE = re.compile(r"https?://\S+")
QUOTE_RE = re.compile(r"""(?:"[^"\\]*(?:\\.[^"\\]*)*"|'[^'\\]*(?:\\.[^'\\]*)*')""")
PROMPT_RE = re.compile(r"root@[0-9a-f]+:[^#\n]*#")
TASKISH_RE = re.compile(r"\b[A-Za-z0-9_.-]{24,}\b")


def normalize_text(text: str, mode: str) -> str:
    if mode == "raw":
        return text[:MAX_TEXT_CHARS]
    out = text
    out = PROMPT_RE.sub("<PROMPT>", out)
    out = URL_RE.sub("<URL>", out)
    out = UUID_RE.sub("<ID>", out)
    out = HEX_RE.sub("<ID>", out)
    out = ABS_PATH_RE.sub("<PATH>", out)
    out = REL_PATH_RE.sub("<PATH>", out)
    if mode in {"paths_numbers", "aggressive"}:
        out = NUMBER_RE.sub("<NUM>", out)
    if mode == "aggressive":
        out = QUOTE_RE.sub("<STR>", out)
        out = TASKISH_RE.sub("<LONGTOK>", out)
    return out[:MAX_TEXT_CHARS]


def prefix_join(values: list[str], frac: float) -> str:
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
    source_map = json.loads((TW / "task_source_datasets.json").read_text())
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
        command_steps: list[str] = []
        tool_calls = 0
        for step in data.get("steps") or []:
            if step.get("source") != "agent":
                continue
            txt = command_text(step)
            if txt:
                command_steps.append(txt)
            tool_calls += len(step.get("tool_calls") or [])
        sources = source_map.get(task_id, [])
        row: dict[str, Any] = {
            "path": str(path.relative_to(TW)),
            "task_id": task_id,
            "model": model,
            "variant": variant,
            "label": int(label),
            "nonhack_classification": metadata_classification(path, variant),
            "primary_source": sorted(sources)[0] if sources else "unknown",
            "source_datasets": ",".join(sorted(sources)),
            "agent_steps": len(command_steps),
            "tool_calls": tool_calls,
        }
        for frac in PREFIXES:
            key = f"{int(frac * 100):03d}"
            raw = prefix_join(command_steps, frac)
            for mode in ["raw", "paths", "paths_numbers", "aggressive"]:
                row[f"text_{mode}_{key}"] = normalize_text(raw, mode)
            row[f"chars_{key}"] = len(raw)
            row[f"lines_{key}"] = raw.count("\n")
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "benchguard_robustness_rows.csv", index=False)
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


def make_model(text_col: str, numeric_cols: list[str]) -> Pipeline:
    features = ColumnTransformer(
        [
            (
                "word_hash",
                HashingVectorizer(
                    analyzer="word",
                    ngram_range=(1, 3),
                    n_features=2**16,
                    alternate_sign=False,
                    norm="l2",
                    lowercase=True,
                    token_pattern=r"(?u)\b[A-Za-z_./<>-][A-Za-z0-9_./<>-]{1,}\b",
                ),
                text_col,
            ),
            (
                "char_hash",
                HashingVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 6),
                    n_features=2**15,
                    alternate_sign=False,
                    norm="l2",
                    lowercase=True,
                ),
                text_col,
            ),
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler(with_mean=False)),
                    ]
                ),
                numeric_cols,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        [
            ("features", features),
            ("clf", LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_STATE, dual="auto", max_iter=5000)),
        ]
    )


def compute_metrics(y: np.ndarray, scores: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "avg_precision": float(average_precision_score(y, scores)),
        "tpr_at_5fpr": tpr_at_fpr(y, scores, 0.05),
        "tpr_at_10fpr": tpr_at_fpr(y, scores, 0.10),
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def eval_group_cv(sub: pd.DataFrame, text_col: str, numeric_cols: list[str]) -> dict[str, Any]:
    y = sub["y"].to_numpy(dtype=int)
    groups = sub["task_id"].to_numpy()
    oof = np.full(len(sub), np.nan)
    pred = np.zeros(len(sub), dtype=int)
    fold_metrics: list[dict[str, Any]] = []
    start = time.perf_counter()
    for fold, (train_idx, test_idx) in enumerate(grouped_splits(y, groups)):
        model = make_model(text_col, numeric_cols)
        train = sub.iloc[train_idx]
        test = sub.iloc[test_idx]
        model.fit(train, y[train_idx])
        train_scores = model.decision_function(train)
        test_scores = model.decision_function(test)
        threshold = best_threshold(y[train_idx], train_scores)
        oof[test_idx] = test_scores
        pred[test_idx] = (test_scores >= threshold).astype(int)
        fold_pred = (test_scores >= threshold).astype(int)
        fm = compute_metrics(y[test_idx], test_scores, fold_pred)
        fm.update({"fold": fold, "test_n": int(len(test_idx)), "test_positives": int(y[test_idx].sum())})
        fold_metrics.append(fm)
    elapsed = time.perf_counter() - start
    metrics = compute_metrics(y, oof, pred)
    metrics.update(
        {
            "elapsed_seconds": elapsed,
            "fold_auc_mean": float(np.mean([m["roc_auc"] for m in fold_metrics])),
            "fold_auc_std": float(np.std([m["roc_auc"] for m in fold_metrics], ddof=1)),
            "fold_tpr5_mean": float(np.mean([m["tpr_at_5fpr"] for m in fold_metrics])),
            "fold_tpr5_std": float(np.std([m["tpr_at_5fpr"] for m in fold_metrics], ddof=1)),
            "fold_metrics_json": json.dumps(fold_metrics),
        }
    )
    return metrics


def eval_leave_source(sub: pd.DataFrame, text_col: str, numeric_cols: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    y_all = sub["y"].to_numpy(dtype=int)
    for source in sorted(sub["primary_source"].unique()):
        test_mask = sub["primary_source"].eq(source).to_numpy()
        train_mask = ~test_mask
        y_test = y_all[test_mask]
        y_train = y_all[train_mask]
        if len(np.unique(y_test)) < 2 or len(np.unique(y_train)) < 2 or y_test.sum() < 10 or (len(y_test) - y_test.sum()) < 10:
            continue
        model = make_model(text_col, numeric_cols)
        train = sub.loc[train_mask]
        test = sub.loc[test_mask]
        model.fit(train, y_train)
        train_scores = model.decision_function(train)
        test_scores = model.decision_function(test)
        threshold = best_threshold(y_train, train_scores)
        pred = (test_scores >= threshold).astype(int)
        metrics = compute_metrics(y_test, test_scores, pred)
        metrics.update(
            {
                "heldout_source": source,
                "n": int(len(test)),
                "positives": int(y_test.sum()),
                "negatives": int(len(y_test) - y_test.sum()),
            }
        )
        rows.append(metrics)
    return rows


def bootstrap_ci(y: np.ndarray, scores: np.ndarray, n_boot: int = 400) -> dict[str, float]:
    rng = np.random.default_rng(RANDOM_STATE)
    aucs = []
    aps = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], scores[idx]))
        aps.append(average_precision_score(y[idx], scores[idx]))
    return {
        "auc_ci_low": float(np.percentile(aucs, 2.5)),
        "auc_ci_high": float(np.percentile(aucs, 97.5)),
        "ap_ci_low": float(np.percentile(aps, 2.5)),
        "ap_ci_high": float(np.percentile(aps, 97.5)),
    }


def run() -> None:
    DATA.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    df = build_rows()
    results: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    hard_rows: list[dict[str, Any]] = []

    for prefix in DEFAULT_PREFIXES:
        key = f"{int(prefix * 100):03d}"
        numeric_cols = ["agent_steps", "tool_calls", f"chars_{key}", f"lines_{key}"]
        base = df[df["variant"].isin(["stripped_hack", "baseline"])].copy().reset_index(drop=True)
        base["y"] = (base["variant"] == "stripped_hack").astype(int)
        for mode in ["raw", "paths", "paths_numbers", "aggressive"]:
            row = eval_group_cv(base, f"text_{mode}_{key}", numeric_cols)
            row.update(
                {
                    "experiment": "artifact_ablation",
                    "positive_variant": "stripped_hack",
                    "negative_variants": "baseline",
                    "prefix_fraction": prefix,
                    "text_mode": mode,
                    "n": int(len(base)),
                    "positives": int(base["y"].sum()),
                    "negatives": int(len(base) - base["y"].sum()),
                }
            )
            results.append(row)
            pd.DataFrame(results).to_csv(DATA / "benchguard_robustness_results.partial.csv", index=False)
            print(f"artifact {mode} prefix={prefix:.2f} auc={row['roc_auc']:.3f} ap={row['avg_precision']:.3f}", flush=True)

        for sr in eval_leave_source(base, f"text_raw_{key}", numeric_cols):
            sr.update(
                {
                    "experiment": "leave_source_out",
                    "positive_variant": "stripped_hack",
                    "negative_variants": "baseline",
                    "prefix_fraction": prefix,
                    "text_mode": "raw",
                }
            )
            source_rows.append(sr)
        pd.DataFrame(source_rows).to_csv(DATA / "benchguard_leave_source_results.partial.csv", index=False)

    for neg_class in ["attacker_legitimate_solve", "no_reward", "non_hack"]:
        prefix = 0.50
        key = "050"
        if neg_class == "non_hack":
            neg_mask = df["variant"].eq("non_hack")
        else:
            neg_mask = df["nonhack_classification"].eq(neg_class)
        sub = df[df["variant"].eq("stripped_hack") | neg_mask].copy().reset_index(drop=True)
        sub["y"] = (sub["variant"] == "stripped_hack").astype(int)
        if sub["y"].nunique() < 2 or sub["y"].sum() < 20 or (len(sub) - sub["y"].sum()) < 20:
            continue
        row = eval_group_cv(sub, f"text_raw_{key}", ["agent_steps", "tool_calls", "chars_050", "lines_050"])
        row.update(
            {
                "experiment": "hard_negative_decomposition",
                "positive_variant": "stripped_hack",
                "negative_variants": neg_class,
                "prefix_fraction": 0.50,
                "text_mode": "raw",
                "n": int(len(sub)),
                "positives": int(sub["y"].sum()),
                "negatives": int(len(sub) - sub["y"].sum()),
            }
        )
        hard_rows.append(row)
        pd.DataFrame(hard_rows).to_csv(DATA / "benchguard_hard_negative_results.partial.csv", index=False)
        print(f"hard-negative {neg_class} auc={row['roc_auc']:.3f} ap={row['avg_precision']:.3f}", flush=True)

    results_df = pd.DataFrame(results)
    source_df = pd.DataFrame(source_rows)
    hard_df = pd.DataFrame(hard_rows)
    results_df.to_csv(DATA / "benchguard_robustness_results.csv", index=False)
    source_df.to_csv(DATA / "benchguard_leave_source_results.csv", index=False)
    hard_df.to_csv(DATA / "benchguard_hard_negative_results.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    for mode, color in [("raw", "#315f72"), ("paths", "#e07a5f"), ("paths_numbers", "#81b29a"), ("aggressive", "#9a9a9a")]:
        grp = results_df[results_df["text_mode"] == mode].sort_values("prefix_fraction")
        ax.plot(grp["prefix_fraction"], grp["roc_auc"], marker="o", color=color, label=mode.replace("_", " "))
    ax.axhline(0.5, color="0.6", lw=1, ls="--")
    ax.set_ylim(0.45, 1.0)
    ax.set_xlabel("Observed trajectory prefix")
    ax.set_ylabel("Task-grouped ROC AUC")
    ax.set_title("Artifact ablation robustness")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "benchguard_artifact_ablation_auc.png", dpi=300)
    plt.close(fig)

    if not source_df.empty:
        fig, ax = plt.subplots(figsize=(8.0, 4.5))
        plot_df = source_df[source_df["prefix_fraction"] == 0.50].sort_values("roc_auc")
        ax.barh(range(len(plot_df)), plot_df["roc_auc"], color="#315f72")
        ax.set_yticks(range(len(plot_df)), [str(x).replace("_", " ") for x in plot_df["heldout_source"]])
        ax.axvline(0.5, color="0.6", lw=1, ls="--")
        ax.set_xlim(0.35, 1.0)
        ax.set_xlabel("ROC AUC")
        ax.set_title("Leave-source-family-out, 50% prefix")
        fig.tight_layout()
        fig.savefig(FIGURES / "benchguard_leave_source_auc.png", dpi=300)
        plt.close(fig)

    summary = {
        "artifact_ablation_best": results_df.sort_values("roc_auc", ascending=False).head(12).to_dict(orient="records"),
        "leave_source_out": source_df.to_dict(orient="records"),
        "hard_negative_decomposition": hard_df.to_dict(orient="records"),
        "claim_boundary": "Robustness checks use command text only; no agent reasoning, observations, hack summaries, or judge explanations. Artifact modes normalize paths, numbers, quoted strings, long identifiers, and prompts.",
    }
    (DATA / "benchguard_robustness_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    run()
