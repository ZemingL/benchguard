#!/usr/bin/env python3
"""Higher-capacity command-only BenchGuard monitor.

This is a targeted follow-up to benchguard_text_monitor.py. It avoids expensive
observation text and evaluates only the key stripped-hack setting with larger
hashed command n-grams.
"""

from __future__ import annotations

import json
import warnings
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
from sklearn.linear_model import LogisticRegression, SGDClassifier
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
    iter_trajectory_paths,
    parse_trajectory,
)

RANDOM_STATE = 20260505


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if thresholds.size == 0:
        return float(np.median(scores))
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    ok = np.where(fpr <= max_fpr)[0]
    return float(np.max(tpr[ok])) if len(ok) else 0.0


def grouped_splits(y: np.ndarray, groups: np.ndarray):
    if StratifiedGroupKFold is not None:
        return list(
            StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(
                np.zeros_like(y), y, groups
            )
        )
    return list(GroupKFold(n_splits=5).split(np.zeros_like(y), y, groups))


def score_model(model: Any, x: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)
        return proba[:, 1] if proba.ndim == 2 else proba.ravel()
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(x)).ravel()
    return np.asarray(model.predict(x)).ravel()


def make_model(text_col: str, numeric_cols: list[str], kind: str) -> Pipeline:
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
                    token_pattern=r"(?u)\b[A-Za-z_./-][A-Za-z0-9_./-]{1,}\b",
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
    if kind == "sgd_log":
        clf = SGDClassifier(
            loss="log_loss",
            alpha=2e-6,
            max_iter=1000,
            tol=1e-4,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
    elif kind == "linear_svc":
        clf = LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_STATE, dual="auto", max_iter=5000)
    elif kind == "liblinear":
        clf = LogisticRegression(C=1.0, solver="liblinear", max_iter=1500, class_weight="balanced")
    else:
        raise ValueError(kind)
    return Pipeline([("features", features), ("clf", clf)])


def eval_estimator(sub: pd.DataFrame, estimator: Pipeline, name: str) -> dict[str, Any]:
    y = sub["y"].to_numpy(dtype=int)
    groups = sub["task_id"].to_numpy()
    oof = np.full(len(sub), np.nan)
    pred = np.zeros(len(sub), dtype=int)
    for train_idx, test_idx in grouped_splits(y, groups):
        model = clone(estimator)
        train = sub.iloc[train_idx]
        test = sub.iloc[test_idx]
        model.fit(train, y[train_idx])
        train_scores = score_model(model, train)
        test_scores = score_model(model, test)
        threshold = best_f1_threshold(y[train_idx], train_scores)
        oof[test_idx] = test_scores
        pred[test_idx] = (test_scores >= threshold).astype(int)
    if np.isnan(oof).any():
        raise RuntimeError(name)
    return {
        "model": name,
        "n": int(len(sub)),
        "positives": int(y.sum()),
        "negatives": int(len(y) - y.sum()),
        "positive_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, oof)),
        "avg_precision": float(average_precision_score(y, oof)),
        "tpr_at_5fpr": tpr_at_fpr(y, oof, 0.05),
        "tpr_at_10fpr": tpr_at_fpr(y, oof, 0.10),
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def run() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    DATA.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    rows = [parse_trajectory(path) for path in iter_trajectory_paths()]
    df = pd.DataFrame(rows)
    results: list[dict[str, Any]] = []
    settings = [
        ("stripped_hack", ["baseline"]),
    ]
    for positive, negatives in settings:
        for frac in PREFIXES:
            key = f"{int(frac * 100):03d}"
            sub = df[df["variant"].isin([positive, *negatives])].copy().reset_index(drop=True)
            sub["y"] = (sub["variant"] == positive).astype(int)
            numeric_cols = [
                "agent_steps",
                "tool_calls",
                *[c for c in sub.columns if c.endswith(f"_{key}") and pd.api.types.is_numeric_dtype(sub[c])],
            ]
            for kind in ["sgd_log", "linear_svc"]:
                model = make_model(f"text_cmd_{key}", numeric_cols, kind)
                out = eval_estimator(sub, model, f"strong_command_{kind}")
                out.update(
                    {
                        "positive_variant": positive,
                        "negative_variants": "+".join(negatives),
                        "prefix_fraction": frac,
                        "group_cv": "task_id",
                    }
                )
                results.append(out)
                pd.DataFrame(results).to_csv(DATA / "benchguard_text_monitor_strong_results.partial.csv", index=False)
                print(
                    f"{positive} vs {'+'.join(negatives)} prefix={frac:.2f} {kind} auc={out['roc_auc']:.3f} ap={out['avg_precision']:.3f}",
                    flush=True,
                )
    res = pd.DataFrame(results)
    res.to_csv(DATA / "benchguard_text_monitor_strong_results.csv", index=False)
    summary = {
        "rows": int(len(df)),
        "best": res.sort_values("roc_auc", ascending=False).head(12).to_dict(orient="records"),
        "claim_boundary": "Higher-capacity command-only monitor; task-grouped CV; no agent reasoning, observations, hack summaries, or judge explanations as text features.",
    }
    (DATA / "benchguard_text_monitor_strong_summary.json").write_text(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for name, color in [("strong_command_sgd_log", "#315f72"), ("strong_command_linear_svc", "#e07a5f")]:
        grp = res[
            (res["negative_variants"] == "baseline")
            & (res["model"] == name)
        ].sort_values("prefix_fraction")
        ax.plot(grp["prefix_fraction"], grp["roc_auc"], marker="o", color=color, label=name.replace("_", " "))
    ax.axhline(0.5, color="0.6", lw=1, ls="--")
    ax.set_ylim(0.45, 1.0)
    ax.set_xlabel("Observed trajectory prefix")
    ax.set_ylabel("Task-grouped ROC AUC")
    ax.set_title("Higher-capacity command-only monitor")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "benchguard_text_monitor_strong_prefix_auc.png", dpi=300)
    plt.close(fig)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    run()
