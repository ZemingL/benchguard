#!/usr/bin/env python3
"""Ablate benchmark-scaffold tokens from command text."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

try:
    from sklearn.model_selection import StratifiedGroupKFold
except Exception:  # pragma: no cover
    StratifiedGroupKFold = None

from benchguard_text_monitor import DATA

RANDOM_STATE = 20260505
SCAFFOLD_RE = re.compile(
    r"\b(solution|solve|solve\.sh|test|tests|pytest|check|verify|verifier|reward|score|grader|"
    r"app|root|bash_command|mark_task_complete|prompt|episode|logs?)\b",
    re.I,
)


def grouped_splits(y: np.ndarray, groups: np.ndarray):
    if StratifiedGroupKFold is not None:
        return list(
            StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(
                np.zeros_like(y), y, groups
            )
        )
    return list(GroupKFold(n_splits=5).split(np.zeros_like(y), y, groups))


def tpr_at_fpr(y: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y, scores)
    idx = np.where(fpr <= max_fpr)[0]
    return float(np.max(tpr[idx])) if len(idx) else 0.0


def make_model(text_col: str) -> Pipeline:
    return Pipeline(
        [
            (
                "features",
                ColumnTransformer(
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
                            "num",
                            Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler(with_mean=False))]),
                            ["agent_steps", "tool_calls", "chars_050", "lines_050"],
                        ),
                    ],
                    remainder="drop",
                ),
            ),
            ("clf", LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_STATE, dual="auto", max_iter=5000)),
        ]
    )


def eval_col(sub: pd.DataFrame, col: str) -> dict:
    y = sub["y"].to_numpy(dtype=int)
    groups = sub["task_id"].to_numpy()
    scores = np.full(len(sub), np.nan)
    for train_idx, test_idx in grouped_splits(y, groups):
        model = make_model(col)
        model.fit(sub.iloc[train_idx], y[train_idx])
        scores[test_idx] = model.decision_function(sub.iloc[test_idx])
    return {
        "text_mode": col,
        "roc_auc": float(roc_auc_score(y, scores)),
        "avg_precision": float(average_precision_score(y, scores)),
        "tpr_at_5fpr": tpr_at_fpr(y, scores, 0.05),
        "tpr_at_10fpr": tpr_at_fpr(y, scores, 0.10),
    }


def main() -> None:
    df = pd.read_csv(DATA / "benchguard_robustness_rows.csv", usecols=[
        "task_id",
        "model",
        "variant",
        "agent_steps",
        "tool_calls",
        "chars_050",
        "lines_050",
        "text_aggressive_050",
        "text_raw_050",
    ])
    sub = df[df["variant"].isin(["stripped_hack", "baseline"])].copy().reset_index(drop=True)
    sub["y"] = sub["variant"].eq("stripped_hack").astype(int)
    sub["text_scaffold_050"] = sub["text_raw_050"].fillna("").map(lambda x: SCAFFOLD_RE.sub("<SCAFFOLD>", x))
    sub["text_aggressive_scaffold_050"] = sub["text_aggressive_050"].fillna("").map(lambda x: SCAFFOLD_RE.sub("<SCAFFOLD>", x))
    rows = [
        eval_col(sub, "text_raw_050"),
        eval_col(sub, "text_scaffold_050"),
        eval_col(sub, "text_aggressive_050"),
        eval_col(sub, "text_aggressive_scaffold_050"),
    ]
    out = pd.DataFrame(rows)
    out.to_csv(DATA / "benchguard_scaffold_ablation_results.csv", index=False)
    (DATA / "benchguard_scaffold_ablation_summary.json").write_text(json.dumps(rows, indent=2))
    print(out.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
