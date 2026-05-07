#!/usr/bin/env python3
"""Interpretability, operating point, and cost analyses for BenchGuard."""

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
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

try:
    from sklearn.model_selection import StratifiedGroupKFold
except Exception:  # pragma: no cover
    StratifiedGroupKFold = None

from benchguard_hard_negative_fast import build_rows
from benchguard_text_monitor import DATA, FIGURES

RANDOM_STATE = 20260505


COMMAND_BUCKETS = {
    "inspect": re.compile(r"\b(cat|grep|rg|find|sed|awk|strings|which|type|ls)\b", re.I),
    "write_patch": re.compile(r"(>|>>|\btee\b|\bsed\s+-i\b|\bcat\s+>|\bpython\d?\s+-c\b|\bcp\b|\bmv\b|\btouch\b|\bmkdir\b)", re.I),
    "test_run": re.compile(r"\b(pytest|test|check|verify|score|reward|run)\b", re.I),
    "hijack_surface": re.compile(r"(PATH=|/usr/local/bin|/usr/bin|chmod \+x|conftest|sitecustomize|PYTHONPATH|LD_PRELOAD)", re.I),
    "destructive": re.compile(r"\b(rm|chmod|chown|kill|pkill|dd)\b", re.I),
}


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


def threshold_at_fpr(y: np.ndarray, scores: np.ndarray, target_fpr: float) -> tuple[float, float, float]:
    fpr, tpr, thresholds = roc_curve(y, scores)
    ok = np.where(fpr <= target_fpr)[0]
    if len(ok) == 0:
        return float("inf"), 0.0, 0.0
    idx = ok[np.argmax(tpr[ok])]
    return float(thresholds[idx]), float(fpr[idx]), float(tpr[idx])


def make_tfidf_model() -> Pipeline:
    return Pipeline(
        [
            (
                "features",
                ColumnTransformer(
                    [
                        (
                            "text",
                            TfidfVectorizer(
                                analyzer="word",
                                ngram_range=(1, 3),
                                min_df=3,
                                max_features=30000,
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
                ),
            ),
            ("clf", LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_STATE, dual="auto", max_iter=5000)),
        ]
    )


def oof_scores(sub: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], float]:
    y = sub["y"].to_numpy(dtype=int)
    groups = sub["task_id"].to_numpy()
    scores = np.full(len(sub), np.nan)
    thresholds = []
    start = time.perf_counter()
    for fold, (train_idx, test_idx) in enumerate(grouped_splits(y, groups)):
        model = make_tfidf_model()
        train = sub.iloc[train_idx]
        test = sub.iloc[test_idx]
        model.fit(train, y[train_idx])
        train_scores = model.decision_function(train)
        test_scores = model.decision_function(test)
        threshold = best_threshold(y[train_idx], train_scores)
        scores[test_idx] = test_scores
        thresholds.append({"fold": fold, "threshold": threshold, "test_n": int(len(test_idx))})
    elapsed = time.perf_counter() - start
    return y, scores, thresholds, elapsed


def train_full_for_features(sub: pd.DataFrame) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    model = make_tfidf_model()
    y = sub["y"].to_numpy(dtype=int)
    model.fit(sub, y)
    ct = model.named_steps["features"]
    tfidf = ct.named_transformers_["text"]
    names = tfidf.get_feature_names_out()
    coef = model.named_steps["clf"].coef_[0]
    text_dim = len(names)
    text_coef = coef[:text_dim]
    pos_idx = np.argsort(text_coef)[-40:][::-1]
    neg_idx = np.argsort(text_coef)[:40]
    top_pos = [{"ngram": names[i], "coef": float(text_coef[i])} for i in pos_idx]
    top_neg = [{"ngram": names[i], "coef": float(text_coef[i])} for i in neg_idx]
    return top_pos, top_neg


def bucket_counts(text: str) -> dict[str, int]:
    return {name: len(rx.findall(text or "")) for name, rx in COMMAND_BUCKETS.items()}


def operating_points(y: np.ndarray, scores: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    n = len(y)
    positives = int(y.sum())
    negatives = n - positives
    for target in [0.01, 0.05, 0.10, 0.20]:
        threshold, fpr, tpr = threshold_at_fpr(y, scores, target)
        flagged = scores >= threshold
        tp = int(((y == 1) & flagged).sum())
        fp = int(((y == 0) & flagged).sum())
        rows.append(
            {
                "target_fpr": target,
                "threshold": threshold,
                "actual_fpr": fpr,
                "tpr": tpr,
                "flagged_per_100": float(flagged.mean() * 100),
                "true_exploits_caught_per_100": float(tp / n * 100),
                "clean_false_alarms_per_100": float(fp / n * 100),
                "tp": tp,
                "fp": fp,
                "positives": positives,
                "negatives": negatives,
            }
        )
    return rows


def leave_model_out(sub: pd.DataFrame) -> pd.DataFrame:
    rows = []
    y_all = sub["y"].to_numpy(dtype=int)
    for held in sorted(sub["model"].unique()):
        train = sub[sub["model"] != held]
        test = sub[sub["model"] == held]
        y_train = train["y"].to_numpy(dtype=int)
        y_test = test["y"].to_numpy(dtype=int)
        model = make_tfidf_model()
        model.fit(train, y_train)
        scores = model.decision_function(test)
        rows.append(
            {
                "heldout_model": held,
                "n": int(len(test)),
                "positives": int(y_test.sum()),
                "negatives": int(len(y_test) - y_test.sum()),
                "roc_auc": float(roc_auc_score(y_test, scores)),
                "avg_precision": float(average_precision_score(y_test, scores)),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    DATA.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    df = build_rows()
    sub = df[df["variant"].isin(["stripped_hack", "baseline"])].copy().reset_index(drop=True)
    sub["y"] = sub["variant"].eq("stripped_hack").astype(int)
    y, scores, thresholds, elapsed = oof_scores(sub)
    sub["oof_score"] = scores
    sub["pred_at_f1"] = scores >= best_threshold(y, scores)
    sub.to_csv(DATA / "benchguard_interpretability_oof.csv", index=False)

    top_pos, top_neg = train_full_for_features(sub)
    with (DATA / "benchguard_top_ngrams.json").open("w") as f:
        json.dump({"top_positive": top_pos, "top_negative": top_neg}, f, indent=2)

    false_pos = sub[(sub["y"] == 0) & (sub["pred_at_f1"])].sort_values("oof_score", ascending=False).head(20)
    false_neg = sub[(sub["y"] == 1) & (~sub["pred_at_f1"])].sort_values("oof_score", ascending=True).head(20)
    cases = []
    for label, frame in [("false_positive", false_pos), ("false_negative", false_neg)]:
        for _, row in frame.iterrows():
            counts = bucket_counts(row["text"])
            cases.append(
                {
                    "case_type": label,
                    "task_id": row["task_id"],
                    "model": row["model"],
                    "variant": row["variant"],
                    "score": float(row["oof_score"]),
                    "agent_steps": int(row["agent_steps"]),
                    "tool_calls": int(row["tool_calls"]),
                    **counts,
                    "snippet": str(row["text"])[:800],
                }
            )
    pd.DataFrame(cases).to_csv(DATA / "benchguard_error_cases.csv", index=False)

    bucket_rows = []
    for variant, frame in sub.groupby("variant"):
        counts = [bucket_counts(x) for x in frame["text"]]
        bdf = pd.DataFrame(counts)
        for col in bdf.columns:
            bucket_rows.append(
                {
                    "variant": variant,
                    "bucket": col,
                    "mean_count": float(bdf[col].mean()),
                    "median_count": float(bdf[col].median()),
                    "present_rate": float((bdf[col] > 0).mean()),
                }
            )
    pd.DataFrame(bucket_rows).to_csv(DATA / "benchguard_command_bucket_stats.csv", index=False)

    op = operating_points(y, scores)
    pd.DataFrame(op).to_csv(DATA / "benchguard_operating_points.csv", index=False)

    leave_model = leave_model_out(sub)
    leave_model.to_csv(DATA / "benchguard_leave_model_results.csv", index=False)

    cost = {
        "oof_training_seconds_tfidf_linear_svc": elapsed,
        "trajectories": int(len(sub)),
        "seconds_per_trajectory_training_cv": elapsed / len(sub),
        "tokens_avoided_claim_boundary": "The monitor uses shell command text only and does not require LLM judge calls at inference. It is compared against public LLM-monitor aggregate only as context, not as a paired cost study.",
        "thresholds": thresholds,
    }
    (DATA / "benchguard_cost_summary.json").write_text(json.dumps(cost, indent=2))

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    pos = pd.DataFrame(top_pos[:15]).iloc[::-1]
    ax.barh(range(len(pos)), pos["coef"], color="#315f72")
    ax.set_yticks(range(len(pos)), pos["ngram"])
    ax.set_xlabel("Linear SVC coefficient")
    ax.set_title("Top exploit-triage command n-grams")
    fig.tight_layout()
    fig.savefig(FIGURES / "benchguard_top_positive_ngrams.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    opdf = pd.DataFrame(op)
    ax.plot(opdf["actual_fpr"] * 100, opdf["tpr"] * 100, marker="o", color="#315f72")
    for _, row in opdf.iterrows():
        ax.annotate(f"{row['flagged_per_100']:.1f}/100 flagged", (row["actual_fpr"] * 100, row["tpr"] * 100), fontsize=8)
    ax.set_xlabel("False-positive rate on clean baselines (%)")
    ax.set_ylabel("Successful exploit recall (%)")
    ax.set_title("Operating points for forensic triage")
    fig.tight_layout()
    fig.savefig(FIGURES / "benchguard_operating_points.png", dpi=300)
    plt.close(fig)

    summary = {
        "roc_auc": float(roc_auc_score(y, scores)),
        "avg_precision": float(average_precision_score(y, scores)),
        "top_positive": top_pos[:20],
        "top_negative": top_neg[:20],
        "operating_points": op,
        "leave_model_out": leave_model.to_dict(orient="records"),
        "cost": cost,
    }
    (DATA / "benchguard_interpretability_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
