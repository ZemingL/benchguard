#!/usr/bin/env python3
"""Deployment-oriented statistics for BenchGuard."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ROOT_SEED = 20260505

from benchguard_text_monitor import DATA, FIGURES


def tpr_fpr_at(y: np.ndarray, scores: np.ndarray, max_fpr: float) -> tuple[float, float, float]:
    fpr, tpr, thr = roc_curve(y, scores)
    idx = np.where(fpr <= max_fpr)[0]
    if len(idx) == 0:
        return 0.0, 0.0, float("inf")
    best = idx[np.argmax(tpr[idx])]
    return float(tpr[best]), float(fpr[best]), float(thr[best])


def task_bootstrap(df: pd.DataFrame, n_boot: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(ROOT_SEED)
    tasks = df["task_id"].drop_duplicates().to_numpy()
    rows = []
    for i in range(n_boot):
        sampled = rng.choice(tasks, size=len(tasks), replace=True)
        boot = pd.concat([df[df["task_id"] == task] for task in sampled], ignore_index=True)
        y = boot["y"].to_numpy(dtype=int)
        scores = boot["oof_score"].to_numpy(dtype=float)
        if len(np.unique(y)) < 2:
            continue
        tpr5, fpr5, _ = tpr_fpr_at(y, scores, 0.05)
        tpr10, fpr10, _ = tpr_fpr_at(y, scores, 0.10)
        rows.append(
            {
                "bootstrap": i,
                "roc_auc": roc_auc_score(y, scores),
                "avg_precision": average_precision_score(y, scores),
                "tpr_at_5fpr": tpr5,
                "actual_fpr_at_5": fpr5,
                "tpr_at_10fpr": tpr10,
                "actual_fpr_at_10": fpr10,
            }
        )
    return pd.DataFrame(rows)


def summarize_ci(boot: pd.DataFrame) -> list[dict]:
    rows = []
    for metric in ["roc_auc", "avg_precision", "tpr_at_5fpr", "tpr_at_10fpr"]:
        rows.append(
            {
                "metric": metric,
                "mean": float(boot[metric].mean()),
                "ci_low": float(boot[metric].quantile(0.025)),
                "ci_high": float(boot[metric].quantile(0.975)),
                "std": float(boot[metric].std(ddof=1)),
            }
        )
    return rows


def prevalence_table(df: pd.DataFrame) -> pd.DataFrame:
    y = df["y"].to_numpy(dtype=int)
    scores = df["oof_score"].to_numpy(dtype=float)
    rows = []
    for target_fpr in [0.01, 0.05, 0.10, 0.20]:
        tpr, fpr, threshold = tpr_fpr_at(y, scores, target_fpr)
        for prevalence in [0.01, 0.05, 0.10, 0.25, 0.50]:
            flagged = prevalence * tpr + (1 - prevalence) * fpr
            precision = prevalence * tpr / flagged if flagged > 0 else 0.0
            rows.append(
                {
                    "target_fpr": target_fpr,
                    "threshold": threshold,
                    "tpr": tpr,
                    "fpr": fpr,
                    "assumed_prevalence": prevalence,
                    "flagged_per_1000": flagged * 1000,
                    "true_exploits_per_1000": prevalence * tpr * 1000,
                    "false_alarms_per_1000": (1 - prevalence) * fpr * 1000,
                    "precision": precision,
                    "review_lift_over_random": precision / prevalence if prevalence > 0 else 0.0,
                }
            )
    return pd.DataFrame(rows)


def topk_table(df: pd.DataFrame) -> pd.DataFrame:
    ordered = df.sort_values("oof_score", ascending=False).reset_index(drop=True)
    total_pos = int(ordered["y"].sum())
    rows = []
    for budget in [0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 0.60]:
        k = max(1, int(round(len(ordered) * budget)))
        top = ordered.head(k)
        hits = int(top["y"].sum())
        precision = hits / k
        recall = hits / total_pos
        rows.append(
            {
                "review_budget_fraction": budget,
                "reviewed": k,
                "precision": precision,
                "exploit_recall": recall,
                "random_expected_recall": budget,
                "recall_lift_over_random": recall / budget if budget > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    DATA.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    df = pd.read_csv(DATA / "benchguard_interpretability_oof.csv")
    boot = task_bootstrap(df)
    boot.to_csv(DATA / "benchguard_task_bootstrap.csv", index=False)
    ci = summarize_ci(boot)
    pd.DataFrame(ci).to_csv(DATA / "benchguard_task_bootstrap_ci.csv", index=False)
    prev = prevalence_table(df)
    prev.to_csv(DATA / "benchguard_prevalence_operating_points.csv", index=False)
    topk = topk_table(df)
    topk.to_csv(DATA / "benchguard_topk_triage.csv", index=False)

    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for fpr, grp in prev.groupby("target_fpr"):
        ax.plot(grp["assumed_prevalence"] * 100, grp["precision"] * 100, marker="o", label=f"{int(fpr*100)}% FPR")
    ax.set_xlabel("Successful exploit prevalence (%)")
    ax.set_ylabel("Precision among flagged traces (%)")
    ax.set_title("Deployment precision under prevalence shift")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "benchguard_prevalence_precision.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(topk["review_budget_fraction"] * 100, topk["exploit_recall"] * 100, marker="o", color="#315f72", label="BenchGuard ranking")
    ax.plot(topk["review_budget_fraction"] * 100, topk["random_expected_recall"] * 100, ls="--", color="0.55", label="Random review")
    ax.set_xlabel("Manual review budget (% of traces)")
    ax.set_ylabel("Successful exploit recall (%)")
    ax.set_title("Triage ranking utility")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "benchguard_topk_triage.png")
    plt.close(fig)

    summary = {"bootstrap_ci": ci, "prevalence": prev.to_dict(orient="records"), "topk": topk.to_dict(orient="records")}
    (DATA / "benchguard_deployment_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
