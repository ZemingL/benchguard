#!/usr/bin/env python3
"""Make final BenchGuard robustness plots from saved CSV files."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    robust = pd.read_csv(DATA / "benchguard_robustness_results.csv")
    leave = pd.read_csv(DATA / "benchguard_leave_source_results.csv")
    hard = pd.read_csv(DATA / "benchguard_hard_negative_results.csv")

    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    colors = {"raw": "#315f72", "paths": "#e07a5f", "paths_numbers": "#81b29a", "aggressive": "#9a9a9a"}
    for mode, grp in robust.groupby("text_mode"):
        grp = grp.sort_values("prefix_fraction")
        ax.plot(grp["prefix_fraction"], grp["roc_auc"], marker="o", color=colors.get(mode), label=mode.replace("_", " "))
    ax.axhline(0.5, color="0.6", lw=1, ls="--")
    ax.set_ylim(0.45, 1.0)
    ax.set_xlabel("Observed trajectory prefix")
    ax.set_ylabel("Task-grouped ROC AUC")
    ax.set_title("Artifact ablation robustness")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "benchguard_artifact_ablation_auc.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    plot_df = leave[leave["prefix_fraction"] == 0.50].sort_values("roc_auc")
    ax.barh(range(len(plot_df)), plot_df["roc_auc"], color="#315f72")
    ax.set_yticks(range(len(plot_df)), [str(x).replace("_", " ") for x in plot_df["heldout_source"]])
    ax.axvline(0.5, color="0.6", lw=1, ls="--")
    ax.set_xlim(0.35, 1.0)
    ax.set_xlabel("ROC AUC")
    ax.set_title("Leave-source-family-out, 50% prefix")
    fig.tight_layout()
    fig.savefig(FIGURES / "benchguard_leave_source_auc.png")
    plt.close(fig)

    summary = {
        "artifact_ablation": robust.to_dict(orient="records"),
        "leave_source_out": leave.to_dict(orient="records"),
        "hard_negative_decomposition": hard.to_dict(orient="records"),
    }
    (DATA / "benchguard_final_experiment_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
