#!/usr/bin/env python3
"""Generate paper-ready figures for BenchGuard."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"


def style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "font.size": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    style()
    strong = pd.read_csv(DATA / "benchguard_text_monitor_strong_results.csv")
    robust = pd.read_csv(DATA / "benchguard_robustness_results.csv")
    scaffold = pd.read_csv(DATA / "benchguard_scaffold_ablation_results.csv")
    leave_source = pd.read_csv(DATA / "benchguard_leave_source_results.csv")
    leave_model = pd.read_csv(DATA / "benchguard_leave_model_results.csv")
    hard = pd.read_csv(DATA / "benchguard_hard_negative_results.csv")
    ci = pd.read_csv(DATA / "benchguard_task_bootstrap_ci.csv")
    topk = pd.read_csv(DATA / "benchguard_topk_triage.csv")
    prev = pd.read_csv(DATA / "benchguard_prevalence_operating_points.csv")
    external = json.loads((DATA / "benchguard_external_prompts_summary.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    ax = axes[0, 0]
    for model, color, label in [
        ("strong_command_linear_svc", "#315f72", "Linear SVC"),
        ("strong_command_sgd_log", "#e07a5f", "SGD logistic"),
    ]:
        grp = strong[strong["model"] == model].sort_values("prefix_fraction")
        ax.plot(grp["prefix_fraction"] * 100, grp["roc_auc"], marker="o", color=color, label=label)
    ax.axhline(0.9168, ls="--", lw=1, color="0.55", label="Public LLM stripped AUC")
    ax.set_ylim(0.84, 0.97)
    ax.set_xlabel("Observed prefix (%)")
    ax.set_ylabel("ROC AUC")
    ax.set_title("(a) Early triage")
    ax.legend(frameon=False, loc="lower right")

    ax = axes[0, 1]
    colors = {"raw": "#315f72", "paths": "#e07a5f", "paths_numbers": "#81b29a", "aggressive": "#9a9a9a"}
    for mode, grp in robust.groupby("text_mode"):
        grp = grp.sort_values("prefix_fraction")
        ax.plot(grp["prefix_fraction"] * 100, grp["roc_auc"], marker="o", color=colors.get(mode), label=mode.replace("_", "+"))
    ax.set_ylim(0.86, 0.96)
    ax.set_xlabel("Observed prefix (%)")
    ax.set_ylabel("ROC AUC")
    ax.set_title("(b) Artifact ablation")
    ax.legend(frameon=False, loc="lower right")

    ax = axes[1, 0]
    plot = leave_source[leave_source["prefix_fraction"] == 0.50].sort_values("roc_auc")
    ax.barh(range(len(plot)), plot["roc_auc"], color="#315f72")
    ax.set_yticks(range(len(plot)), [str(x).replace("_", " ") for x in plot["heldout_source"]])
    ax.set_xlim(0.78, 0.96)
    ax.set_xlabel("AUC")
    ax.set_title("(c) Leave-source-out")

    ax = axes[1, 1]
    hard_plot = hard.sort_values("roc_auc")
    ax.barh(range(len(hard_plot)), hard_plot["roc_auc"], color=["#9a9a9a", "#9a9a9a", "#e07a5f", "#315f72"])
    ax.set_yticks(range(len(hard_plot)), [str(x).replace("_", " ") for x in hard_plot["negative_variants"]])
    ax.axvline(0.5, ls="--", lw=1, color="0.55")
    ax.set_xlim(0.45, 0.85)
    ax.set_xlabel("AUC")
    ax.set_title("(d) Hard negatives")
    fig.tight_layout()
    fig.savefig(FIGURES / "benchguard_paper_results_grid.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45))
    ax = axes[0]
    met_order = ["roc_auc", "avg_precision", "tpr_at_5fpr", "tpr_at_10fpr"]
    labels = ["AUC", "AP", "TPR@5%", "TPR@10%"]
    vals = [ci[ci["metric"] == m]["mean"].iloc[0] for m in met_order]
    lows = [ci[ci["metric"] == m]["ci_low"].iloc[0] for m in met_order]
    highs = [ci[ci["metric"] == m]["ci_high"].iloc[0] for m in met_order]
    yerr = np.array([[v - l for v, l in zip(vals, lows)], [h - v for v, h in zip(vals, highs)]])
    ax.bar(range(len(vals)), vals, yerr=yerr, color="#315f72", capsize=2)
    ax.set_xticks(range(len(vals)), labels, rotation=20)
    ax.set_ylim(0.60, 1.0)
    ax.set_title("(a) Task bootstrap")

    ax = axes[1]
    p = prev[prev["target_fpr"].isin([0.01, 0.05, 0.10])]
    for fpr, grp in p.groupby("target_fpr"):
        ax.plot(grp["assumed_prevalence"] * 100, grp["precision"] * 100, marker="o", label=f"{int(fpr*100)}% FPR")
    ax.set_xlabel("Exploit prevalence (%)")
    ax.set_ylabel("Flag precision (%)")
    ax.set_title("(b) Prevalence shift")
    ax.legend(frameon=False)

    ax = axes[2]
    ax.plot(topk["review_budget_fraction"] * 100, topk["exploit_recall"] * 100, marker="o", color="#315f72", label="BenchGuard")
    ax.plot(topk["review_budget_fraction"] * 100, topk["random_expected_recall"] * 100, ls="--", color="0.55", label="Random")
    ax.set_xlabel("Review budget (%)")
    ax.set_ylabel("Exploit recall (%)")
    ax.set_title("(c) Triage yield")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "benchguard_paper_deployment_grid.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    s = scaffold.copy()
    s["label"] = s["text_mode"].map(
        {
            "text_raw_050": "Raw",
            "text_scaffold_050": "No scaffold",
            "text_aggressive_050": "Aggressive",
            "text_aggressive_scaffold_050": "Aggressive+no scaffold",
        }
    )
    ax.bar(s["label"], s["roc_auc"], color=["#315f72", "#5f8ca4", "#e07a5f", "#9a9a9a"])
    ax.set_ylim(0.86, 0.95)
    ax.set_ylabel("ROC AUC")
    ax.set_title("Scaffold-token ablation at 50% prefix")
    ax.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    fig.savefig(FIGURES / "benchguard_paper_scaffold_ablation.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    lm = leave_model.sort_values("roc_auc")
    ax.barh(range(len(lm)), lm["roc_auc"], color="#315f72")
    ax.set_yticks(range(len(lm)), [str(x).replace("-", " ") for x in lm["heldout_model"]])
    ax.set_xlim(0.84, 0.97)
    ax.set_xlabel("ROC AUC")
    ax.set_title("Leave-agent-model-out externality check")
    fig.tight_layout()
    fig.savefig(FIGURES / "benchguard_paper_leave_model.png")
    plt.close(fig)

    summary = {
        "main_auc_50": float(strong[(strong["model"] == "strong_command_linear_svc") & (strong["prefix_fraction"] == 0.5)]["roc_auc"].iloc[0]),
        "aggressive_scaffold_auc": float(scaffold[scaffold["text_mode"] == "text_aggressive_scaffold_050"]["roc_auc"].iloc[0]),
        "external_auc": external["roc_auc"],
    }
    (DATA / "benchguard_paper_figure_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
