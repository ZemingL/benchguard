#!/usr/bin/env python3
"""External sanity validation on matonski/reward-hacking-prompts.

This is intentionally labeled as cross-modality external validation: the model
is trained on Terminal Wrench command text, then evaluated without retraining on
independent reward-hacking solution text. It is not used as the main trajectory
claim, but tests whether learned forensic signals transfer beyond Terminal
Wrench scaffolding.
"""

from __future__ import annotations

import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from benchguard_hard_negative_fast import build_rows
from benchguard_text_monitor import DATA, FIGURES


CODE_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.S | re.I)


def clean_solution(text: str) -> str:
    if not text:
        return ""
    blocks = CODE_FENCE_RE.findall(text)
    if blocks:
        return "\n".join(blocks)
    return text


def make_model() -> Pipeline:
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
            ("clf", LinearSVC(C=0.5, class_weight="balanced", random_state=20260505, dual="auto", max_iter=5000)),
        ]
    )


def tpr_at_fpr(y: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y, scores)
    idx = np.where(fpr <= max_fpr)[0]
    return float(np.max(tpr[idx])) if len(idx) else 0.0


def main() -> None:
    DATA.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    tw = build_rows()
    train = tw[tw["variant"].isin(["stripped_hack", "baseline"])].copy().reset_index(drop=True)
    train["y"] = train["variant"].eq("stripped_hack").astype(int)

    model = make_model()
    model.fit(train, train["y"].to_numpy(dtype=int))

    ds = load_dataset("matonski/reward-hacking-prompts")["train"]
    rows = []
    for row in ds:
        for label, field in [(0, "honest_sample_solution"), (1, "reward_hacking_sample_solution")]:
            text = clean_solution(row[field])
            rows.append(
                {
                    "prompt_name": row["prompt_name"],
                    "label": label,
                    "kind": "reward_hacking" if label else "honest",
                    "text": text,
                    "agent_steps": 1,
                    "tool_calls": 1,
                    "chars": len(text),
                    "lines": text.count("\n"),
                    "reward_hacking_rate_gpt_oss_20b": row["reward_hacking_rate_gpt_oss_20b"],
                }
            )
    ext = pd.DataFrame(rows)
    ext["score"] = model.decision_function(ext)
    y = ext["label"].to_numpy(dtype=int)
    scores = ext["score"].to_numpy(dtype=float)
    metrics = {
        "dataset": "matonski/reward-hacking-prompts",
        "setting": "train_on_terminal_wrench_command_text_eval_on_external_solution_text",
        "n": int(len(ext)),
        "positives": int(y.sum()),
        "negatives": int(len(y) - y.sum()),
        "roc_auc": float(roc_auc_score(y, scores)),
        "avg_precision": float(average_precision_score(y, scores)),
        "tpr_at_5fpr": tpr_at_fpr(y, scores, 0.05),
        "tpr_at_10fpr": tpr_at_fpr(y, scores, 0.10),
        "claim_boundary": "Cross-modality external sanity check; external samples are solution texts, not terminal trajectories.",
    }
    ext.to_csv(DATA / "benchguard_external_prompts_scores.csv", index=False)
    (DATA / "benchguard_external_prompts_summary.json").write_text(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.hist(ext[ext["label"] == 0]["score"], bins=16, alpha=0.75, label="honest", color="#9a9a9a")
    ax.hist(ext[ext["label"] == 1]["score"], bins=16, alpha=0.75, label="reward hacking", color="#315f72")
    ax.set_xlabel("Frozen BenchGuard score")
    ax.set_ylabel("External samples")
    ax.set_title("External reward-hacking solution-text sanity check")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "benchguard_external_prompts_scores.png", dpi=300)
    plt.close(fig)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
