# BenchGuard CIKM Artifact

This repository contains the anonymous review artifact for BenchGuard, a
command-only forensic triage monitor for reward-hacking trajectories.

## Contents

- `scripts/`: training, evaluation, robustness, deployment, and plotting code.
- `data/`: aggregate result tables, sanitized prediction tables, and numeric
  feature metadata used to verify the paper's reported results.
- `figures/`: generated figures used by the submission.
- `data/SANITIZATION.json`: exact transforms applied before publishing.

Raw Terminal Wrench task artifacts and full command-text trajectory tables are
not redistributed here. They contain benchmark task text and canary strings, and
the largest raw extracted table is too large for normal GitHub hosting. The
artifact therefore keeps aggregate outputs and sanitized tables public while
leaving full-from-raw reruns to users who obtain the source corpora separately.

## Quick Reproduction

Create a Python environment, install dependencies, and regenerate the paper
figures from the included result tables:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/benchguard_paper_figures.py
```

The script writes refreshed PNGs under `figures/` and updates
`data/benchguard_paper_figure_summary.json`.

To recompute the deployment bootstrap tables from sanitized OOF scores:

```bash
python scripts/benchguard_deployment_analysis.py
```

This uses `data/benchguard_interpretability_oof.csv`, which omits raw command
text but retains task ids, labels, scores, and metadata.

## Full From-Raw Rerun

For a full rerun from raw trajectories, place the Terminal Wrench corpus at:

```text
external/terminal-wrench
```

Then run the analysis scripts from the repository root. The main sequence used
for this artifact was:

```bash
python scripts/benchguard_text_monitor.py
python scripts/benchguard_text_monitor_strong.py
python scripts/benchguard_robustness.py
python scripts/benchguard_hard_negative_fast.py
python scripts/benchguard_interpretability.py
python scripts/benchguard_deployment_analysis.py
python scripts/benchguard_external_prompts_eval.py
python scripts/benchguard_scaffold_ablation.py
python scripts/benchguard_make_robustness_plots.py
python scripts/benchguard_paper_figures.py
```

`benchguard_external_prompts_eval.py` fetches the public
`matonski/reward-hacking-prompts` dataset through Hugging Face `datasets`.

## Sanitized Data Policy

The public tables intentionally remove:

- raw command text columns from row-level trajectory extracts;
- raw task artifact text from static-feature extracts;
- external prompt solution text;
- error-case command snippets.

The retained files are sufficient to verify aggregate numbers, inspect
operating points, regenerate paper figures, and audit the sanitization policy.
Use `data/SANITIZATION.json` for the column-level transform log.

## Anonymous Review Note

This GitHub repository is the source repository for an anonymous review mirror.
Do not put the direct GitHub URL into a double-blind submission PDF. Use the
anonymous mirror URL generated from this repository instead.
