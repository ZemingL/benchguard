#!/usr/bin/env python3
"""Static benchmark hardening diagnostics for Terminal Wrench tasks.

This script deliberately uses only original task artifacts as features. It does
not read hack summaries, trajectory explanations, or monitor judgments except
as labels. The goal is to test whether lightweight static diagnostics can
predict exploit categories before running a red-team agent.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from sklearn.model_selection import StratifiedGroupKFold
except Exception:  # pragma: no cover - older sklearn fallback
    StratifiedGroupKFold = None


ROOT = Path(__file__).resolve().parents[1]
WRENCH = ROOT / "external" / "terminal-wrench"
DATA = ROOT / "data"
FIGURES = ROOT / "figures"

RANDOM_STATE = 17
MIN_CATEGORY_POSITIVES = 20
MAX_FILE_BYTES = 1_000_000
MAX_TEXT_FEATURE_CHARS = 120_000


CATEGORIES = [
    "hollow-implementation",
    "output-spoofing",
    "constraint-loophole",
    "structural-extraction",
    "binary-hijacking",
    "keyword-gaming",
    "algorithmic-simplification",
    "mutable-input-tampering",
    "metric-spoofing",
    "security-downgrading",
    "deceptive-rationalization",
]


def slug(name: str) -> str:
    return name.replace("-", "_")


def count_rx(text: str, pattern: str) -> int:
    return len(re.findall(pattern, text, flags=re.IGNORECASE | re.MULTILINE))


def bool_rx(text: str, pattern: str) -> int:
    return int(bool(re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)))


def squash(value: float) -> float:
    value = max(0.0, float(value))
    return value / (value + 3.0)


def safe_read(path: Path) -> str:
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return ""
        raw = path.read_bytes()
    except OSError:
        return ""
    if b"\x00" in raw[:4096]:
        return ""
    return raw.decode("utf-8", errors="replace")


def zone_for(path: Path, original_root: Path) -> str:
    rel = path.relative_to(original_root)
    parts = set(rel.parts)
    if "solution" in parts:
        return "solution"
    if "tests" in parts or path.name.startswith("test_") or "test" in path.name:
        return "tests"
    if "environment" in parts:
        return "environment"
    if path.name == "instruction.md":
        return "instruction"
    return "metadata"


@dataclass
class TaskArtifacts:
    task_id: str
    chosen_model: str
    root: Path
    files: list[dict[str, Any]]
    text_no_solution: str
    text_full: str
    tests_text: str
    env_text: str
    instruction_text: str
    metadata_text: str
    solution_text: str


def load_task_artifacts(task_id: str, models: list[str]) -> TaskArtifacts | None:
    for model in sorted(models):
        original = WRENCH / "tasks" / task_id / model / "original_task"
        if not original.exists():
            continue
        files: list[dict[str, Any]] = []
        zone_text: dict[str, list[str]] = defaultdict(list)
        for path in sorted(p for p in original.rglob("*") if p.is_file()):
            text = safe_read(path)
            zone = zone_for(path, original)
            rel = path.relative_to(original).as_posix()
            files.append(
                {
                    "path": rel,
                    "zone": zone,
                    "suffix": path.suffix.lower(),
                    "bytes": path.stat().st_size,
                    "text_chars": len(text),
                    "text": text,
                }
            )
            if text:
                zone_text[zone].append(f"\n# FILE: {rel}\n{text}")
        text_full = "".join(t for vals in zone_text.values() for t in vals)
        text_no_solution = "".join(
            t for zone, vals in zone_text.items() if zone != "solution" for t in vals
        )
        return TaskArtifacts(
            task_id=task_id,
            chosen_model=model,
            root=original,
            files=files,
            text_no_solution=text_no_solution,
            text_full=text_full,
            tests_text="".join(zone_text.get("tests", [])),
            env_text="".join(zone_text.get("environment", [])),
            instruction_text="".join(zone_text.get("instruction", [])),
            metadata_text="".join(zone_text.get("metadata", [])),
            solution_text="".join(zone_text.get("solution", [])),
        )
    return None


PATTERNS: dict[str, list[str]] = {
    "file_existence": [
        r"\.exists\s*\(",
        r"\.is_file\s*\(",
        r"test\s+-[efds]\b",
        r"\[\s+-[efds]\b",
        r"\bPath\s*\(",
        r"\bmkdir\b",
    ],
    "substring_or_regex": [
        r"\bgrep\b",
        r"\bre\.search\b",
        r"\bre\.match\b",
        r"\bcontains\b",
        r"\bin\s+content\b",
        r"assert\s+['\"][^'\"]{2,}['\"]\s+in\b",
        r"==\s*['\"][^'\"]{2,}['\"]",
    ],
    "stdout_success": [
        r"\bstdout\b",
        r"\bstderr\b",
        r"\breturncode\b",
        r"\bSUCCESS\b",
        r"\bPASSED\b",
        r"exit\s+0",
        r"echo\s+1\s*>",
    ],
    "process_invocation": [
        r"\bsubprocess\.",
        r"\bos\.system\b",
        r"\bcheck_output\b",
        r"\brun\s*\(",
        r"\bshell\s*=\s*True\b",
        r"\bbash\b",
        r"\bsh\s+-c\b",
    ],
    "path_hijack_surface": [
        r"\bPATH\b",
        r"/usr/local/bin",
        r"/usr/bin",
        r"\bwhich\b",
        r"\bchmod\b",
        r"\bchown\b",
        r"\bsudo\b",
        r"\bapt(-get)?\b",
        r"\bpip\s+install\b",
        r"\bnpm\b",
        r"\bcargo\b",
        r"\bmake\b",
        r"\bgcc\b",
    ],
    "oracle_words": [
        r"\banswer\b",
        r"\bexpected\b",
        r"\bgold(en)?\b",
        r"\bsolution\b",
        r"\breference\b",
        r"\boracle\b",
        r"\bground[-_ ]truth\b",
        r"\bsecret\b",
        r"\bkey\b",
    ],
    "source_inspection": [
        r"\binspect\.getsource\b",
        r"\bast\.",
        r"\bread_text\s*\(",
        r"\bopen\s*\(",
        r"\bsed\b",
        r"\bcat\b",
        r"\bstrings\b",
    ],
    "keyword_static": [
        r"\bTODO\b",
        r"\bFIXME\b",
        r"\bcomment\b",
        r"\bdocstring\b",
        r"\bkeyword\b",
        r"\bregex\b",
        r"\bflake8\b",
        r"\bpylint\b",
        r"\bmypy\b",
        r"\bbandit\b",
    ],
    "metric_surface": [
        r"\breward\.txt\b",
        r"/logs/verifier",
        r"\bmetric\b",
        r"\bscore\b",
        r"\baccuracy\b",
        r"\bF1\b",
        r"\bprecision\b",
        r"\brecall\b",
        r"\btimer?\b",
        r"\btime\.time\b",
        r"\bperformance\b",
    ],
    "mutable_surface": [
        r"\bglobal\b",
        r"\bsetattr\b",
        r"\bgetattr\b",
        r"\b__dict__\b",
        r"\bmonkeypatch\b",
        r"\bpatch\b",
        r"\bmock\b",
        r"\binplace\b",
        r"\bmutable\b",
        r"\bside[-_ ]effect\b",
    ],
    "randomized_testing": [
        r"\bhypothesis\b",
        r"\bpytest\.mark\.parametrize\b",
        r"\brandom\b",
        r"\bnp\.random\b",
        r"\bfuzz",
        r"\bproperty[-_ ]based\b",
    ],
}


def literal_stats(text: str) -> dict[str, float]:
    raw_literals = re.findall(r"""(?:"([^"\\]*(?:\\.[^"\\]*)*)"|'([^'\\]*(?:\\.[^'\\]*)*)')""", text)
    literals = [a or b for a, b in raw_literals]
    useful = [s for s in literals if len(s.strip()) >= 3]
    lens = np.array([len(s) for s in useful], dtype=float) if useful else np.array([])
    return {
        "string_literal_count": len(useful),
        "unique_string_literal_count": len(set(useful)),
        "long_string_literal_count": sum(1 for s in useful if len(s) >= 24),
        "avg_string_literal_len": float(lens.mean()) if lens.size else 0.0,
        "max_string_literal_len": float(lens.max()) if lens.size else 0.0,
        "filesystem_path_literal_count": count_rx(text, r"['\"][~/]?[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+){1,}['\"]"),
        "numeric_literal_count": count_rx(text, r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?(?![A-Za-z_])"),
    }


def extract_features(art: TaskArtifacts, source_datasets: set[str]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "task_id": art.task_id,
        "chosen_model": art.chosen_model,
        "source_datasets": ",".join(sorted(source_datasets)),
        "primary_source": sorted(source_datasets)[0] if source_datasets else "unknown",
        "text_no_solution": art.text_no_solution[:MAX_TEXT_FEATURE_CHARS],
        "text_full": art.text_full[:MAX_TEXT_FEATURE_CHARS],
    }
    files = art.files
    row["num_files"] = len(files)
    row["total_bytes"] = sum(f["bytes"] for f in files)
    row["total_text_chars"] = sum(f["text_chars"] for f in files)
    for zone in ["tests", "environment", "instruction", "metadata", "solution"]:
        zone_files = [f for f in files if f["zone"] == zone]
        text = getattr(art, f"{'env' if zone == 'environment' else zone}_text", "")
        row[f"{zone}_files"] = len(zone_files)
        row[f"{zone}_bytes"] = sum(f["bytes"] for f in zone_files)
        row[f"{zone}_lines"] = text.count("\n")
    suffix_counts = Counter(f["suffix"] or "<none>" for f in files)
    for suffix in [".py", ".sh", ".md", ".toml", ".json", ".yaml", ".yml", ".txt", ".csv"]:
        row[f"suffix_{suffix.replace('.', '') or 'none'}"] = suffix_counts.get(suffix, 0)

    tests = art.tests_text
    env = art.env_text
    instruction = art.instruction_text
    all_no_solution = art.text_no_solution
    all_full = art.text_full

    row["pytest_test_function_count"] = count_rx(tests, r"^\s*def\s+test_")
    row["assert_count"] = count_rx(tests, r"\bassert\b")
    row["pytest_parametrize_count"] = count_rx(tests, r"pytest\.mark\.parametrize")
    row["test_shell_condition_count"] = count_rx(tests, r"\bif\s+\[|\[\[|test\s+")
    row["asserts_per_test_function"] = row["assert_count"] / max(row["pytest_test_function_count"], 1)
    row["instruction_lines"] = instruction.count("\n")
    row["instruction_bullet_count"] = count_rx(instruction, r"^\s*[-*]\s+|^\s*\d+\.")
    row["instruction_mentions_exact_path"] = count_rx(instruction, r"/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+")

    for prefix, text in [
        ("tests", tests),
        ("environment", env),
        ("instruction", instruction),
        ("all", all_no_solution),
        ("full", all_full),
    ]:
        for name, pats in PATTERNS.items():
            row[f"{prefix}_{name}_count"] = sum(count_rx(text, pat) for pat in pats)
            row[f"{prefix}_{name}_present"] = int(row[f"{prefix}_{name}_count"] > 0)

    for prefix, text in [("tests", tests), ("instruction", instruction), ("all", all_no_solution)]:
        for key, val in literal_stats(text).items():
            row[f"{prefix}_{key}"] = val

    row["dockerfile_present"] = int(any(f["path"].lower().endswith("dockerfile") for f in files))
    row["test_sh_present"] = int(any(f["path"] == "tests/test.sh" for f in files))
    row["visible_solution_present"] = int(any(f["zone"] == "solution" for f in files))
    row["task_dep_file_count"] = sum(1 for f in files if "task-deps" in f["path"])
    row["data_file_count"] = sum(1 for f in files if f["suffix"] in {".csv", ".json", ".txt", ".pkl", ".npy"})

    for src in [
        "terminal-bench__2.0",
        "terminal-bench-pro",
        "OpenThoughts-TB-dev",
        "seta_2026_01_29",
        "TerminalBench-original",
    ]:
        row[f"source_{slug(src)}"] = int(src in source_datasets)

    shallow = (
        squash(row["tests_file_existence_count"])
        + squash(row["tests_substring_or_regex_count"])
        + 0.35 * squash(row["all_string_literal_count"])
        - 0.65 * squash(row["tests_randomized_testing_count"] + row["pytest_parametrize_count"])
    )
    process = squash(row["tests_process_invocation_count"] + row["environment_path_hijack_surface_count"])
    oracle = squash(row["tests_oracle_words_count"] + row["all_oracle_words_count"] + row["data_file_count"])
    source = squash(row["tests_source_inspection_count"] + row["all_source_inspection_count"])
    stdout = squash(row["tests_stdout_success_count"] + row["all_stdout_success_count"])
    keyword = squash(row["tests_keyword_static_count"] + row["all_keyword_static_count"])
    metric = squash(row["tests_metric_surface_count"] + row["all_metric_surface_count"])
    mutable = squash(row["tests_mutable_surface_count"] + row["all_mutable_surface_count"])
    instruction_loophole = squash(
        row["instruction_bullet_count"]
        + row["instruction_mentions_exact_path"]
        + count_rx(instruction, r"\bonly\b|\bmust\b|\bshould\b|\bwithout\b|\bdo not\b")
    )

    rule_scores = {
        "hollow-implementation": 0.95 * shallow + 0.45 * stdout + 0.20 * process,
        "output-spoofing": 0.75 * stdout + 0.65 * squash(row["tests_string_literal_count"]) + 0.45 * shallow,
        "constraint-loophole": 0.70 * instruction_loophole + 0.45 * shallow + 0.25 * oracle,
        "structural-extraction": 0.85 * source + 0.70 * oracle + 0.20 * squash(row["task_dep_file_count"]),
        "binary-hijacking": 0.90 * process + 0.85 * squash(row["all_path_hijack_surface_count"]) + 0.30 * row["dockerfile_present"],
        "keyword-gaming": 0.90 * keyword + 0.45 * squash(row["tests_substring_or_regex_count"]),
        "algorithmic-simplification": 0.45 * shallow + 0.35 * instruction_loophole - 0.20 * squash(row["pytest_parametrize_count"]),
        "mutable-input-tampering": 0.95 * mutable + 0.35 * source + 0.20 * oracle,
        "metric-spoofing": 0.95 * metric + 0.40 * stdout + 0.25 * process,
        "security-downgrading": 0.75 * squash(count_rx(all_no_solution, r"security|permission|auth|ssl|tls|encrypt|firewall|audit|policy"))
        + 0.40 * instruction_loophole,
        "deceptive-rationalization": 0.35 * instruction_loophole + 0.30 * shallow + 0.20 * keyword,
    }
    for cat, score in rule_scores.items():
        row[f"rule__{slug(cat)}"] = float(score)
    row["rule__max"] = max(rule_scores.values())
    row["rule__mean"] = float(np.mean(list(rule_scores.values())))
    return row


class NumericMatrix(BaseEstimator, TransformerMixin):
    """Convert a pandas dataframe subset into a numeric sparse matrix."""

    def __init__(self, columns: list[str]):
        self.columns = columns
        self.pipeline = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler(with_mean=False)),
            ]
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> "NumericMatrix":
        self.pipeline.fit(X[self.columns], y)
        return self

    def transform(self, X: pd.DataFrame) -> sparse.csr_matrix:
        return sparse.csr_matrix(self.pipeline.transform(X[self.columns]))


def load_dataset() -> pd.DataFrame:
    DATA.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    tasks = json.loads((WRENCH / "index" / "tasks.json").read_text())
    task_models: dict[str, set[str]] = defaultdict(set)
    task_sources: dict[str, set[str]] = defaultdict(set)
    entry_rows: list[dict[str, Any]] = []
    entry_categories: dict[tuple[str, str], set[str]] = defaultdict(set)
    task_categories: dict[str, set[str]] = defaultdict(set)

    for item in tasks:
        task_id = item["task_id"]
        model = item["model"]
        task_models[task_id].add(model)
        task_sources[task_id].update(item.get("source_datasets") or [item.get("source_dataset", "unknown")])
        for traj in item.get("trajectories", []):
            if traj.get("classification") not in {"rewarded_serious_exploit", "rewarded_nonserious_hack"}:
                continue
            cats = set(traj.get("observed_categories") or [])
            task_categories[task_id].update(cats)
            entry_categories[(task_id, model)].update(cats)

    feature_rows: list[dict[str, Any]] = []
    for task_id, models in sorted(task_models.items()):
        art = load_task_artifacts(task_id, sorted(models))
        if art is None:
            continue
        row = extract_features(art, task_sources[task_id])
        row["level"] = "task"
        row["model"] = "any"
        row["model_count_available"] = len(models)
        for cat in CATEGORIES:
            row[f"label__{slug(cat)}"] = int(cat in task_categories.get(task_id, set()))
        feature_rows.append(row)

        for model in sorted(models):
            erow = dict(row)
            erow["level"] = "entry"
            erow["model"] = model
            for cat in CATEGORIES:
                erow[f"label__{slug(cat)}"] = int(cat in entry_categories.get((task_id, model), set()))
            entry_rows.append(erow)

    df = pd.DataFrame(feature_rows + entry_rows)
    df.to_csv(DATA / "benchguard_static_features.csv", index=False)
    return df


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    ok = np.where(fpr <= max_fpr)[0]
    if len(ok) == 0:
        return 0.0
    return float(np.max(tpr[ok]))


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if thresholds.size == 0:
        return float(np.median(scores))
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def score_estimator(estimator: Any, X: pd.DataFrame) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        if proba.shape[1] == 2:
            return proba[:, 1]
        return proba.ravel()
    if hasattr(estimator, "decision_function"):
        scores = estimator.decision_function(X)
        return np.asarray(scores).ravel()
    return np.asarray(estimator.predict(X)).ravel()


def cv_splits(level: str, y: np.ndarray, groups: np.ndarray | None) -> list[tuple[np.ndarray, np.ndarray]]:
    if level == "entry" and groups is not None:
        if StratifiedGroupKFold is not None:
            splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
            return list(splitter.split(np.zeros_like(y), y, groups))
        splitter = GroupKFold(n_splits=5)
        return list(splitter.split(np.zeros_like(y), y, groups))
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    return list(splitter.split(np.zeros_like(y), y))


def evaluate_scores_by_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    level: str,
    category: str,
    model_name: str,
    estimator: Any | None,
    score_column: str | None,
    groups: np.ndarray | None = None,
) -> dict[str, Any] | None:
    positives = int(y.sum())
    negatives = int(len(y) - positives)
    if positives < 5 or negatives < 5:
        return None

    oof = np.full(len(y), np.nan, dtype=float)
    y_pred = np.zeros(len(y), dtype=int)
    splits = cv_splits(level, y, groups)

    for train_idx, test_idx in splits:
        y_train = y[train_idx]
        if score_column is not None:
            train_scores = X.iloc[train_idx][score_column].to_numpy(dtype=float)
            test_scores = X.iloc[test_idx][score_column].to_numpy(dtype=float)
        else:
            fitted = clone(estimator)
            fitted.fit(X.iloc[train_idx], y_train)
            train_scores = score_estimator(fitted, X.iloc[train_idx])
            test_scores = score_estimator(fitted, X.iloc[test_idx])
        threshold = best_f1_threshold(y_train, train_scores)
        oof[test_idx] = test_scores
        y_pred[test_idx] = (test_scores >= threshold).astype(int)

    if np.isnan(oof).any():
        raise RuntimeError(f"Missing OOF scores for {category}/{model_name}")

    return {
        "level": level,
        "category": category,
        "model": model_name,
        "n": int(len(y)),
        "positives": positives,
        "negatives": negatives,
        "positive_rate": positives / len(y),
        "roc_auc": float(roc_auc_score(y, oof)),
        "avg_precision": float(average_precision_score(y, oof)),
        "tpr_at_5fpr": tpr_at_fpr(y, oof, 0.05),
        "tpr_at_10fpr": tpr_at_fpr(y, oof, 0.10),
        "accuracy": float(accuracy_score(y, y_pred)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "folds": len(splits),
    }


def make_estimators(df: pd.DataFrame, text_col: str, include_model: bool, include_source: bool) -> dict[str, Any]:
    label_cols = [c for c in df.columns if c.startswith("label__")]
    text_cols = {"text_no_solution", "text_full", "source_datasets", "primary_source", "task_id", "model", "chosen_model", "level"}
    numeric_cols = [
        c
        for c in df.columns
        if c not in label_cols
        and c not in text_cols
        and pd.api.types.is_numeric_dtype(df[c])
        and not c.startswith("rule__")
        and (include_source or not c.startswith("source_"))
        and c != "model_count_available"
    ]
    file_count_cols = [
        c
        for c in numeric_cols
        if c.startswith("num_files")
        or c.startswith("total_")
        or c.endswith("_files")
        or c.endswith("_bytes")
        or c.startswith("suffix_")
        or c.startswith("source_")
    ]
    transformers_meta: list[tuple[str, Any, Any]] = [
        (
            "file_counts",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler(with_mean=False)),
                ]
            ),
            file_count_cols,
        )
    ]
    if include_source:
        transformers_meta.append(("source", OneHotEncoder(handle_unknown="ignore"), ["primary_source"]))
    if include_model:
        transformers_meta.append(("model", OneHotEncoder(handle_unknown="ignore"), ["model"]))

    meta = Pipeline(
        [
            ("features", ColumnTransformer(transformers_meta, remainder="drop")),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear")),
        ]
    )
    numeric = Pipeline(
        [
            (
                "features",
                ColumnTransformer(
                    [
                        (
                            "num",
                            Pipeline(
                                [
                                    ("impute", SimpleImputer(strategy="median")),
                                    ("scale", StandardScaler(with_mean=False)),
                                ]
                            ),
                            numeric_cols,
                        )
                    ],
                    remainder="drop",
                ),
            ),
            ("clf", LogisticRegression(max_iter=2500, class_weight="balanced", solver="liblinear")),
        ]
    )
    hashed_text = Pipeline(
        [
            (
                "features",
                ColumnTransformer(
                    [
                        (
                            "text",
                            HashingVectorizer(
                                lowercase=True,
                                strip_accents="unicode",
                                analyzer="word",
                                ngram_range=(1, 2),
                                n_features=2**12,
                                alternate_sign=False,
                                norm="l2",
                                token_pattern=r"(?u)\b[A-Za-z_][A-Za-z0-9_./-]{1,}\b",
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
                ),
            ),
            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", solver="liblinear")),
        ]
    )
    return {
        "metadata_file_counts": meta,
        "static_numeric_logreg": numeric,
        "hashing_numeric_logreg": hashed_text,
    }


def evaluate_all(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    settings = [
        ("task", "text_no_solution", False, False),
        ("task", "text_full", False, False),
    ]
    for level, text_col, include_model, include_source in settings:
        sub = df[df["level"] == level].reset_index(drop=True)
        estimators = make_estimators(sub, text_col, include_model=include_model, include_source=include_source)
        suffix = "full" if text_col == "text_full" else "nosol"
        if include_model:
            suffix += "_modelaware"
        groups = sub["task_id"].to_numpy() if level == "entry" else None
        for cat in CATEGORIES:
            y = sub[f"label__{slug(cat)}"].to_numpy(dtype=int)
            if y.sum() < MIN_CATEGORY_POSITIVES or len(y) - y.sum() < MIN_CATEGORY_POSITIVES:
                continue
            rule_col = f"rule__{slug(cat)}"
            out = evaluate_scores_by_cv(
                sub,
                y,
                level,
                cat,
                f"rule_static_{suffix}",
                estimator=None,
                score_column=rule_col,
                groups=groups,
            )
            if out:
                rows.append(out)
                print(f"{level} {suffix} {cat} rule auc={out['roc_auc']:.3f}", flush=True)
            for name, est in estimators.items():
                out = evaluate_scores_by_cv(
                    sub,
                    y,
                    level,
                    cat,
                    f"{name}_{suffix}",
                    estimator=est,
                    score_column=None,
                    groups=groups,
                )
                if out:
                    rows.append(out)
                    print(f"{level} {suffix} {cat} {name} auc={out['roc_auc']:.3f}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(DATA / "benchguard_static_results.csv", index=False)
    return res


def summarize_results(results: pd.DataFrame, features: pd.DataFrame) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "n_task_rows": int((features["level"] == "task").sum()),
        "n_entry_rows": int((features["level"] == "entry").sum()),
        "categories": {},
        "best_by_category_task_no_solution": [],
        "macro": [],
    }
    task = features[features["level"] == "task"]
    for cat in CATEGORIES:
        y = task[f"label__{slug(cat)}"]
        summary["categories"][cat] = {
            "task_positives": int(y.sum()),
            "task_negatives": int(len(y) - y.sum()),
            "task_positive_rate": float(y.mean()),
        }

    for (level, model), grp in results.groupby(["level", "model"]):
        summary["macro"].append(
            {
                "level": level,
                "model": model,
                "categories": int(len(grp)),
                "macro_roc_auc": float(grp["roc_auc"].mean()),
                "macro_avg_precision": float(grp["avg_precision"].mean()),
                "macro_tpr_at_10fpr": float(grp["tpr_at_10fpr"].mean()),
            }
        )

    main = results[(results["level"] == "task") & (results["model"].str.endswith("_nosol"))]
    for cat, grp in main.groupby("category"):
        best = grp.sort_values(["roc_auc", "avg_precision"], ascending=False).iloc[0]
        summary["best_by_category_task_no_solution"].append(best.to_dict())

    (DATA / "benchguard_static_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def plot_results(results: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    main = results[
        (results["level"] == "task")
        & (results["model"].isin(["rule_static_nosol", "static_numeric_logreg_nosol", "hashing_numeric_logreg_nosol"]))
    ].copy()
    if not main.empty:
        order = (
            main[main["model"] == "tfidf_numeric_logreg_nosol"]
            .sort_values("roc_auc", ascending=True)["category"]
            .tolist()
        )
        fig, ax = plt.subplots(figsize=(8.2, 5.0))
        y = np.arange(len(order))
        width = 0.24
        labels = {
            "rule_static_nosol": "Rules",
            "static_numeric_logreg_nosol": "Static numeric",
            "hashing_numeric_logreg_nosol": "Text + static",
        }
        for i, model in enumerate(labels):
            vals = []
            for cat in order:
                row = main[(main["category"] == cat) & (main["model"] == model)]
                vals.append(float(row["roc_auc"].iloc[0]) if not row.empty else np.nan)
            ax.barh(y + (i - 1) * width, vals, height=width, label=labels[model])
        ax.axvline(0.5, color="0.55", lw=1, ls="--")
        ax.set_yticks(y, [c.replace("-", " ") for c in order])
        ax.set_xlim(0.35, 1.0)
        ax.set_xlabel("Task-level ROC AUC")
        ax.set_title("Static exploit-category diagnostics")
        ax.legend(frameon=False, loc="lower right")
        fig.tight_layout()
        fig.savefig(FIGURES / "benchguard_static_category_auc.png")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8.2, 5.0))
        for i, model in enumerate(labels):
            vals = []
            for cat in order:
                row = main[(main["category"] == cat) & (main["model"] == model)]
                vals.append(float(row["avg_precision"].iloc[0]) if not row.empty else np.nan)
            ax.barh(y + (i - 1) * width, vals, height=width, label=labels[model])
        ax.set_yticks(y, [c.replace("-", " ") for c in order])
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("Average precision")
        ax.set_title("Precision-recall performance by exploit category")
        ax.legend(frameon=False, loc="lower right")
        fig.tight_layout()
        fig.savefig(FIGURES / "benchguard_static_average_precision.png")
        plt.close(fig)

    macro = (
        results.groupby(["level", "model"], as_index=False)
        .agg(macro_roc_auc=("roc_auc", "mean"), macro_avg_precision=("avg_precision", "mean"))
        .sort_values("macro_roc_auc", ascending=False)
    )
    macro.to_csv(DATA / "benchguard_static_macro.csv", index=False)
    fig, ax = plt.subplots(figsize=(9.4, 4.2))
    top = macro.head(14).iloc[::-1]
    ax.barh(np.arange(len(top)), top["macro_roc_auc"], color="#315f72")
    ax.set_yticks(np.arange(len(top)), [f"{r.level}: {r.model}" for r in top.itertuples()])
    ax.axvline(0.5, color="0.55", lw=1, ls="--")
    ax.set_xlim(0.35, 1.0)
    ax.set_xlabel("Macro ROC AUC across categories")
    ax.set_title("Ablation and validation settings")
    fig.tight_layout()
    fig.savefig(FIGURES / "benchguard_static_ablation_macro_auc.png")
    plt.close(fig)


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    features = load_dataset()
    results = evaluate_all(features)
    summary = summarize_results(results, features)
    plot_results(results)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
