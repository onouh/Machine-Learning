"""Shared MLflow tracking & experiment configuration for the hotel-booking project.

Provides strict types, global reproducibility primitives, and Git metadata
inspection used by all downstream experiment branches.
"""

from __future__ import annotations

import os
import random
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

import numpy as np

# ---------------------------------------------------------------------------
# Strict types
# ---------------------------------------------------------------------------


class TaskType(str, Enum):
    """Supported ML task categories."""

    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    CLUSTERING = "clustering"


class ExperimentStage(str, Enum):
    """Experiment lifecycle stages used for MLflow tagging."""

    BASELINE = "baseline"
    OPTIMIZED = "optimized"
    ENSEMBLE = "ensemble"


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def set_global_seed(seed: int = 42, enable_boosting_seeds: bool = True) -> None:
    """Lock the RNGs this process actually uses to *seed*.

    Seeds stdlib ``random`` and NumPy's legacy global RNG, and exports
    ``PYTHONHASHSEED`` so that **child** processes (subprocess launches, repeated
    CLI runs) inherit the same string-hash seed.

    Setting ``PYTHONHASHSEED`` here cannot change the already-running
    interpreter: CPython reads it once at startup. For hash-order reproducibility
    set it in the launcher or CI environment before Python starts, e.g.
    ``PYTHONHASHSEED=42 python main.py ...`` (audit L1).

    Boosting libraries are seeded **per estimator** through their own
    ``random_state`` parameter; there is no documented process-global seed for
    them (audit L2).
    """
    random.seed(seed)
    np.random.seed(seed)
    # Inherited by child processes; has no effect on this interpreter (see above).
    os.environ.setdefault("PYTHONHASHSEED", str(seed))

    if enable_boosting_seeds:
        _set_xgboost_seed(seed)
        _set_lightgbm_seed(seed)


def _set_xgboost_seed(seed: int) -> None:
    """XGBoost exposes no documented global seed; seeding is per estimator.

    Kept as an explicit no-op so callers do not believe a global seed was set.
    Pass ``random_state=seed`` to each ``XGBRegressor`` / ``XGBClassifier``.
    """
    return None


def _set_lightgbm_seed(seed: int) -> None:
    """LightGBM has no documented global seed; seeding is per estimator.

    The previous implementation called ``lgb.global_setting``, which is not a
    public LightGBM API, and swallowed every exception, so it either did nothing
    or failed silently (audit L2). Pass ``random_state=seed`` to each
    ``LGBMRegressor`` / ``LGBMClassifier`` instead — every factory in the
    runners does.
    """
    return None


# ---------------------------------------------------------------------------
# Git metadata
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GitMetadata:
    """Safe, fallback-friendly git context for an experiment run."""

    commit: str
    branch: str
    is_dirty: bool


def get_git_metadata() -> GitMetadata:
    """Return current git commit (short SHA), branch, and dirty flag.

    Gracefully degrades when git is unavailable or the working tree is not a
    repository: ``commit`` and ``branch`` fall back to ``"unknown"`` and
    ``is_dirty`` to ``False``.
    """
    commit: str = "unknown"
    branch: str = "unknown"
    is_dirty: bool = False

    try:
        commit = _run_git(
            ["rev-parse", "--short", "HEAD"], fallback="unknown"
        )
        branch = _run_git(
            ["rev-parse", "--abbrev-ref", "HEAD"], fallback="unknown"
        )
        # A true dirty state requires both a working-tree and index check.
        if commit != "unknown":
            is_dirty = bool(_run_git(["status", "--porcelain"], fallback=""))
    except Exception:
        pass

    return GitMetadata(commit=commit, branch=branch, is_dirty=is_dirty)


def _run_git(args: list[str], fallback: str = "") -> str:
    """Run a git subcommand and return stripped output or *fallback*."""
    try:
        result = subprocess.run(
            ["git"] + args,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            return result.stdout.strip()
        return fallback
    except Exception:
        return fallback


# ---------------------------------------------------------------------------
# Experiment configuration helpers
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    """Current UTC timestamp in ISO-8601 with second resolution."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def model_family_from_name(model_name: str) -> str:
    """Coarse model-family label derived from a model class name.

    Keeps the tracker's ``model_family`` tag consistent across tasks without
    requiring importers to carry a separate registry.
    """
    name = model_name.lower()
    if "sgd" in name or "logistic" in name or "linear" in name:
        return "linear"
    if "xgb" in name or "lightgbm" in name or "lgbm" in name or "gbdt" in name or "hist" in name:
        return "gbdt"
    if "forest" in name or "randomforest" in name:
        return "forest"
    if "svm" in name or "svc" in name:
        return "svm"
    if "hdbscan" in name or "dbscan" in name or "kmeans" in name or "birch" in name:
        return "density"
    if "stacking" in name or "voting" in name or "consensus" in name:
        return "stacking"
    if "mlp" in name or "neural" in name:
        return "neural"
    return "other"
