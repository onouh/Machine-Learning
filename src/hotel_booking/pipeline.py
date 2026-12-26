"""Unified pipeline for the three ML modes (classification, regression, clustering).

Each mode keeps its own runner, but every entry point (CLI, app, tests) goes
through this module. ``PipelineConfig.task`` is the model selection: it decides
which family of models is trained, which target and metric are used, and which
runner executes the shared stages (baseline -> tuning -> ensemble -> report).

Usage::

    from hotel_booking.pipeline import PipelineConfig, run_pipeline

    result = run_pipeline(PipelineConfig(task="regression", n_trials=5))

    # Run every mode in sequence:
    results = run_pipeline(PipelineConfig(task="all"))
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Mode names (the "model selection" values understood by the dispatcher)
# ---------------------------------------------------------------------------

CLASSIFICATION = "classification"
REGRESSION = "regression"
CLUSTERING = "clustering"

# Order used by ``task="all"`` and by the CLI choices.
TASKS: tuple[str, ...] = (CLASSIFICATION, REGRESSION, CLUSTERING)
ALL_TASKS = "all"

# ---------------------------------------------------------------------------
# Duplicate-handling mode selection
# ---------------------------------------------------------------------------

DUPE_MODE_GROUP_FOLDS = "group_folds"  # existing: groups keep duplicates together in folds
DUPE_MODE_DEDUPLICATE_TRAIN = "deduplicate_train"  # remove exact duplicates from training data
DUPE_MODE_DEDUPLICATE_AND_GROUP = "deduplicate_and_group"  # both: deduplicate + group folds

VALID_DUPE_MODES = (
    DUPE_MODE_GROUP_FOLDS,
    DUPE_MODE_DEDUPLICATE_TRAIN,
    DUPE_MODE_DEDUPLICATE_AND_GROUP,
)

DEFAULT_DATA_PATH = Path("data/raw/H2.csv")
DEFAULT_MLFLOW_URI = "sqlite:///artifacts/metrics.db"


@dataclass(frozen=True)
class PipelineConfig:
    """Options shared by every task pipeline."""

    task: str = REGRESSION
    data_path: Path = DEFAULT_DATA_PATH
    mlflow_uri: str = DEFAULT_MLFLOW_URI
    artifact_root: str = "artifacts"
    output_dir: str = "outputs"
    report_dir: str = "docs/reports"
    n_trials: int = 20
    timeout_sec: int = 900
    seed: int = 42
    # Supervised modes: voting/stacking ensembles. Clustering: consensus partition.
    run_ensemble: bool = True
    # Duplicate handling mode: group_folds (existing behaviour), deduplicate_train,
    # or deduplicate_and_group. Selectable without breaking backward compatibility.
    duplicate_handling: str = "group_folds"
    # Regression-only stage selection (ignored by the other tasks):
    # baseline | optimize | ensemble | all; quick caps Optuna trials.
    stage: str = "all"
    quick: bool = False
    tune_top_k: int | None = 6
    # Strict CV-only governance: never score or log holdout metrics.
    cv_only: bool = False
    # Phase B single-shot sealed holdout evaluation of a locked CV #1 winner.
    locked_model: str | None = None
    locked_artifact: str | None = None
    # Regression v2 burn-in & causal feature controls
    n_splits: int = 4
    min_train_checkout_days: int = 365
    use_otb: bool = True
    use_season_priors: bool = True
    recency_half_life_days: float | None = None

    def __post_init__(self) -> None:
        # Accept strings from argparse and normalise to a Path once.
        object.__setattr__(self, "data_path", Path(self.data_path))
        # Fail fast on a typo instead of deep inside a runner.
        if self.task not in (*TASKS, ALL_TASKS):
            raise ValueError(
                f"Unsupported task {self.task!r}; expected one of {(*TASKS, ALL_TASKS)}."
            )
        if self.stage not in ("baseline", "optimize", "ensemble", "all"):
            raise ValueError(
                f"Unsupported stage {self.stage!r}; expected baseline|optimize|ensemble|all."
            )
        if self.duplicate_handling not in VALID_DUPE_MODES:
            raise ValueError(
                f"Unsupported duplicate_handling mode {self.duplicate_handling!r}; "
                f"expected one of {VALID_DUPE_MODES}."
            )

    def for_task(self, task: str) -> PipelineConfig:
        """Return a copy of this config aimed at another task."""
        return replace(self, task=task)

    def require_dataset(self) -> Path:
        """Return the dataset path or raise an actionable ``FileNotFoundError``."""
        if not self.data_path.is_file():
            raise FileNotFoundError(
                f"Dataset not found: {self.data_path}. See data/README.md for setup instructions."
            )
        return self.data_path


@dataclass(frozen=True)
class TaskPipeline:
    """Metadata plus the adapter that runs one task's existing pipeline."""

    task: str
    target: str
    primary_metric: str
    run: Callable[[PipelineConfig], dict[str, Any]]


# ---------------------------------------------------------------------------
# Adapters: map the shared config onto each runner's keyword arguments
# ---------------------------------------------------------------------------


def _run_classification(config: PipelineConfig) -> dict[str, Any]:
    """Run the IsCanceled benchmark (ROC-AUC, threshold tuning, ensembles)."""
    # Imported lazily so this module stays cheap and optional model libraries
    # (xgboost/lightgbm) load only when the pipeline actually runs.
    from hotel_booking.classification.runner import run_classification_pipeline

    return run_classification_pipeline(
        data_path=str(config.data_path),
        mlflow_uri=config.mlflow_uri,
        artifact_root=config.artifact_root,
        output_dir=config.output_dir,
        report_dir=config.report_dir,
        n_trials=config.n_trials,
        timeout_sec=config.timeout_sec,
        seed=config.seed,
        run_ensemble=config.run_ensemble,
        duplicate_handling=config.duplicate_handling,
    )


def _run_regression(config: PipelineConfig) -> dict[str, Any]:
    """Run the ADR benchmark (MAE, Optuna tuning, voting/stacking/blending)."""
    from hotel_booking.regression.runner import (
        run_locked_holdout_evaluation,
        run_regression_pipeline,
    )

    if config.locked_model:
        return run_locked_holdout_evaluation(
            locked_model=config.locked_model,
            data_path=str(config.data_path),
            mlflow_uri=config.mlflow_uri,
            artifact_root=config.artifact_root,
            output_dir=config.output_dir,
            report_dir=config.report_dir,
            locked_artifact=config.locked_artifact,
            seed=config.seed,
            n_splits=config.n_splits,
            min_train_checkout_days=config.min_train_checkout_days,
            use_otb=config.use_otb,
            use_season_priors=config.use_season_priors,
            recency_half_life_days=config.recency_half_life_days,
        )

    return run_regression_pipeline(
        data_path=str(config.data_path),
        mlflow_uri=config.mlflow_uri,
        artifact_root=config.artifact_root,
        output_dir=config.output_dir,
        report_dir=config.report_dir,
        n_trials=config.n_trials,
        timeout_sec=config.timeout_sec,
        seed=config.seed,
        n_splits=config.n_splits,
        tuning_folds=config.n_splits,
        min_train_checkout_days=config.min_train_checkout_days,
        use_otb=config.use_otb,
        use_season_priors=config.use_season_priors,
        recency_half_life_days=config.recency_half_life_days,
        run_ensemble=config.run_ensemble,
        duplicate_handling=config.duplicate_handling,
        stage=config.stage,
        quick=config.quick,
        tune_top_k=config.tune_top_k,
        cv_only=config.cv_only,
    )


def _run_clustering(config: PipelineConfig) -> dict[str, Any]:
    """Run the booking-segment benchmark (unsupervised, silhouette/composite)."""
    from hotel_booking.clustering.runner import run_clustering_pipeline

    # ``run_consensus`` is the clustering counterpart of the supervised ensemble.
    return run_clustering_pipeline(
        data_path=str(config.data_path),
        mlflow_uri=config.mlflow_uri,
        artifact_root=config.artifact_root,
        output_dir=config.output_dir,
        report_dir=config.report_dir,
        n_trials=config.n_trials,
        timeout_sec=config.timeout_sec,
        seed=config.seed,
        run_consensus=config.run_ensemble,
        duplicate_handling=config.duplicate_handling,
    )


# ---------------------------------------------------------------------------
# Registry and dispatch
# ---------------------------------------------------------------------------

PIPELINES: dict[str, TaskPipeline] = {
    CLASSIFICATION: TaskPipeline(
        task=CLASSIFICATION,
        target="IsCanceled",
        primary_metric="roc_auc",
        run=_run_classification,
    ),
    REGRESSION: TaskPipeline(
        task=REGRESSION,
        target="ADR",
        primary_metric="rmse",
        run=_run_regression,
    ),
    CLUSTERING: TaskPipeline(
        task=CLUSTERING,
        target="",  # unsupervised: no label is used at any stage
        primary_metric="silhouette",
        run=_run_clustering,
    ),
}


def resolve_pipeline(task: str) -> TaskPipeline:
    """Select the pipeline for *task* (the model-selection switch)."""
    try:
        return PIPELINES[task]
    except KeyError:
        raise ValueError(
            f"Unsupported task {task!r}; expected one of {(*TASKS, ALL_TASKS)}."
        ) from None


def run_pipeline(config: PipelineConfig) -> dict[str, Any]:
    """Run the pipeline selected by ``config.task``.

    ``task="all"`` runs every mode in :data:`TASKS` and returns a mapping of
    task name to that mode's result.
    """
    # "all" is a convenience meta-task, not a pipeline of its own.
    if config.task == ALL_TASKS:
        results: dict[str, Any] = {}
        task_status: dict[str, str] = {}
        any_failed = False
        for task in TASKS:
            try:
                results[task] = run_pipeline(config.for_task(task))
                task_status[task] = "OK"
            except Exception as exc:
                import traceback as _tb
                _tb.print_exc()
                results[task] = {"status": "FAILED", "error": str(exc)}
                task_status[task] = "FAILED"
                any_failed = True
        # Print per-task status table
        print("=" * 70)
        print("PER-TASK STATUS TABLE")
        print("=" * 70)
        print(f"{'Task':<20} {'Status':<10}")
        print("-" * 30)
        for task in TASKS:
            print(f"{task:<20} {task_status[task]:<10}")
        print("=" * 70)
        if any_failed:
            raise RuntimeError("One or more tasks failed during --task all")
        return results

    pipeline = resolve_pipeline(config.task)

    # Validate the shared input before any expensive work starts.
    dataset_path = config.require_dataset()

    # Each runner prints its own stage log; this header shows which mode was
    # selected and where its inputs/outputs live.
    print("=" * 70)
    print(f"PIPELINE SELECTED: {pipeline.task}")
    print(f"  target          : {pipeline.target or '(unsupervised)'}")
    print(f"  primary metric  : {pipeline.primary_metric}")
    print(f"  dataset         : {dataset_path}")
    print("=" * 70)

    return pipeline.run(config)
