"""Shared MLflow tracking wrapper with an enforced run metadata schema.

Every run logged through :class:`ExperimentTracker` records a standardized schema
(audited by the smoke tests and used by the leaderboard generator):

* Required metadata & tags: ``run_id``, ``timestamp``, ``git_commit``, ``branch``,
  ``task``, ``stage``, ``model_family``, ``model_name``, ``is_trial``.
* Required params: full hyperparameters serialized as JSON (also preserved for CSV
  export).
* Required metrics: per-CV metrics (``<metric>_cv_mean``, ``<metric>_cv_std``),
  holdout test metrics (``<metric>_test``), and timing metrics
  (``train_time_sec``, ``inference_time_sec``).

Nested runs are supported for Optuna trials via ``start_child_run``.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd

from hotel_booking.experiment.config import (
    ExperimentStage,
    GitMetadata,
    TaskType,
    get_git_metadata,
    model_family_from_name,
    utc_now_iso,
)

# ---------------------------------------------------------------------------
# Constants & defaults
# ---------------------------------------------------------------------------

DEFAULT_URI = "sqlite:///" + str(Path("artifacts/metrics.db").resolve())
TRACKED_REPORT_DIR = Path("docs/reports")
RAW_OUTPUT_DIR = Path("outputs")

CLASSIFICATION_METRICS = ("roc_auc", "accuracy", "f1")
REGRESSION_METRICS = ("r2", "rmse", "mae")
CLUSTERING_METRICS = ("silhouette", "calinski_harabasz", "davies_bouldin")


def _ensure_sqlite_uri(uri: str | Path) -> str:
    """Coerce a URI to sqlite:/// format required by MLflow 3.x."""
    raw = str(uri)
    if raw.startswith("sqlite:"):
        return raw
    path = Path(raw).resolve()
    return f"sqlite:///{path}"


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------


class ExperimentTracker:
    """Context-manager wrapper around MLflow guaranteeing standardized run schema.

    Typical usage::

        with ExperimentTracker(
            task="classification",
            stage="baseline",
            model_name="XGBClassifier",
            uri="artifacts/metrics.db",
        ) as tracker:
            tracker.log_param("n_estimators", 100)
            tracker.log_metric("accuracy", 0.85)
            tracker.log_model_artifact(pipeline, "pipeline.joblib")
    """

    def __init__(
        self,
        task: TaskType | str,
        stage: ExperimentStage | str,
        model_name: str,
        model_family: str | None = None,
        uri: str | Path | None = None,
        artifact_root: Path | str | None = None,
        parent_run_id: str | None = None,
        stream_level: str = "INFO",
    ) -> None:
        self.task = TaskType(task).value
        self.stage = ExperimentStage(stage).value
        self.model_name = model_name
        self.model_family = model_family or model_family_from_name(model_name)

        self.uri = _ensure_sqlite_uri(uri or DEFAULT_URI)
        self.artifact_root = Path(artifact_root or "artifacts").resolve()
        self.parent_run_id = parent_run_id

        self.run_id: str | None = None
        self._start_time: float = 0.0
        self._client: Any = None

        self.git: GitMetadata = get_git_metadata()
        self._logger = self._make_logger(stream_level)

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> ExperimentTracker:
        from mlflow.tracking import MlflowClient

        os.environ["MLFLOW_TRACKING_URI"] = self.uri
        self._client = MlflowClient()

        experiment_name = self._experiment_name
        try:
            experiment = self._client.get_experiment_by_name(experiment_name)
            if experiment is None:
                experiment_id = self._client.create_experiment(
                    experiment_name, artifact_location=str(self.artifact_root)
                )
            else:
                experiment_id = experiment.experiment_id
        except Exception:
            experiment_id = 0

        run_name = f"{self.task}-{self.stage}-{self.model_name}"
        run = self._client.create_run(experiment_id=experiment_id, run_name=run_name)
        self.run_id = run.info.run_id
        self._start_time = time.time()
        self._log_metadata()
        self._logger.info("started run %s (%s / %s)", self.run_id, self.task, self.stage)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.run_id is not None and self._client is not None:
            try:
                self._client.set_terminated(self.run_id)
            except Exception:
                pass
            elapsed = time.time() - self._start_time
            self._logger.info("finished run %s in %.2fs", self.run_id, elapsed)

    # ------------------------------------------------------------------
    # Metadata + params + metrics  (MLflow 3.x API)
    # ------------------------------------------------------------------

    def _log_metadata(self) -> None:
        """Log the enforced schema metadata + tags for the run."""
        if self._client is None or self.run_id is None:
            return
        now = utc_now_iso()
        tags = {
            "timestamp": now,
            "git_commit": self.git.commit,
            "branch": self.git.branch,
            "task": self.task,
            "stage": self.stage,
            "model_family": self.model_family,
            "model_name": self.model_name,
            "is_trial": "false",
        }
        for key, value in tags.items():
            try:
                self._client.set_tag(self.run_id, key, value)
            except Exception as exc:
                self._logger.warning("failed to set tag %s: %s", key, exc)

    def log_param(self, key: str, value: Any) -> None:
        """Log a single hyperparameter."""
        if self._client is None or self.run_id is None:
            return
        try:
            if isinstance(value, (str, int, float, bool)):
                self._client.log_param(self.run_id, key, value)
            else:
                self._client.log_param(self.run_id, key, json.dumps(value, default=str))
        except Exception as exc:
            self._logger.warning("failed to log param %s: %s", key, exc)

    def log_params(self, params: dict[str, Any]) -> None:
        """Log all hyperparameters as JSON-serialized params."""
        if self._client is None or self.run_id is None:
            return
        try:
            for k, v in params.items():
                if isinstance(v, (str, int, float, bool)):
                    self._client.log_param(self.run_id, k, v)
                else:
                    self._client.log_param(self.run_id, k, json.dumps(v, default=str))
            # ``fetch_runs_df`` reads the whole hyperparameter dict from this tag.
            self._client.set_tag(
                self.run_id, "hyperparameters", json.dumps(params, default=str)
            )
        except Exception as exc:
            self._logger.warning("failed to log params: %s", exc)

    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        """Log a single metric."""
        if self._client is None or self.run_id is None:
            return
        try:
            self._client.log_metric(self.run_id, key, value)
        except Exception as exc:
            self._logger.warning("failed to log metric %s: %s", key, exc)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log all metrics."""
        if self._client is None or self.run_id is None:
            return
        try:
            for k, v in metrics.items():
                self._client.log_metric(self.run_id, k, v)
        except Exception as exc:
            self._logger.warning("failed to log metrics: %s", exc)

    def log_model_artifact(self, obj: Any, artifact_path: str) -> Path:
        """Save *obj* to ``artifacts/<artifact_path>`` and log it to MLflow."""
        dest = self.artifact_root / artifact_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        import joblib

        joblib.dump(obj, dest)
        if self._client is not None and self.run_id is not None:
            try:
                self._client.log_artifact(self.run_id, str(dest))
            except Exception as exc:
                self._logger.warning("failed to log artifact: %s", exc)
        return dest

    def log_dict_artifact(self, data: dict[str, Any], artifact_path: str) -> Path:
        """Persist *data* as JSON under ``artifacts/<artifact_path>``."""
        dest = self.artifact_root / artifact_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        if self._client is not None and self.run_id is not None:
            try:
                self._client.log_artifact(self.run_id, str(dest))
            except Exception as exc:
                self._logger.warning("failed to log dict artifact: %s", exc)
        return dest

    # ------------------------------------------------------------------
    # Nested (child) runs for Optuna trials
    # ------------------------------------------------------------------

    def start_child_run(self, is_trial: bool = True) -> ExperimentTracker:
        """Open a nested child run under the current MLflow run for Optuna trials."""
        if self._client is None or self.run_id is None:
            raise RuntimeError("Parent tracker not initialized")

        # MLflow 3.x uses the run's own id space; child runs are created with
        # the same experiment but linked via the parent_run_id field in tags.
        child_name = f"trial-{int(time.time())}-{self._child_counter()}"
        child = self._client.create_run(
            experiment_id=self._client.get_run(self.run_id).info.experiment_id,
            run_name=child_name,
        )
        child_tracker = ExperimentTracker(
            task=self.task,
            stage=self.stage,
            model_name=self.model_name,
            model_family=self.model_family,
            uri=self.uri,
            artifact_root=self.artifact_root,
            parent_run_id=self.run_id,
        )
        child_tracker.run_id = child.info.run_id
        child_tracker._start_time = time.time()
        child_tracker._client = self._client
        child_tracker.git = self.git
        child_tracker._log_metadata()

        # Tag as trial and link to parent
        try:
            child_tracker._client.set_tag(child.info.run_id, "is_trial", "true")
            child_tracker._client.set_tag(child.info.run_id, "parent_run_id", self.run_id)
        except Exception:
            pass

        return child_tracker

    def _child_counter(self) -> int:
        """Simple counter for unique child run names."""
        if not hasattr(self, "_child_idx"):
            self._child_idx = 0
        self._child_idx += 1
        return self._child_idx

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def _experiment_name(self) -> str:
        return f"hotel-booking-{self.task}"

    def _make_logger(self, level: str):
        import logging

        logger = logging.getLogger(f"hotel_booking.experiment.{self.task}")
        logger.setLevel(getattr(logging, level.upper(), logging.INFO))
        if not logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logger.addHandler(handler)
        return logger

    # ------------------------------------------------------------------
    # Static helpers operating on the live store
    # ------------------------------------------------------------------

    @staticmethod
    def fetch_runs_df(task: TaskType | str) -> pd.DataFrame:
        """Mirror all runs for *task* from the MLflow store into a DataFrame.

        Falls back to reading ``outputs/<task>_all_runs.csv`` when the MLflow
        store is unavailable, so reporting works without a live server.
        """
        uri = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI)
        if not uri.startswith("sqlite:"):
            uri = _ensure_sqlite_uri(uri)

        try:
            from mlflow.tracking import MlflowClient

            client = MlflowClient(tracking_uri=uri)
            experiment = client.get_experiment_by_name(f"hotel-booking-{task}")
            if experiment is None:
                return pd.DataFrame()

            runs = client.search_runs(
                experiment_ids=[experiment.experiment_id],
                order_by=["start_time DESC"],
            )
            rows = []
            for r in runs:
                # MLflow 3.x returns tags as a plain dict, not a TagCollection
                tags = dict(r.data.tags) if r.data.tags else {}
                metrics = dict(r.data.metrics) if r.data.metrics else {}
                rows.append(
                    {
                        "run_id": r.info.run_id,
                        "timestamp": tags.get("timestamp", ""),
                        "git_commit": tags.get("git_commit", ""),
                        "branch": tags.get("branch", ""),
                        "task": tags.get("task", task),
                        "stage": tags.get("stage", ""),
                        "model_family": tags.get("model_family", ""),
                        "model_name": tags.get("model_name", ""),
                        "is_trial": tags.get("is_trial", "false"),
                        "params": tags.get("hyperparameters", ""),
                        "metrics": json.dumps(metrics),
                        "start_time": r.info.start_time,
                        "end_time": r.info.end_time,
                    }
                )
            df = pd.DataFrame(rows)
            return df if not df.empty else pd.DataFrame()
        except Exception:
            csv_path = RAW_OUTPUT_DIR / f"{task}_all_runs.csv"
            if csv_path.is_file():
                return pd.read_csv(csv_path)
            return pd.DataFrame()

    @staticmethod
    def dump_runs_csv(task: TaskType | str, df: pd.DataFrame | None = None) -> Path:
        """Write the raw run table for *task* to ``outputs/<task>_all_runs.csv``."""
        RAW_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        target = RAW_OUTPUT_DIR / f"{task}_all_runs.csv"
        if df is None:
            df = ExperimentTracker.fetch_runs_df(task)
        if df.empty:
            df = pd.DataFrame(
                columns=[
                    "run_id", "timestamp", "git_commit", "branch",
                    "task", "stage", "model_family", "model_name",
                    "is_trial", "params", "metrics", "start_time", "end_time",
                ]
            )
        df.to_csv(target, index=False)
        return target


# ---------------------------------------------------------------------------
# Public factory helpers
# ---------------------------------------------------------------------------


def get_tracker(
    task: TaskType | str,
    stage: ExperimentStage | str,
    model_name: str,
    model_family: str | None = None,
    uri: str | Path | None = None,
) -> ExperimentTracker:
    """Convenience constructor for the tracker with standard defaults."""
    return ExperimentTracker(
        task=task,
        stage=stage,
        model_name=model_name,
        model_family=model_family,
        uri=uri,
    )
