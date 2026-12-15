"""Centralized MLflow configuration for every hotel-booking mode.

Defaults point at a local SQLite tracking store and a local artifact directory::

    tracking URI : sqlite:///<repo>/mlflow.db
    artifacts    : <repo>/mlartifacts

Both are overridable through the standard environment variables
``MLFLOW_TRACKING_URI`` and ``MLFLOW_ARTIFACT_ROOT`` (read at call time), or per
call via the ``settings`` / ``tracking_uri`` / ``artifact_root`` arguments.

Typical use::

    from hotel_booking.utils.mlflow_utils import configure_mlflow, start_run

    configure_mlflow()
    with start_run(run_name="smoke-test"):
        import mlflow
        mlflow.log_param("seed", 42)
        mlflow.log_metric("rmse", 1.23)

``ExperimentTracker`` builds on these helpers, so CLI runs, ad-hoc scripts and
tests all write to the same store by default.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hotel_booking.utils.paths import (
    PROJECT_ROOT,
    default_artifact_root,
    default_tracking_uri,
    resolve_path,
)

TRACKING_URI_ENV_VAR = "MLFLOW_TRACKING_URI"
ARTIFACT_ROOT_ENV_VAR = "MLFLOW_ARTIFACT_ROOT"
EXPERIMENT_NAME_ENV_VAR = "MLFLOW_EXPERIMENT_NAME"

DEFAULT_EXPERIMENT = "hotel-booking"
#: Module-level snapshot used for keyword-argument defaults. Explicit calls to
#: :func:`resolve_tracking_uri` still read the environment at call time.
DEFAULT_TRACKING_URI = os.getenv(TRACKING_URI_ENV_VAR) or default_tracking_uri()
DEFAULT_ARTIFACT_DIR = default_artifact_root()


@dataclass(frozen=True)
class MlflowSettings:
    """Resolved tracking location for one process or one run."""

    tracking_uri: str
    artifact_root: Path

    def as_env(self) -> dict[str, str]:
        """Environment variables that reproduce these settings."""
        return {
            TRACKING_URI_ENV_VAR: self.tracking_uri,
            ARTIFACT_ROOT_ENV_VAR: str(self.artifact_root),
        }


def resolve_tracking_uri(uri: str | Path | None = None) -> str:
    """Normalize a tracking URI or a bare path to a local SQLite database.

    ``None`` falls back to ``MLFLOW_TRACKING_URI`` and then to
    ``sqlite:///<repo>/mlflow.db``. Paths are resolved to absolute paths so the
    store does not move with the current working directory.
    """
    raw = str(uri or os.getenv(TRACKING_URI_ENV_VAR) or default_tracking_uri())
    if "://" in raw or raw.startswith(("sqlite:", "file:", "databricks")):
        return raw
    return f"sqlite:///{resolve_path(raw).resolve()}"


def resolve_artifact_root(root: str | Path | None = None) -> Path:
    """Normalize the artifact directory, defaulting to ``<repo>/mlartifacts``."""
    raw: str | Path = (
        root or os.getenv(ARTIFACT_ROOT_ENV_VAR) or default_artifact_root()
    )
    return resolve_path(raw).resolve()


def current_settings() -> MlflowSettings:
    """Read the effective settings from the environment without side effects."""
    return MlflowSettings(
        tracking_uri=resolve_tracking_uri(),
        artifact_root=resolve_artifact_root(),
    )


def configure_mlflow(
    tracking_uri: str | Path | None = None,
    artifact_root: str | Path | None = None,
) -> MlflowSettings:
    """Point MLflow at the local store and make sure its directories exist.

    Exports the resolved values as environment variables as well, because
    MLflow's fluent API and Optuna's MLflow callbacks read them directly.
    """
    settings = MlflowSettings(
        tracking_uri=resolve_tracking_uri(tracking_uri),
        artifact_root=resolve_artifact_root(artifact_root),
    )
    settings.artifact_root.mkdir(parents=True, exist_ok=True)
    for key, value in settings.as_env().items():
        os.environ[key] = value

    import mlflow

    mlflow.set_tracking_uri(settings.tracking_uri)
    return settings


def ensure_experiment(
    name: str = DEFAULT_EXPERIMENT,
    settings: MlflowSettings | None = None,
) -> str:
    """Return the id of *name*, creating the experiment if it does not exist."""
    from mlflow.tracking import MlflowClient

    resolved = settings or current_settings()
    resolved.artifact_root.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=resolved.tracking_uri)
    experiment = client.get_experiment_by_name(name)
    if experiment is not None:
        return experiment.experiment_id
    try:
        return client.create_experiment(
            name, artifact_location=str(resolved.artifact_root)
        )
    except Exception:
        # A concurrent process may have created it between the two calls.
        experiment = client.get_experiment_by_name(name)
        if experiment is None:
            raise
        return experiment.experiment_id


def experiment_name_for_task(task: str) -> str:
    """Canonical MLflow experiment name for one modelling mode."""
    return f"{DEFAULT_EXPERIMENT}-{task}"


def _activate(settings: MlflowSettings | None) -> MlflowSettings:
    """Make *settings* the process-wide MLflow target and return them."""
    if settings is None:
        return configure_mlflow()
    return configure_mlflow(settings.tracking_uri, settings.artifact_root)


def use_experiment(
    name: str = DEFAULT_EXPERIMENT,
    settings: MlflowSettings | None = None,
) -> str:
    """Ensure *name* exists and make it MLflow's active experiment."""
    resolved = _activate(settings)
    experiment_id = ensure_experiment(name, settings=resolved)

    import mlflow

    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id


@contextmanager
def start_run(
    run_name: str | None = None,
    *,
    experiment_name: str = DEFAULT_EXPERIMENT,
    settings: MlflowSettings | None = None,
    nested: bool = False,
    tags: Mapping[str, Any] | None = None,
) -> Iterator[Any]:
    """Open an MLflow run in a guaranteed-existing experiment.

    The run is terminated by MLflow's context manager even when the body raises,
    so a failed stage never leaves a dangling ``RUNNING`` entry in the store.
    """
    import mlflow

    resolved = _activate(settings)
    experiment_id = ensure_experiment(experiment_name, settings=resolved)
    with mlflow.start_run(
        run_name=run_name,
        experiment_id=experiment_id,
        nested=nested,
        tags=dict(tags or {}),
    ) as run:
        yield run


def list_experiments(uri: str | Path | None = None) -> list[tuple[str, str]]:
    """Return ``(experiment_id, name)`` pairs from the tracking store."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=resolve_tracking_uri(uri))
    return [
        (experiment.experiment_id, experiment.name)
        for experiment in client.search_experiments()
    ]


def verify_tracking_store(uri: str | Path | None = None) -> list[tuple[str, str]]:
    """Connect to the store and return its experiments, raising on failure."""
    experiments = list_experiments(uri)
    if not experiments:
        raise RuntimeError("MLflow tracking store is reachable but has no experiments.")
    return experiments


__all__ = [
    "ARTIFACT_ROOT_ENV_VAR",
    "DEFAULT_ARTIFACT_DIR",
    "DEFAULT_EXPERIMENT",
    "DEFAULT_TRACKING_URI",
    "MlflowSettings",
    "PROJECT_ROOT",
    "TRACKING_URI_ENV_VAR",
    "configure_mlflow",
    "current_settings",
    "ensure_experiment",
    "experiment_name_for_task",
    "list_experiments",
    "resolve_artifact_root",
    "resolve_tracking_uri",
    "start_run",
    "use_experiment",
    "verify_tracking_store",
]
