"""Smoke tests for the centralized MLflow configuration.

Everything writes to an isolated SQLite store under ``tmp_path``; the tests
never touch the repository's ``mlflow.db`` or ``mlartifacts/``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from hotel_booking.experiment.tracker import ExperimentTracker
from hotel_booking.utils import mlflow_utils
from hotel_booking.utils.paths import PROJECT_ROOT, resolve_path


def _isolated_settings(tmp_path: Path) -> mlflow_utils.MlflowSettings:
    return mlflow_utils.MlflowSettings(
        tracking_uri=f"sqlite:///{tmp_path / 'tracking.db'}",
        artifact_root=tmp_path / "artifacts",
    )


def test_defaults_are_anchored_at_the_project_root(monkeypatch) -> None:
    monkeypatch.delenv(mlflow_utils.TRACKING_URI_ENV_VAR, raising=False)
    monkeypatch.delenv(mlflow_utils.ARTIFACT_ROOT_ENV_VAR, raising=False)

    assert Path(PROJECT_ROOT, "pyproject.toml").is_file()
    assert mlflow_utils.resolve_tracking_uri() == f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
    assert mlflow_utils.resolve_artifact_root() == PROJECT_ROOT / "mlartifacts"


def test_environment_variables_override_the_defaults(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(mlflow_utils.TRACKING_URI_ENV_VAR, f"sqlite:///{tmp_path / 'env.db'}")
    monkeypatch.setenv(mlflow_utils.ARTIFACT_ROOT_ENV_VAR, str(tmp_path / "env-artifacts"))

    settings = mlflow_utils.current_settings()

    assert settings.tracking_uri == f"sqlite:///{tmp_path / 'env.db'}"
    assert settings.artifact_root == tmp_path / "env-artifacts"


def test_bare_paths_become_sqlite_uris(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(mlflow_utils.TRACKING_URI_ENV_VAR, raising=False)

    assert mlflow_utils.resolve_tracking_uri(tmp_path / "store.db") == (
        f"sqlite:///{tmp_path / 'store.db'}"
    )
    assert mlflow_utils.resolve_tracking_uri("http://127.0.0.1:5001") == (
        "http://127.0.0.1:5001"
    )
    assert resolve_path("data/raw/H2.csv") == PROJECT_ROOT / "data" / "raw" / "H2.csv"


def test_start_run_creates_experiment_and_logs_payload(tmp_path) -> None:
    settings = _isolated_settings(tmp_path)

    import mlflow

    artifact = tmp_path / "smoke.txt"
    artifact.write_text("hello mlflow", encoding="utf-8")

    with mlflow_utils.start_run("smoke-test", settings=settings) as run:
        mlflow.log_param("seed", 42)
        mlflow.log_metric("rmse", 1.25)
        mlflow.log_artifact(str(artifact))
        assert run.info.run_id

    experiments = mlflow_utils.verify_tracking_store(settings.tracking_uri)
    assert mlflow_utils.DEFAULT_EXPERIMENT in {name for _, name in experiments}

    client = mlflow.tracking.MlflowClient(tracking_uri=settings.tracking_uri)
    stored = client.get_run(run.info.run_id)
    assert stored.data.params["seed"] == "42"
    assert stored.data.metrics["rmse"] == pytest.approx(1.25)
    assert "smoke.txt" in {
        artifact.path for artifact in client.list_artifacts(run.info.run_id)
    }


def test_experiment_helpers_are_idempotent(tmp_path) -> None:
    settings = _isolated_settings(tmp_path)

    first = mlflow_utils.ensure_experiment("hotel-booking-regression", settings)
    second = mlflow_utils.ensure_experiment("hotel-booking-regression", settings)

    assert first == second
    assert settings.artifact_root.is_dir()


def test_experiment_tracker_uses_the_shared_store(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "tracker.db"
    monkeypatch.setenv(mlflow_utils.TRACKING_URI_ENV_VAR, f"sqlite:///{db_path}")

    tracker = ExperimentTracker(
        task="regression",
        stage="baseline",
        model_name="Ridge",
        artifact_root=tmp_path / "tracker-artifacts",
    )
    with tracker:
        tracker.log_param("alpha", 1.0)
        tracker.log_metric("rmse", 2.5)

    assert tracker.uri == f"sqlite:///{db_path}"
    assert os.environ[mlflow_utils.TRACKING_URI_ENV_VAR] == tracker.uri

    frame = ExperimentTracker.fetch_runs_df("regression")
    assert frame.loc[frame["run_id"] == tracker.run_id].shape[0] == 1
