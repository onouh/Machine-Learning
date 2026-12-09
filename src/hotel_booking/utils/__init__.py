"""Shared utilities: project paths, MLflow configuration and seed sweeping.

This package is installed with the rest of ``hotel_booking``; every task runner,
the CLI and the standalone scripts import their paths and tracking settings
from here instead of hardcoding relative locations.
"""

from hotel_booking.utils.mlflow_utils import (
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_EXPERIMENT,
    DEFAULT_TRACKING_URI,
    MlflowSettings,
    configure_mlflow,
    ensure_experiment,
    experiment_name_for_task,
    resolve_tracking_uri,
    start_run,
)
from hotel_booking.utils.paths import (
    PROJECT_ROOT,
    default_artifact_root,
    default_data_path,
    default_output_dir,
    default_report_dir,
    default_tracking_uri,
    resolve_path,
)

__all__ = [
    "DEFAULT_ARTIFACT_DIR",
    "DEFAULT_EXPERIMENT",
    "DEFAULT_TRACKING_URI",
    "MlflowSettings",
    "PROJECT_ROOT",
    "configure_mlflow",
    "default_artifact_root",
    "default_data_path",
    "default_output_dir",
    "default_report_dir",
    "default_tracking_uri",
    "ensure_experiment",
    "experiment_name_for_task",
    "resolve_path",
    "resolve_tracking_uri",
    "start_run",
]
