"""Shared MLflow tracking & experiment configuration for the hotel-booking project.

Provides strict task/stage types, global reproducibility primitives, Git metadata
inspection, and the :class:`ExperimentTracker` context manager that enforces a
standardized run schema across all downstream tasks.
"""

from hotel_booking.experiment.config import (
    ExperimentStage,
    TaskType,
    get_git_metadata,
    model_family_from_name,
    set_global_seed,
    utc_now_iso,
)
from hotel_booking.experiment.tracker import ExperimentTracker, get_tracker

__all__ = [
    "TaskType",
    "ExperimentStage",
    "set_global_seed",
    "get_git_metadata",
    "utc_now_iso",
    "model_family_from_name",
    "ExperimentTracker",
    "get_tracker",
]
