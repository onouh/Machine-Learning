"""Tracing for the shared hotel-booking training workflow."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any


def trace_stage(operation: Callable[..., Any]) -> Callable[..., Any]:
    """Time a training stage only within an active workflow trace.

    Stage arguments and results can contain datasets and fitted models, so
    record the operation, duration and status without serializing them.
    """

    @wraps(operation)
    def stage(*args: Any, **kwargs: Any) -> Any:
        import mlflow

        if mlflow.get_current_active_span() is None:
            return operation(*args, **kwargs)
        with mlflow.start_span(operation.__name__, span_type="CHAIN"):
            return operation(*args, **kwargs)

    return stage