"""Tests for the unified task dispatcher (no model training)."""

from __future__ import annotations

import dataclasses

import pytest

from hotel_booking.pipeline import (
    CLASSIFICATION,
    CLUSTERING,
    PIPELINES,
    REGRESSION,
    TASKS,
    PipelineConfig,
    resolve_pipeline,
    run_pipeline,
)


def test_all_three_modes_are_registered() -> None:
    assert set(TASKS) == {CLASSIFICATION, REGRESSION, CLUSTERING}
    assert set(PIPELINES) == set(TASKS)


def test_resolve_pipeline_selects_the_matching_pipeline() -> None:
    assert resolve_pipeline(REGRESSION).target == "ADR"
    assert resolve_pipeline(CLASSIFICATION).target == "IsCanceled"
    assert resolve_pipeline(CLUSTERING).target == ""
    assert resolve_pipeline(CLUSTERING).primary_metric == "silhouette"


def test_unknown_task_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported task"):
        resolve_pipeline("forecasting")
    with pytest.raises(ValueError, match="Unsupported task"):
        PipelineConfig(task="forecasting")


def test_missing_dataset_raises_before_training(tmp_path) -> None:
    config = PipelineConfig(task=REGRESSION, data_path=tmp_path / "missing.csv")

    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        config.require_dataset()


def test_run_pipeline_dispatches_to_the_selected_pipeline(monkeypatch, tmp_path) -> None:
    data_path = tmp_path / "h2.csv"
    data_path.write_text("column\n1\n", encoding="utf-8")
    seen: list[PipelineConfig] = []

    # Swap in a stub runner so the test never trains a model.
    stub = dataclasses.replace(
        PIPELINES[CLUSTERING], run=lambda config: seen.append(config) or {"ok": True}
    )
    monkeypatch.setitem(PIPELINES, CLUSTERING, stub)

    result = run_pipeline(PipelineConfig(task=CLUSTERING, data_path=data_path))

    assert result == {"ok": True}
    assert seen and seen[0].task == CLUSTERING


def test_run_pipeline_all_runs_every_mode(monkeypatch, tmp_path) -> None:
    data_path = tmp_path / "h2.csv"
    data_path.write_text("column\n1\n", encoding="utf-8")
    called: list[str] = []

    for task in TASKS:
        stub = dataclasses.replace(
            PIPELINES[task], run=lambda config: called.append(config.task) or {}
        )
        monkeypatch.setitem(PIPELINES, task, stub)

    run_pipeline(PipelineConfig(task="all", data_path=data_path))

    assert called == list(TASKS)
