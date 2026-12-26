"""Tests for the GitHub Actions workflow, dispatch runner."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from scripts import ci_run_models

WORKFLOW_PATH = Path(".github/workflows/run-models.yml")


# ---------------------------------------------------------------------------
# Task 1: GitHub Actions workflow & ci_run_models tests
# ---------------------------------------------------------------------------


def test_workflow_yaml_structure_and_security() -> None:
    doc = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    trigger = doc.get("on") or doc.get(True)
    assert "workflow_dispatch" in trigger
    inputs = trigger["workflow_dispatch"]["inputs"]
    assert {"task", "models", "mode", "dataset_path", "resume", "extra_args"} <= set(inputs)
    assert inputs["task"]["type"] == "choice"
    assert inputs["mode"]["type"] == "choice"
    assert inputs["resume"]["type"] == "boolean"
    assert inputs["models"]["default"] == "all"

    job = doc["jobs"]["run-models"]
    steps = job["steps"]
    upload_steps = [
        s for s in steps if str(s.get("uses", "")).startswith("actions/upload-artifact")
    ]
    assert upload_steps, "Expected actions/upload-artifact step"
    artifact_name = upload_steps[0]["with"]["name"]
    assert "inputs.task" in artifact_name
    assert "inputs.mode" in artifact_name
    assert "github.run_id" in artifact_name

    # Security check: workflow inputs must pass through env:, never interpolated into run:.
    for step in steps:
        run_block = step.get("run", "")
        assert "${{ inputs." not in run_block


def test_ci_runner_validation_and_injection_guards(tmp_path: Path) -> None:
    cfg = ci_run_models.validate_inputs(
        task="regression",
        models="Ridge,LinearSVR",
        mode="smoke",
        resume=True,
        extra_args="--n-trials 3 --seed 7 --quick",
        run_dir=tmp_path / "run",
    )
    assert cfg.models == ["Ridge", "LinearSVR"]
    assert cfg.extra_options["n_trials"] == 3
    assert cfg.extra_options["seed"] == 7
    assert cfg.extra_options["quick"] is True

    with pytest.raises(ValueError, match="Unsupported task"):
        ci_run_models.validate_inputs(task="badtask", models="all", mode="smoke")

    with pytest.raises(ValueError, match="Unsupported mode"):
        ci_run_models.validate_inputs(task="regression", models="all", mode="ultra")

    with pytest.raises(ValueError, match="Unknown model"):
        ci_run_models.validate_inputs(task="regression", models="NotARealModel", mode="smoke")

    with pytest.raises(ValueError, match="Unsafe characters"):
        ci_run_models.validate_inputs(
            task="regression",
            models="all",
            mode="smoke",
            extra_args="--seed 42; rm -rf /",
        )

    with pytest.raises(ValueError, match="Unsupported flag"):
        ci_run_models.validate_inputs(
            task="regression",
            models="all",
            mode="smoke",
            extra_args="--evil-flag 1",
        )


def test_ci_runner_smoke_execution_summary_and_resume(tmp_path: Path, monkeypatch) -> None:
    summary_file = tmp_path / "gha_summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))
    # Force the deterministic synthetic smoke dataset fallback instead of reading 79k H2.csv.
    monkeypatch.setattr(ci_run_models, "default_data_path", lambda: tmp_path / "missing_H2.csv")

    run_dir = tmp_path / "ci_out"
    code = ci_run_models.main(
        [
            "--task", "regression",
            "--models", "Ridge",
            "--mode", "smoke",
            "--run-dir", str(run_dir),
        ]
    )
    assert code == 0
    assert (run_dir / "summary.md").is_file()
    summary_text = summary_file.read_text(encoding="utf-8")
    assert "## On-Demand ML Run" in summary_text
    assert "`regression`" in summary_text
    assert (run_dir / ".checkpoint_regression_smoke.done").is_file()

    # Re-run with --resume: should skip re-running via checkpoint cleanly.
    code_resume = ci_run_models.main(
        [
            "--task", "regression",
            "--models", "Ridge",
            "--mode", "smoke",
            "--resume",
            "--run-dir", str(run_dir),
        ]
    )
    assert code_resume == 0
    assert os.path.isfile(run_dir / "reports" / "regression_summary.csv")
