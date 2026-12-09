"""Fast smoke tests for the `deduplicate_and_group` path across all runners.

Uses tiny synthetic frames and n_trials=1 to verify the dedup_and_group pipeline
path runs and that the holdout is scored once, on its unmodified population.
The runners must NOT emit a `test_dedup_metrics` key: re-scoring the test set
after de-duplicating it changes the evaluation population after seeing it
(audit M9).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

# Import synthetic frame generators from existing test modules

spec_cls = importlib.util.spec_from_file_location(
    "test_classification", Path("tests/test_classification.py")
)
mod_cls = importlib.util.module_from_spec(spec_cls)
spec_cls.loader.exec_module(mod_cls)

spec_reg = importlib.util.spec_from_file_location(
    "test_regression", Path("tests/test_regression.py")
)
mod_reg = importlib.util.module_from_spec(spec_reg)
spec_reg.loader.exec_module(mod_reg)

spec_clust = importlib.util.spec_from_file_location(
    "test_clustering", Path("tests/test_clustering.py")
)
mod_clust = importlib.util.module_from_spec(spec_clust)
spec_clust.loader.exec_module(mod_clust)


@pytest.fixture
def synthetic_csv_cls(tmp_path):
    path = tmp_path / "synthetic_h2.csv"
    mod_cls._synthetic_frame().to_csv(path, index=False)
    return path


@pytest.fixture
def tiny_cls_models():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    return {
        "LogisticRegression": lambda **kw: LogisticRegression(max_iter=200, **kw),
        "RandomForestClassifier": lambda **kw: RandomForestClassifier(
            n_estimators=3, max_features="sqrt", random_state=42, n_jobs=1, **kw
        ),
    }


@pytest.fixture
def synthetic_csv_reg(tmp_path):
    path = tmp_path / "synthetic_h2_reg.csv"
    mod_reg._synthetic_frame().to_csv(path, index=False)
    return path


@pytest.fixture
def tiny_reg_models():
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression

    return {
        "LinearRegression": lambda **kw: LinearRegression(**kw),
        "RandomForestRegressor": lambda **kw: RandomForestRegressor(
            n_estimators=3, random_state=42, n_jobs=1, **kw
        ),
    }


@pytest.fixture
def synthetic_csv_clust(tmp_path):
    path = tmp_path / "synthetic_h2_clust.csv"
    mod_clust._synthetic_frame().to_csv(path, index=False)
    return path


def test_classification_dedup_smoke(synthetic_csv_cls, tmp_path, tiny_cls_models):
    from hotel_booking.classification.runner import run_classification_pipeline

    result = run_classification_pipeline(
        data_path=str(synthetic_csv_cls),
        mlflow_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        artifact_root=str(tmp_path / "artifacts"),
        output_dir=str(tmp_path / "outputs"),
        report_dir=str(tmp_path / "docs" / "reports"),
        n_trials=1,
        n_splits=2,
        tuning_folds=2,
        baseline_models=tiny_cls_models,
        tuning_model_names=["LogisticRegression"],
        run_ensemble=False,
        run_sensitivity=False,
        duplicate_handling="deduplicate_and_group",
    )

    # Audit M9: the holdout is scored once, on its unmodified population, so the
    # runner must no longer emit a de-duplicated test score.
    baseline = result.get("baseline", {})
    for model_name, model_result in baseline.items():
        assert "test_dedup_metrics" not in model_result, (
            f"Holdout must not be re-scored on a de-duplicated population ({model_name})"
        )
        assert "test_metrics" in model_result, f"Missing test_metrics for {model_name}"

    # Check no failed models
    failed = [k for k, v in baseline.items() if v.get("status") == "FAILED"]
    assert len(failed) == 0, f"Failed models: {failed}"


def test_regression_dedup_smoke(synthetic_csv_reg, tmp_path, tiny_reg_models):
    from hotel_booking.regression.runner import run_regression_pipeline

    result = run_regression_pipeline(
        data_path=str(synthetic_csv_reg),
        mlflow_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        artifact_root=str(tmp_path / "artifacts"),
        output_dir=str(tmp_path / "outputs"),
        report_dir=str(tmp_path / "docs" / "reports"),
        n_trials=1,
        duplicate_handling="deduplicate_and_group",
    )

    baseline = result.get("baseline", {})
    for model_name, model_result in baseline.items():
        assert "test_dedup_metrics" not in model_result, (
            f"Holdout must not be re-scored on a de-duplicated population ({model_name})"
        )
        assert "test_metrics" in model_result, f"Missing test_metrics for {model_name}"

    failed = [k for k, v in baseline.items() if v.get("status") == "FAILED"]
    assert len(failed) == 0, f"Failed models: {failed}"


def test_clustering_dedup_smoke(synthetic_csv_clust, tmp_path):
    from hotel_booking.clustering.runner import run_clustering_pipeline

    result = run_clustering_pipeline(
        data_path=str(synthetic_csv_clust),
        mlflow_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        artifact_root=str(tmp_path / "artifacts"),
        output_dir=str(tmp_path / "outputs"),
        report_dir=str(tmp_path / "docs" / "reports"),
        n_trials=1,
        duplicate_handling="deduplicate_and_group",
    )

    baseline = result.get("baseline", {})
    failed = [k for k, v in baseline.items() if v.get("status") == "FAILED"]
    assert len(failed) == 0, f"Failed models: {failed}"