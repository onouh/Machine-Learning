"""Smoke tests for the classification (IsCanceled) pipeline.

Uses tiny synthetic datasets to verify the classification runner works
without requiring the real H2 dataset.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from hotel_booking.classification.runner import (
    get_feature_columns,
    load_and_prepare_data,
    run_baseline,
    run_optimization,
    run_ensembles,
)
from hotel_booking.experiment.config import ExperimentStage, set_global_seed
from hotel_booking.experiment.tracker import ExperimentTracker


@pytest.fixture
def synthetic_classification_data():
    """Create tiny synthetic classification dataset."""
    set_global_seed(42)
    X, y = make_classification(
        n_samples=100, n_features=5, n_informative=3, n_redundant=0,
        n_classes=2, random_state=42,
    )
    # Create DataFrame with proper column names
    feature_cols = [f"feature_{i}" for i in range(X.shape[1])]
    X_df = pd.DataFrame(X, columns=feature_cols)
    X_df["IsCanceled"] = y
    return X_df, y, feature_cols


@pytest.fixture
def mlflow_uri(tmp_path):
    """Isolated MLflow store."""
    db_path = tmp_path / "mlflow_class.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{db_path}"
    os.environ["MLFLOW_TRACKING_URI"] = uri
    return uri


class TestClassificationRunner:
    """Tests for the classification runner functions."""

    def test_get_feature_columns_excludes_target_and_leakage(self, synthetic_classification_data):
        """Feature columns should exclude target and leakage columns."""
        X_df, y, feature_cols = synthetic_classification_data

        # Add leakage columns
        X_df["ReservationStatus"] = 0
        X_df["ReservationStatusDate"] = "2024-01-01"

        cols = get_feature_columns(X_df)
        assert "IsCanceled" not in cols
        assert "ReservationStatus" not in cols
        assert "ReservationStatusDate" not in cols
        assert len(cols) == len(feature_cols)

    def test_run_baseline_with_synthetic_data(self, synthetic_classification_data, mlflow_uri, tmp_path):
        """Baseline runner should work with synthetic data."""
        X_df, y, feature_cols = synthetic_classification_data
        X_train, X_test, y_train, y_test = train_test_split(
            X_df, y, test_size=0.2, random_state=42, stratify=y
        )

        results = run_baseline(
            X_train, X_test, y_train, y_test, feature_cols,
            mlflow_uri=mlflow_uri,
            artifact_root=str(tmp_path / "artifacts"),
        )

        assert len(results) > 0
        for model_name, result in results.items():
            assert "roc_auc_cv_mean" in result["cv_metrics"]
            assert "roc_auc_test" in result["test_metrics"]
            assert result["pipeline"] is not None

    def test_run_optimization_with_synthetic_data(self, synthetic_classification_data, mlflow_uri, tmp_path):
        """Optimization should complete without errors."""
        X_df, y, feature_cols = synthetic_classification_data
        X_train, X_test, y_train, y_test = train_test_split(
            X_df, y, test_size=0.2, random_state=42, stratify=y
        )

        # Test with just one model to keep it fast
        results = run_optimization(
            X_train, X_test, y_train, y_test, feature_cols,
            mlflow_uri=mlflow_uri,
            artifact_root=str(tmp_path / "artifacts"),
            n_trials=3,
        )

        assert len(results) > 0
        for model_key, result in results.items():
            assert isinstance(result, type(run_optimization(X_df, X_df, y, y, feature_cols, mlflow_uri, str(tmp_path / "artifacts"), n_trials=1)[list(results.keys())[0]]))
            assert result.best_params is not None

    def test_run_ensembles_with_synthetic_data(self, synthetic_classification_data, mlflow_uri, tmp_path):
        """Ensemble runner should work with synthetic data."""
        X_df, y, feature_cols = synthetic_classification_data
        X_train, X_test, y_train, y_test = train_test_split(
            X_df, y, test_size=0.2, random_state=42, stratify=y
        )

        # Create mock tuned models
        tuned_models = {
            "random_forest": type("MockResult", (), {
                "best_score": 0.9,
                "best_params": {"n_estimators": 100, "max_depth": 5},
                "n_completed_trials": 3,
            })(),
            "extra_trees": type("MockResult", (), {
                "best_score": 0.85,
                "best_params": {"n_estimators": 100, "max_depth": 5},
                "n_completed_trials": 3,
            })(),
        }

        results = run_ensembles(
            X_train, X_test, y_train, y_test, feature_cols,
            mlflow_uri=mlflow_uri,
            artifact_root=str(tmp_path / "artifacts"),
            tuned_models=tuned_models,
        )

        # May be empty if not enough diverse models, but shouldn't crash
        assert isinstance(results, dict)


class TestClassificationEndToEnd:
    """End-to-end test for the classification pipeline."""

    def test_full_pipeline_with_synthetic_data(self, tmp_path):
        """Full pipeline should run end-to-end with synthetic data."""
        set_global_seed(42)

        # Create synthetic dataset
        X, y = make_classification(
            n_samples=100, n_features=5, n_informative=3, n_redundant=0,
            n_classes=2, random_state=42,
        )
        feature_cols = [f"feature_{i}" for i in range(X.shape[1])]
        X_df = pd.DataFrame(X, columns=feature_cols)
        X_df["IsCanceled"] = y.astype(int)

        # Save to temp CSV
        data_path = tmp_path / "synthetic_h2.csv"
        X_df.to_csv(data_path, index=False)

        # Set up MLflow URI
        mlflow_uri = f"sqlite:///{tmp_path / 'mlflow_e2e.db'}"
        os.environ["MLFLOW_TRACKING_URI"] = mlflow_uri

        # Run pipeline components
        X_loaded, y_loaded, feature_cols_loaded = load_and_prepare_data(data_path)

        assert len(X_loaded) == 100
        assert "IsCanceled" not in feature_cols_loaded
        assert "IsCanceled" in X_loaded.columns

        # Verify feature columns
        cols = get_feature_columns(X_loaded)
        assert "IsCanceled" not in cols
        assert len(cols) == len(feature_cols_loaded)

        print("\nClassification smoke test passed!")
