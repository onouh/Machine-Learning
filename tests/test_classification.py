"""Synthetic smoke tests for the IsCanceled classification benchmark.

All tests use tiny generated frames (never ``data/raw/H2.csv``) and an isolated
MLflow SQLite store under ``tmp_path``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hotel_booking.classification.runner import (
    EXCLUDED_FEATURES,
    TARGET_COLUMN,
    available_model_factories,
    best_threshold,
    classification_metrics,
    get_feature_columns,
    run_classification_pipeline,
    write_summary_csv,
)
from hotel_booking.data.validate import EXPECTED_COLUMNS
from hotel_booking.experiment.config import get_git_metadata, model_family_from_name


def _synthetic_frame(n_rows: int = 200, seed: int = 42) -> pd.DataFrame:
    """Build a small frame with the full H2 schema and a learnable cancel signal."""
    rng = np.random.default_rng(seed)
    lead_time = rng.integers(0, 400, n_rows)
    deposit = rng.choice(["No Deposit", "Non Refund"], n_rows)

    frame = pd.DataFrame(
        {
            "IsCanceled": np.zeros(n_rows, dtype=int),
            "LeadTime": lead_time,
            "ArrivalDateYear": rng.choice([2015, 2016, 2017], n_rows),
            "ArrivalDateMonth": rng.choice(
                ["January", "March", "July", "December"], n_rows
            ),
            "ArrivalDateWeekNumber": rng.integers(1, 52, n_rows),
            "ArrivalDateDayOfMonth": rng.integers(1, 28, n_rows),
            "StaysInWeekendNights": rng.integers(0, 4, n_rows),
            "StaysInWeekNights": rng.integers(0, 10, n_rows),
            "Adults": rng.integers(1, 4, n_rows),
            "Children": rng.integers(0, 3, n_rows),
            "Babies": rng.integers(0, 2, n_rows),
            "Meal": rng.choice(["BB", "HB", "SC"], n_rows),
            "Country": rng.choice(["PRT", "GBR", "FRA", "ESP"], n_rows),
            "MarketSegment": rng.choice(["Online TA", "Direct", "Groups"], n_rows),
            "DistributionChannel": rng.choice(["TA/TO", "Direct", "Corporate"], n_rows),
            "IsRepeatedGuest": rng.integers(0, 2, n_rows),
            "PreviousCancellations": rng.integers(0, 5, n_rows),
            "PreviousBookingsNotCanceled": rng.integers(0, 5, n_rows),
            "ReservedRoomType": rng.choice(["A", "D", "E"], n_rows),
            "AssignedRoomType": rng.choice(["A", "D", "E"], n_rows),
            "BookingChanges": rng.integers(0, 5, n_rows),
            "DepositType": deposit,
            "Agent": rng.integers(1, 200, n_rows),
            "Company": rng.integers(0, 50, n_rows),
            "DaysInWaitingList": rng.integers(0, 20, n_rows),
            "CustomerType": rng.choice(["Transient", "Contract", "Group"], n_rows),
            "RequiredCarParkingSpaces": rng.integers(0, 2, n_rows),
            "TotalOfSpecialRequests": rng.integers(0, 4, n_rows),
            "ReservationStatus": rng.choice(["Check-Out", "Canceled"], n_rows),
            "ReservationStatusDate": "2017-01-01",
            "ADR": np.round(rng.uniform(50, 200, n_rows), 2),
        }
    )
    # Nonlinear logit driven only by features that are available at booking time.
    logit = (
        -1.2
        + 0.006 * lead_time
        - 1.0 * frame["IsRepeatedGuest"].to_numpy()
        + 0.5 * frame["PreviousCancellations"].to_numpy()
        + 1.2 * (deposit == "Non Refund")
    )
    probability = 1.0 / (1.0 + np.exp(-logit))
    frame[TARGET_COLUMN] = rng.binomial(1, probability)
    return frame[list(EXPECTED_COLUMNS)]


@pytest.fixture
def synthetic_csv(tmp_path):
    path = tmp_path / "synthetic_h2.csv"
    _synthetic_frame().to_csv(path, index=False)
    return path


@pytest.fixture
def tiny_models():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    return {
        "LogisticRegression": lambda **kw: LogisticRegression(max_iter=200, **kw),
        "RandomForestClassifier": lambda **kw: RandomForestClassifier(
            n_estimators=5, max_features="sqrt", random_state=42, n_jobs=1, **kw
        ),
    }


class TestFeatureContract:
    def test_leakage_columns_are_excluded(self):
        frame = _synthetic_frame(20)
        features = get_feature_columns(frame)
        assert TARGET_COLUMN not in features
        assert set(features).isdisjoint(EXCLUDED_FEATURES)
        for column in (
            "ReservationStatus",
            "ReservationStatusDate",
            "BookingChanges",
            "DaysInWaitingList",
            "AssignedRoomType",
            "DepositType",
        ):
            assert column not in features
        assert "LeadTime" in features

    def test_booking_date_split_enforces_checkout_embargo(self):
        from hotel_booking.classification.runner import split_data
        from hotel_booking.preprocessing.leakage import (
            booking_dates_from_features,
            checkout_dates_from_features,
        )

        frame = _synthetic_frame(240, seed=7)
        X = frame[get_feature_columns(frame)].copy()
        y = frame[TARGET_COLUMN].astype(int)
        X_train, X_test, _, _ = split_data(X, y, test_size=0.2, seed=42)
        cut_ts = booking_dates_from_features(X_test).min()
        assert (booking_dates_from_features(X_train) < cut_ts).all()
        assert (checkout_dates_from_features(X_train) < cut_ts).all()

    def test_oof_ensembles_require_fit(self):
        from sklearn.exceptions import NotFittedError
        from sklearn.linear_model import LogisticRegression

        from hotel_booking.classification.runner import (
            _ForwardChainingOOFBlenderClassifier,
            _ForwardChainingOOFStackingClassifier,
            make_pipeline,
            split_feature_types,
        )

        frame = _synthetic_frame(40, seed=3)
        cols = get_feature_columns(frame)
        num, cat = split_feature_types(frame[cols], cols)
        base = [("lr", make_pipeline(LogisticRegression(max_iter=200), num, cat))]
        for est in (
            _ForwardChainingOOFStackingClassifier(estimators=base, n_splits=2),
            _ForwardChainingOOFBlenderClassifier(estimators=base, n_splits=2),
        ):
            with pytest.raises(NotFittedError):
                est.predict_proba(frame[cols])

    def test_metrics_and_threshold(self):
        y_true = np.array([0, 0, 1, 1])
        y_proba = np.array([0.1, 0.4, 0.6, 0.9])
        metrics = classification_metrics(y_true, y_proba)
        assert metrics["roc_auc"] == pytest.approx(1.0)
        assert metrics["f1"] == pytest.approx(1.0)
        assert 0.0 <= metrics["log_loss"] <= 2.0
        assert 0.0 <= metrics["brier_score"] <= 1.0

        # A high threshold that sends everything negative must hurt F1.
        assert best_threshold(y_true, y_proba, grid=np.array([0.95])) == pytest.approx(
            0.95
        )

    def test_model_registry_has_diverse_families(self):
        factories = available_model_factories()
        families = {model_family_from_name(name) for name in factories}
        assert len(factories) >= 5
        assert "DummyClassifier" in factories
        assert {"linear", "forest", "gbdt"}.issubset(families)


class TestPipelineEndToEnd:
    def test_full_pipeline_writes_tracked_reports(
        self, synthetic_csv, tmp_path, tiny_models
    ):
        result = run_classification_pipeline(
            data_path=str(synthetic_csv),
            mlflow_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            artifact_root=str(tmp_path / "artifacts"),
            output_dir=str(tmp_path / "outputs"),
            report_dir=str(tmp_path / "docs" / "reports"),
            n_trials=2,
            timeout_sec=120,
            n_splits=2,
            tuning_folds=2,
            baseline_models=tiny_models,
            tuning_model_names=["LogisticRegression", "RandomForestClassifier"],
        )

        assert result["baseline"], "baseline runs missing"
        assert result["optimized"], "tuned runs missing"
        assert result["ensemble"], "ensemble runs missing"
        assert {
            "VotingClassifier",
            "StackingClassifier",
            "WeightedBlending",
        }.issubset(result["ensemble"])

        summary = pd.read_csv(result["paths"]["summary_csv"])
        assert not summary.empty
        # Audit §2.1: PR-AUC is the ranking metric; ROC-AUC is reported alongside.
        for column in ("rank", "stage", "model_name", "avg_precision_cv_mean", "params"):
            assert column in summary.columns
        assert "decision_threshold" in summary["params"].iloc[0]
        assert set(summary["stage"]) >= {"baseline", "optimized", "ensemble"}

        leaderboard = (
            tmp_path / "docs" / "reports" / "classification_leaderboard.md"
        ).read_text()
        assert "Stage Comparison Summary" in leaderboard
        assert "Primary metric: **avg_precision**" in leaderboard

        # Higher ROC-AUC is better, so the top rank must have the largest value.
        ordered = summary.sort_values("rank")
        assert ordered["rank"].is_monotonic_increasing
        assert ordered["primary_value"].is_monotonic_decreasing

    def test_baseline_only_pipeline_still_reports(
        self, synthetic_csv, tmp_path, tiny_models
    ):
        result = run_classification_pipeline(
            data_path=str(synthetic_csv),
            mlflow_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            artifact_root=str(tmp_path / "artifacts"),
            output_dir=str(tmp_path / "outputs"),
            report_dir=str(tmp_path / "docs" / "reports"),
            n_trials=1,
            n_splits=2,
            tuning_folds=2,
            baseline_models=tiny_models,
            tuning_model_names=["LogisticRegression"],
            run_ensemble=False,
        )
        assert result["ensemble"] == {}
        assert result["optimized"]


def test_write_summary_csv_empty_frame(tmp_path):
    path = write_summary_csv("classification", pd.DataFrame(), tmp_path)
    assert path.exists()
    assert path.read_text().strip() == ""


def test_git_metadata_degrades_gracefully():
    metadata = get_git_metadata()
    assert metadata.commit
    assert metadata.branch
