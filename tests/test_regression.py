"""Synthetic smoke tests for the ADR regression benchmark.

All tests use tiny generated frames (never ``data/raw/H2.csv``) and an isolated
MLflow SQLite store under ``tmp_path``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hotel_booking.data.validate import EXPECTED_COLUMNS
from hotel_booking.experiment.config import get_git_metadata, model_family_from_name
from hotel_booking.regression.runner import (
    EXCLUDED_FEATURES,
    TARGET_COLUMN,
    available_model_factories,
    best_per_model_configs,
    choose_promotion,
    get_feature_columns,
    regression_metrics,
    run_regression_pipeline,
    write_summary_csv,
)


def _synthetic_frame(n_rows: int = 180, seed: int = 42) -> pd.DataFrame:
    """Build a small frame with the full H2 schema and a learnable ADR signal."""
    rng = np.random.default_rng(seed)
    lead_time = rng.integers(0, 300, n_rows)
    nights = rng.integers(0, 10, n_rows)
    adults = rng.integers(1, 4, n_rows)

    frame = pd.DataFrame(
        {
            "IsCanceled": rng.integers(0, 2, n_rows),
            "LeadTime": lead_time,
            "ArrivalDateYear": rng.choice([2015, 2016, 2017], n_rows),
            "ArrivalDateMonth": rng.choice(
                ["January", "March", "July", "December"], n_rows
            ),
            "ArrivalDateWeekNumber": rng.integers(1, 52, n_rows),
            "ArrivalDateDayOfMonth": rng.integers(1, 28, n_rows),
            "StaysInWeekendNights": rng.integers(0, 4, n_rows),
            "StaysInWeekNights": nights,
            "Adults": adults,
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
            "DepositType": rng.choice(["No Deposit", "Non Refund"], n_rows),
            "Agent": rng.integers(1, 200, n_rows),
            "Company": rng.integers(0, 50, n_rows),
            "DaysInWaitingList": rng.integers(0, 20, n_rows),
            "CustomerType": rng.choice(["Transient", "Contract", "Group"], n_rows),
            "RequiredCarParkingSpaces": rng.integers(0, 2, n_rows),
            "TotalOfSpecialRequests": rng.integers(0, 4, n_rows),
            "ReservationStatus": rng.choice(["Check-Out", "Canceled"], n_rows),
            "ReservationStatusDate": "2017-01-01",
        }
    )
    # ADR strictly positive and driven by stay/nights/party/season.
    adr = (
        60.0
        + 0.15 * lead_time
        + 8.0 * nights
        + 12.0 * adults
        + 25.0 * (frame["ArrivalDateMonth"] == "July")
        + rng.normal(0, 3, n_rows)
    )
    frame["ADR"] = np.round(np.clip(adr, 5.0, 400.0), 2)
    return frame[list(EXPECTED_COLUMNS)]


@pytest.fixture
def synthetic_csv(tmp_path):
    path = tmp_path / "synthetic_h2.csv"
    _synthetic_frame().to_csv(path, index=False)
    return path


@pytest.fixture
def tiny_models():
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge

    return {
        "Ridge": lambda **kw: Ridge(**kw),
        "RandomForestRegressor": lambda **kw: RandomForestRegressor(
            n_estimators=5, random_state=42, n_jobs=1, **kw
        ),
    }


class TestFeatureContract:
    def test_leakage_columns_are_excluded(self):
        frame = _synthetic_frame(20)
        features = get_feature_columns(frame)
        assert TARGET_COLUMN not in features
        assert "ReservationStatus" not in features
        assert "ReservationStatusDate" not in features
        assert set(features).isdisjoint(EXCLUDED_FEATURES)
        assert "LeadTime" in features and "MarketSegment" in features

    def test_metrics_are_in_adr_units(self):
        y_true = np.array([100.0, 200.0, 0.0])
        y_pred = np.array([90.0, 220.0, 0.0])
        metrics = regression_metrics(y_true, y_pred)
        assert metrics["rmse"] == pytest.approx(np.sqrt((100 + 400) / 3))
        assert metrics["mae"] == pytest.approx(10.0)
        assert metrics["mape"] == pytest.approx(10.0)  # zero row excluded
        assert -1.0 <= metrics["r2"] <= 1.0

    def test_model_registry_has_diverse_families(self):
        factories = available_model_factories()
        families = {model_family_from_name(name) for name in factories}
        assert len(factories) >= 5
        assert {"linear", "forest", "gbdt"}.issubset(families)


class TestPipelineEndToEnd:
    def test_full_pipeline_writes_tracked_reports(self, synthetic_csv, tmp_path, tiny_models):
        result = run_regression_pipeline(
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
            tuning_model_names=["Ridge", "RandomForestRegressor"],
            run_sensitivity=False,
        )

        assert result["baseline"], "baseline runs missing"
        assert result["optimized"], "tuned runs missing"
        assert result["ensemble"], "ensemble runs missing"
        assert {"VotingRegressor", "StackingRegressor", "WeightedBlending"}.issubset(
            result["ensemble"]
        )

        summary = pd.read_csv(result["paths"]["summary_csv"])
        assert not summary.empty
        # Audit C2: MAE is the ranking metric; RMSE is a reported diagnostic.
        for column in ("rank", "stage", "model_name", "mae_cv_mean", "mae_cv_std", "params"):
            assert column in summary.columns
        assert set(summary["stage"]) >= {"baseline", "optimized", "ensemble"}

        leaderboard = (tmp_path / "docs" / "reports" / "regression_leaderboard.md").read_text()
        assert "Stage Comparison Summary" in leaderboard
        assert "Primary metric: **mae**" in leaderboard

        # Ranking must put the lowest holdout RMSE first (primary metric).
        ordered = summary.sort_values("rank")
        assert ordered["rank"].is_monotonic_increasing
        assert ordered["primary_value"].is_monotonic_increasing

    def test_baseline_only_pipeline_still_reports(self, synthetic_csv, tmp_path, tiny_models):
        result = run_regression_pipeline(
            data_path=str(synthetic_csv),
            mlflow_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            artifact_root=str(tmp_path / "artifacts"),
            output_dir=str(tmp_path / "outputs"),
            report_dir=str(tmp_path / "docs" / "reports"),
            n_trials=1,
            n_splits=2,
            tuning_folds=2,
            baseline_models=tiny_models,
            tuning_model_names=["Ridge"],
            run_ensemble=False,
            run_sensitivity=False,
        )
        assert result["ensemble"] == {}
        assert result["optimized"]


def test_write_summary_csv_empty_frame(tmp_path):
    path = write_summary_csv("regression", pd.DataFrame(), tmp_path)
    assert path.exists()
    assert path.read_text().strip() == ""


def test_git_metadata_degrades_gracefully():
    metadata = get_git_metadata()
    assert metadata.commit
    assert metadata.branch


def test_promotion_guard_never_promotes_worse_than_baseline():
    # 5-fold scores: tuned XGB degraded (16.182) vs default/baseline (14.869).
    params, promotion = choose_promotion(16.182, 14.869, 14.869)
    assert promotion == "default_params"
    assert params == {}
    # A tuned config that beats both default and baseline prompts promotion.
    _, promotion = choose_promotion(14.0, 14.869, 14.869)
    assert promotion == "tuned"
    # Baseline cap alone blocks a tuned config worse than the baseline,
    # even when it beats a weaker same-fold default score.
    _, promotion = choose_promotion(15.0, 16.0, 14.869)
    assert promotion == "default_params"


def test_best_per_model_configs_keeps_baseline_winner():
    baseline = {
        "XGBRegressor": {
            "params": {"model": "XGBRegressor", "n_estimators": 200},
            "cv_metrics": {"mae_cv_mean": 14.869},
        },
        "CatBoostRegressor": {
            "params": {"model": "CatBoostRegressor"},
            "cv_metrics": {"mae_cv_mean": 15.632},
        },
    }
    tuned = {
        "XGBRegressor": {
            "best_params": {"n_estimators": 400},
            "cv_metrics": {"mae_cv_mean": 16.182},
        }
    }
    bases = best_per_model_configs(baseline, tuned)
    # Baseline XGB wins on 5-fold CV, so its default params feed ensembles.
    assert bases["XGBRegressor"]["promotion"] == "default_params"
    assert bases["XGBRegressor"]["best_params"] == {"n_estimators": 200}
    # CatBoost (baseline only) is kept, not dropped.
    assert "CatBoostRegressor" in bases
    assert bases["CatBoostRegressor"]["best_params"] == {}


def test_write_export_zip_matches_exact_stage_and_run_id(tmp_path):
    import zipfile

    import colab_regression

    output_root = tmp_path / "out"
    report_dir = output_root / "reports"
    artifact_root = output_root / "mlartifacts"
    report_dir.mkdir(parents=True)
    # Rank #1 is baseline XGB; tuned XGB (Rank #9 scenario) must not be picked.
    summary = pd.DataFrame(
        [
            {
                "rank": 1, "stage": "baseline", "model_name": "XGBRegressor",
                "run_id": "run-baseline", "mae_cv_mean": 14.869,
            },
            {
                "rank": 2, "stage": "optimized", "model_name": "XGBRegressor",
                "run_id": "run-tuned", "mae_cv_mean": 16.182,
            },
            {
                "rank": 3, "stage": "ensemble", "model_name": "VotingRegressor",
                "run_id": "run-ens", "mae_cv_mean": 15.317,
            },
        ]
    )
    summary.to_csv(report_dir / "regression_summary.csv", index=False)
    for run_id, fname in (
        ("run-baseline", "regression_XGBRegressor_baseline.joblib"),
        ("run-tuned", "regression_XGBRegressor_tuned.joblib"),
        ("run-ens", "regression_VotingRegressor_ensemble.joblib"),
    ):
        job_dir = artifact_root / run_id / "artifacts"
        job_dir.mkdir(parents=True)
        (job_dir / fname).write_bytes(b"stub")
    names = [
        p.name
        for p in colab_regression._top_joblib_paths(
            report_dir / "regression_summary.csv", output_root, report_dir, top_n=3
        )
    ]
    assert names[0] == "regression_XGBRegressor_baseline.joblib"
    archive = colab_regression.write_export_zip(
        output_root, report_dir, "teststamp",
        summary_csv=report_dir / "regression_summary.csv",
    )
    with zipfile.ZipFile(archive) as zf:
        archived = sorted(zf.namelist())
    assert "artifacts/regression_XGBRegressor_baseline.joblib" in archived
    assert "artifacts/regression_XGBRegressor_tuned.joblib" in archived
