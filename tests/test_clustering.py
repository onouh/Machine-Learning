"""Synthetic smoke tests for the booking-segment clustering benchmark.

All tests use tiny generated frames (never ``data/raw/H2.csv``) and an isolated
MLflow SQLite store under ``tmp_path``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hotel_booking.clustering.runner import (
    EXCLUDED_FEATURES,
    clustering_metrics,
    composite_scores,
    get_feature_columns,
    load_and_prepare_data,
    run_clustering_pipeline,
    segment_profiles,
    write_summary_csv,
)
from hotel_booking.data.validate import EXPECTED_COLUMNS
from hotel_booking.experiment.config import get_git_metadata


def _synthetic_frame(n_rows: int = 240, seed: int = 42) -> pd.DataFrame:
    """Build a small frame with the full H2 schema and three latent segments."""
    rng = np.random.default_rng(seed)
    segment = rng.integers(0, 3, n_rows)

    frame = pd.DataFrame(
        {
            "IsCanceled": rng.integers(0, 2, n_rows),
            "LeadTime": rng.integers(0, 400, n_rows) + 100 * segment,
            "ArrivalDateYear": rng.choice([2015, 2016, 2017], n_rows),
            "ArrivalDateMonth": rng.choice(
                ["January", "March", "July", "December"], n_rows
            ),
            "ArrivalDateWeekNumber": rng.integers(1, 52, n_rows),
            "ArrivalDateDayOfMonth": rng.integers(1, 28, n_rows),
            "StaysInWeekendNights": rng.integers(0, 4, n_rows),
            "StaysInWeekNights": rng.integers(0, 10, n_rows) + segment,
            "Adults": rng.integers(1, 4, n_rows),
            "Children": rng.integers(0, 3, n_rows),
            "Babies": rng.integers(0, 2, n_rows),
            "Meal": rng.choice(["BB", "HB", "SC"], n_rows),
            "Country": rng.choice(["PRT", "GBR", "FRA", "ESP"], n_rows),
            "MarketSegment": np.where(
                segment == 0,
                "Online TA",
                np.where(segment == 1, "Direct", "Groups"),
            ),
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
            "ADR": np.round(60.0 + 40.0 * segment + rng.normal(0, 5, n_rows), 2),
        }
    )
    return frame[list(EXPECTED_COLUMNS)]


@pytest.fixture
def synthetic_csv(tmp_path):
    path = tmp_path / "synthetic_h2.csv"
    _synthetic_frame().to_csv(path, index=False)
    return path


class TestFeatureContract:
    def test_leakage_columns_are_excluded(self):
        frame = _synthetic_frame(20)
        features = get_feature_columns(frame)
        assert set(features).isdisjoint(EXCLUDED_FEATURES)
        for column in ("IsCanceled", "ReservationStatus", "ReservationStatusDate", "DepositType"):
            assert column not in features
        assert "LeadTime" in features

    def test_arrival_year_dropped_post_split(self):
        from hotel_booking.clustering.runner import prepare_embeddings

        frame = _synthetic_frame(120)
        features = get_feature_columns(frame)
        assert "ArrivalDateYear" in features
        prepared = prepare_embeddings(frame[features], features, n_components=4, seed=42)
        assert "ArrivalDateYear" not in prepared["model_feature_cols"]
        assert "embedding_pipeline" in prepared

    def test_degenerate_partition_is_flagged(self):
        rng = np.random.default_rng(0)
        embedding = rng.normal(size=(40, 4))
        metrics = clustering_metrics(embedding, np.zeros(40, dtype=int))
        assert metrics["n_clusters"] == 1.0
        assert np.isnan(metrics["silhouette"])

    def test_composite_prefers_high_silhouette_and_low_db(self):
        frame = pd.DataFrame(
            {
                "silhouette": [0.1, 0.6],
                "calinski_harabasz": [50.0, 300.0],
                "davies_bouldin": [2.0, 0.8],
            }
        )
        scores = composite_scores(frame)
        assert scores.iloc[1] > scores.iloc[0]

    def test_sampled_rows_keep_original_index_for_profiles(self, tmp_path):
        """Regression: the sampled matrix must keep its original row index.

        Resetting it made the pipeline profile the full 79k-row frame with
        labels for the 8k analysis sample (length-mismatch crash).
        """
        frame = _synthetic_frame(300)
        path = tmp_path / "h2.csv"
        frame.to_csv(path, index=False)

        sample, full, feature_cols = load_and_prepare_data(path, n_rows=120, seed=42)

        assert len(sample) == 120
        assert sample.index.isin(full.index).all()
        assert not sample.index.equals(pd.RangeIndex(len(sample)))

        # Labels follow sample order; profiling the matching frame slice must work.
        labels = np.zeros(len(sample), dtype=int)
        profiles = segment_profiles(full.loc[sample.index], labels, feature_cols)
        assert int(profiles["bookings"].sum()) == len(sample)

    def test_segment_profiles_describe_clusters(self):
        frame = _synthetic_frame(60)
        labels = np.array([0] * 30 + [1] * 30)
        profiles = segment_profiles(frame, labels, get_feature_columns(frame))
        assert set(profiles["cluster"]) == {0, 1}
        assert profiles["share"].sum() == pytest.approx(1.0)
        assert "mean_LeadTime" in profiles.columns


class TestPipelineEndToEnd:
    def test_full_pipeline_writes_tracked_reports(self, synthetic_csv, tmp_path):
        from sklearn.cluster import AgglomerativeClustering, KMeans

        candidates = [
            ("KMeans_k3", {"n_clusters": 3}, KMeans),
            ("Agglomerative_ward_k3", {"n_clusters": 3, "linkage": "ward"},
             AgglomerativeClustering),
        ]
        result = run_clustering_pipeline(
            data_path=str(synthetic_csv),
            mlflow_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            artifact_root=str(tmp_path / "artifacts"),
            output_dir=str(tmp_path / "outputs"),
            report_dir=str(tmp_path / "docs" / "reports"),
            n_trials=1,
            timeout_sec=60,
            pca_components=4,
            baseline_candidates_override=candidates,
        )

        assert result["baseline"], "baseline runs missing"
        assert result["optimized"], "tuned runs missing"
        assert result["ensemble"], "consensus run missing"
        assert result["promoted_model"]

        summary = pd.read_csv(result["paths"]["summary_csv"])
        assert not summary.empty
        assert {"rank", "stage", "model_name", "silhouette"}.issubset(summary.columns)
        assert set(summary["stage"]) >= {"baseline", "optimized", "ensemble"}

        # Ranking and promotion must agree: the promoted model is rank 1.
        assert result["promoted_model"] == summary.iloc[0]["model_name"]

        leaderboard = (
            tmp_path / "docs" / "reports" / "clustering_leaderboard.md"
        ).read_text()
        assert "Primary metric: **composite**" in leaderboard

        segments = (
            tmp_path / "docs" / "reports" / "clustering_segments.md"
        ).read_text()
        assert "Segment profiles" in segments

        profiles = pd.read_csv(tmp_path / "outputs" / "clustering_segment_profiles.csv")
        assert not profiles.empty
        assert "top_DepositType" not in profiles.columns
        assert (tmp_path / "docs" / "reports" / "clustering_holdout_metrics.json").is_file()
        assert (tmp_path / "docs" / "reports" / "clustering_segment_profiles.csv").is_file()
        assert (tmp_path / "docs" / "reports" / "clustering_cluster_stability.csv").is_file()

        # Holdout evaluation and the dominance audit are first-class outputs.
        stability = result["cluster_stability"]
        assert {"metric", "train", "holdout", "delta"}.issubset(stability.columns)
        assert "size_distribution_tvd" in set(stability["metric"])
        assert np.isfinite(result["test_metrics"]["silhouette"])

        dominance = result["feature_dominance"]
        assert not dominance.empty
        for column in (
            "feature",
            "mutual_info",
            "mutual_info_share",
            "binary_ari",
            "single_feature_reproduction_ari",
        ):
            assert column in dominance.columns
        assert dominance["mutual_info"].is_monotonic_decreasing
        assert (tmp_path / "outputs" / "clustering_feature_dominance.csv").exists()


def test_write_summary_csv_empty_frame(tmp_path):
    path = write_summary_csv("clustering", pd.DataFrame(), tmp_path)
    assert path.exists()
    assert path.read_text().strip() == ""


def test_git_metadata_degrades_gracefully():
    metadata = get_git_metadata()
    assert metadata.commit
    assert metadata.branch