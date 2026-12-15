"""Automated data-leakage guard tests for the ADR regression pipeline.

Covers:
1. Disjointness, near-duplicate group isolation, and strict chronology in
   ``split_data`` and ``ForwardChainingSplit``.
2. Unfitted guard (``NotFittedError``) across custom transformers.
3. Canary / invariance checks verifying that extreme mutations to validation
   or holdout features/targets never alter fitted training-fold parameters.
4. Ensemble fold-isolation checks for ``L1SimplexBlender`` and
   ``_ForwardChainingOOFStacking`` inside ``cross_validate_pipeline``.
5. Correctness of ``has_parking`` from ``RequiredCarParkingSpaces``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from hotel_booking.data.validate import EXPECTED_COLUMNS
from hotel_booking.preprocessing.leakage import (
    CATEGORICAL_INTERACTION_COLUMNS,
    PREDICTOR_FEATURE_COLUMNS,
    TARGET_ENCODED_COLUMNS,
    BlockVarianceBalancer,
    CausalBookingPaceTransformer,
    FeatureEngineeringTransformer,
    FoldSafeTargetEncoder,
    ForwardChainingSplit,
    NativeCategoricalCaster,
    NativeCategoricalEncoder,
    NativeToCatBoostText,
    QuantileClipper,
    SettledSeasonPriorTransformer,
    arrival_dates_from_features,
    near_duplicate_groups,
)
from hotel_booking.regression.runner import (
    PROMOTED_POOL_A_NAMES,
    PROMOTED_POOL_B_NAMES,
    PROMOTED_POOL_C_NAMES,
    TUNING_ORDER,
    ChronologicalEarlyStoppingXGB,
    DetrendedGBDTRegressor,
    L1SimplexBlender,
    LogTargetRegressor,
    LogTrendDetrendedRegressor,
    MedianVotingRegressor,
    ShrunkL1SimplexBlender,
    TrimmedMeanVotingRegressor,
    WinsorizedTargetRegressor,
    _baseline_params,
    _ForwardChainingOOFStacking,
    _safe_model_params,
    available_model_factories,
    get_feature_columns,
    make_pipeline,
    select_tuning_candidates,
    split_data,
    split_feature_types,
    train_groups,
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
            "ArrivalDateMonth": rng.choice(["January", "March", "July", "December"], n_rows),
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


def _chronological_frame(n_rows: int = 240, seed: int = 7) -> pd.DataFrame:
    """Create a synthetic frame with ordered arrival dates across 2015-2017."""
    frame = _synthetic_frame(n_rows=n_rows, seed=seed)
    rng = np.random.default_rng(seed + 1)
    dates = pd.date_range("2015-07-01", periods=n_rows, freq="3D")
    frame["ArrivalDateYear"] = dates.year
    frame["ArrivalDateMonth"] = dates.strftime("%B")
    frame["ArrivalDateDayOfMonth"] = dates.day
    # Keep LeadTime moderate relative to the synthetic date span so post-embargo
    # training splits remain well-populated on 150-row test frames.
    frame["LeadTime"] = rng.integers(0, 30, n_rows)
    return frame


class TestSplitDisjointnessAndChronology:
    def test_split_data_chronological_and_near_duplicate_disjoint(self) -> None:
        frame = _chronological_frame(n_rows=200, seed=11)
        # Inject a near-duplicate booking at the cut boundary with a altered
        # peripheral column (TotalOfSpecialRequests) to ensure grouping holds.
        row_cut = frame.iloc[160].copy()
        row_dup = row_cut.copy()
        row_dup["TotalOfSpecialRequests"] = int(row_cut["TotalOfSpecialRequests"]) + 2
        frame = pd.concat([frame, pd.DataFrame([row_dup])], ignore_index=True)

        feature_cols = get_feature_columns(frame)
        X = frame[feature_cols].copy()
        y = frame["ADR"].astype("float64")

        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, seed=42)

        assert set(X_train.index).isdisjoint(set(X_test.index))
        assert len(X_train) + len(X_test) <= len(X)
        assert len(y_train) == len(X_train)
        assert len(y_test) == len(X_test)

        from hotel_booking.preprocessing.leakage import (
            booking_dates_from_features,
            checkout_dates_from_features,
        )

        train_book = booking_dates_from_features(X_train)
        test_book = booking_dates_from_features(X_test)
        train_chk = checkout_dates_from_features(X_train)
        assert train_book is not None and test_book is not None and train_chk is not None
        assert train_book.max() < test_book.min()
        assert train_chk.max() < test_book.min()

        groups = near_duplicate_groups(X)
        train_grp = set(np.unique(groups[X.index.get_indexer(X_train.index)]))
        test_grp = set(np.unique(groups[X.index.get_indexer(X_test.index)]))
        assert train_grp.isdisjoint(test_grp)

    def test_forward_chaining_split_strict_temporal_and_group_disjoint(self) -> None:
        frame = _chronological_frame(n_rows=180, seed=19)
        feature_cols = get_feature_columns(frame)
        X = frame[feature_cols].copy()
        # Duplicate a booking across time (same stay key, different Agent)
        X_dup = X.iloc[[40]].copy()
        X_dup["Agent"] = 999
        X = pd.concat([X, X_dup], ignore_index=True)
        y = pd.Series(np.linspace(50.0, 200.0, len(X)))

        dates = arrival_dates_from_features(X)
        assert dates is not None
        groups = near_duplicate_groups(X)
        splitter = ForwardChainingSplit(dates, n_splits=5)

        folds = list(splitter.split(X, y, groups))
        assert len(folds) == 5
        for train_idx, val_idx in folds:
            assert dates.iloc[train_idx].max() < dates.iloc[val_idx].min()
            assert set(groups[train_idx]).isdisjoint(set(groups[val_idx]))


class TestUnfittedGuards:
    def test_unfitted_transformers_raise_not_fitted_error(self) -> None:
        frame = _chronological_frame(n_rows=20)
        feature_cols = get_feature_columns(frame)
        X = frame[feature_cols]

        with pytest.raises(NotFittedError):
            FeatureEngineeringTransformer().transform(X)
        with pytest.raises(NotFittedError):
            CausalBookingPaceTransformer().transform(X)
        with pytest.raises(NotFittedError):
            SettledSeasonPriorTransformer().transform(X)
        with pytest.raises(NotFittedError):
            LogTrendDetrendedRegressor().predict(X)
        with pytest.raises(NotFittedError):
            FoldSafeTargetEncoder().transform(X)
        with pytest.raises(NotFittedError):
            NativeCategoricalCaster(["Country"]).transform(X)
        with pytest.raises(NotFittedError):
            NativeCategoricalEncoder().transform(X)
        with pytest.raises(NotFittedError):
            NativeToCatBoostText().transform(X)
        with pytest.raises(NotFittedError):
            QuantileClipper().transform(np.ones((5, 3)))
        with pytest.raises(NotFittedError):
            BlockVarianceBalancer().transform(np.ones((5, 3)))


class TestCanaryInvariance:
    def test_pipeline_fit_invariant_to_validation_and_holdout_mutations(self) -> None:
        frame = _chronological_frame(n_rows=150, seed=23)
        feature_cols = get_feature_columns(frame)
        X = frame[feature_cols].copy()
        y = frame["ADR"].astype("float64")

        X_train, X_holdout, y_train, y_holdout = split_data(X, y, test_size=0.2, seed=42)
        groups_clean = train_groups(X, X_train)

        # Mutate holdout with extreme values, unseen categories, and year 2099
        X_mut = X.copy()
        holdout_pos = X.index.get_indexer(X_holdout.index)
        X_mut.iloc[holdout_pos, X_mut.columns.get_loc("LeadTime")] = 1_000_000.0
        X_mut.iloc[holdout_pos, X_mut.columns.get_loc("ArrivalDateYear")] = 2099
        X_mut.iloc[holdout_pos, X_mut.columns.get_loc("Country")] = "ZZZ_UNSEEN"
        y_mut = y.copy()
        y_mut.iloc[holdout_pos] = 9_999_999.0

        X_train_mut = X_mut.loc[X_train.index]
        groups_mut = train_groups(X_mut, X_train_mut)
        np.testing.assert_array_equal(groups_clean, groups_mut)

        num_cols, cat_cols = split_feature_types(X_train, feature_cols)
        pipe_clean = make_pipeline(Ridge(alpha=10.0), num_cols, cat_cols, model_name="Ridge")
        pipe_mut = clone(pipe_clean)

        # Fit on first 80 rows of train, probe on fixed subset
        X_fold = X_train.iloc[:80]
        y_fold = y_train.iloc[:80]
        X_probe = X_train.iloc[80:95]

        pipe_clean.fit(X_fold, y_fold)
        pipe_mut.fit(X_train_mut.iloc[:80], y_mut.loc[X_fold.index])

        fe_clean = pipe_clean.named_steps["features"]
        fe_mut = pipe_mut.named_steps["features"]
        assert fe_clean._train_min_arrival_ == fe_mut._train_min_arrival_

        pre_clean = pipe_clean.named_steps["preprocessor"]
        pre_mut = pipe_mut.named_steps["preprocessor"]
        np.testing.assert_allclose(
            pre_clean.named_transformers_["num"].named_steps["scaler"].center_,
            pre_mut.named_transformers_["num"].named_steps["scaler"].center_,
        )
        np.testing.assert_allclose(
            pipe_clean.predict(X_probe),
            pipe_mut.predict(X_probe),
        )


class TestEnsembleFoldIsolation:
    def test_blender_and_stacker_isolated_from_outer_val_fold_mutations(self) -> None:
        frame = _chronological_frame(n_rows=180, seed=31)
        feature_cols = get_feature_columns(frame)
        X = frame[feature_cols].copy()
        y = frame["ADR"].astype("float64")
        num_cols, cat_cols = split_feature_types(X, feature_cols)

        def make_bases() -> list[tuple[str, Pipeline]]:
            p1 = make_pipeline(Ridge(alpha=1.0), num_cols, cat_cols, model_name="Ridge")
            p2 = make_pipeline(Ridge(alpha=50.0), num_cols, cat_cols, model_name="Ridge")
            return [("ridge1", p1), ("ridge2", p2)]

        dates = arrival_dates_from_features(X)
        assert dates is not None
        splitter = ForwardChainingSplit(dates, n_splits=3)
        train_idx, val_idx = next(splitter.split(X, y))

        # Construct ensembles with full-length dummy precomputed OOF to ensure
        # outer CV folds (subset length < full length) NEVER reuse full-train OOF.
        dummy_oof = np.full((len(X), 2), 12345.0, dtype="float64")
        dummy_mask = np.ones(len(X), dtype=bool)

        blender_a = L1SimplexBlender(
            estimators=make_bases(),
            n_splits=2,
            seed=42,
            oof_matrix=dummy_oof,
            oof_valid_mask=dummy_mask,
        )
        blender_b = clone(blender_a)

        stacker_a = _ForwardChainingOOFStacking(
            estimators=make_bases(),
            final_estimator=Ridge(alpha=10.0, positive=True),
            n_splits=2,
            seed=42,
            oof_matrix=dummy_oof,
            oof_valid_mask=dummy_mask,
        )
        stacker_b = clone(stacker_a)

        # Mutate outer validation fold wildly for run B
        X_mut = X.copy()
        y_mut = y.copy()
        X_mut.iloc[val_idx, X_mut.columns.get_loc("LeadTime")] = 99999.0
        y_mut.iloc[val_idx] = -50000.0

        blender_a.fit(X.iloc[train_idx], y.iloc[train_idx])
        blender_b.fit(X_mut.iloc[train_idx], y_mut.iloc[train_idx])
        np.testing.assert_allclose(blender_a.weights_, blender_b.weights_)
        assert blender_a.oof_valid_rows_ < len(train_idx)

        stacker_a.fit(X.iloc[train_idx], y.iloc[train_idx])
        stacker_b.fit(X_mut.iloc[train_idx], y_mut.iloc[train_idx])
        np.testing.assert_allclose(
            stacker_a.final_estimator_.coef_,
            stacker_b.final_estimator_.coef_,
        )
        assert stacker_a.oof_valid_rows_ < len(train_idx)


class TestFeatureEngineeringFixes:
    def test_has_parking_reads_required_car_parking_spaces(self) -> None:
        frame = _chronological_frame(n_rows=10, seed=5)
        frame["RequiredCarParkingSpaces"] = [0, 1, 2, 0, 0, 1, 0, 3, 0, 0]
        feature_cols = get_feature_columns(frame)
        X = frame[feature_cols]

        fe = FeatureEngineeringTransformer()
        out = fe.fit_transform(X)
        expected = np.array([0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0])
        np.testing.assert_array_equal(out["has_parking"].to_numpy(), expected)

    def test_domain_and_interaction_features_work_with_or_without_cyclical(self) -> None:
        frame = _chronological_frame(n_rows=12, seed=9)
        frame["Meal"] = ["SC", "BB", "HB", "FB"] * 3
        frame["Adults"] = [2, 1, 2, 3] * 3
        frame["Children"] = [0, 1, 0, 0] * 3
        frame["Babies"] = [0, 0, 1, 0] * 3
        frame["MarketSegment"] = ["Direct", "Complementary", "Online TA", "Groups"] * 3
        frame["ReservedRoomType"] = ["A", "D", "E", "G"] * 3
        X = frame[get_feature_columns(frame)]

        fe = FeatureEngineeringTransformer(include_cyclical=False, include_interactions=True)
        out = fe.fit_transform(X)
        np.testing.assert_array_equal(out["board_level"].to_numpy()[:4], [0.0, 1.0, 2.0, 3.0])
        np.testing.assert_array_equal(out["total_guests"].to_numpy()[:4], [2.0, 2.0, 3.0, 3.0])
        np.testing.assert_array_equal(out["board_x_guests"].to_numpy()[:4], [0.0, 2.0, 6.0, 9.0])
        np.testing.assert_array_equal(
            out["is_direct_booking"].to_numpy()[:4], [1.0, 0.0, 0.0, 0.0]
        )
        np.testing.assert_array_equal(
            out["is_complementary"].to_numpy()[:4], [0.0, 1.0, 0.0, 0.0]
        )
        assert out["room_x_meal"].iloc[0] == "A__SC"
        assert out["segment_x_room"].iloc[1] == "Complementary__D"


class TestFoldSafeTargetEncoder:
    def test_oof_group_isolation_prevents_self_and_duplicate_target_leakage(self) -> None:
        frame = _chronological_frame(n_rows=30, seed=17)
        # Create two near-duplicate rows sharing an exclusive rare Agent ID and huge ADR.
        row_a = frame.iloc[0].copy()
        row_a["Agent"] = 999001
        row_a["ADR"] = 9999.0
        row_b = row_a.copy()
        row_b["TotalOfSpecialRequests"] = int(row_b["TotalOfSpecialRequests"]) + 1
        frame = pd.concat([frame, pd.DataFrame([row_a, row_b])], ignore_index=True)

        X = frame[get_feature_columns(frame)].copy()
        y = frame["ADR"].astype("float64")
        enc = FoldSafeTargetEncoder(cols=("Agent",), smoothing=1.0, n_splits=5, random_state=42)
        out = enc.fit_transform(X, y)

        # Because near-duplicates share the same inner fold, neither row may
        # encode the 9999.0 target into its own training representation.
        dup_te = out.iloc[-2:]["Agent__te_mean"].to_numpy()
        assert np.all(dup_te < 500.0)

        # Unseen category at inference falls back strictly to training-fold globals.
        unseen = X.iloc[[0]].copy()
        unseen["Agent"] = "UNSEEN_AGENT_XYZ"
        unseen_out = enc.transform(unseen)
        np.testing.assert_allclose(unseen_out["Agent__te_mean"].iloc[0], enc.global_mean_)
        np.testing.assert_allclose(unseen_out["Agent__te_median"].iloc[0], enc.global_median_)
        assert unseen_out["Agent__te_freq"].iloc[0] == 0.0

    def test_pipeline_with_target_encoding_invariant_to_holdout_target_mutation(self) -> None:
        frame = _chronological_frame(n_rows=150, seed=41)
        feature_cols = get_feature_columns(frame)
        X = frame[feature_cols].copy()
        y = frame["ADR"].astype("float64")

        X_train, X_holdout, y_train, _ = split_data(X, y, test_size=0.2, seed=42)
        holdout_pos = X.index.get_indexer(X_holdout.index)
        y_mut = y.copy()
        y_mut.iloc[holdout_pos] = 9_999_999.0
        X_mut = X.copy()
        X_mut.iloc[holdout_pos, X_mut.columns.get_loc("Country")] = "ZZZ_MUTATED"

        num_cols, cat_cols = split_feature_types(X_train, feature_cols)
        pipe_a = make_pipeline(
            Ridge(alpha=10.0),
            num_cols,
            cat_cols,
            model_name="Ridge",
            include_interactions=True,
            use_target_encoding=True,
        )
        pipe_b = clone(pipe_a)

        X_fold = X_train.iloc[:80]
        y_fold = y_train.iloc[:80]
        X_probe = X_train.iloc[80:95]
        pipe_a.fit(X_fold, y_fold)
        pipe_b.fit(X_mut.loc[X_fold.index], y_mut.loc[X_fold.index])

        np.testing.assert_allclose(pipe_a.predict(X_probe), pipe_b.predict(X_probe))


class TestIteration3LeakageGuards:
    def test_pruned_calendar_concatenations_absent(self) -> None:
        assert "month_x_room" not in CATEGORICAL_INTERACTION_COLUMNS
        assert "month_x_room" not in TARGET_ENCODED_COLUMNS
        assert "lead_time_weeks" not in PREDICTOR_FEATURE_COLUMNS

    def test_winsorized_target_regressor_unfitted_and_canary(self) -> None:
        frame = _chronological_frame(n_rows=140, seed=55)
        feature_cols = get_feature_columns(frame)
        X = frame[feature_cols].copy()
        y = frame["ADR"].astype("float64")
        y.iloc[10] = 5000.0  # Extreme training outlier inside training slice

        with pytest.raises(NotFittedError):
            WinsorizedTargetRegressor(Ridge(alpha=10.0)).predict(np.ones((5, 3)))

        X_train, X_holdout, y_train, _ = split_data(X, y, test_size=0.2, seed=42)
        holdout_pos = X.index.get_indexer(X_holdout.index)
        y_mut = y.copy()
        y_mut.iloc[holdout_pos] = 9_999_999.0
        X_mut = X.copy()
        X_mut.iloc[holdout_pos, X_mut.columns.get_loc("LeadTime")] = 999_999.0

        num_cols, cat_cols = split_feature_types(X_train, feature_cols)
        pipe_a = make_pipeline(
            WinsorizedTargetRegressor(Ridge(alpha=10.0), upper_quantile=0.95),
            num_cols,
            cat_cols,
            model_name="Ridge",
        )
        pipe_b = clone(pipe_a)

        X_fold = X_train.iloc[:80]
        y_fold = y_train.iloc[:80]
        X_probe = X_train.iloc[80:95]
        pipe_a.fit(X_fold, y_fold)
        pipe_b.fit(X_mut.loc[X_fold.index], y_mut.loc[X_fold.index])

        reg_a = pipe_a.named_steps["regressor"]
        reg_b = pipe_b.named_steps["regressor"]
        assert reg_a.upper_bound_ < 5000.0
        np.testing.assert_allclose(reg_a.upper_bound_, reg_b.upper_bound_)
        np.testing.assert_allclose(pipe_a.predict(X_probe), pipe_b.predict(X_probe))

    def test_detrended_gbdt_unfitted_clone_and_canary(self) -> None:
        from sklearn.ensemble import HistGradientBoostingRegressor

        frame = _chronological_frame(n_rows=140, seed=61)
        feature_cols = get_feature_columns(frame)
        X = frame[feature_cols].copy()
        y = frame["ADR"].astype("float64")
        X_train, X_holdout, y_train, _ = split_data(X, y, test_size=0.2, seed=42)
        num_cols, cat_cols = split_feature_types(X_train, feature_cols)

        det = DetrendedGBDTRegressor(
            numeric_cols=num_cols,
            categorical_cols=cat_cols,
            stage1_estimator=Ridge(alpha=10.0),
            stage2_estimator=HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=15,
                random_state=42,
                categorical_features="from_dtype",
            ),
            stage2_name="HistGradientBoostingRegressor",
            y_clip_quantile=0.98,
        )
        with pytest.raises(NotFittedError):
            det.predict(X_train.iloc[:5])

        holdout_pos = X.index.get_indexer(X_holdout.index)
        y_mut = y.copy()
        y_mut.iloc[holdout_pos] = 9_999_999.0
        X_mut = X.copy()
        X_mut.iloc[holdout_pos, X_mut.columns.get_loc("Country")] = "ZZZ_BAD"

        pipe_a = make_pipeline(det, num_cols, cat_cols, model_name="DetrendedHGB")
        pipe_b = clone(pipe_a)

        X_fold = X_train.iloc[:80]
        y_fold = y_train.iloc[:80]
        X_probe = X_train.iloc[80:95]
        pipe_a.fit(X_fold, y_fold)
        pipe_b.fit(X_mut.loc[X_fold.index], y_mut.loc[X_fold.index])
        np.testing.assert_allclose(pipe_a.predict(X_probe), pipe_b.predict(X_probe))

    def test_chronological_early_stopping_xgb_unfitted_clone_and_canary(self) -> None:
        pytest.importorskip("xgboost")
        frame = _chronological_frame(n_rows=160, seed=73)
        feature_cols = get_feature_columns(frame)
        X = frame[feature_cols].copy()
        y = frame["ADR"].astype("float64")
        X_train, X_holdout, y_train, _ = split_data(X, y, test_size=0.2, seed=42)
        num_cols, cat_cols = split_feature_types(X_train, feature_cols)

        est = ChronologicalEarlyStoppingXGB(
            numeric_cols=num_cols,
            categorical_cols=cat_cols,
            xgb_params={
                "n_estimators": 20,
                "max_depth": 4,
                "learning_rate": 0.1,
                "device": "cpu",
                "tree_method": "hist",
                "objective": "reg:absoluteerror",
                "enable_categorical": True,
                "random_state": 42,
            },
            val_fraction=0.2,
            early_stopping_rounds=5,
            log_target=True,
            y_clip_quantile=0.98,
        )
        with pytest.raises(NotFittedError):
            est.predict(X_train.iloc[:5])

        holdout_pos = X.index.get_indexer(X_holdout.index)
        y_mut = y.copy()
        y_mut.iloc[holdout_pos] = 9_999_999.0
        X_mut = X.copy()
        X_mut.iloc[holdout_pos, X_mut.columns.get_loc("LeadTime")] = 888_888.0

        pipe_a = make_pipeline(est, num_cols, cat_cols, model_name="ChronoXGB")
        pipe_b = clone(pipe_a)

        X_fold = X_train.iloc[:90]
        y_fold = y_train.iloc[:90]
        X_probe = X_train.iloc[90:105]
        pipe_a.fit(X_fold, y_fold)
        pipe_b.fit(X_mut.loc[X_fold.index], y_mut.loc[X_fold.index])

        reg_a = pipe_a.named_steps["regressor"]
        reg_b = pipe_b.named_steps["regressor"]
        assert reg_a.best_iteration_ == reg_b.best_iteration_
        np.testing.assert_allclose(reg_a.clip_upper_, reg_b.clip_upper_)
        preds = pipe_a.predict(X_probe)
        assert np.all(preds >= 0.0)
        np.testing.assert_allclose(preds, pipe_b.predict(X_probe))


class TestIteration4LeakageGuards:
    @pytest.mark.parametrize("calib_mode", ["median", "l1_calib", "duan"])
    def test_log_target_regressor_unfitted_clone_and_canary(self, calib_mode: str) -> None:
        frame = _chronological_frame(n_rows=140, seed=81)
        feature_cols = get_feature_columns(frame)
        X = frame[feature_cols].copy()
        y = frame["ADR"].astype("float64")
        y.iloc[5] = 8000.0  # Extreme outlier inside training slice

        with pytest.raises(NotFittedError):
            LogTargetRegressor(Ridge(alpha=10.0), calib_mode=calib_mode).predict(np.ones((5, 3)))

        X_train, X_holdout, y_train, _ = split_data(X, y, test_size=0.2, seed=42)
        holdout_pos = X.index.get_indexer(X_holdout.index)
        y_mut = y.copy()
        y_mut.iloc[holdout_pos] = 9_999_999.0
        X_mut = X.copy()
        X_mut.iloc[holdout_pos, X_mut.columns.get_loc("LeadTime")] = 999_999.0

        num_cols, cat_cols = split_feature_types(X_train, feature_cols)
        pipe_a = make_pipeline(
            LogTargetRegressor(Ridge(alpha=10.0), y_clip_quantile=0.95, calib_mode=calib_mode),
            num_cols,
            cat_cols,
            model_name="Ridge",
        )
        pipe_b = clone(pipe_a)

        X_fold = X_train.iloc[:80]
        y_fold = y_train.iloc[:80]
        X_probe = X_train.iloc[80:95]
        pipe_a.fit(X_fold, y_fold)
        pipe_b.fit(X_mut.loc[X_fold.index], y_mut.loc[X_fold.index])

        reg_a = pipe_a.named_steps["regressor"]
        reg_b = pipe_b.named_steps["regressor"]
        assert reg_a.upper_bound_ < 8000.0
        np.testing.assert_allclose(reg_a.upper_bound_, reg_b.upper_bound_)
        np.testing.assert_allclose(reg_a.scale_, reg_b.scale_)
        preds = pipe_a.predict(X_probe)
        assert np.all(preds >= 0.0)
        np.testing.assert_allclose(preds, pipe_b.predict(X_probe))

    def test_mlp_regressor_unfitted_clone_canary_and_pool_exclusion(self) -> None:
        factories = available_model_factories()
        assert "MLPRegressor" in factories
        for pool in (PROMOTED_POOL_A_NAMES, PROMOTED_POOL_B_NAMES, PROMOTED_POOL_C_NAMES):
            assert "MLPRegressor" not in pool

        frame = _chronological_frame(n_rows=140, seed=91)
        feature_cols = get_feature_columns(frame)
        X = frame[feature_cols].copy()
        y = frame["ADR"].astype("float64")
        y.iloc[5] = 8000.0
        X_train, X_holdout, y_train, _ = split_data(X, y, test_size=0.2, seed=42)
        num_cols, cat_cols = split_feature_types(X_train, feature_cols)

        bare_mlp = factories["MLPRegressor"](max_iter=30)
        winsor_mlp = WinsorizedTargetRegressor(
            factories["MLPRegressor"](max_iter=30),
            upper_quantile=0.98,
        )
        with pytest.raises(NotFittedError):
            bare_mlp.predict(np.ones((5, 3)))
        with pytest.raises(NotFittedError):
            winsor_mlp.predict(np.ones((5, 3)))

        holdout_pos = X.index.get_indexer(X_holdout.index)
        y_mut = y.copy()
        y_mut.iloc[holdout_pos] = 9_999_999.0
        X_mut = X.copy()
        X_mut.iloc[holdout_pos, X_mut.columns.get_loc("LeadTime")] = 999_999.0
        X_mut.iloc[holdout_pos, X_mut.columns.get_loc("Country")] = "ZZZ_BAD"

        X_fold = X_train.iloc[:80]
        y_fold = y_train.iloc[:80]
        X_probe = X_train.iloc[80:95]

        for model_obj, is_winsorized in ((bare_mlp, False), (winsor_mlp, True)):
            pipe_a = make_pipeline(model_obj, num_cols, cat_cols, model_name="MLPRegressor")
            assert list(pipe_a.named_steps) == [
                "features",
                "otb_pace",
                "season_priors",
                "preprocessor",
                "regressor",
            ]
            assert "native_cat" not in pipe_a.named_steps
            with pytest.raises(NotFittedError):
                pipe_a.predict(X_probe)

            pipe_b = clone(pipe_a)
            with pytest.raises(NotFittedError):
                pipe_b.predict(X_probe)

            pipe_a.fit(X_fold, y_fold)
            pipe_b.fit(X_mut.loc[X_fold.index], y_mut.loc[X_fold.index])

            if is_winsorized:
                reg_a = pipe_a.named_steps["regressor"]
                reg_b = pipe_b.named_steps["regressor"]
                assert reg_a.upper_bound_ < 8000.0
                np.testing.assert_allclose(reg_a.upper_bound_, reg_b.upper_bound_)

            preds = pipe_a.predict(X_probe)
            assert preds.shape == (len(X_probe),)
            assert np.all(np.isfinite(preds))
            np.testing.assert_allclose(preds, pipe_b.predict(X_probe))

    def test_median_voting_and_shrunk_simplex_guards_and_canary(self) -> None:
        frame = _chronological_frame(n_rows=180, seed=101)
        feature_cols = get_feature_columns(frame)
        X = frame[feature_cols].copy()
        y = frame["ADR"].astype("float64")
        num_cols, cat_cols = split_feature_types(X, feature_cols)

        def make_bases() -> list[tuple[str, Pipeline]]:
            p1 = make_pipeline(Ridge(alpha=1.0), num_cols, cat_cols, model_name="Ridge")
            p2 = make_pipeline(Ridge(alpha=50.0), num_cols, cat_cols, model_name="Ridge")
            p3 = make_pipeline(Ridge(alpha=200.0), num_cols, cat_cols, model_name="Ridge")
            return [("r1", p1), ("r2", p2), ("r3", p3)]

        with pytest.raises(NotFittedError):
            MedianVotingRegressor(make_bases()).predict(X.iloc[:5])
        with pytest.raises(NotFittedError):
            ShrunkL1SimplexBlender(make_bases()).predict(X.iloc[:5])

        dates = arrival_dates_from_features(X)
        assert dates is not None
        splitter = ForwardChainingSplit(dates, n_splits=3)
        train_idx, val_idx = next(splitter.split(X, y))

        # Test min_oof_rows uniform fallback guard when train rows < min_oof_rows.
        fallback_blender = ShrunkL1SimplexBlender(
            estimators=make_bases(), n_splits=2, shrinkage=5.0, min_oof_rows=15_000, seed=42
        ).fit(X.iloc[train_idx], y.iloc[train_idx])
        assert fallback_blender.oof_valid_rows_ == 0
        np.testing.assert_allclose(fallback_blender.weights_, np.full(3, 1.0 / 3.0))

        # Test shrunk simplex weights with active inner OOF + canary isolation.
        dummy_oof = np.full((len(X), 3), 12345.0, dtype="float64")
        dummy_mask = np.ones(len(X), dtype=bool)
        shrunk_a = ShrunkL1SimplexBlender(
            estimators=make_bases(),
            n_splits=2,
            shrinkage=2.0,
            min_oof_rows=10,
            seed=42,
            oof_matrix=dummy_oof,
            oof_valid_mask=dummy_mask,
        )
        shrunk_b = clone(shrunk_a)
        med_a = MedianVotingRegressor(make_bases())
        med_b = clone(med_a)

        X_mut = X.copy()
        y_mut = y.copy()
        X_mut.iloc[val_idx, X_mut.columns.get_loc("LeadTime")] = 99999.0
        y_mut.iloc[val_idx] = -50000.0

        shrunk_a.fit(X.iloc[train_idx], y.iloc[train_idx])
        shrunk_b.fit(X_mut.iloc[train_idx], y_mut.iloc[train_idx])
        np.testing.assert_allclose(shrunk_a.weights_, shrunk_b.weights_)
        np.testing.assert_allclose(shrunk_a.weights_.sum(), 1.0)
        assert np.all(shrunk_a.weights_ >= 0.0)
        assert shrunk_a.oof_valid_rows_ < len(train_idx)

        med_a.fit(X.iloc[train_idx], y.iloc[train_idx])
        med_b.fit(X_mut.iloc[train_idx], y_mut.iloc[train_idx])
        np.testing.assert_allclose(
            med_a.predict(X.iloc[train_idx[:10]]),
            med_b.predict(X.iloc[train_idx[:10]]),
        )

    def test_log_target_catboost_wrapping_in_make_pipeline(self) -> None:
        cb = pytest.importorskip("catboost")
        frame = _chronological_frame(n_rows=60, seed=111)
        feature_cols = get_feature_columns(frame)
        X = frame[feature_cols].copy()
        y = frame["ADR"].astype("float64")
        num_cols, cat_cols = split_feature_types(X, feature_cols)
        pipe = make_pipeline(
            LogTargetRegressor(
                cb.CatBoostRegressor(loss_function="RMSE", iterations=5, verbose=0, random_seed=42),
                y_clip_quantile=0.98,
                calib_mode="median",
            ),
            num_cols,
            cat_cols,
            model_name="CatBoostRegressor",
        )
        fp = clone(pipe).fit(X.iloc[:45], y.iloc[:45])
        preds = fp.predict(X.iloc[45:])
        assert preds.shape == (15,)
        assert np.all(np.isfinite(preds))

    def test_trimmed_mean_voting_unfitted_arithmetic_clone_and_canary(self) -> None:
        from sklearn.dummy import DummyRegressor

        X_tiny = np.zeros((3, 2))
        y_tiny = np.array([1.0, 2.0, 3.0])
        # Verify row-wise min and max (10.0 and 1000.0) are trimmed, averaging middle [20, 40].
        est_const = TrimmedMeanVotingRegressor(
            estimators=[
                ("c1", DummyRegressor(strategy="constant", constant=10.0)),
                ("c2", DummyRegressor(strategy="constant", constant=20.0)),
                ("c3", DummyRegressor(strategy="constant", constant=40.0)),
                ("c4", DummyRegressor(strategy="constant", constant=1000.0)),
            ],
            trim_count=1,
        )
        with pytest.raises(NotFittedError):
            est_const.predict(X_tiny)
        est_const.fit(X_tiny, y_tiny)
        np.testing.assert_allclose(est_const.predict(X_tiny), np.full(3, 30.0))

        frame = _chronological_frame(n_rows=180, seed=121)
        feature_cols = get_feature_columns(frame)
        X = frame[feature_cols].copy()
        y = frame["ADR"].astype("float64")
        num_cols, cat_cols = split_feature_types(X, feature_cols)
        bases_a = [
            (f"r{i}", make_pipeline(Ridge(alpha=float(a)), num_cols, cat_cols, model_name="Ridge"))
            for i, a in enumerate([1.0, 10.0, 50.0, 200.0])
        ]
        trim_a = TrimmedMeanVotingRegressor(estimators=bases_a, trim_count=1)
        trim_b = clone(trim_a)

        dates = arrival_dates_from_features(X)
        assert dates is not None
        train_idx, val_idx = next(ForwardChainingSplit(dates, n_splits=3).split(X, y))
        X_mut = X.copy()
        y_mut = y.copy()
        X_mut.iloc[val_idx, X_mut.columns.get_loc("LeadTime")] = 99999.0
        y_mut.iloc[val_idx] = -50000.0

        trim_a.fit(X.iloc[train_idx], y.iloc[train_idx])
        trim_b.fit(X_mut.iloc[train_idx], y_mut.iloc[train_idx])
        np.testing.assert_allclose(
            trim_a.predict(X.iloc[train_idx[:12]]),
            trim_b.predict(X.iloc[train_idx[:12]]),
        )


class TestPhaseBProductionWiring:
    def test_promoted_factories_registered_and_catboost_included_in_tuning(self) -> None:
        factories = available_model_factories()
        if "XGBRegressor" in factories:
            assert {
                "LogXGBRegressor",
                "LogXGBL1Regressor",
                "LogXGBTE100Regressor",
                "LogTrendXGBRegressor",
                "DetrendedXGBRegressor",
                "DetrendedXGBPHubRegressor",
            }.issubset(factories)
        if "LGBMRegressor" in factories:
            assert {"LogLGBMRegressor", "LogTrendLGBMRegressor", "DetrendedLGBMRegressor"}.issubset(
                factories
            )
        if "CatBoostRegressor" in factories:
            assert "LogTrendCatBoostRegressor" in factories
        assert "CatBoostRegressor" in TUNING_ORDER
        assert "LogTrendXGBRegressor" in TUNING_ORDER
        picked = select_tuning_candidates(
            {
                "CatBoostRegressor": {"cv_metrics": {"mae_cv_mean": 10.0}},
                "XGBRegressor": {"cv_metrics": {"mae_cv_mean": 15.0}},
            },
            tune_top_k=4,
            available=factories,
        )
        if "CatBoostRegressor" in factories:
            assert "CatBoostRegressor" in picked

    def test_log_xgb_te100_auto_target_encoding_and_canary(self) -> None:
        pytest.importorskip("xgboost")
        factories = available_model_factories()
        frame = _chronological_frame(n_rows=180, seed=131)
        feature_cols = get_feature_columns(frame)
        X = frame[feature_cols].copy()
        y = frame["ADR"].astype("float64")
        num_cols, cat_cols = split_feature_types(X, feature_cols)

        pipe_plain = make_pipeline(
            factories["LogXGBRegressor"](), num_cols, cat_cols, model_name="LogXGBRegressor"
        )
        assert "target_enc" not in pipe_plain.named_steps

        pipe_a = make_pipeline(
            factories["LogXGBTE100Regressor"](),
            num_cols,
            cat_cols,
            model_name="LogXGBTE100Regressor",
        )
        assert "target_enc" in pipe_a.named_steps
        assert pipe_a.named_steps["target_enc"].enabled is True
        assert pipe_a.named_steps["target_enc"].smoothing == pytest.approx(100.0)

        pipe_b = clone(pipe_a)
        dates = arrival_dates_from_features(X)
        assert dates is not None
        train_idx, val_idx = next(ForwardChainingSplit(dates, n_splits=3).split(X, y))
        X_mut = X.copy()
        y_mut = y.copy()
        X_mut.iloc[val_idx, X_mut.columns.get_loc("LeadTime")] = 99999.0
        y_mut.iloc[val_idx] = -50000.0

        pipe_a.fit(X.iloc[train_idx], y.iloc[train_idx])
        pipe_b.fit(X_mut.iloc[train_idx], y_mut.iloc[train_idx])
        np.testing.assert_allclose(
            pipe_a.predict(X.iloc[train_idx[:12]]),
            pipe_b.predict(X.iloc[train_idx[:12]]),
        )

    def test_safe_model_params_and_baseline_params_roundtrip(self) -> None:
        factories = available_model_factories()
        for name in ("LogXGBRegressor", "DetrendedLGBMRegressor"):
            if name not in factories:
                continue
            model = factories[name]()
            params = _safe_model_params(name, model)
            for value in params.values():
                assert value is None or isinstance(value, (bool, int, float, str))
            reconstructed = factories[name](**_baseline_params({"params": params}))
            assert type(reconstructed) is type(model)

    def test_voting_from_fitted_matches_fit_and_clone_raises_not_fitted(self) -> None:
        rng = np.random.default_rng(141)
        X = pd.DataFrame({"x1": rng.normal(size=60), "x2": rng.normal(size=60)})
        y = pd.Series(3.0 * X["x1"] - 1.5 * X["x2"] + rng.normal(scale=0.1, size=60))
        X_tr, X_te = X.iloc[:45], X.iloc[45:]
        y_tr = y.iloc[:45]

        specs = [(f"r{i}", Ridge(alpha=float(a))) for i, a in enumerate((0.5, 2.0, 10.0, 50.0))]
        fitted = [(name, clone(est).fit(X_tr, y_tr)) for name, est in specs]

        med_direct = MedianVotingRegressor(estimators=specs).fit(X_tr, y_tr)
        med_cached = MedianVotingRegressor.from_fitted(fitted, n_features_in=X_tr.shape[1])
        np.testing.assert_allclose(med_cached.predict(X_te), med_direct.predict(X_te))
        with pytest.raises(NotFittedError):
            clone(med_cached).predict(X_te)

        trim_direct = TrimmedMeanVotingRegressor(estimators=specs, trim_count=1).fit(X_tr, y_tr)
        trim_cached = TrimmedMeanVotingRegressor.from_fitted(
            fitted, n_features_in=X_tr.shape[1], trim_count=1
        )
        np.testing.assert_allclose(trim_cached.predict(X_te), trim_direct.predict(X_te))
        with pytest.raises(NotFittedError):
            clone(trim_cached).predict(X_te)

