"""Deterministic tests for booking-date leakage remediation and CV-only governance."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from hotel_booking.data.validate import EXPECTED_COLUMNS
from hotel_booking.pipeline import PipelineConfig, run_pipeline
from hotel_booking.preprocessing.leakage import (
    OTB_FEATURE_COLUMNS,
    REGRESSION_LEAKAGE_COLUMNS,
    SETTLED_PRIOR_FEATURE_COLUMNS,
    CausalBookingPaceTransformer,
    FeatureEngineeringTransformer,
    ForwardChainingSplit,
    SettledSeasonPriorTransformer,
    booking_dates_from_features,
    build_causal_booking_ledger,
    checkout_dates_from_features,
    duplicate_groups,
    leakage_columns_for_task,
    near_duplicate_groups,
)
from hotel_booking.regression.runner import (
    TUNING_ORDER,
    TUNING_SPACES,
    LogTrendDetrendedRegressor,
    _instantiate_model_with_recency,
    available_model_factories,
    get_feature_columns,
    load_and_prepare_data,
    make_pipeline,
    run_locked_holdout_evaluation,
    run_regression_pipeline,
    split_data,
    split_feature_types,
    train_groups,
)
from hotel_booking.serving.loader import load_model, prepare_inference_frame
from hotel_booking.serving.schemas import build_reference_schema


def _booking_chronological_frame(n_rows: int = 240, seed: int = 7) -> pd.DataFrame:
    """Synthetic H2 frame with clean booking dates and short stays so all folds populate."""
    rng = np.random.default_rng(seed)
    booking_dates = pd.date_range("2015-01-01", periods=n_rows, freq="3D")
    lead_time = rng.integers(1, 20, n_rows)
    arrival_dates = booking_dates + pd.to_timedelta(lead_time, unit="D")
    weekend = rng.integers(0, 2, n_rows)
    week = rng.integers(1, 4, n_rows)
    adults = rng.integers(1, 4, n_rows)

    frame = pd.DataFrame(
        {
            "IsCanceled": rng.integers(0, 2, n_rows),
            "LeadTime": lead_time,
            "ArrivalDateYear": arrival_dates.year,
            "ArrivalDateMonth": arrival_dates.strftime("%B"),
            "ArrivalDateWeekNumber": arrival_dates.isocalendar().week.astype(int).to_numpy(),
            "ArrivalDateDayOfMonth": arrival_dates.day,
            "StaysInWeekendNights": weekend,
            "StaysInWeekNights": week,
            "Adults": adults,
            "Children": rng.integers(0, 2, n_rows),
            "Babies": rng.integers(0, 1, n_rows),
            "Meal": rng.choice(["BB", "HB", "SC"], n_rows),
            "Country": rng.choice(["PRT", "GBR", "FRA", "ESP"], n_rows),
            "MarketSegment": rng.choice(["Online TA", "Direct", "Groups"], n_rows),
            "DistributionChannel": rng.choice(["TA/TO", "Direct", "Corporate"], n_rows),
            "IsRepeatedGuest": rng.integers(0, 2, n_rows),
            "PreviousCancellations": rng.integers(0, 3, n_rows),
            "PreviousBookingsNotCanceled": rng.integers(0, 3, n_rows),
            "ReservedRoomType": rng.choice(["A", "D", "E"], n_rows),
            "AssignedRoomType": rng.choice(["A", "D", "E"], n_rows),
            "BookingChanges": rng.integers(0, 3, n_rows),
            "DepositType": rng.choice(["No Deposit", "Non Refund"], n_rows),
            "Agent": rng.integers(1, 50, n_rows),
            "Company": rng.integers(0, 10, n_rows),
            "DaysInWaitingList": rng.integers(0, 10, n_rows),
            "CustomerType": rng.choice(["Transient", "Contract", "Group"], n_rows),
            "RequiredCarParkingSpaces": rng.integers(0, 2, n_rows),
            "TotalOfSpecialRequests": rng.integers(0, 4, n_rows),
            "ReservationStatus": rng.choice(["Check-Out", "Canceled"], n_rows),
            "ReservationStatusDate": "2017-01-01",
        }
    )
    frame["ADR"] = np.round(
        70.0 + 0.2 * lead_time + 10.0 * adults + rng.normal(0, 3.0, n_rows), 2
    )
    return frame[list(EXPECTED_COLUMNS)]


def test_deposit_type_excluded_from_leakage_list_features_and_schema() -> None:
    assert "DepositType" in REGRESSION_LEAKAGE_COLUMNS
    assert "DepositType" in leakage_columns_for_task("regression")

    frame = _booking_chronological_frame(n_rows=60)
    feature_cols = get_feature_columns(frame)
    assert "DepositType" not in feature_cols

    X = frame[feature_cols].copy()
    fe = FeatureEngineeringTransformer()
    X_eng = fe.fit_transform(X)
    assert "DepositType" not in X_eng.columns

    schema = build_reference_schema("regression")
    assert "DepositType" not in schema.raw_feature_names
    for task in ("classification", "clustering"):
        assert "DepositType" in leakage_columns_for_task(task)
        assert "DepositType" not in build_reference_schema(task).raw_feature_names


def test_split_helper_metadata_columns_never_enter_feature_matrix() -> None:
    frame = _booking_chronological_frame(n_rows=80)
    feature_cols = get_feature_columns(frame)
    X = frame[feature_cols].copy()
    fe = FeatureEngineeringTransformer()
    X_eng = fe.fit_transform(X)

    forbidden = {"booking_date", "checkout_date", "arrival_date"}
    assert forbidden.isdisjoint(set(X.columns))
    assert forbidden.isdisjoint(set(X_eng.columns))


def test_holdout_and_cv_enforce_booking_date_checkout_embargo_and_group_isolation() -> None:
    frame = _booking_chronological_frame(n_rows=250, seed=13)
    # Inject a synthetic edge-case row booked BEFORE the holdout cutoff whose
    # stay checks out ON/AFTER the holdout cutoff: it must be embargoed from train.
    feature_cols = get_feature_columns(frame)
    X = frame[feature_cols].copy()
    y = frame["ADR"].astype("float64")

    # Compute the raw cutoff date before adding the embargo probe.
    raw_book = booking_dates_from_features(X)
    assert raw_book is not None
    cutoff_approx = raw_book.sort_values().iloc[int(len(X) * 0.8)]

    embargo_row = X.iloc[0].copy()
    # Booked 10 days before cutoff, arrives 5 days after cutoff, checks out 8 days after cutoff.
    arr_probe = cutoff_approx + pd.Timedelta(days=5)
    embargo_row["ArrivalDateYear"] = arr_probe.year
    embargo_row["ArrivalDateMonth"] = arr_probe.strftime("%B")
    embargo_row["ArrivalDateDayOfMonth"] = arr_probe.day
    embargo_row["LeadTime"] = 15
    embargo_row["StaysInWeekendNights"] = 1
    embargo_row["StaysInWeekNights"] = 2
    embargo_idx = len(X)
    X = pd.concat([X, pd.DataFrame([embargo_row])], ignore_index=True)
    y = pd.concat([y, pd.Series([150.0])], ignore_index=True)

    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, seed=42)

    # Edge-case row must be dropped from training (and not placed in holdout).
    assert embargo_idx not in set(X_train.index)
    assert embargo_idx not in set(X_test.index)

    tr_book = booking_dates_from_features(X_train)
    te_book = booking_dates_from_features(X_test)
    tr_chk = checkout_dates_from_features(X_train)
    assert tr_book is not None and te_book is not None and tr_chk is not None
    assert tr_book.max() < te_book.min()
    assert tr_chk.max() < te_book.min()

    # Exact-duplicate and booking-key group isolation on holdout.
    exact = duplicate_groups(X)
    near = near_duplicate_groups(X)
    assert set(exact[X_train.index]).isdisjoint(set(exact[X_test.index]))
    assert set(near[X_train.index]).isdisjoint(set(near[X_test.index]))

    # 5-fold CV on post-embargo training set.
    train_grp = train_groups(X, X_train)
    train_exact = duplicate_groups(X_train)
    splitter = ForwardChainingSplit(tr_book, n_splits=5, checkout_dates=tr_chk)
    folds = list(splitter.split(X_train, y_train, train_grp))
    assert len(folds) == 5
    for tr_idx, va_idx in folds:
        assert tr_book.iloc[tr_idx].max() < tr_book.iloc[va_idx].min()
        assert tr_chk.iloc[tr_idx].max() < tr_book.iloc[va_idx].min()
        assert set(train_grp[tr_idx]).isdisjoint(set(train_grp[va_idx]))
        assert set(train_exact[tr_idx]).isdisjoint(set(train_exact[va_idx]))


def test_feature_audit_script_gates_strictly_on_cv_without_holdout() -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "regression_feature_audit.py"
    source = script_path.read_text(encoding="utf-8")
    assert "holdout_mae" not in source
    assert "HOLDOUT_CEILING" not in source
    assert "regression_metrics(y_test" not in source

    spec = importlib.util.spec_from_file_location("regression_feature_audit", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ok, _ = mod.evaluate_cv_gate(
        {"mae_cv_mean": 18.0, "mae_cv_std": 2.0},
        {"mae_cv_mean": 17.5, "mae_cv_std": 1.8},
    )
    assert ok is True
    bad, _ = mod.evaluate_cv_gate(
        {"mae_cv_mean": 18.0, "mae_cv_std": 2.0},
        {"mae_cv_mean": 21.0, "mae_cv_std": 2.0},
    )
    assert bad is False


def test_cv_only_and_locked_holdout_two_phase_protocol(tmp_path: Path) -> None:
    frame = _booking_chronological_frame(n_rows=200, seed=17)
    csv_path = tmp_path / "h2_synth.csv"
    frame.to_csv(csv_path, index=False)

    tiny = {"Ridge": lambda **kw: Ridge(**kw)}
    cv_res = run_regression_pipeline(
        data_path=csv_path,
        mlflow_uri=f"sqlite:///{tmp_path / 'cv.db'}",
        artifact_root=str(tmp_path / "cv_art"),
        output_dir=str(tmp_path / "cv_out"),
        report_dir=str(tmp_path / "cv_rep"),
        n_trials=1,
        n_splits=3,
        tuning_folds=3,
        baseline_models=tiny,
        tuning_model_names=[],
        run_ensemble=False,
        run_sensitivity=False,
        stage="baseline",
        cv_only=True,
    )
    # Phase A: holdout completely sealed (empty test_metrics, no holdout diagnostics file).
    assert cv_res["baseline"]["Ridge"]["test_metrics"] == {}
    assert not (tmp_path / "cv_rep" / "regression_holdout_diagnostics.csv").exists()
    assert (tmp_path / "cv_rep" / "regression_split_audit.json").is_file()

    # Phase B: single-shot locked holdout evaluation.
    locked = run_locked_holdout_evaluation(
        locked_model="Ridge",
        data_path=csv_path,
        mlflow_uri=f"sqlite:///{tmp_path / 'locked.db'}",
        artifact_root=str(tmp_path / "locked_art"),
        output_dir=str(tmp_path / "locked_out"),
        report_dir=str(tmp_path / "locked_rep"),
        seed=42,
        n_splits=3,
    )
    assert np.isfinite(locked["holdout_metrics"]["mae"])
    assert (tmp_path / "locked_rep" / "regression_locked_holdout.json").is_file()
    assert (tmp_path / "locked_rep" / "regression_holdout_diagnostics.csv").is_file()


def test_pipeline_and_colab_regression_parity_on_local_h2(tmp_path: Path) -> None:
    h2_path = Path(__file__).resolve().parents[1] / "data" / "raw" / "H2.csv"
    if not h2_path.is_file():
        pytest.skip("Local data/raw/H2.csv not present")

    import colab_regression

    # Both pipeline.py and colab_regression.py execute the exact same shared
    # load_and_prepare_data + split_data + run_regression_pipeline path.
    resolved = colab_regression.resolve_data_path(str(h2_path))
    assert resolved.resolve() == h2_path.resolve()
    colab_regression.validate_data(resolved)

    X1, y1, cols1 = load_and_prepare_data(h2_path)
    X_tr1, X_te1, _, _ = split_data(X1, y1, seed=42)

    X2, y2, cols2 = load_and_prepare_data(resolved)
    X_tr2, X_te2, _, _ = split_data(X2, y2, seed=42)

    assert cols1 == cols2
    assert "DepositType" not in cols1
    np.testing.assert_array_equal(X_tr1.index.to_numpy(), X_tr2.index.to_numpy())
    np.testing.assert_array_equal(X_te1.index.to_numpy(), X_te2.index.to_numpy())

    # Verify PipelineConfig exposes cv_only / locked_model parity with colab_regression.
    cfg = PipelineConfig(task="regression", data_path=h2_path, cv_only=True)
    assert cfg.cv_only is True
    assert callable(run_pipeline)
    assert make_pipeline is not None and split_feature_types is not None


def test_future_perturbation_invariance_for_otb_priors_and_log_trend() -> None:
    """Bit-for-bit invariance under booking_date >= t or checkout_date >= t corruption."""
    frame = _booking_chronological_frame(n_rows=260, seed=29)
    feature_cols = get_feature_columns(frame)
    b_dates = booking_dates_from_features(frame)
    c_dates = checkout_dates_from_features(frame)
    assert b_dates is not None and c_dates is not None

    # Pick slice date t ~70% through the booking window and build a fixed query row at t.
    cutoff_t = pd.Timestamp(b_dates.sort_values().iloc[180])
    query_row = frame.iloc[[180]].copy()
    arr_q = cutoff_t + pd.Timedelta(days=10)
    query_row["ArrivalDateYear"] = arr_q.year
    query_row["ArrivalDateMonth"] = arr_q.strftime("%B")
    query_row["ArrivalDateDayOfMonth"] = arr_q.day
    query_row["LeadTime"] = 10  # booking_date == cutoff_t
    query_row["ReservedRoomType"] = "A"
    query_row["MarketSegment"] = "Online TA"

    train_mask = (b_dates < cutoff_t) & (c_dates < cutoff_t)
    assert train_mask.sum() >= 60

    # Perturbed copy: scramble/corrupt ADR, IsCanceled, LeadTime, ReservedRoomType, MarketSegment
    # on EVERY row with booking_date >= t OR checkout_date >= t (and keep query_row unmodified).
    rng = np.random.default_rng(123)
    perturbed = frame.copy()
    future_or_inflight = (b_dates >= cutoff_t) | (c_dates >= cutoff_t)
    n_mut = int(future_or_inflight.sum())
    assert n_mut > 0
    perturbed.loc[future_or_inflight, "ADR"] = 99_999.0
    perturbed.loc[future_or_inflight, "IsCanceled"] = (
        1 - perturbed.loc[future_or_inflight, "IsCanceled"]
    )
    perturbed.loc[future_or_inflight, "LeadTime"] = rng.integers(50, 250, n_mut)
    perturbed.loc[future_or_inflight, "ReservedRoomType"] = rng.choice(["F", "G", "C"], n_mut)
    perturbed.loc[future_or_inflight, "MarketSegment"] = rng.choice(["Direct", "Aviation"], n_mut)

    X_tr_clean = frame.loc[train_mask, feature_cols].reset_index(drop=True)
    y_tr_clean = frame.loc[train_mask, "ADR"].astype("float64").reset_index(drop=True)
    X_tr_mut = perturbed.loc[train_mask, feature_cols].reset_index(drop=True)
    y_tr_mut = perturbed.loc[train_mask, "ADR"].astype("float64").reset_index(drop=True)

    # Query batch mixes query_row (at t) with corrupted >= t rows (including same-day == t).
    extra_at_t = perturbed.iloc[181:210].copy()
    arr_same = cutoff_t + pd.Timedelta(days=10)
    extra_at_t.iloc[0, extra_at_t.columns.get_loc("ArrivalDateYear")] = arr_same.year
    extra_at_t.iloc[0, extra_at_t.columns.get_loc("ArrivalDateMonth")] = arr_same.strftime("%B")
    extra_at_t.iloc[0, extra_at_t.columns.get_loc("ArrivalDateDayOfMonth")] = arr_same.day
    extra_at_t.iloc[0, extra_at_t.columns.get_loc("LeadTime")] = 10  # also booking_date == t

    q_clean = pd.concat(
        [query_row[feature_cols], frame.iloc[181:210][feature_cols]], ignore_index=True
    )
    q_mut = pd.concat([query_row[feature_cols], extra_at_t[feature_cols]], ignore_index=True)

    # 1. CausalBookingPaceTransformer (train-only): identical on train and query@t
    otb_clean = CausalBookingPaceTransformer()
    otb_mut = CausalBookingPaceTransformer()
    tr_otb_clean = otb_clean.fit_transform(X_tr_clean, y_tr_clean)
    tr_otb_mut = otb_mut.fit_transform(X_tr_mut, y_tr_mut)
    for col in OTB_FEATURE_COLUMNS:
        np.testing.assert_array_equal(
            tr_otb_clean[col].to_numpy(),
            tr_otb_mut[col].to_numpy(),
        )
    q_otb_clean = otb_clean.transform(q_clean)
    q_otb_mut = otb_mut.transform(q_mut)
    for col in OTB_FEATURE_COLUMNS:
        np.testing.assert_array_equal(
            q_otb_clean[col].iloc[:1].to_numpy(),
            q_otb_mut[col].iloc[:1].to_numpy(),
        )

    # 1b. CausalBookingPaceTransformer with pre-cutoff PMS ledger (ADR/IsCanceled corrupted
    #     on checkout_date >= t, and all fields corrupted on booking_date >= t).
    pre_t_clean = frame.loc[b_dates < cutoff_t, feature_cols].copy()
    pre_t_mut_targets = frame.loc[b_dates < cutoff_t].copy()
    pre_t_mut_targets.loc[c_dates.loc[b_dates < cutoff_t] >= cutoff_t, "ADR"] = 99_999.0
    pre_t_mut_targets.loc[c_dates.loc[b_dates < cutoff_t] >= cutoff_t, "IsCanceled"] = 1
    ledger_a = build_causal_booking_ledger(pre_t_clean)
    ledger_b = build_causal_booking_ledger(pre_t_mut_targets[feature_cols])
    otb_led_a = CausalBookingPaceTransformer(booking_ledger=ledger_a).fit(X_tr_clean, y_tr_clean)
    otb_led_b = CausalBookingPaceTransformer(booking_ledger=ledger_b).fit(X_tr_clean, y_tr_clean)
    for col in OTB_FEATURE_COLUMNS:
        np.testing.assert_array_equal(
            otb_led_a.transform(q_clean)[col].iloc[:1].to_numpy(),
            otb_led_b.transform(q_mut)[col].iloc[:1].to_numpy(),
        )

    # 2. SettledSeasonPriorTransformer: bit-for-bit identical on train and query@t
    sp_clean = SettledSeasonPriorTransformer()
    sp_mut = SettledSeasonPriorTransformer()
    tr_sp_clean = sp_clean.fit_transform(X_tr_clean, y_tr_clean)
    tr_sp_mut = sp_mut.fit_transform(X_tr_mut, y_tr_mut)
    for col in SETTLED_PRIOR_FEATURE_COLUMNS:
        np.testing.assert_array_equal(
            tr_sp_clean[col].to_numpy(),
            tr_sp_mut[col].to_numpy(),
        )
    np.testing.assert_array_equal(
        sp_clean.transform(q_clean)[list(SETTLED_PRIOR_FEATURE_COLUMNS)].iloc[:1].to_numpy(),
        sp_mut.transform(q_mut)[list(SETTLED_PRIOR_FEATURE_COLUMNS)].iloc[:1].to_numpy(),
    )

    # 3. LogTrendDetrendedRegressor: bit-for-bit identical Stage-1 design matrices and
    #    non-prior Stage-2 features on train and mixed query batches, plus solver-invariant
    #    residual priors and outputs (Huber/Ridge BLAS reductions vary ~1e-18..1e-14 ULPs on
    #    macOS Accelerate, scaling to ~3e-13 in standardized Stage-2 residual season priors).
    num_cols, cat_cols = split_feature_types(X_tr_clean, feature_cols)
    lt_clean = LogTrendDetrendedRegressor(
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        stage2_estimator=Ridge(alpha=10.0),
        stage2_name="Ridge",
        recency_half_life_days=180.0,
    ).fit(X_tr_clean, y_tr_clean)
    lt_mut = LogTrendDetrendedRegressor(
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        stage2_estimator=Ridge(alpha=10.0),
        stage2_name="Ridge",
        recency_half_life_days=180.0,
    ).fit(X_tr_mut, y_tr_mut)
    np.testing.assert_array_equal(
        lt_clean._build_stage1_design(X_tr_clean, fit=False),
        lt_mut._build_stage1_design(X_tr_mut, fit=False),
    )
    np.testing.assert_array_equal(
        lt_clean._build_stage1_design(q_clean, fit=False)[:1],
        lt_mut._build_stage1_design(q_mut, fit=False)[:1],
    )
    pre_tr_clean = lt_clean.stage2_[:-1].transform(X_tr_clean)
    pre_tr_mut = lt_mut.stage2_[:-1].transform(X_tr_mut)
    pre_q_clean = lt_clean.stage2_[:-1].transform(q_clean)[:1]
    pre_q_mut = lt_mut.stage2_[:-1].transform(q_mut)[:1]
    pre_names = lt_clean.stage2_.named_steps["preprocessor"].get_feature_names_out()
    non_prior_idx = [i for i, name in enumerate(pre_names) if "season_prior_" not in name]
    assert len(non_prior_idx) > 0
    np.testing.assert_array_equal(pre_tr_clean[:, non_prior_idx], pre_tr_mut[:, non_prior_idx])
    np.testing.assert_array_equal(pre_q_clean[:, non_prior_idx], pre_q_mut[:, non_prior_idx])
    np.testing.assert_allclose(pre_tr_clean, pre_tr_mut, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(pre_q_clean, pre_q_mut, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(
        lt_clean.stage1_.coef_, lt_mut.stage1_.coef_, rtol=1e-10, atol=1e-11
    )
    np.testing.assert_allclose(
        lt_clean.calib_scale_, lt_mut.calib_scale_, rtol=1e-10, atol=1e-11
    )
    np.testing.assert_allclose(
        lt_clean.predict(X_tr_clean), lt_mut.predict(X_tr_mut), rtol=1e-10, atol=1e-11
    )
    np.testing.assert_allclose(
        lt_clean.predict(q_clean)[:1],
        lt_mut.predict(q_mut)[:1],
        rtol=1e-10,
        atol=1e-11,
    )


def test_causal_otb_is_strictly_independent_of_is_canceled() -> None:
    """Flipping IsCanceled on all historical rows leaves OTB features bit-for-bit identical."""
    frame = _booking_chronological_frame(n_rows=140, seed=37)
    flipped = frame.copy()
    flipped["IsCanceled"] = 1 - flipped["IsCanceled"]

    feature_cols = get_feature_columns(frame)
    assert "IsCanceled" not in feature_cols

    otb_a = CausalBookingPaceTransformer().fit_transform(frame[feature_cols])
    otb_b = CausalBookingPaceTransformer().fit_transform(flipped[feature_cols])
    for col in OTB_FEATURE_COLUMNS:
        np.testing.assert_array_equal(otb_a[col].to_numpy(), otb_b[col].to_numpy())

    # Even if IsCanceled is maliciously left in the input frame, OTB ignores it completely.
    otb_raw_a = CausalBookingPaceTransformer().fit_transform(frame)
    otb_raw_b = CausalBookingPaceTransformer().fit_transform(flipped)
    for col in OTB_FEATURE_COLUMNS:
        np.testing.assert_array_equal(otb_raw_a[col].to_numpy(), otb_raw_b[col].to_numpy())


def test_h2_burn_in_cv_split_invariants() -> None:
    """Verify 12-month checkout burn-in schedule and zero leakage on local H2.csv."""
    h2_path = Path(__file__).resolve().parents[1] / "data" / "raw" / "H2.csv"
    if not h2_path.is_file():
        pytest.skip("Local data/raw/H2.csv not present")

    X, y, _ = load_and_prepare_data(h2_path, drop_zero_adr=True)
    X_train, X_test, y_train, _ = split_data(X, y, seed=42)
    groups = train_groups(X, X_train)

    tr_book = booking_dates_from_features(X_train)
    te_book = booking_dates_from_features(X_test)
    tr_chk = checkout_dates_from_features(X_train)
    assert tr_book is not None and te_book is not None and tr_chk is not None
    assert tr_book.max() < te_book.min()
    assert tr_chk.max() < te_book.min()

    exact_all = duplicate_groups(X)
    near_all = near_duplicate_groups(X)
    assert set(exact_all[X_train.index]).isdisjoint(set(exact_all[X_test.index]))
    assert set(near_all[X_train.index]).isdisjoint(set(near_all[X_test.index]))

    splitter = ForwardChainingSplit(
        tr_book, n_splits=4, checkout_dates=tr_chk, min_train_checkout_days=365
    )
    folds = list(splitter.split(X_train, y_train, groups))
    assert len(folds) == 4
    exact_tr = duplicate_groups(X_train)
    for diag, (tr_idx, va_idx) in zip(splitter.last_fold_diagnostics_, folds, strict=True):
        assert diag["burn_in_applied"] is True
        assert diag["train_checkout_span_days"] >= 365
        assert pd.Timestamp(diag["cutoff_booking_date"]) >= pd.Timestamp("2016-07-04")
        assert tr_book.iloc[tr_idx].max() < tr_book.iloc[va_idx].min()
        assert tr_chk.iloc[tr_idx].max() < tr_book.iloc[va_idx].min()
        assert set(groups[tr_idx]).isdisjoint(set(groups[va_idx]))
        assert set(exact_tr[tr_idx]).isdisjoint(set(exact_tr[va_idx]))


def test_live_inference_and_schema_parity_with_v2_pipeline(tmp_path: Path) -> None:
    """Persisted v2 pipeline with OTB/priors serves single rows without DepositType."""
    import joblib

    frame = _booking_chronological_frame(n_rows=140, seed=53)
    feature_cols = get_feature_columns(frame)
    X = frame[feature_cols].copy()
    y = frame["ADR"].astype("float64")
    num_cols, cat_cols = split_feature_types(X, feature_cols)

    model = LogTrendDetrendedRegressor(
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        stage2_estimator=Ridge(alpha=10.0),
        stage2_name="Ridge",
    )
    pipe = make_pipeline(
        model,
        num_cols,
        cat_cols,
        model_name="LogTrendDetrendedRegressor",
        use_otb=True,
        use_season_priors=True,
    )
    pipe.fit(X, y)

    artifact_path = tmp_path / "regression_LogTrendDetrendedRegressor_tuned.joblib"
    joblib.dump(pipe, artifact_path)

    loaded = load_model(artifact_path, probe=True)
    assert "DepositType" not in loaded.schema.raw_feature_names
    for internal_col in (*OTB_FEATURE_COLUMNS, *SETTLED_PRIOR_FEATURE_COLUMNS):
        assert internal_col not in loaded.schema.raw_feature_names

    single_row = prepare_inference_frame(loaded.schema.default_payload(), loaded.schema)
    pred = loaded.estimator.predict(single_row)
    assert pred.shape == (1,)
    assert np.isfinite(pred[0]) and pred[0] > 0.0


def test_optuna_tuner_creates_sqlite_parent_dir(tmp_path: Path) -> None:
    """OptunaTuner must create missing parent dirs for sqlite:/// URIs."""
    from hotel_booking.tuning.tuner import OptunaTuner

    db_file = tmp_path / "missing_nested_dir" / "sub" / "optuna_studies.db"
    assert not db_file.parent.exists()

    tuner = OptunaTuner(
        task="regression",
        model_family="linear",
        model_name="Ridge",
        estimator_fn=lambda t: Ridge(alpha=t.suggest_float("alpha", 0.1, 10.0)),
        direction="minimize",
        n_trials=2,
        seed=42,
        storage_uri=f"sqlite:///{db_file}",
        objective_fn=lambda t, _x, _y: float(t.suggest_float("alpha", 0.1, 10.0)),
    )
    frame = _booking_chronological_frame(n_rows=40, seed=11)
    result = tuner.run(frame[["LeadTime"]], frame["ADR"])
    assert db_file.parent.is_dir()
    assert db_file.is_file()
    assert result.n_completed_trials == 2


def test_log_target_nested_params_and_clone() -> None:
    """Log-GBDT families are registered in Optuna spaces and support nested params + clone."""
    from sklearn.base import clone

    factories = available_model_factories()
    for name in ("LogLGBMRegressor", "LogXGBTE100Regressor", "LogXGBRegressor"):
        assert name in TUNING_ORDER
        assert name in TUNING_SPACES
        if name not in factories:
            continue
        est, hl = _instantiate_model_with_recency(
            factories[name],
            {
                "calib_mode": "l1_calib",
                "y_clip_quantile": 0.99,
                "recency_half_life_days": 270.0,
                "estimator__n_estimators": 120,
            },
            default_half_life=365.0,
        )
        assert hl == 270.0
        assert est.calib_mode == "l1_calib"
        assert est.y_clip_quantile == 0.99
        assert est.estimator.n_estimators == 120
        cloned = clone(est)
        assert cloned.estimator.n_estimators == 120
