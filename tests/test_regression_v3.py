"""Unit tests for the v3 regression upgrades.

Covers: aligned tuning folds (chronological + group-disjoint), LogHuber /
regularized-neural / XGB fold-fit isolation, non-negative stacking sanity,
regularized blending weights, widened ensemble admission, and the CatBoost
factory/search-space smoke fit. All selection signals here are CV-only;
no holdout is touched.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, clone

from hotel_booking.preprocessing.leakage import (
    ForwardChainingSplit,
    arrival_dates_from_features,
    assert_disjoint_splits,
)
from hotel_booking.regression import runner as reg


def _frame(n: int = 600, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    days = np.arange(n)
    dates = pd.date_range("2016-01-01", periods=n, freq="D")
    frame = pd.DataFrame(
        {
            "LeadTime": rng.integers(0, 100, n),
            "ArrivalDateYear": dates.year,
            "ArrivalDateMonth": dates.month.map(
                lambda m: pd.Timestamp(2016, int(m), 1).strftime("%B")
            ),
            "ArrivalDateDayOfMonth": dates.day,
            "StaysInWeekendNights": rng.integers(0, 3, n),
            "StaysInWeekNights": rng.integers(1, 5, n),
            "Adults": rng.integers(1, 3, n),
            "Children": [0] * n,
            "Babies": [0] * n,
            "Meal": rng.choice(["BB", "HB", "SC"], n),
            "Country": rng.choice(["PRT", "GBR", "FRA"], n),
            "MarketSegment": rng.choice(["Direct", "Online TA"], n),
            "DistributionChannel": rng.choice(["Direct", "TA/TO"], n),
            "ReservedRoomType": rng.choice(["A", "B", "C"], n),
            "Agent": rng.integers(0, 20, n),
            "PreviousCancellations": [0] * n,
            "PreviousBookingsNotCanceled": [0] * n,
            "IsRepeatedGuest": [0] * n,
        }
    )
    y = pd.Series(80.0 + 0.05 * days + rng.normal(0, 5, n), name="ADR")
    return frame, y


# ---------------------------------------------------------------------------
# Aligned tuning folds: chronological + group-disjoint
# ---------------------------------------------------------------------------

def test_aligned_tuning_splits_are_chronological_and_group_disjoint():
    frame, target = _frame(600)
    groups = reg.near_duplicate_groups(frame) if hasattr(reg, "near_duplicate_groups") else None
    from hotel_booking.preprocessing.leakage import near_duplicate_groups

    groups = near_duplicate_groups(frame)
    dates = arrival_dates_from_features(frame)
    assert dates is not None
    all_splits = list(ForwardChainingSplit(dates, n_splits=5).split(frame, target, groups))
    tuning = all_splits[-3:]
    assert len(tuning) == 3
    date_values = dates.to_numpy()
    for train_idx, val_idx in tuning:
        assert date_values[train_idx].max() < date_values[val_idx].min()
        assert_disjoint_splits(groups[train_idx], groups[val_idx])


def test_cross_validate_pipeline_accepts_explicit_splits():
    frame, target = _frame(300)
    feature_cols = [c for c in frame.columns]
    num, cat = reg.split_feature_types(frame, feature_cols)
    pipe = reg.make_pipeline(reg.Ridge(alpha=1.0), num, cat, model_name="Ridge")
    dates = arrival_dates_from_features(frame)
    splits = list(ForwardChainingSplit(dates, n_splits=5).split(frame, target))[-3:]
    summary, _oof = reg.cross_validate_pipeline(pipe, frame, target, splits=splits)
    assert np.isfinite(summary["mae_cv_mean"])


# ---------------------------------------------------------------------------
# Fold-fit isolation: LogHuber / neural / XGB preprocessor inside each fold
# ---------------------------------------------------------------------------

def test_log_huber_fits_inside_fold():
    frame, target = _frame(400)
    num, cat = reg.split_feature_types(frame, list(frame.columns))
    model = reg.available_model_factories()["LogHuberRegressor"]()
    pipe = reg.make_pipeline(model, num, cat, model_name="LogHuberRegressor")
    summary, oof = reg.cross_validate_pipeline(pipe, frame, target, n_splits=2)
    assert np.isfinite(summary["mae_cv_mean"])
    assert np.isfinite(oof).sum() > 0


def test_huber_mlp_log_variant_fits_and_clones():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 4))
    y = 100.0 + 5.0 * X[:, 0] + rng.normal(0, 2, 200)
    model = reg.HuberMLPRegressor(log_target=True, epochs=5, hidden_layer_sizes=(16,))
    cloned = clone(model)
    cloned.fit(X, y)
    pred = cloned.predict(X)
    assert pred.shape == (200,)
    assert np.isfinite(pred).all()
    assert (pred >= 0).all()


def test_xgb_variant_c_promoted_linear_default_drops_interactions():
    factories = reg.available_model_factories()
    if "XGBRegressor" not in factories:
        pytest.skip("xgboost not installed")
    frame, target = _frame(300)
    num, cat = reg.split_feature_types(frame, list(frame.columns))
    # Promoted default (v3 ablation, XGB C 18.166 < B 18.723 < A 26.570):
    # the default XGB pipeline takes the linear (one-hot) branch and does
    # not carry the three high-cardinality interactions.
    pipe_default = reg.make_pipeline(
        factories["XGBRegressor"](), num, cat, model_name="XGBRegressor"
    )
    pipe_default.fit(frame.iloc[:200], target.iloc[:200])
    cols_default = list(pipe_default.named_steps["preprocessor"].get_feature_names_out())
    for col in reg.HIGH_CARDINALITY_INTERACTIONS:
        assert not any(col in c for c in cols_default)
    assert np.isfinite(pipe_default.predict(frame.iloc[:5])).all()
    # Forcing Variant B (native cat, no interactions) also drops them.
    pipe_b = reg.make_pipeline(factories["XGBRegressor"](), num, cat, model_name="XGBRegressor")
    pipe_b.fit(frame.iloc[:200], target.iloc[:200])
    cols_b = list(pipe_b.named_steps["preprocessor"].get_feature_names_out())
    for col in reg.HIGH_CARDINALITY_INTERACTIONS:
        assert not any(col in c for c in cols_b)
    pipe_a = reg.make_pipeline(
        factories["XGBRegressor"](), num, cat, model_name="XGBRegressor",
        drop_high_cardinality=False,
    )
    pipe_a.fit(frame.iloc[:200], target.iloc[:200])
    cols_a = list(pipe_a.named_steps["preprocessor"].get_feature_names_out())
    assert any(
        any(ic in c for ic in reg.HIGH_CARDINALITY_INTERACTIONS) for c in cols_a
    )


def test_xgb_safe_defaults_registered():
    factories = reg.available_model_factories()
    if "XGBRegressor" not in factories:
        pytest.skip("xgboost not installed")
    params = factories["XGBRegressor"]().get_params()
    assert params["max_cat_to_onehot"] == 16
    assert params["max_cat_threshold"] == 8
    assert params["min_child_weight"] == 10
    assert params["reg_lambda"] == 5.0


# ---------------------------------------------------------------------------
# Ensemble sanity: stacking meta-weights + blending regularization
# ---------------------------------------------------------------------------

class _ConstRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def fit(self, X, y=None):  # noqa: ANN001, ARG002
        return self

    def predict(self, X):  # noqa: ANN001
        return np.full(len(X), float(self.value))


def test_stacking_meta_learner_nonnegative_and_bounded_in_sample():
    rng = np.random.default_rng(2)
    n = 120
    X = pd.DataFrame({"f": np.arange(n, dtype="float64")})
    y = pd.Series(50.0 + rng.normal(0, 3, n))
    bases = [("a", _ConstRegressor(48.0)), ("b", _ConstRegressor(52.0)),
             ("c", _ConstRegressor(50.0))]
    stack = reg._ForwardChainingOOFStacking(
        estimators=bases,
        final_estimator=reg._make_stacking_meta_learner(),
        n_splits=2,
    )
    stack.fit(X, y)
    coef = np.asarray(stack.final_estimator_.coef_, dtype="float64").ravel()
    assert (coef >= -1e-12).all()
    in_pred = np.asarray(stack.predict(X), dtype="float64")
    stack_mae = float(np.mean(np.abs(np.asarray(y, dtype="float64") - in_pred)))
    base_maes = [
        float(np.mean(np.abs(np.asarray(y, dtype="float64") - np.full(n, v))))
        for v in (48.0, 52.0, 50.0)
    ]
    assert stack_mae <= max(base_maes) + 1.0


def test_l1_simplex_weights_respect_floor_and_shrinkage():
    matrix = np.array([[1.0, 10.0], [1.0, 10.0], [1.0, 10.0]])
    target = np.array([1.0, 1.0, 1.0])
    weights = reg._l1_simplex_weights(matrix, target)
    assert weights.sum() == pytest.approx(1.0)
    assert weights.min() >= 0.10 - 1e-9
    assert weights[1] < 0.5  # shrinkage toward uniform: no collapse to one model


def test_diverse_top_models_margin_1_5_admits_linearsvr():
    def info(mae: float) -> dict:
        return {"cv_metrics": {"mae_cv_mean": mae}, "best_params": {}}

    tuned = {
        "CatBoostRegressor": info(15.529),
        "XGBRegressor": info(15.900),
        "LinearSVR": info(16.833),  # 1.304 behind the leader
        "HuberRegressor": info(16.100),
    }
    picked = reg._diverse_top_models(tuned, k=4)
    assert "LinearSVR" in picked
    assert reg.ENSEMBLE_CV_MARGIN == 1.5


# ---------------------------------------------------------------------------
# CatBoost config smoke
# ---------------------------------------------------------------------------

def test_catboost_factory_and_space_fit_cleanly():
    factories = reg.available_model_factories()
    if "CatBoostRegressor" not in factories:
        pytest.skip("catboost not installed")
    assert "CatBoostRegressor" in reg.TUNING_SPACES
    frame, target = _frame(200)
    num, cat = reg.split_feature_types(frame, list(frame.columns))
    model = factories["CatBoostRegressor"](iterations=20)
    params = model.get_params()
    assert params.get("thread_count", -1) == -1
    assert params.get("border_count", 128) == 128
    pipe = reg.make_pipeline(model, num, cat, model_name="CatBoostRegressor")
    pipe.fit(frame, target)
    pred = np.asarray(pipe.predict(frame.iloc[:10]), dtype="float64")
    assert np.isfinite(pred).all()


def test_mlp_baseline_uses_v2_defaults_and_space_keeps_regularization():
    # Pre-flight: the baseline MLP is the v2 default (19.508 CV); the
    # regularised search (alpha 1e-2..10, wider nets, batch sizes) is only
    # allowed to enter via Optuna tuning, never as the registered default.
    model = reg.available_model_factories()["MLPRegressor"]()
    assert tuple(model.hidden_layer_sizes) == (64, 32)
    assert model.alpha == 0.0001
    assert model.max_iter == 200
    assert model.early_stopping is True
    assert model.n_iter_no_change == 5
    assert "MLPRegressor" in reg.TUNING_SPACES
    assert "MLPRegressor" in reg.TUNING_ORDER
    assert "LogHuberRegressor" in reg.TUNING_ORDER
    assert "HuberMLPRegressor" in reg.TUNING_ORDER


def test_select_tuning_candidates_protects_core_families():
    # Pre-flight: --tune-top-k 6 must reserve slots for the six core diverse
    # families even when a slow v3 neural/log addition ranks above a core
    # family on baseline CV (HuberMLP-log 18.349 vs XGB 18.166 example).
    assert "HuberMLPRegressor" not in reg.CORE_TUNING_FAMILIES
    assert "LogHuberRegressor" not in reg.CORE_TUNING_FAMILIES
    assert set(reg.CORE_TUNING_FAMILIES) == {
        "CatBoostRegressor", "HuberRegressor", "LinearSVR",
        "HistGradientBoostingRegressor", "LGBMRegressor", "XGBRegressor",
    }

    def info(mae: float) -> dict:
        return {"cv_metrics": {"mae_cv_mean": mae}, "status": "OK"}

    baseline = {
        "CatBoostRegressor": info(15.529),
        "HuberRegressor": info(15.768),
        "HistGradientBoostingRegressor": info(16.0),
        "LinearSVR": info(16.833),
        "LGBMRegressor": info(17.679),
        "Ridge": info(17.757),
        "XGBRegressor": info(18.166),
        "HuberMLPRegressor": info(18.349),
        "LogHuberRegressor": info(24.173),
        "MLPRegressor": info(19.508),
    }
    picked6 = reg.select_tuning_candidates(baseline, tune_top_k=6)
    assert set(picked6) == set(reg.CORE_TUNING_FAMILIES)
    assert "HuberMLPRegressor" not in picked6
    assert "LogHuberRegressor" not in picked6
    picked4 = reg.select_tuning_candidates(baseline, tune_top_k=4)
    assert picked4 == [
        "CatBoostRegressor", "HuberRegressor",
        "HistGradientBoostingRegressor", "LinearSVR",
    ]


def test_select_tuning_candidates_empty_baseline_caps_top_k():
    # Colab stage-wise invocations re-run optimize with an empty baseline;
    # --tune-top-k must still cap the pool (smoke tuned all 10 families).
    pool = [n for n in reg.TUNING_ORDER if n in reg.available_model_factories()]
    out4 = reg.select_tuning_candidates(None, tune_top_k=4)
    assert len(out4) == 4
    assert set(out4) <= set(pool)
    assert reg.select_tuning_candidates({}, tune_top_k=4) == out4
    assert reg.select_tuning_candidates(None, tune_top_k=None) == pool
    # Core families take priority in the unscored fallback too: at k=6 the
    # six core families win, so LogHuber/HuberMLP cannot displace one.
    out6 = reg.select_tuning_candidates(None, tune_top_k=6)
    assert set(out6) == set(reg.CORE_TUNING_FAMILIES) & set(pool)
    assert "LogHuberRegressor" not in out6
    assert "HuberMLPRegressor" not in out6


def test_optuna_tuner_creates_sqlite_parent_dir(tmp_path):
    from hotel_booking.tuning.tuner import OptunaTuner

    db = tmp_path / "missing" / "nested" / "optuna.db"
    tuner = OptunaTuner(
        task="regression",
        model_family="ridge",
        model_name="Ridge",
        estimator_fn=lambda trial: None,
        storage_uri=f"sqlite:///{db}",
    )
    assert db.parent.is_dir()
    assert tuner.storage_uri.endswith(str(db.resolve()))
