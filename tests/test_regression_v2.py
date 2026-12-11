"""Unit tests for the v2 regression fixes.

Covers: (a) causal rate encoder zero future leakage, (b) detrended GBDT
clone/fit/predict and extrapolation, (c) MLP BatchNorm snapshot rollback,
(d) Colab ``--resume`` checkpoint planning, (e) optimisation promotion guard
without a redundant CV, and (f) in-fold blending weights.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor

from hotel_booking.neural.mlp import MLP, MLPConfig
from hotel_booking.pipeline import PIPELINES, REGRESSION
from hotel_booking.preprocessing.leakage import FeatureEngineeringTransformer
from hotel_booking.regression import runner as reg
from hotel_booking.tuning.tuner import TuningResult


def _booking_frame(days: list[int], y: list[float]) -> tuple[pd.DataFrame, pd.Series]:
    """Minimal H2-like frame with three arrival dates and a stable key."""
    n = len(days)
    frame = pd.DataFrame(
        {
            "LeadTime": [30] * n,
            "ArrivalDateYear": [2016] * n,
            "ArrivalDateMonth": ["January"] * n,
            "ArrivalDateDayOfMonth": days,
            "StaysInWeekendNights": [1] * n,
            "StaysInWeekNights": [2] * n,
            "Adults": [2] * n,
            "Children": [0] * n,
            "Babies": [0] * n,
            "Meal": ["BB"] * n,
            "Country": ["PRT"] * n,
            "MarketSegment": ["Direct"] * n,
            "DistributionChannel": ["Direct"] * n,
            "ReservedRoomType": ["A"] * n,
            "Agent": [9] * n,
            "PreviousCancellations": [0] * n,
            "PreviousBookingsNotCanceled": [0] * n,
            "IsRepeatedGuest": [0] * n,
        }
    )
    return frame, pd.Series(y, name="ADR")


# ---------------------------------------------------------------------------
# (a) Causal historical rate encoder
# ---------------------------------------------------------------------------


def test_causal_rate_encoder_uses_only_earlier_arrivals():
    frame, target = _booking_frame([1, 15, 15], [50.0, 100.0, 1000.0])
    encoder = FeatureEngineeringTransformer()
    encoded = encoder.fit_transform(frame, target)

    # First date has no history -> no past median, so the rate stays NaN.
    assert np.isnan(encoded.loc[0, "room_month_adr_rate"])
    assert np.isnan(encoded.loc[0, "agent_adr_rate"])
    # The 15-January rows see only the 1-January row (50), never themselves.
    assert encoded.loc[1, "room_month_adr_rate"] == pytest.approx(50.0)
    assert encoded.loc[2, "room_month_adr_rate"] == pytest.approx(50.0)

    # Changing a later target must not move any earlier encoding.
    _, shifted_target = _booking_frame([1, 15, 15], [50.0, 100.0, 99999.0])
    shifted = encoder.fit_transform(frame, shifted_target)
    assert np.isnan(shifted.loc[0, "room_month_adr_rate"])
    assert shifted.loc[1, "room_month_adr_rate"] == pytest.approx(50.0)
    # Same-date rows never see each other either.
    assert shifted.loc[2, "room_month_adr_rate"] == pytest.approx(50.0)


def test_causal_rate_encoder_never_reads_its_own_row():
    frame, target = _booking_frame([1, 1], [10.0, 20.0])
    encoded = FeatureEngineeringTransformer().fit_transform(frame, target)
    # Same arrival date for both rows: neither has a strictly earlier row.
    assert np.isnan(encoded["room_month_adr_rate"]).all()


# ---------------------------------------------------------------------------
# (b) Detrended GBDT
# ---------------------------------------------------------------------------


def _trend_frame(n: int = 240) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    days = np.arange(n, dtype="float64")
    frame = pd.DataFrame(
        {
            "days_since_start": days,
            "doy_sin1": np.sin(2 * np.pi * (days % 365) / 366),
            "doy_cos1": np.cos(2 * np.pi * (days % 365) / 366),
            "ReservedRoomType": pd.Categorical(["A"] * n),
            "MarketSegment": pd.Categorical(["Direct"] * n),
            "noise": rng.normal(0, 0.5, n),
        }
    )
    target = 80.0 + 0.25 * days + rng.normal(0, 1.0, n)
    return frame, target


def test_detrended_gbdt_clone_fit_predict_and_extrapolate():
    frame, target = _trend_frame()
    model = reg.DetrendedGBDTRegressor(
        model=HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=40,
            random_state=0,
            categorical_features="from_dtype",
        )
    )
    cloned = clone(model)
    assert isinstance(cloned, reg.DetrendedGBDTRegressor)

    cloned.fit(frame, target)
    predictions = cloned.predict(frame)
    assert predictions.shape == target.shape
    assert np.mean(np.abs(predictions - target)) < 5.0

    future = frame.iloc[-1:].copy()
    future["days_since_start"] = float(len(frame) + 60)
    extrapolation = cloned.predict(future)
    # The trend must be able to leave the training window upward.
    assert extrapolation[0] > target[-1] + 5.0


def test_trend_residual_regressor_uses_the_time_column_by_name():
    frame, target = _trend_frame(120)
    model = reg.TrendResidualRegressor(n_estimators=30)
    model.fit(frame, target)
    # A 30-day forward step must extrapolate: the old code fitted the trend on
    # the first column (LeadTime-like) and could not.
    future = frame.iloc[-1:].copy()
    future["days_since_start"] = float(len(frame) + 30)
    assert model.predict(future)[0] > target[-1]


def test_lightgbm_and_xgb_defaults_enable_their_flags():
    factories = reg.available_model_factories()
    if "LGBMRegressor" in factories:
        params = factories["LGBMRegressor"]().get_params()
        assert params["subsample_freq"] == 1
    if "XGBRegressor" in factories:
        params = factories["XGBRegressor"]().get_params()
        assert params["enable_categorical"] is True


def test_regression_pipeline_primary_metric_is_mae():
    assert PIPELINES[REGRESSION].primary_metric == "mae"


# ---------------------------------------------------------------------------
# (c) MLP BatchNorm snapshot rollback
# ---------------------------------------------------------------------------


def test_batchnorm_running_stats_are_snapshotted_and_restored():
    config = MLPConfig(norm="batch", hidden=(4,), epochs=2, batch_size=8, seed=0)
    model = MLP(config)
    model.initialize(3)
    keys = ("W", "b", "g", "beta", "running_mean", "running_var")
    model.running_mean = [np.full(4, 2.0)]
    model.running_var = [np.full(4, 3.0)]
    snapshot = model._snapshot(keys)
    model.running_mean = [np.zeros(4)]
    model.running_var = [np.ones(4)]
    model._restore(snapshot, keys)
    assert np.allclose(model.running_mean[0], 2.0)
    assert np.allclose(model.running_var[0], 3.0)


def test_best_epoch_restore_includes_batchnorm_statistics(monkeypatch):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(48, 3))
    y = X[:, 0] * 2.0 + 1.0
    config = MLPConfig(
        norm="batch", hidden=(6,), epochs=5, patience=3, lr=0.01, batch_size=8, seed=1
    )
    model = MLP(config)
    captured: dict[str, object] = {}

    original_restore = MLP._restore

    def spy(self, state, keys):  # noqa: ANN001 - test spy
        captured["keys"] = tuple(keys)
        captured["state"] = {key: [a.copy() for a in value] for key, value in state.items()}
        return original_restore(self, state, keys)

    monkeypatch.setattr(MLP, "_restore", spy)
    model.fit(X, y, X, y + 0.5)
    assert "running_mean" in captured["keys"]
    assert "running_var" in captured["keys"]
    state = captured["state"]
    assert np.allclose(model.running_mean[0], state["running_mean"][0])
    assert np.allclose(model.running_var[0], state["running_var"][0])


# ---------------------------------------------------------------------------
# (d) Colab --resume checkpoints
# ---------------------------------------------------------------------------


def test_resume_plan_skips_only_completed_stages(tmp_path):
    import colab_regression

    root = tmp_path / "run"
    root.mkdir()
    assert colab_regression.planned_stages("all", root, resume=False) == [
        "baseline",
        "optimize",
        "ensemble",
    ]
    colab_regression._mark_checkpoint(root, "baseline")
    assert (root / ".checkpoint_baseline.done").is_file()
    assert colab_regression.planned_stages("all", root, resume=True) == [
        "optimize",
        "ensemble",
    ]
    colab_regression._mark_checkpoint(root, "optimize")
    assert (root / ".checkpoint_optimized.done").is_file()
    assert colab_regression.planned_stages("all", root, resume=True) == ["ensemble"]
    colab_regression._mark_checkpoint(root, "ensemble")
    assert colab_regression.planned_stages("all", root, resume=True) == []
    # Without --resume the same root still plans every requested stage.
    assert len(colab_regression.planned_stages("all", root, resume=False)) == 3


# ---------------------------------------------------------------------------
# (e) Promotion guard reuses the baseline CV (no third CV run)
# ---------------------------------------------------------------------------


class _NullTracker:
    def __init__(self, *args, **kwargs):  # noqa: ANN002, ANN003 - test double
        self.run_id = "null-run"

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def log_params(self, *args, **kwargs):  # noqa: ANN002, ANN003
        return None

    def log_metrics(self, *args, **kwargs):  # noqa: ANN002, ANN003
        return None

    def log_model_artifact(self, *args, **kwargs):  # noqa: ANN002, ANN003
        return None


class _FakeTuner:
    def __init__(self, *args, **kwargs):  # noqa: ANN002, ANN003
        self.kwargs = kwargs

    def run(self, X, y):  # noqa: ANN001, ARG002
        return TuningResult(
            best_params={"alpha": 2.0},
            best_score=9.5,
            study_name="fake",
            n_completed_trials=1,
        )


def test_run_optimization_reuses_baseline_cv(monkeypatch):
    frame, target = _trend_frame(80)
    feature_cols = [c for c in frame.columns if c != "noise"]
    calls: list[int] = []

    def fake_cv(pipeline, X, y, n_splits=5, seed=42, groups=None, fold_callback=None):
        calls.append(int(n_splits))
        return {"mae_cv_mean": 9.0, "mae_cv_std": 0.5}, np.full(len(X), np.nan)

    monkeypatch.setattr(reg, "cross_validate_pipeline", fake_cv)
    monkeypatch.setattr(reg, "available_model_factories", lambda: {"Ridge": reg.Ridge})
    monkeypatch.setattr(reg, "OptunaTuner", _FakeTuner)
    monkeypatch.setattr(reg, "ExperimentTracker", _NullTracker)

    results = reg.run_optimization(
        frame,
        frame.iloc[:5],
        target,
        target[:5],
        feature_cols,
        mlflow_uri="sqlite:///:memory:",
        artifact_root="unused",
        n_trials=1,
        model_names=["Ridge"],
        tuning_folds=3,
        cv_folds=5,
        baseline_cv_mae={"Ridge": 9.5},
        baseline_cv_metrics={"Ridge": {"mae_cv_mean": 9.5, "mae_cv_std": 0.3}},
    )
    # Only the tuned guard CV ran: the default summary was reused from the
    # baseline and the promoted config was not scored a third time.
    assert calls == [5]
    assert results["Ridge"]["promotion"] == "tuned"
    assert results["Ridge"]["cv_metrics"]["mae_cv_mean"] == pytest.approx(9.0)


# ---------------------------------------------------------------------------
# (f) Blending weights are fit on the rows each fit is handed
# ---------------------------------------------------------------------------


class _ConstantRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def fit(self, X, y=None):  # noqa: ANN001, ARG002
        return self

    def predict(self, X):  # noqa: ANN001
        return np.full(len(X), float(self.value))


def test_weighted_blending_refits_weights_per_fit():
    X = pd.DataFrame({"f": np.arange(20, dtype="float64")})
    blender = reg.WeightedBlendingRegressor(
        estimators=[
            ("low", _ConstantRegressor(1.0)),
            ("high", _ConstantRegressor(10.0)),
        ],
        n_splits=2,
    )
    blender.fit(X, pd.Series(np.ones(20)))
    first = blender.weights_.copy()
    blender.fit(X, pd.Series(np.full(20, 10.0)))
    second = blender.weights_.copy()

    assert first.sum() == pytest.approx(1.0)
    assert second.sum() == pytest.approx(1.0)
    # The weights flip between fits (refit per fit), but the v3
    # regularized simplex caps dominance: shrinkage toward uniform plus a
    # minimum-weight floor keep the loser at >= ~0.1 and the winner below
    # the pre-v3 0.9 extreme. Unregularized v2 weights (>0.9/<0.1) lost to
    # equal-weight voting in run-v2-prod.
    assert first[0] > first[1]
    assert second[1] > second[0]
    assert first.min() >= 0.09
    assert second.min() >= 0.09
    assert first.max() < 0.9
    assert second.max() < 0.9
