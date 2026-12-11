"""Regression task runner for predicting hotel booking ADR (Average Daily Rate).

Model selection (ML operation choice: regression)
-------------------------------------------------
This pipeline selects the best model for predicting ADR (continuous regression).
- Model families: Ridge, Lasso, ElasticNet, LinearSVR, RandomForest, ExtraTrees,
  HistGradientBoosting, MLP, XGBoost (optional), LightGBM (optional).
- Selection metric: MAE (minimize) via Optuna hyperparameter search.
- Optuna tuning searches diverse model families; the best configuration is promoted
  based on CV MAE, with a guard comparing tuned vs. default params.
- Ensembles: VotingRegressor, StackingRegressor (non-negative Ridge
  meta-learner), and NNLS-weighted blending over the top-3 tuned models.
- New: FeatureEngineeringTransformer (sinusoidal date encoding, log-LeadTime,
  booking-time domain features), model-specific preprocessors, and L1 losses.

Target: ``ADR`` (booking-time prediction, per ``docs/leakage_audit.md``).

Stages
------
1. **Baseline** — every candidate model with default parameters and the new
   leakage-free preprocessing pipeline.
2. **Optimized** — Optuna tuning of the top diverse families, minimizing CV MAE;
   the promoted tuned model is refit on the full training set and scored on the
   untouched holdout.
3. **Ensemble** — ``VotingRegressor``, ``StackingRegressor`` (non-negative
   Ridge meta-learner) and NNLS-weighted blending whose weights are fit
   strictly on out-of-fold CV predictions.
4. **PCA Optimized** — Optuna tuning with PCA dimensionality reduction inside CV.
5. **Feature Selected** — Optuna tuning with SelectKBest feature selection inside CV.

Every run is logged through the shared :class:`ExperimentTracker`. Preprocessing
(imputation, scaling, one-hot encoding) lives inside the scikit-learn
``Pipeline`` so it is refit inside every CV fold.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.linear_model import ElasticNet, HuberRegressor, Lasso, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVR

from hotel_booking.experiment.config import (
    ExperimentStage,
    model_family_from_name,
    set_global_seed,
)
from hotel_booking.experiment.tracing import trace_stage
from hotel_booking.experiment.tracker import (
    ExperimentTracker,
    clean_params,
    loggable_metrics,
)
from hotel_booking.preprocessing.leakage import (
    ENGINEERED_CATEGORICAL_COLUMNS,
    PREDICTOR_FEATURE_COLUMNS,
    FeatureEngineeringTransformer,
    NativeCategoricalCaster,
    NativeToCatBoostText,
    assert_disjoint_splits,
    build_linear_preprocessor,
    build_native_preprocessor,
    build_pca_transformer,
    duplicate_groups,
    get_cv_splitter,
    group_holdout_indices,
    leakage_columns_for_task,
    near_duplicate_groups,
    select_k_best_features,
)
from hotel_booking.reporting.leaderboard import (  # noqa: E402
    generate_leaderboard,
    write_summary_csv,
)
from hotel_booking.tuning.tuner import OptunaTuner, TuningResult
from hotel_booking.utils.mlflow_utils import DEFAULT_ARTIFACT_DIR, DEFAULT_TRACKING_URI
from hotel_booking.utils.paths import (
    default_data_path,
    default_output_dir,
    default_report_dir,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TARGET_COLUMN = "ADR"
LEAKAGE_COLS = leakage_columns_for_task("regression")
# ``Company`` is 95.34% missing and the remainder is an agent-company identifier
# rather than a booking attribute (audit M6 / §3.3), so it is excluded outright.
EXCLUDED_FEATURES = LEAKAGE_COLS | {"ReservationStatus", "ReservationStatusDate", "Company"}

SEED = 42
# Primary metric: MAE on CV (holdout is strictly a final generalization check).
PRIMARY_METRIC = "mae"
# Rows above this ADR are the sparse service-tier tail; reported separately.
CORE_ADR_CEILING = 500.0

#: High-cardinality string interactions. XGBoost/LightGBM native-categorical
#: partitioning overfits these (run-v2-prod XGB collapse); CatBoost ordered
#: target statistics handle them cleanly, so they stay only for CatBoost
#: (and for the one-hot linear path, where min_frequency groups rare levels).
HIGH_CARDINALITY_INTERACTIONS: tuple[str, ...] = ENGINEERED_CATEGORICAL_COLUMNS

#: How far behind the CV leader an ensemble base may be and still enter.
#: 1.5 admits LinearSVR-class bases (16.833 vs 15.529 leader, delta 1.304)
#: that a 1.0 margin cut off in run-v2-prod.
ENSEMBLE_CV_MARGIN = 1.5

#: Cap on log-target inverse predictions: log1p(12000) approx 9.4, so a bad
#: trial cannot overflow expm1 into astronomic ADR values.
_LOG_TARGET_MAX = 9.4


def _safe_expm1(values: Any) -> np.ndarray:
    """``expm1`` with clipped log-predictions (overflow-safe inverse)."""
    return np.expm1(np.clip(np.asarray(values, dtype="float64"), 0.0, _LOG_TARGET_MAX))


def _make_log_huber_regressor(**kwargs: Any) -> TransformedTargetRegressor:
    """Build ``LogHuberRegressor``: Huber on log1p(ADR), fit inside each fold.

    Multiplicative form: errors scale with price, so the log target stops a
    few luxury rows dominating the fit. Unused transform kwargs that the
    baseline-params plumbing may pass are ignored; the log1p/safe-expm1 pair
    is forced so a tuned trial can never change the target transform.
    """
    regressor = kwargs.pop("regressor", None)
    for key in ("func", "inverse_func", "check_inverse"):
        kwargs.pop(key, None)
    if regressor is None:
        huber_params: dict[str, Any] = {"alpha": 10.0, "max_iter": 500}
        huber_params.update(kwargs)
        regressor = HuberRegressor(**huber_params)
    elif kwargs:
        regressor.set_params(**kwargs)
    return TransformedTargetRegressor(
        regressor=regressor, func=np.log1p, inverse_func=_safe_expm1
    )


def _make_stacking_meta_learner() -> Ridge:
    """Non-negative, regularized stacking meta-learner (no free intercept).

    Replaces the unconstrained Huber meta-learner, which on unscaled
    collinear OOF predictions assigned opposing signed weights and diverged
    out of window (run-v2-prod stacking holdout 40.207, R2 -0.890).
    ``positive=True`` forbids negative coefficients; ``alpha=10`` shrinks
    toward zero; no intercept stops a constant term amplifying extrapolation.
    """
    return Ridge(alpha=10.0, positive=True, fit_intercept=False)

# Split provenance attached to every logged run, so the tracked reports can
# state the protocol their numbers were produced under instead of leaving the
# reader to infer it (audit M5). Populated once per pipeline run.
SPLIT_PROTOCOL: dict[str, Any] = {}


def record_split_protocol(X_train: pd.DataFrame, X_test: pd.DataFrame) -> None:
    """Record how rows were split, for the run log and the report headers."""
    from hotel_booking.preprocessing.leakage import arrival_dates_from_features as _dates

    SPLIT_PROTOCOL.clear()
    SPLIT_PROTOCOL.update(
        {
            "split_policy": "chronological_holdout",
            "cv_policy": "forward_chaining_group_disjoint",
            "grouping": "near_duplicate_booking_key",
            "data_rows": int(len(X_train) + len(X_test)),
            "train_rows": int(len(X_train)),
            "holdout_rows": int(len(X_test)),
        }
    )
    train_dates, test_dates = _dates(X_train), _dates(X_test)
    if train_dates is not None and test_dates is not None:
        SPLIT_PROTOCOL["train_window"] = (
            f"{train_dates.min():%Y-%m-%d}..{train_dates.max():%Y-%m-%d}"
        )
        SPLIT_PROTOCOL["holdout_window"] = (
            f"{test_dates.min():%Y-%m-%d}..{test_dates.max():%Y-%m-%d}"
        )


# ---------------------------------------------------------------------------
# Model zoo
# ---------------------------------------------------------------------------

def _import_optional(module: str) -> Any | None:
    try:
        return __import__(module)
    except Exception:
        return None


_CUDA_CACHE: bool | None = None


def cuda_available() -> bool:
    """True when a CUDA GPU is usable (Colab GPU runtime); cached, never raises.

    Torch is probed first (authoritative); ``nvidia-smi`` on PATH is the
    fallback so a GPU runtime without torch still enables device="cuda" for
    XGBoost. Any failure means the safe CPU path.
    """
    global _CUDA_CACHE
    if _CUDA_CACHE is not None:
        return _CUDA_CACHE
    found = False
    try:
        import torch

        found = bool(torch.cuda.is_available())
    except Exception:
        import shutil

        found = shutil.which("nvidia-smi") is not None
    _CUDA_CACHE = found
    return found


def _factory(cls: Callable[..., Any], **defaults: Any) -> Callable[..., Any]:
    """Build a parameterised constructor; explicit kwargs override defaults."""

    def build(**kwargs: Any) -> Any:
        params = dict(defaults)
        params.update(kwargs)
        return cls(**params)

    return build


def available_model_factories() -> dict[str, Callable[..., Any]]:
    """Return the ordered candidate-model registry for the regression task."""
    factories: dict[str, Callable[..., Any]] = {
        "Ridge": lambda **kw: Ridge(**{"alpha": 100.0, "random_state": SEED, **kw}),
        "Lasso": lambda **kw: Lasso(random_state=SEED, max_iter=5000, **kw),
        "ElasticNet": lambda **kw: ElasticNet(random_state=SEED, max_iter=5000, **kw),
        "LinearSVR": lambda **kw: LinearSVR(random_state=SEED, max_iter=5000, **kw),
        "HuberRegressor": lambda **kw: HuberRegressor(**{"alpha": 10.0, "max_iter": 500, **kw}),
        # Multiplicative extrapolator: Huber on log1p(ADR). Registered under
        # its own name so baseline/tuning/ensemble plumbing treats it as a
        # distinct candidate; the wrapper is fit strictly inside each fold.
        "LogHuberRegressor": _make_log_huber_regressor,
        "HuberMLPRegressor": lambda **kw: _make_huber_mlp_regressor(**{"log_target": True, **kw}),
        "RandomForestRegressor": _factory(
            RandomForestRegressor,
            n_estimators=80,
            max_features="sqrt",
            random_state=SEED,
            n_jobs=-1,
        ),
        "ExtraTreesRegressor": _factory(
            ExtraTreesRegressor,
            n_estimators=80,
            max_features="sqrt",
            random_state=SEED,
            n_jobs=-1,
        ),
        # L1 loss: the selection metric is MAE, so the booster optimises it
        # directly instead of the squared loss (audit C2).
        "HistGradientBoostingRegressor": _factory(
            HistGradientBoostingRegressor, loss="absolute_error", random_state=SEED,
            categorical_features="from_dtype",
        ),
        # v2 baseline defaults restored (pre-flight): host regularised MLP
        # (alpha 1e-2..10, wider nets) scored 23.175 CV in the v3 ablation
        # versus 19.508 for the v2 default. Stronger regularisation lives
        # only in TUNING_SPACES["MLPRegressor"], never in this baseline.
        "MLPRegressor": _factory(
            MLPRegressor,
            hidden_layer_sizes=(64, 32),
            alpha=0.0001,
            max_iter=200,
            early_stopping=True,
            n_iter_no_change=5,
            random_state=SEED,
        ),
        "LogMLPRegressor": lambda **kw: TransformedTargetRegressor(
            regressor=MLPRegressor(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                alpha=1.0,
                batch_size=256,
                learning_rate_init=1e-3,
                max_iter=300,
                early_stopping=True,
                n_iter_no_change=10,
                random_state=SEED,
                **{k: v for k, v in kw.items() if k != "regressor"},
            ),
            func=np.log1p,
            inverse_func=_safe_expm1,
        ),
        "TrendResidualRegressor": lambda **kw: TrendResidualRegressor(
            **{"alpha": 1.0, "n_estimators": 200, "random_state": SEED, **kw}
        ),
    }
    if _import_optional("xgboost") is not None:
        import xgboost as xgb

        xgb_defaults: dict[str, Any] = {
            "n_estimators": 200,
            "random_state": SEED,
            "n_jobs": -1,
            "tree_method": "hist",
            "objective": "reg:absoluteerror",
            # Read pandas ``category`` columns natively instead of one-hot.
            # Correct with tree_method="hist" on CPU and CUDA.
            "enable_categorical": True,
            # Variant B safer defaults (run-v2-prod collapse fix): rare levels
            # go one-hot at <=16, large categories need support to split, and
            # leaves need real weight before a split is taken.
            "max_cat_to_onehot": 16,
            "max_cat_threshold": 8,
            "min_child_weight": 10,
            "reg_lambda": 5.0,
        }
        if cuda_available():
            # Colab GPU runtime: hist + cuda; CPU fallback is the default path.
            xgb_defaults["device"] = "cuda"
        factories["XGBRegressor"] = _factory(xgb.XGBRegressor, **xgb_defaults)
    if _import_optional("lightgbm") is not None:
        import lightgbm as lgb

        factories["LGBMRegressor"] = _factory(
            lgb.LGBMRegressor,
            n_estimators=200,
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
            objective="regression_l1",
            # LightGBM ignores ``subsample`` unless bagging_freq > 0.
            subsample=0.8,
            subsample_freq=1,
            # Variant B safe defaults: small leaves cannot chase a few rare
            # interaction levels in the earliest forward-chaining folds.
            # NOTE: the v3 ablation deconfounded routing vs defaults and
            # showed the old defaults (min_child_samples=20, reg_lambda=0)
            # beat these safe ones at the promoted Variant A routing.
            min_child_samples=20,
            reg_lambda=0.0,
        )
    # Optional boosted-tree family: registered only when catboost is installed.
    if _import_optional("catboost") is not None:
        from catboost import CatBoostRegressor

        catboost_defaults: dict[str, Any] = {
            "random_seed": SEED,
            "loss_function": "MAE",
            "verbose": 0,
            "thread_count": -1,
            "border_count": 128,
        }
        if _catboost_gpu_works():
            catboost_defaults["task_type"] = "GPU"
        factories["CatBoostRegressor"] = _factory(
            CatBoostRegressor, **catboost_defaults
        )
    else:
        # Faithful to audit: cleanly omit the optional family instead of
        # registering a factory that returns None (that None silently vanished
        # from the passed/failed accounting: "8 passed, 0 failed out of 9").
        pass

    return factories


_CATBOOST_GPU_OK: bool | None = None


def _catboost_gpu_works() -> bool:
    """Probe: True only if a tiny MAE GPU fit with string cats fits cleanly.

    Task rule: enable ``task_type="GPU"`` only when the probe passes on the
    active machine (Colab GPU). Any failure (no GPU, driver, string-cat
    refusal) keeps CatBoost on clean multithreaded CPU. Cached; never raises.
    """
    global _CATBOOST_GPU_OK
    if _CATBOOST_GPU_OK is not None:
        return _CATBOOST_GPU_OK
    _CATBOOST_GPU_OK = False
    if not cuda_available():
        return _CATBOOST_GPU_OK
    try:
        from catboost import CatBoostRegressor

        frame = pd.DataFrame(
            {"x": [0.0, 1.0, 2.0, 3.0], "c": pd.Categorical(["a", "b", "a", "b"])}
        )
        probe = CatBoostRegressor(
            iterations=4,
            loss_function="MAE",
            task_type="GPU",
            verbose=0,
            random_seed=SEED,
        )
        probe.fit(frame, [1.0, 2.0, 3.0, 4.0], cat_features=[1])
        _CATBOOST_GPU_OK = bool(np.isfinite(probe.predict(frame)).all())
    except Exception:
        _CATBOOST_GPU_OK = False
    return _CATBOOST_GPU_OK


class HuberMLPRegressor(BaseEstimator, RegressorMixin):
    """sklearn wrapper over ``hotel_booking.neural.mlp.MLP`` (NumPy backend).

    Huber loss, ``norm="layer"``, per-layer dropout, AdamW weight decay, and
    a chronological in-fold validation tail for early stopping (best weights
    restored). The pipeline puts scaling/one-hot *before* this estimator, so
    the network only ever sees fold-fit dense features. When ``torch`` is
    installed the same NumPy backend still drives training (it needs no
    torch), so Colab and local Mac behave identically; the torch path is
    deliberately not required. ``loss="l1"`` maps to the backend Huber with
    a tiny delta (near-L1). Set ``log_target=True`` for the log1p form; the
    registry exposes that as ``LogMLPRegressor``-style raw/log variants via
    ``_make_huber_mlp_regressor``.

    All state is created inside ``fit`` on the rows handed to it: zero
    leakage under CV.
    """

    _VALID_LOSSES = ("huber", "l1", "mse")

    def __sklearn_tags__(self) -> Any:
        # sklearn's VotingRegressor validates members via tags; an untagged
        # wrapper (estimator_type=None) fails "should be a regressor".
        # Delegate via BaseEstimator to avoid a super() loop
        # (RegressorMixin.__sklearn_tags__ calls super()).
        tags = BaseEstimator.__sklearn_tags__(self)
        tags.estimator_type = "regressor"
        return tags

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (128, 64),
        activation: str = "relu",
        dropout: float = 0.2,
        weight_decay: float = 1e-2,
        norm: str = "layer",
        loss: str = "huber",
        huber_delta: float = 1.0,
        learning_rate: float = 1e-3,
        batch_size: int = 256,
        epochs: int = 60,
        patience: int = 8,
        log_target: bool = False,
        random_state: int = SEED,
    ) -> None:
        self.hidden_layer_sizes = tuple(hidden_layer_sizes)
        self.activation = activation
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.norm = norm
        self.loss = loss
        self.huber_delta = huber_delta
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.log_target = log_target
        self.random_state = random_state

    def _config(self) -> Any:
        from hotel_booking.neural.mlp import MLPConfig

        loss_name = str(self.loss).lower()
        if loss_name == "l1":
            backend_loss, delta = "huber", min(float(self.huber_delta), 0.05)
        elif loss_name == "huber":
            backend_loss, delta = "huber", float(self.huber_delta)
        elif loss_name == "mse":
            backend_loss, delta = "mse", float(self.huber_delta)
        else:
            raise ValueError(f"Unsupported loss {self.loss!r}; use one of {self._VALID_LOSSES}.")
        return MLPConfig(
            task="regression",
            hidden=tuple(int(h) for h in self.hidden_layer_sizes),
            activation=str(self.activation),
            norm=str(self.norm),
            dropout=float(self.dropout),
            weight_decay=float(self.weight_decay),
            optimizer="adamw",
            lr=float(self.learning_rate),
            batch_size=int(self.batch_size),
            epochs=int(self.epochs),
            patience=int(self.patience),
            loss=backend_loss,
            huber_delta=delta,
            seed=int(self.random_state),
            dtype="float32",
        )

    def fit(self, X: Any, y: Any) -> "HuberMLPRegressor":
        from hotel_booking.neural.mlp import MLP

        matrix = np.asarray(X, dtype="float64")
        if matrix.ndim == 1:
            matrix = matrix.reshape(-1, 1)
        target = np.asarray(y, dtype="float64").reshape(-1)
        finite = np.isfinite(target)
        matrix, target = matrix[finite], target[finite]
        # Median-impute any residual NaN the preprocessor left through.
        medians = np.nanmedian(np.where(np.isfinite(matrix), matrix, np.nan), axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
        bad = ~np.isfinite(matrix)
        if bad.any():
            rows, cols = np.where(bad)
            matrix[rows, cols] = medians[cols]
        self.medians_ = medians
        work = np.log1p(np.clip(target, 0.0, None)) if self.log_target else target
        # Chronological in-fold tail (rows are date-sorted by the caller) is
        # the early-stopping monitor; it never contains validation/holdout rows.
        n_val = int(0.12 * len(work))
        if len(work) >= 400 and n_val >= 50:
            X_tr, y_tr = matrix[:-n_val], work[:-n_val]
            X_val, y_val = matrix[-n_val:], work[-n_val:]
        else:
            X_tr, y_tr, X_val, y_val = matrix, work, None, None
        self.network_ = MLP(self._config())
        self.network_.fit(X_tr, y_tr, X_val=X_val, y_val=y_val)
        self.n_features_in_ = matrix.shape[1]
        return self

    def predict(self, X: Any) -> np.ndarray:
        if getattr(self, "network_", None) is None:
            raise RuntimeError("HuberMLPRegressor is not fitted")
        matrix = np.asarray(X, dtype="float64")
        if matrix.ndim == 1:
            matrix = matrix.reshape(-1, 1)
        bad = ~np.isfinite(matrix)
        if bad.any():
            rows, cols = np.where(bad)
            matrix = matrix.copy()
            matrix[rows, cols] = self.medians_[cols]
        pred = np.asarray(self.network_.predict(matrix), dtype="float64").reshape(-1)
        if self.log_target:
            pred = _safe_expm1(pred)
        return pred


def _make_huber_mlp_regressor(**kwargs: Any) -> Any:
    """Huber-MLP factory: raw-by-default, ``log_target=True`` for log variant."""
    kwargs.pop("regressor", None)
    return HuberMLPRegressor(**kwargs)


#: Column names the detrending design reads by name (never by position).
TREND_TIME_FEATURES: tuple[str, ...] = ("days_since_start",)
TREND_HARMONIC_FEATURES: tuple[str, ...] = (
    "doy_sin1", "doy_cos1", "doy_sin2", "doy_cos2",
)
TREND_GROUP_FEATURES: tuple[str, ...] = ("ReservedRoomType", "MarketSegment")


class DetrendedGBDTRegressor(RegressorMixin, BaseEstimator):
    """Hubert/L1 linear trend, then an L1 GBDT on the residual (fold-fit).

    Tree boosters cannot extrapolate a trend past the last training date, so a
    chronological holdout scores them on a region they have never seen. This
    wrapper splits the job inside every fold:

    1. Build a design from **named** columns: ``days_since_start`` (the
       monotone time index), the true calendar harmonics (``doy_sin1/cos1``
       and, when present, ``doy_sin2/cos2``), and one-hot ``ReservedRoomType``
       / ``MarketSegment`` price-group indicators.
    2. Fit a Huber (L1-ish) ``HuberRegressor`` on that design. It carries the
       slope and seasonality that must extrapolate.
    3. Fit the native-categorical L1 GBDT (XGBoost, LightGBM, CatBoost or
       HistGradientBoosting) on the residuals only.

    Predictions sum both halves. Every encoder and coefficient is fit on the
    rows handed to ``fit``, so the wrapper is leakage-free under CV. It accepts
    a pandas frame (columns looked up by name) and falls back to the first
    numeric column as a time index for a bare array.
    """

    # Class-level defaults so subclasses can override only what they need.
    trend_alpha: float = 1.0
    trend_epsilon: float = 1.35
    trend_features: tuple[str, ...] = TREND_TIME_FEATURES
    harmonic_features: tuple[str, ...] = TREND_HARMONIC_FEATURES
    group_features: tuple[str, ...] = TREND_GROUP_FEATURES

    def __init__(
        self,
        model: Any = None,
        trend_alpha: float = 1.0,
        trend_epsilon: float = 1.35,
        trend_features: tuple[str, ...] = TREND_TIME_FEATURES,
        harmonic_features: tuple[str, ...] = TREND_HARMONIC_FEATURES,
        group_features: tuple[str, ...] = TREND_GROUP_FEATURES,
    ) -> None:
        self.model = model
        self.trend_alpha = trend_alpha
        self.trend_epsilon = trend_epsilon
        self.trend_features = trend_features
        self.harmonic_features = harmonic_features
        self.group_features = group_features

    # ------------------------------------------------------------- helpers
    def _make_model(self) -> Any:
        """Return a fresh native-categorical L1 GBDT for the residual fit."""
        if self.model is not None:
            return clone(self.model)
        return HistGradientBoostingRegressor(
            loss="absolute_error",
            categorical_features="from_dtype",
            random_state=SEED,
        )

    @staticmethod
    def _as_frame(X: Any) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        values = np.asarray(X, dtype="float64")
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        return pd.DataFrame(values)

    def _numeric_column(self, frame: pd.DataFrame, name: str) -> pd.Series | None:
        if name not in frame.columns:
            return None
        return pd.to_numeric(frame[name], errors="coerce").astype("float64")

    def _design(self, frame: pd.DataFrame, fitting: bool = False) -> np.ndarray:
        columns: list[np.ndarray] = [np.ones(len(frame), dtype="float64")]
        used_time = False
        for name in self.trend_features:
            series = self._numeric_column(frame, name)
            if series is not None:
                columns.append(series.fillna(0.0).to_numpy())
                used_time = True
        for name in self.harmonic_features:
            series = self._numeric_column(frame, name)
            if series is not None:
                columns.append(series.fillna(0.0).to_numpy())
        if not used_time:
            # Bare-array fallback: the first column is the time index.
            columns.append(frame.iloc[:, 0].to_numpy(dtype="float64"))
        design = np.column_stack(columns)
        groups = [name for name in self.group_features if name in frame.columns]
        if groups:
            group_frame = (
                frame[groups].astype("string").fillna("__MISSING__")
            )
            if fitting:
                self.group_encoder_ = OneHotEncoder(
                    handle_unknown="ignore", sparse_output=False
                )
                encoded = self.group_encoder_.fit_transform(group_frame)
            elif getattr(self, "group_encoder_", None) is not None:
                encoded = self.group_encoder_.transform(group_frame)
            else:
                encoded = np.empty((len(frame), 0))
            design = np.column_stack([design, np.asarray(encoded, dtype="float64")])
        return design

    def fit(self, X: Any, y: Any) -> "DetrendedGBDTRegressor":
        frame = self._as_frame(X)
        target = np.asarray(y, dtype="float64")
        design = self._design(frame, fitting=True)
        self.trend_ = HuberRegressor(
            epsilon=float(self.trend_epsilon),
            alpha=float(self.trend_alpha),
            max_iter=500,
        )
        self.trend_.fit(design, target)
        residual = target - self.trend_.predict(design)
        self.residual_ = self._make_model()
        self.residual_.fit(frame, residual)
        self.n_features_in_ = frame.shape[1]
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        return self

    def predict(self, X: Any) -> np.ndarray:
        frame = self._as_frame(X)
        trend = self.trend_.predict(self._design(frame))
        residual = np.asarray(self.residual_.predict(frame), dtype="float64")
        return trend + residual


class TrendResidualRegressor(DetrendedGBDTRegressor):
    """Backward-compatible name: HistGradientBoosting residual model.

    Previously this class sliced ``values[:, 0]`` and applied harmonics to a
    scaled column, so the trend term was fitted on ``LeadTime`` instead of the
    time index. It now delegates the whole trend/residual split to
    :class:`DetrendedGBDTRegressor`, which looks the columns up by name.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        max_leaf_nodes: int = 31,
        random_state: int = SEED,
    ) -> None:
        self.alpha = alpha
        # DetrendedGBDTRegressor reads ``trend_alpha``; keep both in step.
        self.trend_alpha = alpha
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.random_state = random_state

    def _make_model(self) -> Any:
        return HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=int(self.n_estimators),
            learning_rate=float(self.learning_rate),
            max_leaf_nodes=int(self.max_leaf_nodes),
            random_state=int(self.random_state),
            categorical_features="from_dtype",
        )


# Hyperparameter search spaces for the diverse top families.
TUNING_SPACES: dict[str, Callable[[Any], dict[str, Any]]] = {
    "Ridge": lambda t: {"alpha": t.suggest_float("alpha", 1e-2, 1e3, log=True)},
    "RandomForestRegressor": lambda t: {
        "n_estimators": t.suggest_int("n_estimators", 100, 200, step=50),
        "max_depth": t.suggest_int("max_depth", 8, 30),
        "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10),
        # Dense feature fractions are prohibitive after one-hot expansion.
        "max_features": t.suggest_categorical("max_features", ["sqrt", "log2"]),
    },
    "ExtraTreesRegressor": lambda t: {
        "n_estimators": t.suggest_int("n_estimators", 100, 200, step=50),
        "max_depth": t.suggest_int("max_depth", 8, 30),
        "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10),
        "max_features": t.suggest_categorical("max_features", ["sqrt", "log2"]),
    },
    "LinearSVR": lambda t: {
        "C": t.suggest_float("C", 1e-3, 10.0, log=True),
        "epsilon": t.suggest_float("epsilon", 0.0, 0.5),
    },
    "HuberRegressor": lambda t: {
        "alpha": t.suggest_float("alpha", 0.1, 30.0, log=True),
        "epsilon": t.suggest_float("epsilon", 1.05, 2.0),
    },
    "HistGradientBoostingRegressor": lambda t: {
        "max_iter": t.suggest_int("max_iter", 300, 1500, step=100),
        "learning_rate": t.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 15, 63),
        "min_samples_leaf": t.suggest_int("min_samples_leaf", 10, 50),
        "l2_regularization": t.suggest_float("l2_regularization", 1e-8, 1.0, log=True),
    },
    "XGBRegressor": lambda t: {
        "n_estimators": t.suggest_int("n_estimators", 300, 2000, step=100),
        "max_depth": t.suggest_int("max_depth", 3, 10),
        "learning_rate": t.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "subsample": t.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": t.suggest_int("min_child_weight", 1, 40),
        # Missing regularisers from the v2 spec.
        "reg_alpha": t.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        "max_cat_to_onehot": t.suggest_int("max_cat_to_onehot", 2, 64),
        "max_cat_threshold": t.suggest_int("max_cat_threshold", 8, 64),
        # L1 loss matches the MAE selection metric.
        "objective": "reg:absoluteerror",
    },
    "LGBMRegressor": lambda t: {
        "n_estimators": t.suggest_int("n_estimators", 300, 2500, step=100),
        "num_leaves": t.suggest_int("num_leaves", 15, 127),
        "learning_rate": t.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "subsample": t.suggest_float("subsample", 0.6, 1.0),
        # Without a positive bagging frequency LightGBM ignores ``subsample``.
        "subsample_freq": 1,
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.6, 1.0),
        "colsample_bynode": t.suggest_float("colsample_bynode", 0.4, 1.0),
        "min_child_samples": t.suggest_int("min_child_samples", 10, 100),
        "reg_alpha": t.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        # L1 loss matches the MAE selection metric.
        "objective": "regression_l1",
    },
    "DetrendedGBDTRegressor": lambda t: {
        "trend_alpha": t.suggest_float("trend_alpha", 1e-2, 100.0, log=True),
        "trend_epsilon": t.suggest_float("trend_epsilon", 1.05, 2.0),
    },
    "TrendResidualRegressor": lambda t: {
        "alpha": t.suggest_float("alpha", 1e-2, 100.0, log=True),
        "n_estimators": t.suggest_int("n_estimators", 300, 1500, step=100),
        "learning_rate": t.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 15, 63),
    },
    "CatBoostRegressor": lambda t: {
        "depth": t.suggest_int("depth", 5, 8),
        "learning_rate": t.suggest_float("learning_rate", 0.03, 0.15, log=True),
        "iterations": t.suggest_int("iterations", 600, 1400, step=200),
        "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
        "random_strength": t.suggest_float("random_strength", 0.5, 3.0),
        "rsm": t.suggest_float("rsm", 0.6, 1.0),
        "thread_count": -1,
        "border_count": 128,
    },
    "MLPRegressor": lambda t: {
        "hidden_layer_sizes": t.suggest_categorical(
            "hidden_layer_sizes", [(64, 32), (128, 64), (128, 64, 32), (96, 48)]
        ),
        "alpha": t.suggest_float("alpha", 1e-2, 10.0, log=True),
        "batch_size": t.suggest_categorical("batch_size", [128, 256, 512]),
        "learning_rate_init": t.suggest_float("learning_rate_init", 3e-4, 3e-3, log=True),
        "activation": t.suggest_categorical("activation", ["relu", "tanh"]),
        "early_stopping": True,
        "n_iter_no_change": 10,
        "max_iter": 300,
    },
    "LogHuberRegressor": lambda t: {
        "alpha": t.suggest_float("alpha", 0.1, 30.0, log=True),
        "epsilon": t.suggest_float("epsilon", 1.05, 2.0),
    },
    "HuberMLPRegressor": lambda t: {
        "hidden_layer_sizes": t.suggest_categorical(
            "hidden_layer_sizes", [(64, 32), (128, 64), (128, 64, 32)]
        ),
        "dropout": t.suggest_float("dropout", 0.1, 0.3),
        "weight_decay": t.suggest_float("weight_decay", 1e-4, 1e-1, log=True),
        "learning_rate": t.suggest_float("learning_rate", 3e-4, 3e-3, log=True),
        "batch_size": t.suggest_categorical("batch_size", [128, 256, 512]),
        "loss": t.suggest_categorical("loss", ["huber", "l1"]),
        "norm": "layer",
        "log_target": t.suggest_categorical("log_target", [False, True]),
        "epochs": 60,
        "patience": 8,
    },
    "PCA": lambda t: {"n_components": t.suggest_float("n_components", 0.50, 0.99, step=0.05)},
    # SelectKBest k selection
    "SelectKBest": lambda t: {"k": t.suggest_int("k", 5, min(50, 200))},  # capped at reasonable max
}

# Families selected for Optuna tuning by default. TrendResidualRegressor
# (slowest tuner, 18.895 CV) and the slow forests are excluded by default:
# they keep their baseline scores and search spaces, but Optuna time goes to
# the top diverse families. ``tune_top_k`` selection below can re-include a
# forest only when its baseline CV MAE is within 1.5 of the best baseline.
TUNING_ORDER = (
    "Ridge",
    "LinearSVR",
    "HuberRegressor",
    "LogHuberRegressor",
    "HistGradientBoostingRegressor",
    "XGBRegressor",
    "LGBMRegressor",
    "CatBoostRegressor",
    "MLPRegressor",
    "HuberMLPRegressor",
)

#: Core diverse families that always receive tuning budget first (when
#: scored and installed). The slow v3 neural/log additions
#: (``HuberMLPRegressor``, ``LogHuberRegressor``, ``LogMLP*``) are kept out
#: of this tuple on purpose: they may fill spare slots only after every
#: scored core family is in, so they can never displace a stronger model.
CORE_TUNING_FAMILIES: tuple[str, ...] = (
    "CatBoostRegressor",
    "HuberRegressor",
    "LinearSVR",
    "HistGradientBoostingRegressor",
    "LGBMRegressor",
    "XGBRegressor",
)

#: Families never tuned by default (baseline score only).
NEVER_TUNE_BY_DEFAULT = frozenset({"TrendResidualRegressor"})
#: A forest more than this many MAE behind the best baseline is not tuned.
FOREST_TUNE_MARGIN = 1.5


def select_tuning_candidates(
    baseline_result: dict[str, dict[str, Any]] | None,
    tune_top_k: int | None = 6,
    available: Any = None,
) -> list[str]:
    """Pick the Optuna candidates from the baseline leaderboard.

    With baseline CV MAEs: drop TrendResidualRegressor and any
    RandomForest/ExtraTrees more than ``FOREST_TUNE_MARGIN`` MAE behind the
    best baseline, then keep the top ``tune_top_k`` by CV MAE (ranked order).
    Without baseline results (or with ``tune_top_k=None``), fall back to the
    static diverse ``TUNING_ORDER`` restricted to installed factories.
    """
    installed = set(available_model_factories()) if available is None else set(available)
    pool = [name for name in TUNING_ORDER if name in installed]
    limit = int(tune_top_k) if tune_top_k is not None and tune_top_k > 0 else None
    if not baseline_result:
        # No baseline scores (e.g. a --stage optimize-only invocation after
        # a checkpoint resume): the top-k budget still applies and the core
        # families still come first, so cap the static pool accordingly
        # instead of silently tuning every family (or letting LogHuber /
        # neural slots displace a core model at k=6).
        if limit:
            core = [n for n in CORE_TUNING_FAMILIES if n in pool]
            picked = core[:limit]
            for name in pool:
                if len(picked) >= limit:
                    break
                if name not in picked:
                    picked.append(name)
            return picked
        return pool
    scored: list[tuple[str, float]] = []
    for name, info in baseline_result.items():
        if info.get("status") == "FAILED" or name in NEVER_TUNE_BY_DEFAULT:
            continue
        mae = (info.get("cv_metrics") or {}).get("mae_cv_mean")
        if mae is None:
            continue
        scored.append((name, float(mae)))
    if not scored:
        if limit:
            core = [n for n in CORE_TUNING_FAMILIES if n in pool]
            picked = core[:limit]
            for name in pool:
                if len(picked) >= limit:
                    break
                if name not in picked:
                    picked.append(name)
            return picked
        return pool
    best_mae = min(mae for _, mae in scored)
    kept = [
        (name, mae)
        for name, mae in scored
        if name in pool
        or (
            name in ("RandomForestRegressor", "ExtraTreesRegressor")
            and name in installed
            and mae <= best_mae + FOREST_TUNE_MARGIN
        )
    ]
    kept.sort(key=lambda item: item[1])
    names = [name for name, _ in kept]
    scored_names = {n for n, _ in scored}
    if tune_top_k is not None and tune_top_k > 0:
        # Budget protection: reserve slots for the scored core families
        # first (best CV first among them), then fill any remaining slots
        # by overall CV rank. Slow v3 additions can only take a spare slot;
        # they never push a core family out of a top-k budget.
        limit = int(tune_top_k)
        mae_by_name = dict(scored)
        core_ranked = sorted(
            (
                name
                for name in CORE_TUNING_FAMILIES
                if name in scored_names
                and name in installed
                and name not in NEVER_TUNE_BY_DEFAULT
            ),
            key=lambda name: mae_by_name[name],
        )
        picked: list[str] = core_ranked[:limit]
        for name in names:
            if len(picked) >= limit:
                break
            if name not in picked:
                picked.append(name)
        # Never fall back to the full pool here: a top-k budget that expires
        # into "tune everything" defeats the budget it exists to protect.
        return picked or names[:limit]
    # No top-k cap: every kept family is tuned; still guarantee the core set.
    for required in CORE_TUNING_FAMILIES:
        if (
            required in scored_names
            and required in installed
            and required not in NEVER_TUNE_BY_DEFAULT
            and required not in names
        ):
            names.append(required)
    return names or pool


def choose_promotion(
    tuned_mae: float,
    default_mae: float,
    baseline_mae: float | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Promotion guard decision: never promote tuned params worse than default.

    Returns ``(params_or_None, promotion_label)``; the caller fills tuned
    params when the label is ``"tuned"``. Both MAEs must be 5-fold
    (``cv_folds``) scores under identical pipeline flags. When a baseline
    5-fold MAE is supplied it caps the tuned score too, so an optimized run
    can never be promoted worse than its own baseline.
    """
    threshold = float(default_mae)
    if baseline_mae is not None:
        threshold = min(threshold, float(baseline_mae))
    if float(tuned_mae) <= threshold:
        return None, "tuned"
    return {}, "default_params"

ASYMMETRIC_CV_SPACE = {"RandomForestRegressor", "ExtraTreesRegressor"}


# ---------------------------------------------------------------------------
# Feature preparation
# ---------------------------------------------------------------------------

def get_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Return feature columns, excluding the target and every leakage column."""
    exclude = EXCLUDED_FEATURES | {TARGET_COLUMN}
    return [col for col in frame.columns if col not in exclude]


def prepare_feature_frame(frame: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Cast features to sklearn-friendly dtypes (float64 / object)."""
    X = frame[feature_cols].copy()
    for column in X.columns:
        if is_numeric_dtype(X[column]):
            X[column] = X[column].astype("float64")
        else:
            X[column] = X[column].astype("object").where(X[column].notna(), np.nan)
    return X


@trace_stage
def load_and_prepare_data(
    data_path: str | Path,
    drop_zero_adr: bool = True,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load the dataset and return ``(X, y, feature_cols)`` for ADR regression.

    Per the leakage audit, rows with ``ADR <= 0`` (complimentary stays and data
    errors) are excluded from the primary modelling set; their count is reported
    by :func:`run_regression_pipeline` and re-checked by the sensitivity analysis.
    """
    from hotel_booking.data.load import load_dataset
    from hotel_booking.data.validate import validate_schema

    frame = load_dataset(data_path)
    issues = validate_schema(frame)
    if issues:
        raise ValueError(f"Schema validation failed: {issues}")

    feature_cols = get_feature_columns(frame)
    X = prepare_feature_frame(frame, feature_cols)
    y = frame[TARGET_COLUMN].astype("float64")

    keep = y.notna() & np.isfinite(y)
    if drop_zero_adr:
        keep &= y > 0
    X = X.loc[keep].reset_index(drop=True)
    y = y.loc[keep].reset_index(drop=True)

    return X, y, feature_cols


@trace_stage
def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Hold out the latest ~20% of stays, with whole duplicate groups per side.

    The split is **chronological** whenever the arrival-date columns are present
    (audit C1): every training row arrives strictly before every holdout row, so
    the holdout measures forward extrapolation rather than interpolation across
    time. Grouping uses :func:`near_duplicate_groups`, which also catches rows
    that are the same stay re-exported with one field changed (audit M1).

    Frames without arrival-date columns (synthetic fixtures in tests) fall back to
    the deterministic grouped-random holdout.
    """
    set_global_seed(seed)
    from hotel_booking.preprocessing.leakage import (
        arrival_dates_from_features as _dates,
    )
    from hotel_booking.preprocessing.leakage import near_duplicate_groups as _ndg

    groups = _ndg(X)
    dates = _dates(X)
    train_idx, test_idx = group_holdout_indices(
        groups, test_size=test_size, seed=seed, y=y, dates=dates
    )
    # Automated split-first guarantee: no duplicate group may straddle the
    # training set and the holdout.
    assert_disjoint_splits(groups[train_idx], groups[test_idx], label_a="train", label_b="holdout")
    return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]


def train_groups(X: pd.DataFrame, X_train: pd.DataFrame) -> np.ndarray:
    """Return duplicate group ids for the training rows of *X*.

    Group ids are hashed once on the whole feature frame and then sliced to the
    training rows, so every exact duplicate booking shares one id.     Folds built
    from these ids cannot put a booking in both the fitting and validation part.
    Uses ``near_duplicate_groups`` (the same stay key as ``split_data``), so a
    near-duplicate cannot straddle a fold either.
    """
    # Group ids are hashed once on the whole feature frame and then sliced to
    # the training rows, so ids are deterministic and independent of row order.
    groups = near_duplicate_groups(X)
    train_groups_arr = groups[X.index.get_indexer(X_train.index)]
    return train_groups_arr


def split_feature_types(
    X: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[list[str], list[str]]:
    """Split *feature_cols* into numeric and categorical column names."""
    numeric_cols = [c for c in feature_cols if is_numeric_dtype(X[c])]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]
    return numeric_cols, categorical_cols


#: Models whose regressor reads pandas ``category`` dtype natively.
NATIVE_CATEGORICAL_MODELS: frozenset[str] = frozenset(
    {"LGBMRegressor", "HistGradientBoostingRegressor", "CatBoostRegressor", "XGBRegressor"}
)
#: Models that need a scaled, one-hot design (linear / kernel / neural).
LINEAR_FAMILY_PREFIXES: tuple[str, ...] = (
    "ridge", "lasso", "elasticnet", "huber", "linear", "svr", "mlp",
)


def model_family_kind(model: Any, model_name: str = "") -> str:
    """Classify a regressor for preprocessing: ``native_cat`` or ``linear``.

    Native-categorical GBDTs keep categoricals as ``category`` dtype (no
    one-hot, no scaling). Everything else (linear, SVR, MLP, forests) gets
    the scaled one-hot design. Forest models work with either; they stay on
    the one-hot path to keep their tuned spaces valid.
    """
    name = (model_name or type(model).__name__).lower()
    cls = type(model).__name__.lower()
    # Unwrap target-transformed / tail-stopped wrappers so the inner
    # estimator decides the family (LogHuber, LogMLP, HuberMLP are linear-phase).
    inner = getattr(model, "regressor", None) or getattr(model, "model", None)
    if inner is not None and inner is not model:
        name = name or type(inner).__name__.lower()
        cls = type(inner).__name__.lower()
    if any(k in cls for k in ("hubermlp",)) or "hubermlp" in name:
        return "linear"
    if any(
        k in name or k in cls
        for k in ("lgbm", "lightgbm", "histgradient", "catboost", "trend", "detrend")
    ):
        return "native_cat"
    if "xgb" in name or "xgb" in cls:
        return "native_cat"
    return "linear"


class _CatBoostCategoricalFit(BaseEstimator):
    """Fit wrapper: set ``cat_features`` indices from the string frame.

    CatBoost needs the categorical column *indices* in the frame it
    receives. The native pipeline emits ``cat__*`` columns in a fixed
    order, so the indices are computed here from the column names at fit
    time (not hardcoded). Numeric columns pass through.
    """

    def __init__(self, model: Any) -> None:
        self.model = model

    # sklearn's VotingRegressor validates members via tags; an untagged
    # wrapper fails "should be a regressor" even though it delegates fit/
    # predict. Delegate the tags to the wrapped CatBoostRegressor (its own
    # __sklearn_tags__ already reports estimator_type="regressor").
    def __sklearn_tags__(self) -> Any:
        return self.model.__sklearn_tags__()

    def fit(self, X: Any, y: Any = None) -> "_CatBoostCategoricalFit":
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
        cat_idx = [i for i, c in enumerate(frame.columns) if str(c).startswith("cat__")]
        self.model_ = clone(self.model)
        try:
            self.model_.set_params(cat_features=cat_idx)
        except Exception:
            pass
        self.model_.fit(frame, y)
        self.n_features_in_ = frame.shape[1]
        if hasattr(frame, "columns"):
            self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_fitted = getattr(self, "model_", None)
        if check_fitted is None:
            raise RuntimeError("_CatBoostCategoricalFit is not fitted")
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
        # CatBoost stores feature names at fit; align columns that sklearn
        # reordered/renamed by the pipeline (cat__ prefix is already set).
        return np.asarray(self.model_.predict(frame), dtype="float64")

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        params: dict[str, Any] = {"model": self.model}
        if deep:
            params.update(
                {
                    f"model__{k}": v
                    for k, v in self.model.get_params(deep=deep).items()
                }
            )
        return params


    def set_params(self, **params: Any) -> "_CatBoostCategoricalFit":
        if "model" in params:
            self.model = params.pop("model")
        if params:
            model_params = {k[7:] if k.startswith("model__") else k: v for k, v in params.items()}
            self.model.set_params(**model_params)
        return self


class TailEarlyStoppingRegressor(RegressorMixin, BaseEstimator):
    """Fit a GBDT with early stopping on a chronological tail slice.

    ``cross_validate_pipeline`` sorts each training fold by arrival date, so
    the last ``eval_fraction`` of the rows is a chronological, in-fold tail.
    The wrapper holds that tail out for the booster's ``eval_set`` and then
    keeps the best iteration. Duplicate-group separation is inherited from the
    fold itself; the tail never contains holdout rows.

    Unsupported libs and any library refusal fall back to a plain ``fit`` on
    all rows, so a run cannot fail because early stopping was unavailable.
    """

    #: Families that accept an external eval set through this wrapper.
    EVAL_SET_FAMILIES = ("xgb", "lgbm", "lightgbm")

    def __init__(
        self,
        model: Any = None,
        eval_fraction: float = 0.12,
        early_stopping_rounds: int = 50,
        min_rows: int = 400,
    ) -> None:
        self.model = model
        self.eval_fraction = eval_fraction
        self.early_stopping_rounds = early_stopping_rounds
        self.min_rows = min_rows

    def fit(self, X: Any, y: Any) -> "TailEarlyStoppingRegressor":
        base = clone(self.model)
        total = len(X)
        n_eval = int(total * float(self.eval_fraction))
        can_split = (
            n_eval >= 50 and (total - n_eval) >= int(self.min_rows)
        )
        if not can_split:
            base.fit(X, y)
            self.model_ = base
            self._set_feature_metadata(X)
            return self
        split = total - n_eval
        if isinstance(X, pd.DataFrame):
            X_fit, y_fit = X.iloc[:split], np.asarray(y)[:split]
            X_eval, y_eval = X.iloc[split:], np.asarray(y)[split:]
        else:
            matrix = np.asarray(X)
            X_fit, y_fit = matrix[:split], np.asarray(y)[:split]
            X_eval, y_eval = matrix[split:], np.asarray(y)[split:]
        name = type(base).__name__.lower()
        fitted = None
        try:
            if "xgb" in name:
                base.set_params(early_stopping_rounds=int(self.early_stopping_rounds))
                base.fit(X_fit, y_fit, eval_set=[(X_eval, y_eval)], verbose=False)
                fitted = base
            elif "lgbm" in name or "lightgbm" in name:
                import lightgbm as lgb

                base.fit(
                    X_fit,
                    y_fit,
                    eval_set=[(X_eval, y_eval)],
                    callbacks=[
                        lgb.early_stopping(int(self.early_stopping_rounds), verbose=False)
                    ],
                )
                fitted = base
            elif "histgradient" in name:
                base.set_params(
                    early_stopping=True,
                    validation_fraction=float(self.eval_fraction),
                    n_iter_no_change=int(self.early_stopping_rounds),
                )
                base.fit(X, y)
                fitted = base
            else:
                base.fit(X, y)
                fitted = base
        except Exception:
            fitted = None
        if fitted is None:
            fallback = clone(self.model)
            fallback.fit(X, y)
            fitted = fallback
        self.model_ = fitted
        self._set_feature_metadata(X)
        return self

    def _set_feature_metadata(self, X: Any) -> None:
        if hasattr(X, "shape"):
            self.n_features_in_ = X.shape[1] if len(X.shape) > 1 else 1

    def predict(self, X: Any) -> np.ndarray:
        check_fitted = getattr(self, "model_", None)
        if check_fitted is None:
            raise RuntimeError("TailEarlyStoppingRegressor is not fitted")
        return np.asarray(self.model_.predict(X), dtype="float64")


def _is_tree_booster(model: Any) -> bool:
    """True for boosters the tail-early-stopping wrapper can drive safely.

    CatBoost is excluded: its sklearn wrapper needs ``cat_features`` set on the
    frame it receives, and the wrapper would sit between the two.
    """
    name = type(model).__name__.lower()
    return any(key in name for key in ("xgb", "lgbm", "lightgbm", "histgradient"))


def make_pipeline(
    model: Any,
    numeric_cols: list[str],
    categorical_cols: list[str],
    use_pca: bool = False,
    n_components: float | int = 0.95,
    use_select_k: bool = False,
    k: int = 20,
    model_name: str = "",
    include_causal_rates: bool = True,
    early_stopping: bool = True,
    log_target: bool = False,
    include_engineered: bool = True,
    drop_high_cardinality: bool | None = None,
    preprocessor_kind: str | None = None,
) -> Pipeline:
    """Wrap *model* behind a leakage-free preprocessor inside one ``Pipeline``.

    The ``FeatureEngineeringTransformer`` is placed as the first step so that
    all feature engineering (sin/cos encodings, log-LeadTime, domain features)
    is fit strictly inside each CV fold.

    Model-family-specific preprocessing (item 2):

    * **Linear / SVR / MLP** (default): ``RobustScaler`` + ``OneHotEncoder``
      (``min_frequency=50``). Sinusoidal harmonics and ``LeadTime_log`` are
      routed in as numeric predictors.
    * **Native-categorical GBDTs** (LightGBM, HistGradientBoosting, CatBoost,
      XGBoost): categoricals are cast to pandas ``category`` dtype with
      ``__MISSING__`` for blanks. No one-hot encoding and no scaling. Raw
      ``ArrivalDateMonth`` / ``ArrivalDateDayOfMonth`` are retained alongside
      ``days_since_start`` and ``LeadTime_log``.

    ``PreviousBookingsNotCanceled`` is always numeric.

    v3 variant routing (promoted by local 5-fold forward-chaining CV):

    * XGB defaults to Variant C (linear one-hot, ``min_frequency=50``,
      interactions dropped): 18.166 vs B 18.723 vs A 26.570.
    * LGBM defaults to Variant A (native cat + interactions, old defaults):
      17.679, beating B 18.220 / C 18.382 (deconfounded: A2, same routing
      with safe defaults, scored 18.280).
    * CatBoost keeps its native path with interactions (unchanged).
    * ``preprocessor_kind`` / ``drop_high_cardinality`` override the routing
      explicitly (used by the ablation script to force Variant A/B/C).
    """
    numeric_cols = list(numeric_cols)
    categorical_cols = list(categorical_cols)
    _name_low = (model_name or type(model).__name__).lower()
    _is_catboost = "catboost" in _name_low
    _is_xgb = "xgb" in _name_low
    _is_lgbm = any(k in _name_low for k in ("lgbm", "lightgbm"))
    _is_xgb_lgbm = _is_xgb or _is_lgbm
    if drop_high_cardinality is None:
        # XGB (Variant C) drops the high-cardinality interactions; LGBM
        # (Variant A) keeps them; CatBoost is unaffected either way.
        drop_high_cardinality = _is_xgb and not _is_catboost
    # The feature step emits these interactions; they are categorical, so the
    # preprocessor must name them on the categorical branch. Raw mode has no
    # feature step, so it must not name them either.
    if include_engineered:
        categorical_cols = list(
            dict.fromkeys([*categorical_cols, *ENGINEERED_CATEGORICAL_COLUMNS])
        )
        if drop_high_cardinality:
            categorical_cols = [
                c for c in categorical_cols
                if c not in HIGH_CARDINALITY_INTERACTIONS
            ]

    # PreviousBookingsNotCanceled is a count: always numeric, never one-hot.
    if "PreviousBookingsNotCanceled" in categorical_cols:
        categorical_cols.remove("PreviousBookingsNotCanceled")
        numeric_cols.append("PreviousBookingsNotCanceled")
    if (
        "PreviousBookingsNotCanceled" not in numeric_cols
        and "PreviousBookingsNotCanceled" in categorical_cols
    ):
        numeric_cols.append("PreviousBookingsNotCanceled")

    # The feature step *adds* engineered columns; the raw columns stay.
    # Dropping ArrivalDate* here (the 2026-12 regression) removed the only
    # trend the holdout could extrapolate. The preprocessor must name every
    # column transform() emits: the raw numeric/categorical lists plus the
    # engineered numerics, which are all numeric by construction.
    if include_engineered:
        numeric_cols = list(dict.fromkeys([*numeric_cols, *PREDICTOR_FEATURE_COLUMNS]))
    # ``IsRepeatedGuest`` is re-emitted by the feature step as a float.
    if "IsRepeatedGuest" in categorical_cols:
        categorical_cols = [c for c in categorical_cols if c != "IsRepeatedGuest"]
        numeric_cols.append("IsRepeatedGuest")

    features_step = FeatureEngineeringTransformer(
        include_cyclical=True,
        include_logleadtime=True,
        include_causal_rates=include_causal_rates,
    )
    kind = model_family_kind(model, model_name)
    if preprocessor_kind is not None:
        kind = preprocessor_kind
    elif _is_xgb and not _is_catboost:
        # Promoted default: XGB runs Variant C (linear one-hot) by default.
        kind = "linear"
    if early_stopping and _is_tree_booster(model):
        # Already-constructed estimator: the wrapper owns the eval_set fit.
        model = TailEarlyStoppingRegressor(model)
    if log_target and kind == "linear":
        model = TransformedTargetRegressor(
            regressor=model, func=np.log1p, inverse_func=np.expm1
        )

    steps: list[tuple[str, Any]] = []
    if include_engineered:
        steps.append(("features", features_step))
    if kind == "native_cat":
        # Keep raw month/day (categorical month, numeric day) with the
        # engineered trend/log features. Cast first, then ColumnTransformer.
        cat_cols = [c for c in categorical_cols if c not in numeric_cols]
        steps.append(("native_cat", NativeCategoricalCaster(cat_cols)))
        preprocessor = build_native_preprocessor(numeric_cols, cat_cols)
        steps.append(("preprocessor", preprocessor))
        if "catboost" in (model_name or type(model).__name__).lower():
            steps.append(("to_text", NativeToCatBoostText()))
            model = _CatBoostCategoricalFit(model)
    else:
        # Drop the redundant calendar year from the linear branch when the
        # engineered trend column is present: both encode the same trend,
        # and on the first forward-chaining fold the year is constant
        # (2015), so the pair can cancel/amplify out of window. The trend
        # column is StandardScaler-scaled (see build_linear_preprocessor).
        linear_numeric = numeric_cols
        if "days_since_start" in numeric_cols and "ArrivalDateYear" in numeric_cols:
            linear_numeric = [c for c in numeric_cols if c != "ArrivalDateYear"]
        preprocessor = build_linear_preprocessor(
            linear_numeric, categorical_cols, min_frequency=50
        )
        steps.append(("preprocessor", preprocessor))

    if use_pca:
        steps.append(("pca", build_pca_transformer(n_components=n_components)))
    if use_select_k:
        steps.append(
            (
                "select_k",
                select_k_best_features(
                    X=None,
                    y=None,
                    k=k,
                    score_func="mutual_info_regression",
                ),
            )
        )
    steps.append(("regressor", model))
    return Pipeline(steps=steps)


# ---------------------------------------------------------------------------
# Metrics & CV
# ---------------------------------------------------------------------------

def regression_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Return the regression metric set in original ADR units."""
    yt = np.asarray(y_true, dtype="float64")
    yp = np.asarray(y_pred, dtype="float64")
    # Forward-chaining CV leaves the earliest block without an out-of-fold
    # prediction, so pooled vectors can contain NaN. Score the rows that have one.
    finite = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[finite], yp[finite]
    if yt.size == 0:
        return {
            "rmse": float("nan"),
            "mae": float("nan"),
            "medae": float("nan"),
            "r2": float("nan"),
            "mape": float("nan"),
            "mae_core": float("nan"),
            "rmse_core": float("nan"),
            "p95_abs_error": float("nan"),
            "max_abs_error": float("nan"),
        }
    non_zero = yt != 0
    mape = (
        float(np.mean(np.abs((yt[non_zero] - yp[non_zero]) / yt[non_zero])) * 100.0)
        if non_zero.any()
        else float("nan")
    )
    absolute = np.abs(yt - yp)
    # Service-tier rows are the documented failure mode; report them separately
    # instead of letting one global number average them away.
    core = yt <= CORE_ADR_CEILING
    return {
        "rmse": float(root_mean_squared_error(yt, yp)),
        "mae": float(mean_absolute_error(yt, yp)),
        "medae": float(np.median(absolute)),
        "r2": float(r2_score(yt, yp)),
        "mape": mape,
        "mae_core": float(np.mean(absolute[core])) if bool(core.any()) else float("nan"),
        "rmse_core": (
            float(root_mean_squared_error(yt[core], yp[core]))
            if bool(core.any())
            else float("nan")
        ),
        "p95_abs_error": float(np.percentile(absolute, 95)) if absolute.size else float("nan"),
        "max_abs_error": float(np.max(absolute)) if absolute.size else float("nan"),
    }


def compute_train_metrics(pipeline: Any, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Compute regression metrics on the full training data after fitting."""
    yt = np.asarray(y, dtype="float64")
    yp = np.asarray(pipeline.predict(X), dtype="float64")
    non_zero = yt != 0
    return {
        "rmse": float(root_mean_squared_error(yt, yp)),
        "mae": float(mean_absolute_error(yt, yp)),
        "r2": float(r2_score(yt, yp)),
        "mape": (
            float(np.mean(np.abs((yt[non_zero] - yp[non_zero]) / yt[non_zero])) * 100.0)
            if non_zero.any()
            else float("nan")
        ),
    }


def _forward_chaining_splitter(dates: pd.Series, n_splits: int) -> Any:
    """Return a forward-chaining splitter instance."""
    from hotel_booking.preprocessing.leakage import ForwardChainingSplit as _FCS
    return _FCS(dates, n_splits=n_splits)


def fit_chronologically(pipeline: Any, X: pd.DataFrame, y: pd.Series) -> Any:
    """Fit *pipeline* on rows sorted by arrival date (in place, returned).

    Sorting makes the last ~12% of the rows a chronological tail, which is what
    :class:`TailEarlyStoppingRegressor` holds out for early stopping. Order has
    no effect on any estimator's fit, so this is otherwise a no-op.
    """
    from hotel_booking.preprocessing.leakage import arrival_dates_from_features as _dates

    dates = _dates(X)
    if dates is not None:
        order = np.argsort(dates.to_numpy(), kind="mergesort")
        pipeline.fit(X.iloc[order], y.iloc[order])
    else:
        pipeline.fit(X, y)
    return pipeline


def cross_validate_pipeline(
    pipeline: Any,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    seed: int = SEED,
    groups: Any | None = None,
    fold_callback: Callable[[int, dict[str, float]], None] | None = None,
    splits: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[dict[str, float], np.ndarray]:
    """Run leakage-free CV; return aggregated metrics and OOF predictions.

    When the arrival-date columns are present the folds are **forward-chaining**
    (``ForwardChainingSplit``): each validation block is strictly later than the
    data it was fitted on, so the CV estimate matches the deployment direction
    (audit C1). Otherwise a grouped K-fold is used, which keeps duplicate
    bookings off both sides of a fold.
    """
    from hotel_booking.preprocessing.leakage import (
        ForwardChainingSplit as _FCS,
    )
    from hotel_booking.preprocessing.leakage import (
        arrival_dates_from_features as _dates,
    )

    if splits is not None:
        fold_list = list(splits)
    else:
        dates = _dates(X)
        if dates is not None:
            splitter: Any = _FCS(dates, n_splits=n_splits)
        else:
            splitter = get_cv_splitter(
                "regression", n_splits=n_splits, seed=seed, group_aware=groups is not None
            )
        fold_list = list(splitter.split(X, y, groups))

    fold_metrics: list[dict[str, float]] = []
    oof = np.full(len(X), np.nan, dtype="float64")

    for fold_index, (train_idx, val_idx) in enumerate(fold_list):
        if groups is not None:
            assert_disjoint_splits(
                np.asarray(groups)[train_idx],
                np.asarray(groups)[val_idx],
                label_a="training fold",
                label_b="validation fold",
            )
        fold_pipeline = clone(pipeline)
        # Sorted fit: the tail-early-stopping slice is chronological.
        fit_chronologically(
            fold_pipeline, X.iloc[train_idx], y.iloc[train_idx]
        )
        pred = np.asarray(fold_pipeline.predict(X.iloc[val_idx]), dtype="float64")
        oof[val_idx] = pred
        metrics = regression_metrics(y.iloc[val_idx], pred)
        fold_metrics.append(metrics)
        if fold_callback is not None:
            fold_callback(fold_index, metrics)

    summary: dict[str, float] = {}
    metric_names = list(fold_metrics[0]) if fold_metrics else []
    for metric in metric_names:
        values = np.array([m[metric] for m in fold_metrics], dtype="float64")
        summary[f"{metric}_cv_mean"] = float(np.nanmean(values))
        summary[f"{metric}_cv_std"] = float(np.nanstd(values))
    return summary, oof


def log_run(
    *,
    stage: str,
    model_name: str,
    model_family: str | None,
    params: dict[str, Any],
    cv_summary: dict[str, float],
    test_metrics: dict[str, float],
    in_sample_metrics: dict[str, float] | None = None,
    train_time_sec: float,
    inference_time_sec: float,
    artifact: Any | None,
    artifact_name: str,
    mlflow_uri: str,
    artifact_root: str,
) -> str | None:
    """Log one promoted run through the shared :class:`ExperimentTracker`."""
    # Attach the split provenance so every reported run is self-describing.
    params = {**SPLIT_PROTOCOL, **params}
    tracker = ExperimentTracker(
        task="regression",
        stage=stage,
        model_name=model_name,
        model_family=model_family or model_family_from_name(model_name),
        uri=mlflow_uri,
        artifact_root=artifact_root,
    )
    metrics = {
        **{k: v for k, v in test_metrics.items()},
        # In-sample fit is a diagnostic on the rows the model was fitted on, so
        # it is logged under an explicit prefix and can never be read as a CV or
        # holdout score (audit M8).
        **{f"in_sample_{k}": v for k, v in (in_sample_metrics or {}).items()},
        **cv_summary,
        "train_time_sec": float(train_time_sec),
        "inference_time_sec": float(inference_time_sec),
    }
    with tracker:
        tracker.log_params(clean_params(params))
        tracker.log_metrics(loggable_metrics(metrics))
        if artifact is not None:
            tracker.log_model_artifact(artifact, artifact_name)
    return tracker.run_id


# ---------------------------------------------------------------------------
# Baseline evaluation
# ---------------------------------------------------------------------------

@trace_stage
def run_baseline(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    feature_cols: list[str],
    mlflow_uri: str,
    artifact_root: str,
    models: dict[str, Callable[..., Any]] | None = None,
    n_splits: int = 5,
    seed: int = SEED,
    groups: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Train every candidate model with default parameters and log each run."""
    models = models if models is not None else available_model_factories()
    numeric_cols, categorical_cols = split_feature_types(X_train, feature_cols)
    results: dict[str, dict[str, Any]] = {}

    for model_name, factory in models.items():
        print(f"[baseline] {model_name}")
        try:
            model = factory()
            pipeline = make_pipeline(
                model, numeric_cols, categorical_cols, use_pca=False, use_select_k=False,
                model_name=model_name,
            )

            started = time.time()
            cv_summary, _ = cross_validate_pipeline(
                pipeline, X_train, y_train, n_splits, seed, groups=groups
            )
            fit_chronologically(pipeline, X_train, y_train)
            train_time = time.time() - started

            # In-sample fit quality. Diagnostics only: it is measured on the
            # rows the model was fitted on, so it is not comparable with CV or
            # the holdout and is never used for selection (audit M8).
            in_sample_metrics = compute_train_metrics(pipeline, X_train, y_train)

            started = time.time()
            predictions = pipeline.predict(X_test)
            inference_time = time.time() - started
            # Scored once, on the unmodified holdout population.
            test_metrics = regression_metrics(y_test, predictions)

            params = {"model": model_name, **model.get_params(deep=False)}
            run_id = log_run(
                stage=ExperimentStage.BASELINE.value,
                model_name=model_name,
                model_family=model_family_from_name(model_name),
                params=params,
                cv_summary=cv_summary,
                test_metrics=test_metrics,
                in_sample_metrics=in_sample_metrics,
                train_time_sec=train_time,
                inference_time_sec=inference_time,
                artifact=pipeline,
                artifact_name=f"regression_{model_name}_baseline.joblib",
                mlflow_uri=mlflow_uri,
                artifact_root=artifact_root,
            )

            results[model_name] = {
                "run_id": run_id,
                "model_family": model_family_from_name(model_name),
                "params": clean_params(params),
                "cv_metrics": cv_summary,
                "test_metrics": test_metrics,
                "in_sample_metrics": in_sample_metrics,
                "pipeline": pipeline,
            }
            print(
                f"  CV MAE {cv_summary['mae_cv_mean']:.3f} ± {cv_summary['mae_cv_std']:.3f}"
                f" | holdout MAE {test_metrics['mae']:.3f}"
                f" RMSE {test_metrics['rmse']:.3f} | R2 {test_metrics['r2']:.4f}"
            )

        except Exception as exc:
            import traceback as _tb
            _tb.print_exc()
            results[model_name] = {
                "run_id": None,
                "model_family": model_family_from_name(model_name),
                "params": {"model": model_name, "status": "FAILED"},
                "cv_metrics": {},
                "test_metrics": {},
                "in_sample_metrics": {},
                "pipeline": None,
                "status": "FAILED",
                "error": str(exc),
            }
            print(f"  FAILED: {exc}")

    return results


# ---------------------------------------------------------------------------
# Optuna optimization
# ---------------------------------------------------------------------------

@trace_stage
def run_optimization(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    feature_cols: list[str],
    mlflow_uri: str,
    artifact_root: str,
    n_trials: int = 20,
    timeout_sec: int = 900,
    model_names: list[str] | None = None,
    tuning_folds: int = 3,
    cv_folds: int = 5,
    seed: int = SEED,
    groups: Any | None = None,
    use_pca: bool = False,
    n_components: float | int = 0.95,
    use_select_k: bool = False,
    k: int = 20,
    baseline_cv_mae: dict[str, float] | None = None,
    baseline_cv_metrics: dict[str, dict[str, float]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Tune the top families with Optuna, minimizing CV MAE.

    Each study objective evaluates a full leakage-free CV pipeline, so
    preprocessing never sees the validation fold. The promoted run (parent
    MLflow run) is refit on the full training set after the study.

    Promotion guard: tuned params are compared against the model's own
    default params on the full ``cv_folds`` forward-chaining CV, under the
    identical preprocessor flags (PCA / SelectKBest). The default config
    (or the already-computed baseline 5-fold MAE when supplied) can never
    be beaten by a worse tuned config: the 3-fold tuning winner sometimes
    loses on 5 folds (optimized XGB 16.182 vs baseline 14.869), so the
    guard must score 5 folds, not the tuning folds.

    New parameters:
    - use_pca: if True, add PCA reduction inside each CV fold
    - use_select_k: if True, add SelectKBest feature selection inside each CV fold
    - baseline_cv_mae: per-model baseline 5-fold MAE; caps promotion.
    """
    factories = available_model_factories()
    # Use all TUNING_ORDER models (no arbitrary truncation)
    candidates = [name for name in (model_names or TUNING_ORDER) if name in factories]
    # Optuna studies live next to the MLflow artifacts of this run, never in
    # a CWD-relative "artifacts/" dir (which may not exist on Colab / CI).
    optuna_root = Path(artifact_root).expanduser().resolve()
    optuna_root.mkdir(parents=True, exist_ok=True)
    optuna_storage_uri = f"sqlite:///{optuna_root / 'optuna_studies.db'}"
    numeric_cols, categorical_cols = split_feature_types(X_train, feature_cols)
    results: dict[str, dict[str, Any]] = {}

    # v3 aligned tuning folds: build the exact cv_folds (5-fold)
    # forward-chaining splitter once, then score trials on its last
    # tuning_folds folds (splits[-tuning_folds:]). Training windows match
    # 5-fold CV, so tuning MAEs track CV MAEs; still strictly chronological
    # and group-disjoint (hence zero leakage).
    from hotel_booking.preprocessing.leakage import ForwardChainingSplit as _FCS
    from hotel_booking.preprocessing.leakage import (
        arrival_dates_from_features as _dates,
    )

    _dates_train = _dates(X_train)
    if _dates_train is not None:
        _all_splits = list(
            _FCS(_dates_train, n_splits=int(cv_folds)).split(X_train, y_train, groups)
        )
    else:
        _splitter = get_cv_splitter(
            "regression", n_splits=int(cv_folds), seed=seed,
            group_aware=groups is not None,
        )
        _all_splits = list(_splitter.split(X_train, y_train, groups))
    _tuning_splits = _all_splits[-int(tuning_folds):] if tuning_folds else _all_splits

    def _guard_pipeline(params: dict[str, Any], name: str) -> Pipeline:
        return make_pipeline(
            factory_for(name)(**params),
            numeric_cols,
            categorical_cols,
            use_pca=use_pca,
            n_components=n_components if use_pca else 0.95,
            use_select_k=use_select_k,
            k=k if use_select_k else 20,
            model_name=name,
        )

    def factory_for(name: str) -> Callable[..., Any]:
        return factories[name]

    for model_name in candidates:
        if model_name not in TUNING_SPACES:
            print(f"[tune] skipping {model_name}: no search space registered")
            continue

        print(f"[tune] {model_name} ({n_trials} trials, {tuning_folds}-fold CV)")
        factory = factories[model_name]
        space = TUNING_SPACES[model_name]

        def objective(trial: Any, _X: Any = None, _y: Any = None) -> float:
            import optuna as _optuna

            params = space(trial)

            # Build pipeline with optional PCA and SelectKBest
            pipeline = make_pipeline(
                factory(**params),
                numeric_cols,
                categorical_cols,
                use_pca=use_pca,
                model_name=model_name,
                n_components=n_components if use_pca else 0.95,
                use_select_k=use_select_k,
                k=k if use_select_k else 20,
            )

            # Report every tuning fold so the MedianPruner can stop a bad trial
            # after its first least-representative fold instead of paying for
            # all of them.
            fold_scores: list[float] = []

            def _on_fold(fold_index: int, metrics: dict[str, float]) -> None:
                fold_scores.append(float(metrics["mae"]))
                trial.report(float(np.mean(fold_scores)), fold_index)
                if trial.should_prune():
                    raise _optuna.TrialPruned()

            summary, _ = cross_validate_pipeline(
                pipeline,
                X_train,
                y_train,
                tuning_folds,
                seed,
                groups=groups,
                fold_callback=_on_fold,
                splits=_tuning_splits,
            )
            # Tune on MAE: RMSE is dominated by a handful of extreme ADR rows
            # and its fold-to-fold spread is one observation, not model variance
            # (audit C2). RMSE is still logged for reporting.
            trial.set_user_attr("mean_mae", summary["mae_cv_mean"])
            trial.set_user_attr("std_mae", summary["mae_cv_std"])
            trial.set_user_attr("mean_rmse", summary["rmse_cv_mean"])
            return summary["mae_cv_mean"]

        tracker = ExperimentTracker(
            task="regression",
            stage=ExperimentStage.OPTIMIZED.value,
            model_name=model_name,
            model_family=model_family_from_name(model_name),
            uri=mlflow_uri,
            artifact_root=artifact_root,
        )
        tuner = OptunaTuner(
            task="regression",
            model_family=model_family_from_name(model_name),
            model_name=model_name,
            estimator_fn=lambda trial, _f=factory, _s=space: _f(**_s(trial)),
            direction="minimize",
            n_trials=n_trials,
            timeout_sec=timeout_sec,
            seed=seed,
            tracker=tracker,
            storage_uri=optuna_storage_uri,
            primary_metric="mae",
            # Score every trial on held-out folds, never on its own training rows.
            objective_fn=objective,
        )

        with tracker:
            tuning: TuningResult = tuner.run(X_train, y_train)
            if not tuning.best_params:
                print(f"  no completed trial for {model_name}; skipping promotion")
                continue

            # Promotion guard: score tuned on the full ``cv_folds``
            # forward-chaining CV with identical preprocessor flags. The
            # default config is only re-scored when no reusable baseline
            # number exists: without PCA/SelectKBest the promoted default IS
            # the baseline run, so re-running it is redundant.
            tuned_summary, _ = cross_validate_pipeline(
                _guard_pipeline(dict(tuning.best_params), model_name),
                X_train, y_train, cv_folds, seed, groups=groups,
            )
            baseline_mae = (baseline_cv_mae or {}).get(model_name)
            reusable_default = (
                baseline_mae is not None and not use_pca and not use_select_k
            )
            if reusable_default:
                default_mae = float(baseline_mae)
                default_summary = dict(
                    (baseline_cv_metrics or {}).get(model_name) or {}
                )
                default_summary.setdefault("mae_cv_mean", default_mae)
            else:
                default_summary, _ = cross_validate_pipeline(
                    _guard_pipeline({}, model_name),
                    X_train, y_train, cv_folds, seed, groups=groups,
                )
                default_mae = float(default_summary["mae_cv_mean"])
            _, promotion = choose_promotion(
                tuned_summary["mae_cv_mean"], default_mae, baseline_mae
            )
            chosen_params: dict[str, Any] = (
                dict(tuning.best_params) if promotion == "tuned" else {}
            )
            print(
                f"  5-fold guard CV MAE tuned {tuned_summary['mae_cv_mean']:.3f} vs "
                f"default {default_mae:.3f}"
                + (f" vs baseline {baseline_mae:.3f}" if baseline_mae is not None else "")
                + f" -> promoting {promotion}"
            )

            best_model = factory(**chosen_params)
            pipeline = make_pipeline(
                best_model,
                numeric_cols,
                categorical_cols,
                use_pca=use_pca,
                model_name=model_name,
                n_components=n_components if use_pca else 0.95,
                use_select_k=use_select_k,
                k=k if use_select_k else 20,
            )

            # Reuse the guard score of the config that was actually promoted:
            # a third identical 5-fold CV bought nothing.
            cv_summary = (
                dict(tuned_summary) if promotion == "tuned" else dict(default_summary)
            )
            started = time.time()
            fit_chronologically(pipeline, X_train, y_train)
            train_time = time.time() - started

            started = time.time()
            predictions = pipeline.predict(X_test)
            inference_time = time.time() - started
            test_metrics = regression_metrics(y_test, predictions)
            in_sample_metrics = compute_train_metrics(pipeline, X_train, y_train)

            tracker.log_params(
                clean_params({"model": model_name, "promotion": promotion, **chosen_params})
            )
            tracker.log_metrics(
                loggable_metrics(
                    {
                        **test_metrics,
                        **{f"in_sample_{k}": v for k, v in in_sample_metrics.items()},
                        **cv_summary,
                        "train_time_sec": train_time,
                        "inference_time_sec": inference_time,
                        "n_trials": float(tuning.n_completed_trials),
                        "study_best_rmse": float(tuning.best_score),
                    }
                )
            )
            tracker.log_model_artifact(
                pipeline, f"regression_{model_name}_tuned.joblib"
            )

        results[model_name] = {
            "run_id": tracker.run_id,
            "model_family": model_family_from_name(model_name),
            "params": clean_params({"model": model_name, "promotion": promotion, **chosen_params}),
            "best_params": chosen_params,
            "cv_metrics": cv_summary,
            "test_metrics": test_metrics,
            "pipeline": pipeline,
            "n_trials": tuning.n_completed_trials,
            "promotion": promotion,
        }
        print(
            f"  best CV MAE {tuning.best_score:.3f} | promoted CV "
            f"{cv_summary['mae_cv_mean']:.3f} | holdout MAE {test_metrics['mae']:.3f}"
        )

    return results


# ---------------------------------------------------------------------------
# Ensembles
# ---------------------------------------------------------------------------

class WeightedAverageRegressor(RegressorMixin, BaseEstimator):
    """Non-negative weighted average of fitted regressors (sklearn-compatible)."""

    def __init__(self, estimators: list[tuple[str, Any]], weights: list[float]):
        self.estimators = estimators
        self.weights = weights

    def fit(self, X: Any, y: Any) -> WeightedAverageRegressor:
        for _, estimator in self.estimators:
            estimator.fit(X, y)
        # Fitted attribute required by sklearn's ``check_is_fitted``.
        self.estimators_ = list(self.estimators)
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict(self, X: Any) -> np.ndarray:
        predictions = np.column_stack(
            [np.asarray(estimator.predict(X), dtype="float64") for _, estimator in self.estimators_]
        )
        weights = np.asarray(self.weights, dtype="float64")
        return predictions @ weights


def _ensemble_family_bucket(name: str, info: dict[str, Any] | None = None) -> str:
    """Coarse diversity bucket for ensemble base selection (item 3c)."""
    low = name.lower()
    linear_keys = ("trend", "huber", "linearsvr", "ridge", "lasso", "elastic")
    if any(k in low for k in linear_keys):
        return "linear_trend"
    gbdt_keys = ("lightgbm", "lgbm", "xgboost", "xgb", "histgradient", "catboost", "gbdt")
    if any(k in low for k in gbdt_keys):
        return "gbdt_l1"
    if "forest" in low or "extratrees" in low or "extra" in low:
        return "forest"
    if "mlp" in low or "neural" in low:
        return "neural"
    fam = str((info or {}).get("model_family") or model_family_from_name(name)).lower()
    return fam or "other"


# (defined once near the top; kept in sync here for readers of this section)
ENSEMBLE_CV_MARGIN = 1.5


def _diverse_top_models(
    tuned_models: dict[str, dict[str, Any]],
    k: int = 4,
    *,
    margin: float = ENSEMBLE_CV_MARGIN,
) -> dict[str, dict[str, Any]]:
    """Pick ensemble bases by strength first, then family diversity. (v3)

    Admits up to ``k=4`` bases within ``margin`` (1.5) MAE of the CV leader,
    preferring distinct family buckets (GBDT / Linear / Neural / Forest).
    """
    ordered = sorted(
        tuned_models.items(),
        key=lambda item: float(item[1]["cv_metrics"]["mae_cv_mean"]),
    )
    if not ordered:
        return {}
    best_mae = float(ordered[0][1]["cv_metrics"]["mae_cv_mean"])
    eligible = [
        (name, info)
        for name, info in ordered
        if float(info["cv_metrics"]["mae_cv_mean"]) <= best_mae + margin
    ]
    picked: dict[str, dict[str, Any]] = {ordered[0][0]: ordered[0][1]}
    seen_buckets = {_ensemble_family_bucket(ordered[0][0], ordered[0][1])}
    # Best model from a different family bucket.
    for name, info in eligible:
        if len(picked) >= k:
            break
        bucket = _ensemble_family_bucket(name, info)
        if bucket not in seen_buckets:
            picked[name] = info
            seen_buckets.add(bucket)
    # Fill remaining slots by CV MAE (strong distinct models, any family).
    for name, info in eligible:
        if len(picked) >= k:
            break
        picked.setdefault(name, info)
    # Ensembles need at least two bases. When the margin admits only the
    # leader (small/synthetic data, or one dominant family), take the next
    # best model overall rather than returning a single-model ensemble.
    if len(picked) < 2 and len(ordered) >= 2:
        for name, info in ordered:
            if name not in picked:
                picked[name] = info
                break
    return picked


def _top_tuned_models(
    tuned_models: dict[str, dict[str, Any]],
    k: int = 3,
) -> dict[str, dict[str, Any]]:
    """Backward-compatible alias: diverse top-k (see :func:`_diverse_top_models`)."""
    return _diverse_top_models(tuned_models, k=k)


def _baseline_params(info: dict[str, Any]) -> dict[str, Any]:
    """Extract constructor kwargs from a baseline result's logged params.

    The baseline params dict carries non-constructor keys ("model", timing
    and split provenance); keep only keys the factory's model accepts.
    """
    factories = available_model_factories()
    model_name = str((info.get("params") or {}).get("model", ""))
    try:
        if model_name in factories:
            accepted = set(factories[model_name]().get_params(deep=False))
        else:
            accepted = set()
    except Exception:
        accepted = set()
    return {
        key: value
        for key, value in (info.get("params") or {}).items()
        if key != "model" and (not accepted or key in accepted)
    }


_NON_CONSTRUCTOR_KEYS = frozenset(
    {"model", "promotion", "status", "split_policy", "cv_policy", "grouping",
     "data_rows", "train_rows", "holdout_rows", "train_window", "holdout_window"}
)


def _constructor_params(params: dict[str, Any] | None) -> dict[str, Any]:
    return {k: v for k, v in (params or {}).items() if k not in _NON_CONSTRUCTOR_KEYS}


def _baseline_as_bases(
    baseline_result: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Shape baseline results like tuning results for the ensemble stage."""
    return {
        name: {
            **info,
            "best_params": _constructor_params(_baseline_params(info)),
            "promotion": "default_params",
        }
        for name, info in baseline_result.items()
        if info.get("status") != "FAILED"
        and (info.get("cv_metrics") or {}).get("mae_cv_mean") is not None
    }


def best_per_model_configs(
    baseline_result: dict[str, dict[str, Any]],
    optuna_results: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Best-by-CV config per model across baseline and optimized runs.

    For each model name, keep whichever run has the lower 5-fold CV MAE and
    attach its constructor params as ``best_params`` (``{}`` for a baseline
    win, the tuned params otherwise). Failed or untrained entries are
    skipped; when both runs exist the loser is replaced, never dropped.
    """
    bases: dict[str, dict[str, Any]] = {}

    def _mae(info: dict[str, Any] | None) -> float | None:
        if not info or info.get("status") == "FAILED":
            return None
        value = (info.get("cv_metrics") or {}).get("mae_cv_mean")
        return float(value) if value is not None else None

    for name in sorted(set(baseline_result) | set(optuna_results)):
        base_info = baseline_result.get(name)
        tuned_info = optuna_results.get(name)
        base_mae, tuned_mae = _mae(base_info), _mae(tuned_info)
        if base_mae is None and tuned_mae is None:
            continue
        if tuned_mae is not None and (base_mae is None or tuned_mae <= base_mae):
            bases[name] = {
                **tuned_info,
                "best_params": _constructor_params(tuned_info.get("best_params")),
            }
        else:
            bases[name] = {
                **(base_info or {}),
                "best_params": _constructor_params(_baseline_params(base_info or {})),
                "promotion": "default_params",
            }
    return bases


def _forward_chain_oof_matrix(
    bases: list[tuple[str, Any]],
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int,
    seed: int,
    groups: Any | None = None,
) -> np.ndarray:
    """Forward-chaining, group-disjoint OOF predictions, one column per base."""
    columns: list[np.ndarray] = []
    for _name, estimator in bases:
        _summary, oof = cross_validate_pipeline(
            clone(estimator), X, y, n_splits, seed, groups=groups
        )
        columns.append(np.asarray(oof, dtype="float64"))
    if not columns:
        return np.zeros((len(X), 0))
    return np.column_stack(columns)


class WeightedBlendingRegressor(BaseEstimator, RegressorMixin):
    """L1 simplex blending whose weights are fit inside every ``fit``.

    The previous implementation fit one weight vector on the full training
    set's OOF predictions and reused it for the outer CV, so the outer folds
    were scored with weights that had already seen their targets. This class
    recomputes the forward-chaining OOF and the weights from the rows it is
    handed, so under ``cross_validate_pipeline`` the weights only ever see the
    outer training part. A precomputed full-train OOF matrix is reused when its
    row count matches (the final refit), which is still leakage-free because
    each OOF prediction comes from an earlier window only.
    """

    def __init__(
        self,
        estimators: list[tuple[str, Any]] | None = None,
        n_splits: int = 5,
        seed: int = SEED,
        groups: Any = None,
        oof_matrix: Any = None,
        oof_valid_mask: Any = None,
    ) -> None:
        self.estimators = estimators
        self.n_splits = n_splits
        self.seed = seed
        self.groups = groups
        self.oof_matrix = oof_matrix
        self.oof_valid_mask = oof_valid_mask

    def fit(self, X: Any, y: Any) -> "WeightedBlendingRegressor":
        target = np.asarray(y, dtype="float64")
        n_bases = len(self.estimators or [])
        precomputed = self.oof_matrix
        matrix: np.ndarray | None = None
        if (
            precomputed is not None
            and np.asarray(precomputed).shape == (len(target), n_bases)
        ):
            matrix = np.asarray(precomputed, dtype="float64")
        elif self.estimators:
            matrix = _forward_chain_oof_matrix(
                list(self.estimators),
                X,
                y,
                int(self.n_splits),
                int(self.seed),
                groups=self.groups,
            )
        if matrix is None or matrix.size == 0:
            self.weights_ = np.full(n_bases, 1.0 / max(n_bases, 1))
        else:
            self.weights_ = _l1_simplex_weights(matrix, target)
        self.estimators_ = []
        for name, estimator in self.estimators or []:
            fitted = clone(estimator)
            fitted.fit(X, y)
            self.estimators_.append((name, fitted))
        self.n_features_in_ = X.shape[1] if hasattr(X, "shape") else n_bases
        return self

    def predict(self, X: Any) -> np.ndarray:
        base_preds = np.column_stack(
            [
                np.asarray(est.predict(X), dtype="float64")
                for _, est in self.estimators_
            ]
        )
        return base_preds @ np.asarray(self.weights_, dtype="float64")


class _ForwardChainingOOFStacking(BaseEstimator, RegressorMixin):
    """Stacking wrapper with forward-chaining, group-disjoint OOF meta-features.

    ``StackingRegressor(cv=...)`` builds meta-features with
    ``cross_val_predict``, which requires a *partition* splitter and rejects
    expanding-window splits (each row must be validated exactly once).
    Forward chaining is therefore applied one level up, where it belongs:

    1. ``fit`` runs its own forward-chaining, group-disjoint OOF loop over
       the exact rows it is handed (``_oofs`` below): every base model is
       cloned and fit on the expanding train window, then predicts the next
       block. No row ever trains its own meta-feature.
    2. The meta-learner (non-negative Ridge, alpha=10, no intercept) is fit
       on the valid OOF rows only. Rows in the first forward block have no
       OOF prediction and are excluded from meta-training, never leaked in.
    3. Base models are refit on all handed rows for inference.

    Because ``fit`` recomputes OOF on whatever rows the outer CV hands it,
    the wrapper is safe under ``cross_validate_pipeline`` refits (outer
    folds, holdout refit) — there is no stored full-train mask to mismatch.
    The standalone OOF matrix in ``run_ensembles`` is used only for the L1
    blending weights; this class always recomputes its own.
    """

    def __init__(
        self,
        estimators: list[tuple[str, Any]] | None = None,
        final_estimator: Any = None,
        *,
        n_splits: int = 5,
        seed: int = SEED,
        groups: Any = None,
        oof_matrix: Any = None,
        oof_valid_mask: Any = None,
    ) -> None:
        self.estimators = estimators
        self.final_estimator = final_estimator
        self.n_splits = n_splits
        self.seed = seed
        self.groups = groups
        # Precomputed forward-chain OOF (same rows ORDER as X handed to fit
        # on the full training frame). When given and the row count matches,
        # fit() reuses it instead of recomputing OOF per base model; the
        # outer-CV fold subsets (row count differs) always recompute.
        self.oof_matrix = oof_matrix
        self.oof_valid_mask = oof_valid_mask

    def _oofs(self, X: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
        """Forward-chaining, group-disjoint OOF predictions on *X*/*y* rows."""
        from hotel_booking.preprocessing.leakage import (
            ForwardChainingSplit as _FCS,
        )
        from hotel_booking.preprocessing.leakage import (
            arrival_dates_from_features as _dates,
        )

        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        target = np.asarray(y, dtype="float64")
        groups = None if self.groups is None else np.asarray(self.groups)
        # Groups must align with the rows handed to fit(); a length mismatch
        # (outer-CV fold subset) means the stored groups do not apply.
        if groups is not None and len(groups) != len(frame):
            groups = None
        dates = _dates(frame) if isinstance(X, pd.DataFrame) else None
        matrix = np.full((len(frame), len(self.estimators or [])), np.nan)
        if dates is not None:
            splitter: Any = _FCS(dates, n_splits=int(self.n_splits))
        else:
            splitter = get_cv_splitter(
                "regression",
                n_splits=int(self.n_splits),
                seed=int(self.seed),
                group_aware=groups is not None,
            )
        for train_idx, val_idx in splitter.split(frame, target, groups):
            if groups is not None:
                assert_disjoint_splits(
                    groups[train_idx],
                    groups[val_idx],
                    label_a="stacking train window",
                    label_b="stacking validation block",
                )
            for j, (_, est) in enumerate(self.estimators or []):
                fold_est = clone(est)
                fold_est.fit(frame.iloc[train_idx], target[train_idx])
                matrix[val_idx, j] = np.asarray(
                    fold_est.predict(frame.iloc[val_idx]), dtype="float64"
                )
        valid = np.isfinite(matrix).all(axis=1) & np.isfinite(target)
        return matrix, valid

    def fit(self, X: Any, y: Any) -> "_ForwardChainingOOFStacking":
        target = np.asarray(y, dtype="float64")
        precomputed = self.oof_matrix
        if (
            precomputed is not None
            and np.asarray(precomputed).shape == (len(target), len(self.estimators or []))
        ):
            matrix = np.asarray(precomputed, dtype="float64")
            if self.oof_valid_mask is not None and len(self.oof_valid_mask) == len(target):
                valid = np.asarray(self.oof_valid_mask, dtype=bool)
            else:
                valid = np.isfinite(matrix).all(axis=1) & np.isfinite(target)
        else:
            matrix, valid = self._oofs(X, y)
        self.oof_valid_rows_ = int(valid.sum())
        self.final_estimator_ = clone(self.final_estimator)
        self.final_estimator_.fit(matrix[valid], target[valid])
        self.estimators_ = []
        for name, est in self.estimators or []:
            fitted = clone(est)
            fitted.fit(X, y)
            self.estimators_.append((name, fitted))
        self.n_features_in_ = (
            X.shape[1] if hasattr(X, "shape") else len(self.estimators_ or [])
        )
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted = getattr(self, "estimators_", None)
        if check_is_fitted is None:
            raise RuntimeError("_ForwardChainingOOFStacking is not fitted")
        base_preds = np.column_stack(
            [np.asarray(est.predict(X), dtype="float64") for _, est in self.estimators_]
        )
        return np.asarray(self.final_estimator_.predict(base_preds), dtype="float64")



def _l1_simplex_weights(
    oof_matrix: np.ndarray,
    target: np.ndarray,
    *,
    shrinkage: float = 0.25,
    min_weight: float = 0.10,
) -> np.ndarray:
    """Fit non-negative blending weights that sum to 1 by minimizing MAE.

    L1 simplex fit on valid OOF rows, then regularized toward uniform:
    ``w = (1 - shrinkage) * w_lp + shrinkage * uniform``, followed by a
    minimum-weight floor (``w_i >= min_weight``, renormalized to sum 1).
    The shrinkage and floor stop early forward-chaining folds (few OOF
    rows) collapsing to extreme single-model weights, which is why
    unregularized blending (15.686 CV) lost to equal-weight voting
    (15.160 CV) in run-v2-prod. Floor is capped at ``0.5 / k`` so the
    constraints stay feasible for any k. Fit strictly inside each fold.
    """
    from scipy import sparse
    from scipy.optimize import linprog

    matrix = np.asarray(oof_matrix, dtype="float64")
    y = np.asarray(target, dtype="float64")
    n_models = matrix.shape[1]
    valid = np.isfinite(matrix).all(axis=1) & np.isfinite(y)
    if int(valid.sum()) < 2 or n_models == 0:
        return np.full(n_models, 1.0 / max(n_models, 1))
    P = matrix[valid]
    t = y[valid]
    n = len(t)
    # variables: w (n_models, >=0), u (n,), v (n,) with u - v = Pw - t, min sum(u+v)
    # equality rows: one simplex row (sum w == 1), then n rows for Pw - u + v == t.
    c = np.concatenate([np.zeros(n_models), np.ones(2 * n)])
    A_eq = sparse.vstack(
        [
            sparse.hstack(
                [
                    sparse.csr_matrix(np.ones((1, n_models))),
                    sparse.csr_matrix((1, 2 * n)),
                ],
                format="csc",
            ),
            sparse.hstack(
                [
                    sparse.csc_matrix(P),
                    -sparse.eye(n, format="csc"),
                    sparse.eye(n, format="csc"),
                ],
                format="csc",
            ),
        ],
        format="csc",
    )
    b_eq = np.concatenate([[1.0], np.asarray(t, dtype="float64").ravel()])
    bounds = [(0.0, 1.0)] * n_models + [(0.0, None)] * (2 * n)
    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if res.success and res.x is not None:
        w = np.clip(np.asarray(res.x[:n_models], dtype="float64"), 0.0, None)
        if w.sum() > 0:
            w = w / w.sum()
            uniform = np.full(n_models, 1.0 / n_models)
            shrink = float(np.clip(shrinkage, 0.0, 1.0))
            w = (1.0 - shrink) * w + shrink * uniform
            floor = min(float(min_weight), 0.5 / n_models)
            if floor > 0:
                w = np.maximum(w, floor)
                w = w / w.sum()
                # One renormalization can dip a weight below the floor when
                # the sum overshoots; iterate the projection twice.
                w = np.maximum(w, floor)
                w = w / w.sum()
            return w
    return np.full(n_models, 1.0 / n_models)


def _numeric_categorical_cols(X_train, feature_cols):
    return split_feature_types(X_train, feature_cols)


def _summarise_folds(folds: list[dict[str, float]]) -> dict[str, float]:
    summary: dict[str, float] = {}
    if not folds:
        return {"mae_cv_mean": float("nan"), "mae_cv_std": float("nan")}
    for metric in folds[0]:
        values = np.array([fold[metric] for fold in folds], dtype="float64")
        summary[f"{metric}_cv_mean"] = float(np.nanmean(values))
        summary[f"{metric}_cv_std"] = float(np.nanstd(values))
    return summary


def _meta_forward_chain_evaluation(
    bases: list[tuple[str, Any]],
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int,
    seed: int,
    groups: Any | None,
    oof_matrix: np.ndarray,
    valid: np.ndarray,
    final_estimator: Any,
) -> tuple[dict[str, dict[str, float]], dict[str, np.ndarray]]:
    """Score stacking and blending on in-fold meta-features, cheaply.

    The old path cloned the stacking wrapper inside ``cross_validate_pipeline``,
    and each clone recomputed its own OOF matrix: 5 outer folds x 5 inner
    windows x k bases refits. This loop fits every base ONCE per outer fold:

    * base predictions for the validation block come from bases fit on the
      outer-train prefix;
    * the meta-learner and the blending weights are fit on the outer-train
      OOF rows only (the OOF prediction of a prefix row was itself produced
      from an earlier window inside that prefix, so no target leaks);
    * validation-block targets are used only to score, never to fit.

    Returns ``(summaries, oof_predictions)`` keyed by ensemble name.
    """
    from hotel_booking.preprocessing.leakage import (
        ForwardChainingSplit as _FCS,
    )
    from hotel_booking.preprocessing.leakage import (
        arrival_dates_from_features as _dates,
    )

    target = np.asarray(y, dtype="float64")
    n_rows = len(X)
    stack_oof = np.full(n_rows, np.nan, dtype="float64")
    blend_oof = np.full(n_rows, np.nan, dtype="float64")
    stack_folds: list[dict[str, float]] = []
    blend_folds: list[dict[str, float]] = []
    if not bases or oof_matrix.size == 0:
        empty = {"mae_cv_mean": float("nan"), "mae_cv_std": float("nan")}
        return (
            {"StackingRegressor": empty, "WeightedBlending": dict(empty)},
            {"StackingRegressor": stack_oof, "WeightedBlending": blend_oof},
        )

    dates = _dates(X)
    if dates is not None:
        splitter: Any = _FCS(dates, n_splits=int(n_splits))
    else:
        splitter = get_cv_splitter(
            "regression",
            n_splits=int(n_splits),
            seed=int(seed),
            group_aware=groups is not None,
        )

    for train_idx, val_idx in splitter.split(X, y, groups):
        if groups is not None:
            assert_disjoint_splits(
                np.asarray(groups)[train_idx],
                np.asarray(groups)[val_idx],
                label_a="meta train window",
                label_b="meta validation block",
            )
        # One base fit per fold, reused by both meta-learners.
        base_val = np.column_stack(
            [
                np.asarray(
                    fit_chronologically(
                        clone(estimator),
                        X.iloc[train_idx],
                        y.iloc[train_idx],
                    ).predict(X.iloc[val_idx]),
                    dtype="float64",
                )
                for _name, estimator in bases
            ]
        )
        train_mask = np.zeros(n_rows, dtype=bool)
        train_mask[np.asarray(train_idx)] = True
        meta_rows = np.asarray(valid, dtype=bool) & train_mask
        if int(meta_rows.sum()) < 2:
            continue
        meta = clone(final_estimator)
        meta.fit(oof_matrix[meta_rows], target[meta_rows])
        stack_pred = np.asarray(meta.predict(base_val), dtype="float64")
        stack_oof[val_idx] = stack_pred
        stack_folds.append(regression_metrics(y.iloc[val_idx], stack_pred))
        weights = _l1_simplex_weights(oof_matrix[meta_rows], target[meta_rows])
        blend_pred = base_val @ weights
        blend_oof[val_idx] = blend_pred
        blend_folds.append(regression_metrics(y.iloc[val_idx], blend_pred))

    return (
        {
            "StackingRegressor": _summarise_folds(stack_folds),
            "WeightedBlending": _summarise_folds(blend_folds),
        },
        {"StackingRegressor": stack_oof, "WeightedBlending": blend_oof},
    )


@trace_stage
def run_ensembles(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    feature_cols: list[str],
    mlflow_uri: str,
    artifact_root: str,
    tuned_models: dict[str, dict[str, Any]],
    n_splits: int = 5,
    seed: int = SEED,
    groups: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate voting, forward-chaining OOF stacking and L1 blending.

    Base models are chosen for family diversity (item 3c): best overall,
    TrendResidualRegressor when tuned, then the best model per remaining
    family bucket (linear/trend, L1 GBDT, forest, neural).

    Stacking meta-features are forward-chaining, group-disjoint OOF
    predictions (item 3a); the meta-learner is HuberRegressor (item 3b).
    Weighted blending fits simplex weights by MAE on valid OOF rows.
    """
    numeric_cols, categorical_cols = split_feature_types(X_train, feature_cols)
    factories = available_model_factories()
    results: dict[str, dict[str, Any]] = {}

    top = _diverse_top_models(tuned_models, k=4)
    if len(top) < 2:
        print("[ensemble] fewer than two tuned models available; skipping ensembles")
        return results

    def fresh_bases() -> list[tuple[str, Any]]:
        """Return new, unfitted *pipelined* instances of the tuned bases.

        Each base carries its own family-specific preprocessor (linear
        one-hot+scaling, or native-categorical), so the stacking/blending
        meta-features are built from raw frames exactly as the single
        models are scored. The outer ``_evaluate`` pipeline then applies
        the shared preprocessor to the stacker output path only.
        """
        return [
            (
                name,
                make_pipeline(
                    model, numeric_cols, categorical_cols, model_name=name
                ),
            )
            for name, model in (
                (n, factories[n](**info["best_params"])) for n, info in top.items()
            )
        ]

    base_estimators = fresh_bases()
    base_labels = [
        (n, _ensemble_family_bucket(n, top[n])) for n, _ in base_estimators
    ]
    print(f"[ensemble] bases (diverse): {base_labels}")

    target = np.asarray(y_train, dtype="float64")
    # One forward-chaining OOF run per base (k CV runs, reused by stacking
    # and blending instead of recomputing 5 x 5 x k refits).
    oof_matrix = _forward_chain_oof_matrix(
        base_estimators, X_train, y_train, n_splits, seed, groups=groups
    )
    if oof_matrix.size:
        valid = np.isfinite(oof_matrix).all(axis=1) & np.isfinite(target)
    else:
        valid = np.zeros(len(X_train), dtype=bool)
    print(
        f"[ensemble] forward-chain OOF: valid rows {int(valid.sum())}/{len(target)} "
        f"(first block excluded, no leakage)"
    )

    def _evaluate(
        name: str,
        model: Any,
        params: dict[str, Any],
        family: str,
        cv_summary: dict[str, float] | None = None,
    ) -> None:
        # Ensemble members are already full pipelines (each base carries its
        # own family preprocessor). Wrapping them again in make_pipeline
        # would feed a preprocessed array into FeatureEngineeringTransformer,
        # which needs the raw frame. Evaluate the member directly on raw X.
        pipeline: Any = model
        started = time.time()
        if cv_summary is None:
            cv_summary, _ = cross_validate_pipeline(
                pipeline, X_train, y_train, n_splits, seed, groups=groups
            )
        fit_chronologically(pipeline, X_train, y_train)
        train_time = time.time() - started

        started = time.time()
        predictions = pipeline.predict(X_test)
        inference_time = time.time() - started
        test_metrics = regression_metrics(y_test, predictions)
        in_sample_metrics = compute_train_metrics(pipeline, X_train, y_train)

        run_id = log_run(
            stage=ExperimentStage.ENSEMBLE.value,
            model_name=name,
            model_family=family,
            params=params,
            cv_summary=cv_summary,
            test_metrics=test_metrics,
            in_sample_metrics=in_sample_metrics,
            train_time_sec=train_time,
            inference_time_sec=inference_time,
            artifact=pipeline,
            artifact_name=f"regression_{name}_ensemble.joblib",
            mlflow_uri=mlflow_uri,
            artifact_root=artifact_root,
        )
        results[name] = {
            "run_id": run_id,
            "model_family": family,
            "params": clean_params(params),
            "cv_metrics": cv_summary,
            "test_metrics": test_metrics,
            "pipeline": pipeline,
        }
        print(
            f"  CV MAE {cv_summary['mae_cv_mean']:.3f} | "
            f"holdout MAE {test_metrics['mae']:.3f}"
        )

    print("[ensemble] VotingRegressor")
    _evaluate(
        "VotingRegressor",
        VotingRegressor(estimators=fresh_bases(), n_jobs=1),
        {"estimators": [name for name, _ in base_estimators], "weights": None},
        model_family_from_name("VotingRegressor"),
    )

    # Stacking and blending: score on strictly in-fold meta-features. One
    # base fit per outer fold, and weights/meta-learner fitted only on the
    # outer-train OOF rows.
    meta_summaries, _meta_oofs = _meta_forward_chain_evaluation(
        base_estimators,
        X_train,
        y_train,
        n_splits,
        seed,
        groups,
        oof_matrix,
        valid,
        _make_stacking_meta_learner(),
    )

    print("[ensemble] StackingRegressor (forward-chain OOF, non-negative Ridge meta-learner)")
    stacking = _ForwardChainingOOFStacking(
        estimators=fresh_bases(),
        final_estimator=_make_stacking_meta_learner(),
        n_splits=n_splits,
        seed=seed,
        groups=groups,
        # Reuse the single forward-chain OOF computed above for the final
        # full-train fit; the outer evaluation above never calls this fit.
        oof_matrix=oof_matrix if oof_matrix.size else None,
        oof_valid_mask=valid if oof_matrix.size else None,
    )
    _evaluate(
        "StackingRegressor",
        stacking,
        {
            "estimators": [name for name, _ in base_estimators],
            "final_estimator": "Ridge(positive=True,alpha=10,fit_intercept=False)",
            "cv": "forward_chaining_group_disjoint_oof",
            "meta_rows": int(valid.sum()),
        },
        model_family_from_name("StackingRegressor"),
        cv_summary=meta_summaries["StackingRegressor"],
    )

    print("[ensemble] WeightedBlending (L1 simplex fit inside each fold)")
    # Full-train weights are for reporting only; the CV score above refit the
    # weights per fold, so those folds never saw their own targets.
    weights = _l1_simplex_weights(oof_matrix, target)
    blender = WeightedBlendingRegressor(
        estimators=fresh_bases(),
        n_splits=n_splits,
        seed=seed,
        groups=groups,
        oof_matrix=oof_matrix if oof_matrix.size else None,
        oof_valid_mask=valid if oof_matrix.size else None,
    )
    _evaluate(
        "WeightedBlending",
        blender,
        {
            "estimators": list(top.keys()),
            "weights": [round(float(w), 6) for w in weights],
            "optimization": "l1_simplex_in_fold_oof",
            "meta_rows": int(valid.sum()),
        },
        model_family_from_name("WeightedBlending"),
        cv_summary=meta_summaries["WeightedBlending"],
    )

    return results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _best_fitted_pipeline(*result_sets: dict[str, dict[str, Any]]) -> tuple[str | None, Any | None]:
    """Return (name, fitted pipeline) of the lowest-CV-MAE entry across result sets."""
    best_name: str | None = None
    best_mae = float("inf")
    best_pipeline: Any | None = None
    for results in result_sets:
        for name, info in (results or {}).items():
            if info.get("status") == "FAILED" or info.get("pipeline") is None:
                continue
            mae = (info.get("cv_metrics") or {}).get("mae_cv_mean")
            if mae is not None and mae < best_mae:
                best_name, best_mae, best_pipeline = name, float(mae), info["pipeline"]
    return best_name, best_pipeline


def write_holdout_diagnostics(
    model_name: str,
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    report_dir: str | Path,
) -> Path:
    """Write holdout residual slices for the best fitted model.

    Slices follow the leakage audit failure modes: ADR band, reserved room
    type, market segment and arrival month. The holdout is only measured, never
    used to select the model printed here (selection is by CV MAE).
    """
    predictions = np.asarray(pipeline.predict(X_test), dtype="float64")
    errors = np.asarray(y_test, dtype="float64") - predictions
    frame = pd.DataFrame(
        {
            "y_true": np.asarray(y_test, dtype="float64"),
            "y_pred": predictions,
            "abs_error": np.abs(errors),
            "signed_error": errors,
        }
    )
    for column in ("ReservedRoomType", "MarketSegment"):
        if column in X_test.columns:
            frame[column] = X_test[column].astype(str).to_numpy()
    if "ArrivalDateMonth" in X_test.columns:
        frame["ArrivalDateMonth"] = X_test["ArrivalDateMonth"].astype(str).to_numpy()
    bands = pd.cut(
        frame["y_true"],
        bins=[-np.inf, 75, 125, 200, 500, np.inf],
        labels=["<=75", "75-125", "125-200", "200-500", ">500"],
    )
    frame["adr_band"] = bands.astype(str)
    slices: list[pd.DataFrame] = []
    for key in ("adr_band", "ReservedRoomType", "MarketSegment", "ArrivalDateMonth"):
        if key not in frame.columns:
            continue
        grouped = (
            frame.groupby(key, dropna=False)
            .agg(
                n=("abs_error", "size"),
                mae=("abs_error", "mean"),
                bias=("signed_error", "mean"),
            )
            .reset_index()
            .rename(columns={key: "slice"})
        )
        grouped.insert(1, "dimension", key)
        slices.append(grouped)
    table = pd.concat(slices, ignore_index=True) if slices else pd.DataFrame()
    overall = regression_metrics(y_test, predictions)
    target = Path(report_dir) / "regression_holdout_diagnostics.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(target, index=False)
    md_target = Path(report_dir) / "regression_holdout_diagnostics.md"
    lines = [
        "# Regression holdout diagnostics",
        "",
        f"Best model by CV MAE: `{model_name}` (selection never uses the holdout).",
        f"Holdout MAE {overall['mae']:.3f} | RMSE {overall['rmse']:.3f} | "
        f"R2 {overall['r2']:.4f} | MedAE {overall['medae']:.3f} | n={len(frame)}",
        "",
        "| dimension | slice | n | MAE | bias (true - pred) |",
        "|---|---|---:|---:|---:|",
    ]
    for _, row in table.iterrows():
        lines.append(
            f"| {row['dimension']} | {row['slice']} | {int(row['n'])} | "
            f"{row['mae']:.3f} | {row['bias']:.3f} |"
        )
    md_target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[report] holdout diagnostics -> {target} and {md_target}")
    return target



@trace_stage
def adr_zero_ablation(
    data_path: str | Path,
    n_splits: int = 5,
    seed: int = SEED,
    test_size: float = 0.2,
) -> dict[str, dict[str, float]]:
    """Compare the two clean ADR iterations side by side.

    Iteration A excludes ``ADR == 0`` rows; iteration B keeps them. Both arms
    get their own group-aware holdout split (duplicate groups never straddle
    train/test), their own fold-fitted preprocessing, and the same two baseline
    families, so the comparison isolates the effect of the zero rows.

    Returns ``{arm: {model: {metric: value}}}`` with CV mean/std and holdout
    metrics for RMSE, MAE and R².
    """
    X_all, y_all, feature_cols = load_and_prepare_data(data_path, drop_zero_adr=False)
    groups_all = duplicate_groups(X_all)
    families = {
        "Ridge": lambda: Ridge(random_state=seed),
        "HistGradientBoostingRegressor": lambda: HistGradientBoostingRegressor(
            random_state=seed
        ),
    }

    out: dict[str, dict[str, float]] = {
        "metadata": {
            "n_rows_all": float(len(y_all)),
            "n_zero_adr": float(int((y_all == 0).sum())),
            # Both arms now use the same chronological split as the main run, so
            # the ablation is comparable with it (audit C1).
            "split_policy": "chronological_holdout",
        }
    }
    for arm, mask in (("A_zero_excluded", y_all > 0), ("B_zero_included", y_all >= 0)):
        X = X_all.loc[mask].reset_index(drop=True)
        y = y_all.loc[mask].reset_index(drop=True)
        groups = groups_all[mask.to_numpy()]
        numeric_cols, categorical_cols = split_feature_types(X, feature_cols)
        from hotel_booking.preprocessing.leakage import (
            arrival_dates_from_features as _dates,
        )

        train_idx, test_idx = group_holdout_indices(
            groups, test_size=test_size, seed=seed, y=y, dates=_dates(X)
        )
        assert_disjoint_splits(groups[train_idx], groups[test_idx])
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        train_groups = groups[train_idx]

        out[arm] = {"n_train": float(len(X_train)), "n_test": float(len(X_test))}
        for name, factory in families.items():
            pipeline = make_pipeline(factory(), numeric_cols, categorical_cols)
            cv_summary, _ = cross_validate_pipeline(
                pipeline, X_train, y_train, n_splits, seed, groups=train_groups
            )
            pipeline.fit(X_train, y_train)
            test_metrics = regression_metrics(y_test, pipeline.predict(X_test))
            out[arm].update(
                {
                    f"{name}_rmse_cv_mean": cv_summary["rmse_cv_mean"],
                    f"{name}_rmse_cv_std": cv_summary["rmse_cv_std"],
                    f"{name}_rmse_holdout": test_metrics["rmse"],
                    f"{name}_mae_cv_mean": cv_summary["mae_cv_mean"],
                    f"{name}_mae_holdout": test_metrics["mae"],
                    f"{name}_r2_cv_mean": cv_summary["r2_cv_mean"],
                    f"{name}_r2_holdout": test_metrics["r2"],
                }
            )
    return out


def adr_zero_sensitivity(
    data_path: str | Path,
    n_splits: int = 3,
    seed: int = SEED,
) -> dict[str, float]:
    """Backwards-compatible flat view of :func:`adr_zero_ablation`."""
    ablation = adr_zero_ablation(data_path, n_splits=n_splits, seed=seed)
    flat: dict[str, float] = dict(ablation.get("metadata", {}))
    for arm in ("A_zero_excluded", "B_zero_included"):
        for key, value in ablation.get(arm, {}).items():
            flat[f"{key}_{arm}"] = value
    return flat


# ---------------------------------------------------------------------------
# Target transform / outlier guard
# ---------------------------------------------------------------------------

def winsorize_target(y: pd.Series, percentile: float = 99.9) -> pd.Series:
    """Winsorize the target at the given percentile using train-only data.

    This is a utility; the actual winsorization inside each CV fold should
    use the fold‑specific percentile to avoid leakage.
    """
    y_arr = np.asarray(y, dtype="float64")
    cap = np.nanpercentile(y_arr, percentile)
    capped = np.clip(y_arr, None, cap)
    return pd.Series(capped, index=y.index, name=y.name)


def _constructor_params_for(name: str, params: dict[str, Any] | None) -> dict[str, Any]:
    """Keep only keys the model factory accepts (drops protocol params)."""
    factories = available_model_factories()
    if name not in factories:
        return {}
    try:
        accepted = set(factories[name]().get_params(deep=False))
    except Exception:
        return {}
    return {
        key: value
        for key, value in (params or {}).items()
        if key in accepted and key not in _NON_CONSTRUCTOR_KEYS
    }


def _load_artifact_pipeline(artifact_root: str | Path, model_name: str, stage: str) -> Any | None:
    """Best-effort load of a previously promoted pipeline from the store.

    Reads are read-only; a missing or unreadable artifact simply means the
    stage refits its bases from the loaded hyperparameters.
    """
    try:
        import joblib

        suffix = {"baseline": "baseline", "optimized": "tuned", "ensemble": "ensemble"}.get(
            stage, stage
        )
        candidate = Path(artifact_root) / f"regression_{model_name}_{suffix}.joblib"
        if candidate.is_file():
            return joblib.load(candidate)
    except Exception:
        return None
    return None


def load_best_configs_from_store(
    mlflow_uri: str,
    artifact_root: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load the best-by-CV-MAE config per model from an existing MLflow store.

    Used by ``--stage ensemble`` and by Colab ``--resume``: the tuning stage is
    not re-run, but its promoted hyperparameters (and, when the artifact is
    readable, its fitted pipeline) are recovered so downstream stages continue
    cleanly. Selection is still CV MAE, never the holdout.
    """
    import json as _json

    os.environ["MLFLOW_TRACKING_URI"] = str(mlflow_uri)
    try:
        frame = ExperimentTracker.fetch_runs_df("regression")
    except Exception:
        return {}
    if frame is None or frame.empty:
        return {}
    ensemble_names = {"VotingRegressor", "StackingRegressor", "WeightedBlending"}
    best: dict[str, dict[str, Any]] = {}
    for row in frame.itertuples(index=False):
        row_map = row._asdict()
        if str(row_map.get("is_trial", "false")).lower() != "false":
            continue
        stage = str(row_map.get("stage", ""))
        name = str(row_map.get("model_name", ""))
        if stage not in {"baseline", "optimized"} or not name or name in ensemble_names:
            continue
        try:
            metrics = _json.loads(row_map.get("metrics") or "{}")
        except Exception:
            metrics = {}
        mae = metrics.get("mae_cv_mean")
        if mae is None:
            continue
        if name in best and float(mae) >= float(best[name]["cv_metrics"]["mae_cv_mean"]):
            continue
        try:
            raw_params = _json.loads(row_map.get("params") or "{}")
        except Exception:
            raw_params = {}
        best[name] = {
            "run_id": row_map.get("run_id"),
            "stage": stage,
            "params": raw_params,
            "cv_metrics": metrics,
        }

    factories = available_model_factories()
    restored: dict[str, dict[str, Any]] = {}
    for name, info in best.items():
        if name not in factories:
            continue
        constructor = _constructor_params_for(name, info["params"])
        pipeline = None
        if artifact_root is not None:
            pipeline = _load_artifact_pipeline(artifact_root, name, str(info["stage"]))
        restored[name] = {
            "run_id": info["run_id"],
            "model_family": model_family_from_name(name),
            "params": {"model": name},
            "best_params": constructor,
            "cv_metrics": info["cv_metrics"],
            "promotion": f"loaded_from_store:{info['stage']}",
            "pipeline": pipeline,
            "loaded_from_store": True,
        }
    if restored:
        print(
            f"[store] loaded {len(restored)} promoted config(s) from the existing "
            f"MLflow store: {sorted(restored)}"
        )
    return restored


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_regression_pipeline(
    data_path: str | Path = str(default_data_path()),
    mlflow_uri: str = DEFAULT_TRACKING_URI,
    artifact_root: str = str(DEFAULT_ARTIFACT_DIR),
    output_dir: str = str(default_output_dir()),
    report_dir: str = str(default_report_dir()),
    n_trials: int = 20,
    timeout_sec: int = 900,
    seed: int = SEED,
    n_splits: int = 5,
    tuning_folds: int = 3,
    baseline_models: dict[str, Callable[..., Any]] | None = None,
    tuning_model_names: list[str] | None = None,
    run_ensemble: bool = True,
    run_sensitivity: bool = True,
    use_pca: bool = False,
    n_components: float | int = 0.95,
    use_select_k: bool = False,
    k: int = 20,
    drop_zero_adr: bool = True,
    duplicate_handling: str = "group_folds",
    stage: str = "all",
    quick: bool = False,
    tune_top_k: int | None = 6,
) -> dict[str, Any]:
    """Run the complete regression pipeline and write the tracked reports.

    Parameters
    ----------
    use_pca : bool
        If True, apply PCA dimensionality reduction inside each CV fold (retain
        *n_components* fraction of variance or number of components).
    n_components : float or int
        Passed to ``build_pca_transformer`` when *use_pca* is True. If float,
        fraction of variance (e.g. 0.95). If int, absolute number of components.
    use_select_k : bool
        If True, apply SelectKBest feature selection inside each CV fold.
    k : int
        Number of top features to select when *use_select_k* is True.
    """
    # Step 0 — Lock every random source so runs are reproducible.
    set_global_seed(seed)
    print("=" * 70)
    print("REGRESSION PIPELINE — ADR")
    print("=" * 70)

    # Step 1 — Load H2, validate the schema, drop the target/leakage columns and
    # (iteration A) the zero-ADR rows. ``drop_zero_adr=False`` runs iteration B;
    # the ablation below always evaluates both arms side by side.
    X, y, feature_cols = load_and_prepare_data(data_path, drop_zero_adr=drop_zero_adr)
    print(f"[data] rows={len(X)} features={len(feature_cols)} "
          f"ADR mean={y.mean():.2f} median={y.median():.2f} max={y.max():.2f}")

    # Step 2 — Hold out the evaluation split once; tuning never sees it again.
    X_train, X_test, y_train, y_test = split_data(X, y, seed=seed)
    groups = train_groups(X, X_train)
    record_split_protocol(X_train, X_test)
    print(f"[data] train={len(X_train)} test={len(X_test)}")
    print(
        f"[split] chronological holdout "
        f"{SPLIT_PROTOCOL.get('train_window')} -> {SPLIT_PROTOCOL.get('holdout_window')}; "
        "forward-chaining CV"
    )

    # Step 3 — Baseline evaluation with the feature step
    baseline_result: dict[str, dict[str, Any]] = {}
    optuna_results: dict[str, dict[str, Any]] = {}
    ensemble_results: dict[str, dict[str, Any]] = {}
    if stage not in {"all", "baseline", "optimize", "ensemble"}:
        raise ValueError(f"stage must be baseline|optimize|ensemble|all, got {stage!r}")
    # The leaderboard reads runs from MLFLOW_TRACKING_URI (see
    # ExperimentTracker.fetch_runs_df), not from the runner argument, so a
    # --stage-only run would silently rank the wrong store. Point it at the
    # store this invocation writes to.
    os.environ["MLFLOW_TRACKING_URI"] = str(mlflow_uri)
    do_baseline = stage in {"all", "baseline"}
    # "ensemble" is not "optimize": it loads the best configs from the store
    # (or falls back to baseline factories) instead of forcing a fresh study.
    do_optimize = stage in {"all", "optimize"}
    do_ensemble = stage in {"all", "ensemble"} and run_ensemble
    if quick:
        # Smoke profile: at most three trials per family (still forward-
        # chaining and group-disjoint).
        n_trials = max(1, min(int(n_trials), 3))
    if do_baseline:
        baseline_result = run_baseline(
            X_train, X_test, y_train, y_test, feature_cols, mlflow_uri, artifact_root,
            models=baseline_models, n_splits=n_splits, seed=seed, groups=groups,
        )

    # Step 4 — Optuna optimization. Default candidates come from the baseline
    # leaderboard (top diverse families; slow forests / TrendResidual pruned).
    baseline_cv_mae = {
        name: float(info["cv_metrics"]["mae_cv_mean"])
        for name, info in baseline_result.items()
        if info.get("status") != "FAILED"
        and (info.get("cv_metrics") or {}).get("mae_cv_mean") is not None
    }
    baseline_cv_metrics = {
        name: dict(info.get("cv_metrics") or {})
        for name, info in baseline_result.items()
        if info.get("status") != "FAILED"
    }
    effective_tuning_names: list[str] | None = tuning_model_names
    if effective_tuning_names is None and do_optimize:
        effective_tuning_names = select_tuning_candidates(baseline_result, tune_top_k=tune_top_k)
        print(f"[tune] candidates (top-k={tune_top_k}): {effective_tuning_names}")
    optuna_results = run_optimization(
        X_train, X_test, y_train, y_test, feature_cols, mlflow_uri, artifact_root,
        n_trials=n_trials, timeout_sec=timeout_sec,
        model_names=effective_tuning_names, tuning_folds=tuning_folds,
        cv_folds=n_splits, seed=seed, groups=groups,
        use_pca=use_pca, n_components=n_components, use_select_k=use_select_k, k=k,
        baseline_cv_mae=baseline_cv_mae or None,
        baseline_cv_metrics=baseline_cv_metrics or None,
    ) if do_optimize else {}

    # Step 5 — Ensembles. Bases are the best-by-CV config per model across
    # baseline and optimized runs, so a baseline winner (e.g. XGB 14.869)
    # is never replaced by its worse tuned config or dropped.
    ensemble_bases = best_per_model_configs(baseline_result, optuna_results)
    if do_ensemble and not ensemble_bases and baseline_result:
        passed = {n: i for n, i in baseline_result.items() if i.get("status") != "FAILED"}
        ensemble_bases = _baseline_as_bases(passed)
    if do_ensemble and not ensemble_bases:
        # --stage ensemble (or a resumed Colab run): recover the promoted
        # configs from the store instead of forcing a fresh tuning study.
        ensemble_bases = load_best_configs_from_store(mlflow_uri, artifact_root)
    if do_ensemble and ensemble_bases:
        ensemble_results = run_ensembles(
            X_train, X_test, y_train, y_test, feature_cols, mlflow_uri, artifact_root,
            ensemble_bases, n_splits=n_splits, seed=seed, groups=groups
        )

    # Step 6 — Sensitivity analysis
    if run_sensitivity:
        adr_zero_sensitivity(data_path, n_splits=3, seed=seed)

    # Step 7 — Rank every promoted run in this tracking store and write the
    # tracked reports, then the holdout residual slices for the best model.
    promoted, csv_path, md_path = generate_leaderboard(
        task="regression",
        primary_metric=PRIMARY_METRIC,
        higher_is_better=False,
        raw_output_dir=output_dir,
        report_dir=report_dir,
    )
    summary_path = write_summary_csv("regression", promoted, report_dir)
    best_name, best_pipeline = _best_fitted_pipeline(
        ensemble_results, optuna_results, baseline_result
    )
    if best_pipeline is not None:
        write_holdout_diagnostics(best_name, best_pipeline, X_test, y_test, report_dir)
    print(f"[report] {csv_path}")
    print(f"[report] {md_path}")
    print(f"[report] {summary_path}")
    print("REGRESSION PIPELINE COMPLETE")
    return {
        "baseline": baseline_result,
        "optimized": optuna_results,
        "optimization": optuna_results,
        "ensemble": ensemble_results,
        "paths": {
            "all_runs_csv": str(csv_path),
            "leaderboard_md": str(md_path),
            "summary_csv": str(summary_path),
        },
    }
