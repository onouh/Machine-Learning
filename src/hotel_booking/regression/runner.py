"""Regression task runner for predicting hotel booking ADR (Average Daily Rate).

Model selection (ML operation choice: regression)
-------------------------------------------------
This pipeline selects the best model for predicting ADR (continuous regression).
- Model families: Ridge, Lasso, ElasticNet, LinearSVR, RandomForest, ExtraTrees,
  HistGradientBoosting, MLP, XGBoost (optional), LightGBM (optional).
- Selection metric: MAE (minimize) via Optuna hyperparameter search.
- Optuna tuning searches diverse model families; the best configuration is promoted
  based on CV MAE, with a guard comparing tuned vs. default params.
- Ensembles: VotingRegressor, StackingRegressor (HuberRegressor meta-learner), and
  NNLS-weighted blending over the top-3 tuned models.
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
3. **Ensemble** — ``VotingRegressor``, ``StackingRegressor`` (HuberRegressor
   meta-learner) and NNLS-weighted blending whose weights are fit strictly on
   out-of-fold CV predictions.
4. **PCA Optimized** — Optuna tuning with PCA dimensionality reduction inside CV.
5. **Feature Selected** — Optuna tuning with SelectKBest feature selection inside CV.

Every run is logged through the shared :class:`ExperimentTracker`. Preprocessing
(imputation, scaling, one-hot encoding) lives inside the scikit-learn
``Pipeline`` so it is refit inside every CV fold.
"""

from __future__ import annotations

import os
import time
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.base import BaseEstimator, RegressorMixin, check_is_fitted, clone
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
    CATEGORICAL_INTERACTION_COLUMNS,
    PREDICTOR_FEATURE_COLUMNS,
    TARGET_ENCODED_COLUMNS,
    FeatureEngineeringTransformer,
    FoldSafeTargetEncoder,
    NativeCategoricalCaster,
    NativeToCatBoostText,
    arrival_dates_from_features,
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
    target_encoded_feature_names,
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
        "HuberRegressor": lambda **kw: HuberRegressor(**{"alpha": 10.0, "max_iter": 1000, **kw}),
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
        "MLPRegressor": _factory(
            MLPRegressor,
            hidden_layer_sizes=(64, 32),
            max_iter=200,
            early_stopping=True,
            n_iter_no_change=5,
            random_state=SEED,
        ),
        "TrendResidualRegressor": lambda **kw: TrendResidualRegressor(
            **{"alpha": 1.0, "n_estimators": 200, "random_state": SEED, **kw}
        ),
    }
    def _detrended_factory(
        stage2_builder: Callable[..., Any], stage2_name: str
    ) -> Callable[..., Any]:
        def _build(**kw: Any) -> DetrendedGBDTRegressor:
            defaults: dict[str, Any] = {
                "stage1_estimator": HuberRegressor(alpha=10.0, max_iter=1000),
                "stage2_estimator": stage2_builder(),
                "stage2_name": stage2_name,
                "include_interactions": True,
                "use_target_encoding_stage1": True,
                "te_smoothing": 100.0,
                "y_clip_quantile": 0.995,
            }
            defaults.update(kw)
            return DetrendedGBDTRegressor(**defaults)

        return _build

    if _import_optional("xgboost") is not None:
        import xgboost as xgb

        def _xgb_model(**overrides: Any) -> Any:
            params: dict[str, Any] = {
                "n_estimators": 200,
                "random_state": SEED,
                "n_jobs": -1,
                "tree_method": "hist",
                "objective": "reg:absoluteerror",
                "enable_categorical": True,
            }
            if cuda_available():
                # Colab GPU runtime: hist + cuda; CPU fallback is the default path.
                params["device"] = "cuda"
            params.update(overrides)
            return xgb.XGBRegressor(**params)

        def _log_xgb_factory(**kw: Any) -> LogTargetRegressor:
            defaults: dict[str, Any] = {"y_clip_quantile": 0.995, "calib_mode": "duan"}
            defaults.update(kw)
            return LogTargetRegressor(
                estimator=_xgb_model(
                    n_estimators=600,
                    learning_rate=0.04,
                    max_depth=6,
                    min_child_weight=20,
                    colsample_bytree=0.80,
                    subsample=0.85,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    objective="reg:squarederror",
                ),
                **defaults,
            )

        factories["XGBRegressor"] = lambda **kw: _xgb_model(**kw)
        factories["LogXGBRegressor"] = _log_xgb_factory
        factories["LogXGBTE100Regressor"] = _log_xgb_factory
        factories["DetrendedXGBRegressor"] = _detrended_factory(
            lambda: _xgb_model(
                n_estimators=500,
                learning_rate=0.04,
                max_depth=6,
                min_child_weight=20,
                colsample_bytree=0.75,
                subsample=0.85,
                reg_alpha=1.0,
                reg_lambda=5.0,
                objective="reg:absoluteerror",
            ),
            "XGBRegressor",
        )
        factories["DetrendedXGBPHubRegressor"] = _detrended_factory(
            lambda: _xgb_model(
                n_estimators=500,
                learning_rate=0.04,
                max_depth=6,
                min_child_weight=20,
                colsample_bytree=0.75,
                subsample=0.85,
                reg_alpha=1.0,
                reg_lambda=5.0,
                objective="reg:pseudohubererror",
                huber_slope=5.0,
            ),
            "XGBRegressor",
        )
    if _import_optional("lightgbm") is not None:
        import lightgbm as lgb

        def _lgbm_model(**overrides: Any) -> Any:
            params: dict[str, Any] = {
                "n_estimators": 200,
                "random_state": SEED,
                "n_jobs": -1,
                "verbose": -1,
                "objective": "regression_l1",
            }
            params.update(overrides)
            return lgb.LGBMRegressor(**params)

        def _log_lgbm_factory(**kw: Any) -> LogTargetRegressor:
            defaults: dict[str, Any] = {"y_clip_quantile": 0.995, "calib_mode": "duan"}
            defaults.update(kw)
            return LogTargetRegressor(
                estimator=_lgbm_model(
                    objective="regression",
                    n_estimators=500,
                    learning_rate=0.04,
                    num_leaves=63,
                    min_child_samples=50,
                    colsample_bytree=0.75,
                    subsample=0.85,
                    subsample_freq=1,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                ),
                **defaults,
            )

        factories["LGBMRegressor"] = lambda **kw: _lgbm_model(**kw)
        factories["LogLGBMRegressor"] = _log_lgbm_factory
        factories["DetrendedLGBMRegressor"] = _detrended_factory(
            lambda: _lgbm_model(
                objective="regression_l1",
                n_estimators=500,
                learning_rate=0.04,
                num_leaves=31,
                min_child_samples=40,
                colsample_bytree=0.75,
                subsample=0.85,
                subsample_freq=1,
                reg_alpha=1.0,
                reg_lambda=5.0,
            ),
            "LGBMRegressor",
        )
    # Optional boosted-tree family: registered only when catboost is installed.
    if _import_optional("catboost") is not None:
        from catboost import CatBoostRegressor

        factories["CatBoostRegressor"] = _factory(
            CatBoostRegressor, random_seed=SEED, loss_function="MAE", verbose=0
        )
    else:
        # Faithful to audit: cleanly omit the optional family instead of
        # registering a factory that returns None (that None silently vanished
        # from the passed/failed accounting: "8 passed, 0 failed out of 9").
        pass

    return factories


class TrendResidualRegressor(RegressorMixin, BaseEstimator):
    """Linear trend + sinusoidal harmonics, then an L1 GBDT on the residuals.

    Tree boosters cannot extrapolate a trend past the last training date, so
    the Summer-2017 holdout is scored by a model that has never seen a trend
    slope. This regressor splits the job: a ridge on ``days_since_start`` plus
    annual/semi-annual harmonics (fit by least squares) carries the extrapolation,
    and a ``HistGradientBoostingRegressor(loss="absolute_error")`` fits what is
    left. Both halves are fit only on the data handed to ``fit``.

    Input is the *preprocessed* matrix (the pipeline's preprocessor runs first),
    so ``days_since_start`` arrives RobustScaler-scaled; the trend terms are
    built from the scaled column, which is monotone in the true day count.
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
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.random_state = random_state

    @staticmethod
    def _design(X: Any) -> np.ndarray:
        values = np.asarray(X, dtype="float64")
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        t = values[:, 0] if values.shape[1] else np.zeros(len(values))
        cols = [np.ones(len(values)), t]
        for k in (1, 2):
            cols += [np.sin(2 * np.pi * k * t), np.cos(2 * np.pi * k * t)]
        return np.column_stack(cols)

    def fit(self, X: Any, y: Any) -> "TrendResidualRegressor":
        y_values = np.asarray(y, dtype="float64")
        design = self._design(X)
        self.trend_ = Ridge(alpha=float(self.alpha), fit_intercept=False)
        self.trend_.fit(design, y_values)
        residual = y_values - self.trend_.predict(design)
        self.residual_ = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=int(self.n_estimators),
            learning_rate=float(self.learning_rate),
            max_leaf_nodes=int(self.max_leaf_nodes),
            random_state=int(self.random_state),
        )
        self.residual_.fit(np.asarray(X, dtype="float64"), residual)
        self.n_features_in_ = np.asarray(X).shape[1] if np.asarray(X).ndim > 1 else 1
        return self

    def predict(self, X: Any) -> np.ndarray:
        values = np.asarray(X, dtype="float64")
        return self.trend_.predict(self._design(values)) + self.residual_.predict(values)


class WinsorizedTargetRegressor(RegressorMixin, BaseEstimator):
    """Clip extreme training-fold target values inside ``fit`` before fitting.

    Thresholds are learned exclusively on the active training fold ``y`` so
    validation and holdout target distributions are never inspected or modified.
    """

    def __init__(
        self,
        estimator: Any = None,
        lower_quantile: float = 0.0,
        upper_quantile: float = 0.995,
    ) -> None:
        self.estimator = estimator
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X: Any, y: Any) -> "WinsorizedTargetRegressor":
        if self.estimator is None:
            raise ValueError("WinsorizedTargetRegressor requires an estimator instance.")
        yt = np.asarray(y, dtype="float64")
        finite = np.isfinite(yt)
        self.lower_bound_ = (
            float(np.quantile(yt[finite], self.lower_quantile))
            if (0.0 < float(self.lower_quantile) < 1.0 and finite.any())
            else -np.inf
        )
        self.upper_bound_ = (
            float(np.quantile(yt[finite], self.upper_quantile))
            if (0.0 < float(self.upper_quantile) < 1.0 and finite.any())
            else np.inf
        )
        y_clipped = np.clip(yt, self.lower_bound_, self.upper_bound_)
        self.estimator_ = clone(self.estimator).fit(X, y_clipped)
        if hasattr(X, "shape") and len(X.shape) > 1:
            self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        return np.asarray(self.estimator_.predict(X), dtype="float64")


class ChronologicalEarlyStoppingXGB(RegressorMixin, BaseEstimator):
    """Raw-frame XGBoost wrapper with chronological group-disjoint early stopping.

    Splits only the active training fold into an earlier chronological prefix
    and a recent group-disjoint validation tail to choose ``best_iteration_``,
    optionally refitting on 100% of the active training fold afterwards.
    """

    def __init__(
        self,
        numeric_cols: list[str] | tuple[str, ...] | None = None,
        categorical_cols: list[str] | tuple[str, ...] | None = None,
        xgb_params: dict[str, Any] | None = None,
        val_fraction: float = 0.15,
        early_stopping_rounds: int = 50,
        include_interactions: bool = True,
        use_target_encoding: bool = False,
        te_smoothing: float = 50.0,
        log_target: bool = False,
        y_clip_quantile: float | None = None,
        refit_full: bool = True,
        random_state: int = SEED,
    ) -> None:
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.xgb_params = xgb_params
        self.val_fraction = val_fraction
        self.early_stopping_rounds = early_stopping_rounds
        self.include_interactions = include_interactions
        self.use_target_encoding = use_target_encoding
        self.te_smoothing = te_smoothing
        self.log_target = log_target
        self.y_clip_quantile = y_clip_quantile
        self.refit_full = refit_full
        self.random_state = random_state

    def _resolved_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "n_estimators": 1500,
            "learning_rate": 0.04,
            "max_depth": 5,
            "min_child_weight": 30,
            "subsample": 0.8,
            "colsample_bytree": 0.6,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "tree_method": "hist",
            "objective": "reg:absoluteerror",
            "enable_categorical": True,
            "n_jobs": -1,
            "random_state": self.random_state,
        }
        if cuda_available():
            params["device"] = "cuda"
        if self.xgb_params:
            params.update(self.xgb_params)
        return params

    def _build_prep_pipeline(
        self, num_cols: list[str], cat_cols: list[str]
    ) -> Pipeline:
        steps, _, _ = _build_feature_and_prep_steps(
            num_cols,
            cat_cols,
            native_cat=True,
            include_interactions=self.include_interactions,
            use_target_encoding=self.use_target_encoding,
            te_smoothing=self.te_smoothing,
        )
        return Pipeline(steps=steps)

    def _transform_target(self, yt: np.ndarray, upper_bound: float) -> np.ndarray:
        clipped = np.clip(yt, None, upper_bound) if np.isfinite(upper_bound) else yt
        if self.log_target:
            return np.log1p(np.clip(clipped, 0.0, None))
        return clipped

    def _chronological_inner_split(
        self, frame: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        n_rows = len(frame)
        if n_rows < 20:
            return np.arange(n_rows), np.empty(0, dtype=int)
        dates = arrival_dates_from_features(frame)
        if dates is not None and dates.notna().any():
            order = np.argsort(dates.to_numpy(dtype="datetime64[ns]"), kind="mergesort")
        else:
            order = np.arange(n_rows)
        split_at = max(1, min(n_rows - 1, int(round(n_rows * (1.0 - self.val_fraction)))))
        tr_pos = order[:split_at]
        va_pos = order[split_at:]
        if dates is not None and dates.notna().any():
            cut_date = dates.iloc[order[split_at]]
            prefix = np.where((dates < cut_date).to_numpy())[0]
            tail = np.where((dates >= cut_date).to_numpy())[0]
            if len(prefix) >= 20 and len(tail) >= 10:
                tr_pos, va_pos = prefix, tail
        groups = near_duplicate_groups(frame)
        tr_groups = set(np.unique(groups[tr_pos]))
        va_clean = np.array([p for p in va_pos if groups[p] not in tr_groups], dtype=int)
        return tr_pos, va_clean

    def fit(self, X: Any, y: Any) -> "ChronologicalEarlyStoppingXGB":
        import xgboost as xgb

        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        yt = np.asarray(y, dtype="float64")
        if self.numeric_cols is None or self.categorical_cols is None:
            num_cols, cat_cols = split_feature_types(frame, list(frame.columns))
        else:
            num_cols = list(self.numeric_cols)
            cat_cols = list(self.categorical_cols)
        self.numeric_cols_ = num_cols
        self.categorical_cols_ = cat_cols
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]

        base_params = self._resolved_params()
        tr_pos, va_pos = self._chronological_inner_split(frame)
        clip_q = self.y_clip_quantile
        has_clip = clip_q is not None and 0.0 < float(clip_q) < 1.0

        if len(va_pos) >= 10:
            y_tr_raw = yt[tr_pos]
            finite_tr = np.isfinite(y_tr_raw)
            tr_upper = (
                float(np.quantile(y_tr_raw[finite_tr], float(clip_q)))
                if (has_clip and finite_tr.any())
                else np.inf
            )
            y_tr = self._transform_target(y_tr_raw, tr_upper)
            y_va = (
                np.log1p(np.clip(yt[va_pos], 0.0, None))
                if self.log_target
                else yt[va_pos]
            )
            es_prep = self._build_prep_pipeline(num_cols, cat_cols)
            X_tr_proc = es_prep.fit_transform(frame.iloc[tr_pos], y_tr)
            X_va_proc = es_prep.transform(frame.iloc[va_pos])
            es_model = xgb.XGBRegressor(
                **base_params,
                early_stopping_rounds=int(self.early_stopping_rounds),
                eval_metric="mae",
            )
            es_model.fit(
                X_tr_proc,
                y_tr,
                eval_set=[(X_va_proc, y_va)],
                verbose=False,
            )
            best_iter = getattr(es_model, "best_iteration", None)
            self.best_iteration_ = (
                int(best_iter)
                if best_iter is not None
                else int(base_params.get("n_estimators", 200)) - 1
            )
        else:
            es_prep = None
            es_model = None
            self.best_iteration_ = int(base_params.get("n_estimators", 200)) - 1

        if self.refit_full or es_model is None or es_prep is None:
            finite_full = np.isfinite(yt)
            self.clip_upper_ = (
                float(np.quantile(yt[finite_full], float(clip_q)))
                if (has_clip and finite_full.any())
                else np.inf
            )
            y_full = self._transform_target(yt, self.clip_upper_)
            full_n = (
                max(25, int(round((self.best_iteration_ + 1) * 1.1)))
                if es_model is not None
                else int(base_params.get("n_estimators", 200))
            )
            self.preprocessor_ = self._build_prep_pipeline(num_cols, cat_cols)
            X_full_proc = self.preprocessor_.fit_transform(frame, y_full)
            full_params = dict(base_params)
            full_params["n_estimators"] = full_n
            self.model_ = xgb.XGBRegressor(**full_params).fit(X_full_proc, y_full)
        else:
            self.clip_upper_ = np.inf
            self.preprocessor_ = es_prep
            self.model_ = es_model
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["preprocessor_", "model_", "best_iteration_"])
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        Xp = self.preprocessor_.transform(frame)
        pred = np.asarray(self.model_.predict(Xp), dtype="float64")
        if self.log_target:
            pred = np.clip(np.expm1(np.clip(pred, -20.0, 20.0)), 0.0, None)
        return pred


class DetrendedGBDTRegressor(RegressorMixin, BaseEstimator):
    """Two-stage raw-frame estimator: Stage-1 linear trend + Stage-2 L1 GBDT.

    Stage 1 learns linear secular drift (``days_since_start``), cyclical
    seasonality, and main category shifts inside a scaled linear pipeline
    (optionally winsorized). Stage 2 fits a native-categorical L1 GBDT on
    the active training-fold residuals ``y - stage1.predict(X)``.
    """

    def __init__(
        self,
        numeric_cols: list[str] | tuple[str, ...] | None = None,
        categorical_cols: list[str] | tuple[str, ...] | None = None,
        stage1_estimator: Any = None,
        stage2_estimator: Any = None,
        stage2_name: str = "XGBRegressor",
        include_interactions: bool = True,
        use_target_encoding_stage1: bool = False,
        use_target_encoding_stage2: bool = False,
        te_smoothing: float = 50.0,
        y_clip_quantile: float | None = 0.995,
    ) -> None:
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.stage1_estimator = stage1_estimator
        self.stage2_estimator = stage2_estimator
        self.stage2_name = stage2_name
        self.include_interactions = include_interactions
        self.use_target_encoding_stage1 = use_target_encoding_stage1
        self.use_target_encoding_stage2 = use_target_encoding_stage2
        self.te_smoothing = te_smoothing
        self.y_clip_quantile = y_clip_quantile

    def fit(self, X: Any, y: Any) -> "DetrendedGBDTRegressor":
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        yt = np.asarray(y, dtype="float64")
        if self.numeric_cols is None or self.categorical_cols is None:
            num_cols, cat_cols = split_feature_types(frame, list(frame.columns))
        else:
            num_cols = list(self.numeric_cols)
            cat_cols = list(self.categorical_cols)
        self.numeric_cols_ = num_cols
        self.categorical_cols_ = cat_cols
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]

        s1_base = (
            clone(self.stage1_estimator)
            if self.stage1_estimator is not None
            else HuberRegressor(alpha=10.0, max_iter=1000)
        )
        s1_name = type(s1_base).__name__
        if self.y_clip_quantile is not None and 0.0 < float(self.y_clip_quantile) < 1.0:
            s1_model: Any = WinsorizedTargetRegressor(
                s1_base, upper_quantile=float(self.y_clip_quantile)
            )
        else:
            s1_model = s1_base
        self.stage1_ = make_pipeline(
            s1_model,
            num_cols,
            cat_cols,
            model_name=s1_name,
            include_interactions=self.include_interactions,
            use_target_encoding=self.use_target_encoding_stage1,
            te_smoothing=self.te_smoothing,
        )
        self.stage1_.fit(frame, yt)

        residuals = yt - np.asarray(self.stage1_.predict(frame), dtype="float64")
        if self.stage2_estimator is not None:
            s2_base = clone(self.stage2_estimator)
        else:
            factories = available_model_factories()
            if self.stage2_name in factories:
                s2_base = factories[self.stage2_name]()
            else:
                s2_base = HistGradientBoostingRegressor(
                    loss="absolute_error",
                    random_state=SEED,
                    categorical_features="from_dtype",
                )
        self.stage2_ = make_pipeline(
            s2_base,
            num_cols,
            cat_cols,
            model_name=self.stage2_name,
            include_interactions=self.include_interactions,
            use_target_encoding=self.use_target_encoding_stage2,
            te_smoothing=self.te_smoothing,
        )
        self.stage2_.fit(frame, residuals)
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["stage1_", "stage2_"])
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        p1 = np.asarray(self.stage1_.predict(frame), dtype="float64")
        p2 = np.asarray(self.stage2_.predict(frame), dtype="float64")
        return p1 + p2


def _fit_log_calibration(
    yt: np.ndarray,
    y_log: np.ndarray,
    pred_log: np.ndarray,
    calib_mode: str,
) -> float:
    """Fit an optional scalar calibration factor strictly on training-fold values."""
    if calib_mode == "median":
        return 1.0
    if calib_mode == "duan":
        resid = y_log - pred_log
        finite = np.isfinite(resid)
        if not finite.any():
            return 1.0
        return float(np.clip(np.mean(np.exp(np.clip(resid[finite], -5.0, 5.0))), 0.5, 5.0))
    if calib_mode == "l1_calib":
        pred_raw = np.expm1(np.clip(pred_log, -20.0, 20.0))
        pos = np.isfinite(yt) & np.isfinite(pred_raw) & (yt > 0.0) & (pred_raw > 1.0)
        if not pos.any():
            return 1.0
        return float(np.clip(np.median(yt[pos] / pred_raw[pos]), 0.85, 1.15))
    raise ValueError(f"Unsupported calib_mode={calib_mode!r}")


def _invert_log_prediction(
    pred_log: np.ndarray,
    calib_mode: str,
    scale: float,
) -> np.ndarray:
    """Invert ``log1p`` predictions back to original ADR units."""
    clipped = np.clip(pred_log, -20.0, 20.0)
    if calib_mode == "duan":
        return np.clip(np.exp(clipped) * float(scale) - 1.0, 0.0, None)
    raw = np.expm1(clipped)
    if calib_mode == "l1_calib":
        return np.clip(float(scale) * raw, 0.0, None)
    if calib_mode == "median":
        return np.clip(raw, 0.0, None)
    raise ValueError(f"Unsupported calib_mode={calib_mode!r}")


class LogTargetRegressor(RegressorMixin, BaseEstimator):
    """Fit any regressor on ``log1p(y)`` with fold-local clipping & calibration."""

    def __init__(
        self,
        estimator: Any = None,
        y_clip_quantile: float | None = 0.995,
        calib_mode: str = "median",
    ) -> None:
        self.estimator = estimator
        self.y_clip_quantile = y_clip_quantile
        self.calib_mode = calib_mode

    def fit(self, X: Any, y: Any) -> "LogTargetRegressor":
        if self.estimator is None:
            raise ValueError("LogTargetRegressor requires an estimator instance.")
        yt = np.asarray(y, dtype="float64")
        finite = np.isfinite(yt)
        q = self.y_clip_quantile
        self.upper_bound_ = (
            float(np.quantile(yt[finite], float(q)))
            if (q is not None and 0.0 < float(q) < 1.0 and finite.any())
            else np.inf
        )
        y_clip = np.clip(yt, None, self.upper_bound_) if np.isfinite(self.upper_bound_) else yt
        y_log = np.log1p(np.clip(y_clip, 0.0, None))
        self.estimator_ = clone(self.estimator).fit(X, y_log)
        pred_log = np.asarray(self.estimator_.predict(X), dtype="float64")
        self.scale_ = _fit_log_calibration(y_clip, y_log, pred_log, self.calib_mode)
        if hasattr(X, "shape") and len(X.shape) > 1:
            self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["estimator_", "scale_"])
        pred_log = np.asarray(self.estimator_.predict(X), dtype="float64")
        return _invert_log_prediction(pred_log, self.calib_mode, self.scale_)


class LogDetrendedGBDTRegressor(RegressorMixin, BaseEstimator):
    """Two-stage raw-frame log-detrended model: Huber on log1p(y) + L2 GBDT residuals."""

    def __init__(
        self,
        numeric_cols: list[str] | tuple[str, ...] | None = None,
        categorical_cols: list[str] | tuple[str, ...] | None = None,
        stage1_estimator: Any = None,
        stage2_estimator: Any = None,
        stage2_name: str = "XGBRegressor",
        include_interactions: bool = True,
        use_target_encoding_stage1: bool = True,
        use_target_encoding_stage2: bool = False,
        te_smoothing: float = 100.0,
        y_clip_quantile: float | None = 0.995,
        calib_mode: str = "median",
    ) -> None:
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.stage1_estimator = stage1_estimator
        self.stage2_estimator = stage2_estimator
        self.stage2_name = stage2_name
        self.include_interactions = include_interactions
        self.use_target_encoding_stage1 = use_target_encoding_stage1
        self.use_target_encoding_stage2 = use_target_encoding_stage2
        self.te_smoothing = te_smoothing
        self.y_clip_quantile = y_clip_quantile
        self.calib_mode = calib_mode

    def fit(self, X: Any, y: Any) -> "LogDetrendedGBDTRegressor":
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        yt = np.asarray(y, dtype="float64")
        if self.numeric_cols is None or self.categorical_cols is None:
            num_cols, cat_cols = split_feature_types(frame, list(frame.columns))
        else:
            num_cols = list(self.numeric_cols)
            cat_cols = list(self.categorical_cols)
        self.numeric_cols_ = num_cols
        self.categorical_cols_ = cat_cols
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]

        finite = np.isfinite(yt)
        q = self.y_clip_quantile
        self.upper_bound_ = (
            float(np.quantile(yt[finite], float(q)))
            if (q is not None and 0.0 < float(q) < 1.0 and finite.any())
            else np.inf
        )
        y_clip = np.clip(yt, None, self.upper_bound_) if np.isfinite(self.upper_bound_) else yt
        y_log = np.log1p(np.clip(y_clip, 0.0, None))

        s1_base = (
            clone(self.stage1_estimator)
            if self.stage1_estimator is not None
            else HuberRegressor(alpha=10.0, max_iter=1000)
        )
        self.stage1_ = make_pipeline(
            s1_base,
            num_cols,
            cat_cols,
            model_name=type(s1_base).__name__,
            include_interactions=self.include_interactions,
            use_target_encoding=self.use_target_encoding_stage1,
            te_smoothing=self.te_smoothing,
        )
        self.stage1_.fit(frame, y_log)

        p1_log = np.asarray(self.stage1_.predict(frame), dtype="float64")
        log_resid = y_log - p1_log

        if self.stage2_estimator is not None:
            s2_base = clone(self.stage2_estimator)
        else:
            factories = available_model_factories()
            if self.stage2_name in factories:
                kw: dict[str, Any] = {}
                if self.stage2_name == "XGBRegressor":
                    kw["objective"] = "reg:squarederror"
                elif self.stage2_name == "LGBMRegressor":
                    kw["objective"] = "regression"
                elif self.stage2_name == "CatBoostRegressor":
                    kw["loss_function"] = "RMSE"
                s2_base = factories[self.stage2_name](**kw)
            else:
                s2_base = HistGradientBoostingRegressor(
                    loss="squared_error",
                    random_state=SEED,
                    categorical_features="from_dtype",
                )
        self.stage2_ = make_pipeline(
            s2_base,
            num_cols,
            cat_cols,
            model_name=self.stage2_name,
            include_interactions=self.include_interactions,
            use_target_encoding=self.use_target_encoding_stage2,
            te_smoothing=self.te_smoothing,
        )
        self.stage2_.fit(frame, log_resid)

        pred_log = p1_log + np.asarray(self.stage2_.predict(frame), dtype="float64")
        self.scale_ = _fit_log_calibration(y_clip, y_log, pred_log, self.calib_mode)
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["stage1_", "stage2_", "scale_"])
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        pred_log = (
            np.asarray(self.stage1_.predict(frame), dtype="float64")
            + np.asarray(self.stage2_.predict(frame), dtype="float64")
        )
        return _invert_log_prediction(pred_log, self.calib_mode, self.scale_)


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
        "max_iter": t.suggest_int("max_iter", 100, 400, step=50),
        "learning_rate": t.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 15, 63),
        "min_samples_leaf": t.suggest_int("min_samples_leaf", 10, 50),
        "l2_regularization": t.suggest_float("l2_regularization", 1e-8, 1.0, log=True),
    },
    "XGBRegressor": lambda t: {
        "n_estimators": t.suggest_int("n_estimators", 100, 400, step=50),
        "max_depth": t.suggest_int("max_depth", 3, 10),
        "learning_rate": t.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "subsample": t.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": t.suggest_int("min_child_weight", 1, 20),
        # L1 loss matches the MAE selection metric.
        "objective": "reg:absoluteerror",
    },
    "LGBMRegressor": lambda t: {
        "n_estimators": t.suggest_int("n_estimators", 100, 400, step=50),
        "num_leaves": t.suggest_int("num_leaves", 15, 127),
        "learning_rate": t.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "subsample": t.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_lambda": t.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        # L1 loss matches the MAE selection metric.
        "objective": "regression_l1",
    },
    "TrendResidualRegressor": lambda t: {
        "alpha": t.suggest_float("alpha", 1e-2, 100.0, log=True),
        "n_estimators": t.suggest_int("n_estimators", 100, 400, step=50),
        "learning_rate": t.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 15, 63),
    },
    # PCA component search (float = fraction of variance)
    "CatBoostRegressor": lambda t: {
        "depth": t.suggest_int("depth", 4, 10),
        "learning_rate": t.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "iterations": t.suggest_int("iterations", 100, 500, step=50),
    },
    "PCA": lambda t: {"n_components": t.suggest_float("n_components", 0.50, 0.99, step=0.05)},
    # SelectKBest k selection
    "SelectKBest": lambda t: {"k": t.suggest_int("k", 5, min(50, 200))},  # capped at reasonable max
}

# Families selected for Optuna tuning by default. TrendResidualRegressor
# (slowest tuner, 18.895 CV), slow CPU CatBoostRegressor, and slow forests are
# excluded by default: they keep their baseline scores, while Optuna time goes
# to the fast diverse families. ``tune_top_k`` selection below can re-include a
# forest only when its baseline CV MAE is within 1.5 of the best baseline.
TUNING_ORDER = (
    "Ridge",
    "LinearSVR",
    "HuberRegressor",
    "HistGradientBoostingRegressor",
    "XGBRegressor",
    "LGBMRegressor",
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
    if not baseline_result:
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
    if tune_top_k is not None and tune_top_k > 0:
        names = names[: int(tune_top_k)]
    # Guarantee the fast diverse families are offered tuning when scored.
    required_families = (
        "XGBRegressor",
        "LGBMRegressor",
        "HuberRegressor",
        "LinearSVR",
    )
    scored_names = {n for n, _ in scored}
    for required in required_families:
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
    """Return duplicate group ids for *X_train* without touching holdout rows.

    Uses ``near_duplicate_groups`` (the same stay key as ``split_data``) on
    ``X_train`` directly, so fold splitting never inspects the holdout frame.
    """
    del X  # Kept in signature for caller/test compatibility.
    return near_duplicate_groups(X_train)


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


def _unwrap_estimator(model: Any) -> Any:
    """Return the innermost wrapped regressor for preprocessing routing."""
    cur = model
    for _ in range(4):
        inner = getattr(cur, "estimator", getattr(cur, "regressor", None))
        if inner is None:
            break
        cur = inner
    return cur


def model_family_kind(model: Any, model_name: str = "") -> str:
    """Classify a regressor for preprocessing: ``native_cat`` or ``linear``.

    Native-categorical GBDTs keep categoricals as ``category`` dtype (no
    one-hot, no scaling). Everything else (linear, SVR, MLP, forests) gets
    the scaled one-hot design. Forest models work with either; they stay on
    the one-hot path to keep their tuned spaces valid.
    """
    inner = _unwrap_estimator(model)
    name = (model_name or type(inner).__name__).lower()
    cls = type(inner).__name__.lower()
    if any(k in name or k in cls for k in ("lgbm", "lightgbm", "histgradient", "catboost")):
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


def _build_feature_and_prep_steps(
    numeric_cols: list[str],
    categorical_cols: list[str],
    *,
    native_cat: bool,
    catboost_text: bool = False,
    include_interactions: bool = True,
    use_target_encoding: bool = False,
    target_encoded_cols: tuple[str, ...] = TARGET_ENCODED_COLUMNS,
    te_smoothing: float = 50.0,
) -> tuple[list[tuple[str, Any]], list[str], list[str]]:
    """Construct fold-local feature engineering, target encoding, and preprocessing steps."""
    numeric_cols = list(numeric_cols)
    categorical_cols = list(categorical_cols)

    # PreviousBookingsNotCanceled is a count: always numeric, never one-hot.
    if "PreviousBookingsNotCanceled" in categorical_cols:
        categorical_cols.remove("PreviousBookingsNotCanceled")
        numeric_cols.append("PreviousBookingsNotCanceled")
    if (
        "PreviousBookingsNotCanceled" not in numeric_cols
        and "PreviousBookingsNotCanceled" in categorical_cols
    ):
        numeric_cols.append("PreviousBookingsNotCanceled")

    numeric_cols = list(dict.fromkeys([*numeric_cols, *PREDICTOR_FEATURE_COLUMNS]))
    if include_interactions:
        categorical_cols = list(
            dict.fromkeys([*categorical_cols, *CATEGORICAL_INTERACTION_COLUMNS])
        )
    if "IsRepeatedGuest" in categorical_cols:
        categorical_cols = [c for c in categorical_cols if c != "IsRepeatedGuest"]
        numeric_cols.append("IsRepeatedGuest")

    features_step = FeatureEngineeringTransformer(
        include_cyclical=True,
        include_logleadtime=True,
        include_interactions=include_interactions,
    )
    steps: list[tuple[str, Any]] = [("features", features_step)]
    if use_target_encoding:
        available_sources = set(numeric_cols) | set(categorical_cols)
        active_te_cols = tuple(c for c in target_encoded_cols if c in available_sources)
        if active_te_cols:
            steps.append(
                (
                    "target_enc",
                    FoldSafeTargetEncoder(
                        cols=active_te_cols,
                        smoothing=float(te_smoothing),
                        enabled=True,
                    ),
                )
            )
            numeric_cols = list(
                dict.fromkeys([*numeric_cols, *target_encoded_feature_names(active_te_cols)])
            )

    if native_cat:
        cat_cols = [c for c in categorical_cols if c not in numeric_cols]
        steps.append(("native_cat", NativeCategoricalCaster(cat_cols)))
        steps.append(("preprocessor", build_native_preprocessor(numeric_cols, cat_cols)))
        if catboost_text:
            steps.append(("to_text", NativeToCatBoostText()))
        categorical_cols = cat_cols
    else:
        linear_numeric = numeric_cols
        if "days_since_start" in numeric_cols and "ArrivalDateYear" in numeric_cols:
            linear_numeric = [c for c in numeric_cols if c != "ArrivalDateYear"]
        steps.append(
            (
                "preprocessor",
                build_linear_preprocessor(linear_numeric, categorical_cols, min_frequency=50),
            )
        )
    return steps, numeric_cols, categorical_cols


def make_pipeline(
    model: Any,
    numeric_cols: list[str],
    categorical_cols: list[str],
    use_pca: bool = False,
    n_components: float | int = 0.95,
    use_select_k: bool = False,
    k: int = 20,
    model_name: str = "",
    include_interactions: bool = True,
    use_target_encoding: bool = False,
    target_encoded_cols: tuple[str, ...] = TARGET_ENCODED_COLUMNS,
    te_smoothing: float = 50.0,
) -> Pipeline:
    """Wrap *model* behind a leakage-free preprocessor inside one ``Pipeline``.

    The ``FeatureEngineeringTransformer`` is placed as the first step so that
    all feature engineering (sin/cos encodings, log-LeadTime, domain features,
    non-calendar categorical interactions) is fit strictly inside each CV fold,
    followed by optional ``FoldSafeTargetEncoder`` out-of-fold statistics.

    Raw-DataFrame hybrid wrappers (``DetrendedGBDTRegressor``,
    ``LogDetrendedGBDTRegressor``, and ``ChronologicalEarlyStoppingXGB``)
    construct their own fold-local pipelines internally and are wrapped
    directly without double transformation.
    """
    if isinstance(
        model,
        (DetrendedGBDTRegressor, LogDetrendedGBDTRegressor, ChronologicalEarlyStoppingXGB),
    ):
        return Pipeline(steps=[("regressor", model)])

    if not use_target_encoding and "te100" in (model_name or "").lower():
        use_target_encoding = True
        te_smoothing = 100.0

    kind = model_family_kind(model, model_name)
    is_catboost = kind == "native_cat" and (
        "catboost" in (model_name or type(_unwrap_estimator(model)).__name__).lower()
    )
    steps, _, _ = _build_feature_and_prep_steps(
        numeric_cols,
        categorical_cols,
        native_cat=(kind == "native_cat"),
        catboost_text=is_catboost,
        include_interactions=include_interactions,
        use_target_encoding=use_target_encoding,
        target_encoded_cols=target_encoded_cols,
        te_smoothing=te_smoothing,
    )
    if is_catboost:
        if isinstance(model, (LogTargetRegressor, WinsorizedTargetRegressor)):
            wrapped = clone(model)
            wrapped.set_params(estimator=_CatBoostCategoricalFit(wrapped.estimator))
            model = wrapped
        else:
            model = _CatBoostCategoricalFit(model)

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


def cross_validate_pipeline(
    pipeline: Any,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    seed: int = SEED,
    groups: Any | None = None,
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

    dates = _dates(X)
    if dates is not None:
        splitter: Any = _FCS(dates, n_splits=n_splits)
    else:
        splitter = get_cv_splitter(
            "regression", n_splits=n_splits, seed=seed, group_aware=groups is not None
        )

    fold_metrics: list[dict[str, float]] = []
    oof = np.full(len(X), np.nan, dtype="float64")

    for train_idx, val_idx in splitter.split(X, y, groups):
        if groups is not None:
            assert_disjoint_splits(
                np.asarray(groups)[train_idx],
                np.asarray(groups)[val_idx],
                label_a="training fold",
                label_b="validation fold",
            )
        fold_pipeline = clone(pipeline)
        fold_pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = np.asarray(fold_pipeline.predict(X.iloc[val_idx]), dtype="float64")
        oof[val_idx] = pred
        fold_metrics.append(regression_metrics(y.iloc[val_idx], pred))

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

def _safe_model_params(model_name: str, model: Any) -> dict[str, Any]:
    """Extract MLflow-safe constructor params, replacing nested estimators with names."""
    raw = model.get_params(deep=False)
    out: dict[str, Any] = {"model": model_name}
    for key, value in raw.items():
        if isinstance(value, BaseEstimator) or (
            key in {"estimator", "stage1_estimator", "stage2_estimator", "estimators"}
            and value is not None
        ):
            out[key] = type(value).__name__
        else:
            out[key] = value
    return out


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
            pipeline.fit(X_train, y_train)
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

            params = _safe_model_params(model_name, model)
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
    tuning_folds: int = 5,
    cv_folds: int = 5,
    seed: int = SEED,
    groups: Any | None = None,
    use_pca: bool = False,
    n_components: float | int = 0.95,
    use_select_k: bool = False,
    k: int = 20,
    baseline_cv_mae: dict[str, float] | None = None,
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
    numeric_cols, categorical_cols = split_feature_types(X_train, feature_cols)
    results: dict[str, dict[str, Any]] = {}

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

            summary, _ = cross_validate_pipeline(
                pipeline, X_train, y_train, tuning_folds, seed, groups=groups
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
            primary_metric="mae",
            # Score every trial on held-out folds, never on its own training rows.
            objective_fn=objective,
        )

        with tracker:
            tuning: TuningResult = tuner.run(X_train, y_train)
            if not tuning.best_params:
                print(f"  no completed trial for {model_name}; skipping promotion")
                continue

            # Promotion guard (bug fix): score tuned AND default on the full
            # cv_folds forward-chaining CV with identical preprocessor flags
            # (the old default pipeline omitted use_pca/use_select_k, and the
            # 3-fold tuning winner could lose on 5 folds). A supplied baseline
            # 5-fold MAE additionally caps the tuned score, so an optimized run
            # is never promoted worse than its own baseline.
            tuned_summary, _ = cross_validate_pipeline(
                _guard_pipeline(dict(tuning.best_params), model_name),
                X_train, y_train, cv_folds, seed, groups=groups,
            )
            default_summary, _ = cross_validate_pipeline(
                _guard_pipeline({}, model_name),
                X_train, y_train, cv_folds, seed, groups=groups,
            )
            baseline_mae = (baseline_cv_mae or {}).get(model_name)
            _, promotion = choose_promotion(
                tuned_summary["mae_cv_mean"],
                default_summary["mae_cv_mean"],
                baseline_mae,
            )
            chosen_params: dict[str, Any] = (
                dict(tuning.best_params) if promotion == "tuned" else {}
            )
            print(
                f"  5-fold guard CV MAE tuned {tuned_summary['mae_cv_mean']:.3f} vs "
                f"default {default_summary['mae_cv_mean']:.3f}"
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

            started = time.time()
            cv_summary, _ = cross_validate_pipeline(
                pipeline, X_train, y_train, cv_folds, seed, groups=groups
            )
            pipeline.fit(X_train, y_train)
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
        fitted_estimators: list[tuple[str, Any]] = []
        for name, estimator in self.estimators:
            est = clone(estimator)
            est.fit(X, y)
            fitted_estimators.append((name, est))
        # Fitted attribute required by sklearn's ``check_is_fitted``.
        self.estimators_ = fitted_estimators
        self.n_features_in_ = X.shape[1] if hasattr(X, "shape") else np.asarray(X).shape[1]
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
    if "detrended" in low:
        return "detrended_hybrid"
    linear_keys = ("trend", "huber", "linearsvr", "ridge", "lasso", "elastic")
    if any(k in low for k in linear_keys):
        return "linear_trend"
    gbdt_keys = ("lightgbm", "lgbm", "xgboost", "xgb", "histgradient", "catboost", "gbdt")
    if low.startswith("log") and any(k in low for k in gbdt_keys):
        return "log_gbdt"
    if any(k in low for k in gbdt_keys):
        return "gbdt_l1"
    if "forest" in low or "extratrees" in low or "extra" in low:
        return "forest"
    if "mlp" in low or "neural" in low:
        return "neural"
    fam = str((info or {}).get("model_family") or model_family_from_name(name)).lower()
    return fam or "other"


ENSEMBLE_CV_MARGIN = 1.0


def _diverse_top_models(
    tuned_models: dict[str, dict[str, Any]],
    k: int = 3,
    *,
    margin: float = ENSEMBLE_CV_MARGIN,
) -> dict[str, dict[str, Any]]:
    """Pick ensemble bases by strength first, then family diversity.

    1. Always pick the #1 overall model by CV MAE.
    2. Pick the best model from a *different* family bucket (linear/trend vs.
       GBDT vs. forest vs. neural) by CV MAE.
    3. Fill the remaining slots with the strongest remaining models by CV
       MAE, allowing two strong GBDTs (e.g. CatBoost + XGBoost) next to a
       strong linear model.

    A model is admitted only if it is within ``margin`` MAE of #1, so a weak
    family (e.g. ExtraTrees/RandomForest > 1.0 MAE behind the leaders) is
    never forced in for diversity's sake. The TrendResidualRegressor is no
    longer force-preferred; it enters only when it is strong enough on CV
    MAE, like every other model.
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
        if key not in {"model", "estimator", "stage1_estimator", "stage2_estimator", "estimators"}
        and not isinstance(value, BaseEstimator)
        and (not accepted or key in accepted)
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


def _target_crc32(target: np.ndarray) -> int:
    return int(zlib.crc32(np.ascontiguousarray(target, dtype="float64").tobytes()))


def _compute_forward_chaining_oof(
    estimators: list[tuple[str, Any]] | None,
    X: Any,
    y: Any,
    *,
    n_splits: int = 5,
    seed: int = SEED,
    groups: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward-chaining, group-disjoint OOF predictions on *X*/*y* rows."""
    from hotel_booking.preprocessing.leakage import (
        ForwardChainingSplit as _FCS,
    )
    from hotel_booking.preprocessing.leakage import (
        arrival_dates_from_features as _dates,
    )

    frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    target = np.asarray(y, dtype="float64")
    if groups is not None and len(groups) == len(frame):
        group_arr: np.ndarray | None = np.asarray(groups)
    elif isinstance(X, pd.DataFrame):
        # Outer CV folds have fewer rows than full X_train; recompute stay
        # groups on the active fold so inner OOF stays strictly group-disjoint.
        group_arr = near_duplicate_groups(frame)
    else:
        group_arr = None
    dates = _dates(frame) if isinstance(X, pd.DataFrame) else None
    matrix = np.full((len(frame), len(estimators or [])), np.nan)
    if dates is not None:
        splitter: Any = _FCS(dates, n_splits=int(n_splits))
    else:
        splitter = get_cv_splitter(
            "regression",
            n_splits=int(n_splits),
            seed=int(seed),
            group_aware=group_arr is not None,
        )
    for train_idx, val_idx in splitter.split(frame, target, group_arr):
        if group_arr is not None:
            assert_disjoint_splits(
                group_arr[train_idx],
                group_arr[val_idx],
                label_a="stacking train window",
                label_b="stacking validation block",
            )
        for j, (_, est) in enumerate(estimators or []):
            fold_est = clone(est)
            fold_est.fit(frame.iloc[train_idx], target[train_idx])
            matrix[val_idx, j] = np.asarray(
                fold_est.predict(frame.iloc[val_idx]), dtype="float64"
            )
    valid = np.isfinite(matrix).all(axis=1) & np.isfinite(target)
    return matrix, valid


def _resolve_oof_for_fit(
    estimators: list[tuple[str, Any]] | None,
    X: Any,
    y: Any,
    *,
    n_splits: int,
    seed: int,
    groups: Any,
    oof_matrix: Any,
    oof_valid_mask: Any,
    oof_target_crc: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reuse precomputed OOF only for exact full-train refits; recompute otherwise."""
    target = np.asarray(y, dtype="float64")
    if (
        oof_matrix is not None
        and np.asarray(oof_matrix).shape == (len(target), len(estimators or []))
        and (oof_target_crc is None or _target_crc32(target) == int(oof_target_crc))
    ):
        matrix = np.asarray(oof_matrix, dtype="float64")
        if oof_valid_mask is not None and len(oof_valid_mask) == len(target):
            valid = np.asarray(oof_valid_mask, dtype=bool)
        else:
            valid = np.isfinite(matrix).all(axis=1) & np.isfinite(target)
        return matrix, valid
    return _compute_forward_chaining_oof(
        estimators, X, y, n_splits=n_splits, seed=seed, groups=groups
    )


class _ForwardChainingOOFStacking(BaseEstimator, RegressorMixin):
    """Stacking wrapper with forward-chaining, group-disjoint OOF meta-features.

    ``StackingRegressor(cv=...)`` builds meta-features with
    ``cross_val_predict``, which requires a *partition* splitter and rejects
    expanding-window splits (each row must be validated exactly once).
    Forward chaining is therefore applied one level up, where it belongs:

    1. ``fit`` runs its own forward-chaining, group-disjoint OOF loop over
       the exact rows it is handed: every base model is cloned and fit on the
       expanding train window, then predicts the next block. No row ever
       trains its own meta-feature.
    2. The meta-learner is fit on the valid OOF rows only. Rows in the first
       forward block have no OOF prediction and are excluded from
       meta-training, never leaked in.
    3. Base models are refit on all handed rows for inference.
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
        oof_target_crc: int | None = None,
    ) -> None:
        self.estimators = estimators
        self.final_estimator = final_estimator
        self.n_splits = n_splits
        self.seed = seed
        self.groups = groups
        self.oof_matrix = oof_matrix
        self.oof_valid_mask = oof_valid_mask
        self.oof_target_crc = oof_target_crc

    def _oofs(self, X: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
        """Forward-chaining, group-disjoint OOF predictions on *X*/*y* rows."""
        return _compute_forward_chaining_oof(
            self.estimators,
            X,
            y,
            n_splits=self.n_splits,
            seed=self.seed,
            groups=self.groups,
        )

    def fit(self, X: Any, y: Any) -> "_ForwardChainingOOFStacking":
        target = np.asarray(y, dtype="float64")
        matrix, valid = _resolve_oof_for_fit(
            self.estimators,
            X,
            y,
            n_splits=self.n_splits,
            seed=self.seed,
            groups=self.groups,
            oof_matrix=self.oof_matrix,
            oof_valid_mask=self.oof_valid_mask,
            oof_target_crc=self.oof_target_crc,
        )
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


class L1SimplexBlender(BaseEstimator, RegressorMixin):
    """Fold-local L1-simplex blending over forward-chaining group-disjoint OOF.

    Weights are learned inside ``fit(X, y)`` exclusively on inner OOF
    predictions of the handed training rows, so outer CV validation folds
    never influence the blend weights.
    """

    def __init__(
        self,
        estimators: list[tuple[str, Any]] | None = None,
        *,
        n_splits: int = 5,
        seed: int = SEED,
        groups: Any = None,
        oof_matrix: Any = None,
        oof_valid_mask: Any = None,
        oof_target_crc: int | None = None,
    ) -> None:
        self.estimators = estimators
        self.n_splits = n_splits
        self.seed = seed
        self.groups = groups
        self.oof_matrix = oof_matrix
        self.oof_valid_mask = oof_valid_mask
        self.oof_target_crc = oof_target_crc

    def fit(self, X: Any, y: Any) -> "L1SimplexBlender":
        target = np.asarray(y, dtype="float64")
        matrix, valid = _resolve_oof_for_fit(
            self.estimators,
            X,
            y,
            n_splits=self.n_splits,
            seed=self.seed,
            groups=self.groups,
            oof_matrix=self.oof_matrix,
            oof_valid_mask=self.oof_valid_mask,
            oof_target_crc=self.oof_target_crc,
        )
        self.oof_valid_rows_ = int(valid.sum())
        self.weights_ = _l1_simplex_weights(matrix[valid], target[valid])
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
        if getattr(self, "estimators_", None) is None:
            raise RuntimeError("L1SimplexBlender is not fitted")
        base_preds = np.column_stack(
            [np.asarray(est.predict(X), dtype="float64") for _, est in self.estimators_]
        )
        return base_preds @ np.asarray(self.weights_, dtype="float64")



def _l1_simplex_weights(oof_matrix: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Fit non-negative blending weights that sum to 1 by minimizing MAE.

    Uses ``scipy.optimize.linprog`` (L1 objective with slack variables,
    simplex constraints w >= 0, sum(w) == 1) on the valid OOF rows. This
    replaces L2 ``nnls``: a single outlier booking cannot dominate the
    weights the way squared loss lets it.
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
            return w / w.sum()
    return np.full(n_models, 1.0 / n_models)


def _shrunk_l1_simplex_weights(
    oof_matrix: np.ndarray,
    target: np.ndarray,
    shrinkage: float = 5.0,
) -> np.ndarray:
    """Fit shrunk simplex weights minimizing smoothed MAE + shrinkage * ||w - 1/K||^2."""
    from scipy.optimize import minimize

    matrix = np.asarray(oof_matrix, dtype="float64")
    y = np.asarray(target, dtype="float64")
    n_models = matrix.shape[1]
    if n_models == 0:
        return np.empty(0, dtype="float64")
    uniform = np.full(n_models, 1.0 / n_models, dtype="float64")
    valid = np.isfinite(matrix).all(axis=1) & np.isfinite(y)
    if int(valid.sum()) < 2:
        return uniform
    P = matrix[valid]
    t = y[valid]
    n = float(len(t))
    eps = 1e-6
    lam = max(float(shrinkage), 0.0)

    def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        resid = P @ w - t
        denom = np.sqrt(resid * resid + eps)
        loss = float(np.mean(denom) + lam * np.sum((w - uniform) ** 2))
        grad = (P.T @ (resid / denom)) / n + 2.0 * lam * (w - uniform)
        return loss, grad

    res = minimize(
        obj_and_grad,
        uniform,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": np.ones_like}],
        options={"maxiter": 200, "ftol": 1e-8},
    )
    if res.success and res.x is not None:
        w = np.clip(np.asarray(res.x, dtype="float64"), 0.0, None)
        if w.sum() > 0:
            return w / w.sum()
    return uniform


def _fit_ensemble_members(
    estimators: list[tuple[str, Any]] | None,
    X: Any,
    y: Any,
    cls_name: str,
) -> list[tuple[str, Any]]:
    if not estimators:
        raise ValueError(f"{cls_name} requires at least one estimator.")
    return [(name, clone(est).fit(X, y)) for name, est in estimators]


def _predict_ensemble_matrix(fitted_estimators: list[tuple[str, Any]], X: Any) -> np.ndarray:
    return np.column_stack(
        [np.asarray(est.predict(X), dtype="float64") for _, est in fitted_estimators]
    )


class MedianVotingRegressor(RegressorMixin, BaseEstimator):
    """Pointwise median ensemble over diverse fitted estimators."""

    def __init__(self, estimators: list[tuple[str, Any]] | None = None) -> None:
        self.estimators = estimators

    @classmethod
    def from_fitted(
        cls,
        fitted_estimators: list[tuple[str, Any]],
        n_features_in: int,
    ) -> "MedianVotingRegressor":
        """Assemble a fitted instance from already-fitted base pipelines."""
        inst = cls(estimators=[(name, clone(est)) for name, est in fitted_estimators])
        inst.estimators_ = [(name, est) for name, est in fitted_estimators]
        inst.n_features_in_ = int(n_features_in)
        return inst

    def fit(self, X: Any, y: Any) -> "MedianVotingRegressor":
        self.estimators_ = _fit_ensemble_members(
            self.estimators, X, y, "MedianVotingRegressor"
        )
        self.n_features_in_ = X.shape[1] if hasattr(X, "shape") else np.asarray(X).shape[1]
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "estimators_")
        return np.median(_predict_ensemble_matrix(self.estimators_, X), axis=1)


class TrimmedMeanVotingRegressor(RegressorMixin, BaseEstimator):
    """Row-wise trimmed mean ensemble over diverse fitted estimators.

    Drops the highest ``trim_count`` and lowest ``trim_count`` predictions per
    row and averages the remaining middle predictions (falling back to median
    when ``n_estimators <= 2 * trim_count``).
    """

    def __init__(
        self,
        estimators: list[tuple[str, Any]] | None = None,
        trim_count: int = 1,
    ) -> None:
        self.estimators = estimators
        self.trim_count = trim_count

    @classmethod
    def from_fitted(
        cls,
        fitted_estimators: list[tuple[str, Any]],
        n_features_in: int,
        trim_count: int = 1,
    ) -> "TrimmedMeanVotingRegressor":
        """Assemble a fitted instance from already-fitted base pipelines."""
        inst = cls(
            estimators=[(name, clone(est)) for name, est in fitted_estimators],
            trim_count=trim_count,
        )
        inst.estimators_ = [(name, est) for name, est in fitted_estimators]
        inst.n_features_in_ = int(n_features_in)
        return inst

    def fit(self, X: Any, y: Any) -> "TrimmedMeanVotingRegressor":
        self.estimators_ = _fit_ensemble_members(
            self.estimators, X, y, "TrimmedMeanVotingRegressor"
        )
        self.n_features_in_ = X.shape[1] if hasattr(X, "shape") else np.asarray(X).shape[1]
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "estimators_")
        preds = np.sort(_predict_ensemble_matrix(self.estimators_, X), axis=1)
        trim = int(self.trim_count)
        if trim > 0 and preds.shape[1] > 2 * trim:
            return np.mean(preds[:, trim:-trim], axis=1)
        return np.median(preds, axis=1)


class ShrunkL1SimplexBlender(RegressorMixin, BaseEstimator):
    """Fold-local shrunk L1-simplex blender with low-sample uniform fallback.

    Falls back to uniform ``1/K`` weights whenever fewer than ``min_oof_rows``
    valid inner OOF predictions are available, eliminating small-fold meta-overfit
    on early forward-chaining splits.
    """

    def __init__(
        self,
        estimators: list[tuple[str, Any]] | None = None,
        *,
        n_splits: int = 5,
        shrinkage: float = 5.0,
        min_oof_rows: int = 15_000,
        seed: int = SEED,
        groups: Any = None,
        oof_matrix: Any = None,
        oof_valid_mask: Any = None,
        oof_target_crc: int | None = None,
    ) -> None:
        self.estimators = estimators
        self.n_splits = n_splits
        self.shrinkage = shrinkage
        self.min_oof_rows = min_oof_rows
        self.seed = seed
        self.groups = groups
        self.oof_matrix = oof_matrix
        self.oof_valid_mask = oof_valid_mask
        self.oof_target_crc = oof_target_crc

    def fit(self, X: Any, y: Any) -> "ShrunkL1SimplexBlender":
        if not self.estimators:
            raise ValueError("ShrunkL1SimplexBlender requires at least one estimator.")
        target = np.asarray(y, dtype="float64")
        n_models = len(self.estimators)
        uniform = np.full(n_models, 1.0 / n_models, dtype="float64")
        has_matching_oof = (
            self.oof_matrix is not None
            and np.asarray(self.oof_matrix).shape == (len(target), n_models)
            and (self.oof_target_crc is None or _target_crc32(target) == int(self.oof_target_crc))
        )

        if not has_matching_oof and len(target) < int(self.min_oof_rows):
            self.oof_valid_rows_ = 0
            self.weights_ = uniform
        else:
            matrix, valid = _resolve_oof_for_fit(
                self.estimators,
                X,
                y,
                n_splits=self.n_splits,
                seed=self.seed,
                groups=self.groups,
                oof_matrix=self.oof_matrix,
                oof_valid_mask=self.oof_valid_mask,
                oof_target_crc=self.oof_target_crc,
            )
            self.oof_valid_rows_ = int(valid.sum())
            if self.oof_valid_rows_ < int(self.min_oof_rows):
                self.weights_ = uniform
            else:
                self.weights_ = _shrunk_l1_simplex_weights(
                    matrix[valid], target[valid], shrinkage=self.shrinkage
                )

        self.estimators_ = []
        for name, est in self.estimators:
            fitted = clone(est).fit(X, y)
            self.estimators_.append((name, fitted))
        self.n_features_in_ = (
            X.shape[1] if hasattr(X, "shape") else n_models
        )
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["estimators_", "weights_"])
        base_preds = np.column_stack(
            [np.asarray(est.predict(X), dtype="float64") for _, est in self.estimators_]
        )
        return base_preds @ np.asarray(self.weights_, dtype="float64")


def _numeric_categorical_cols(X_train, feature_cols):
    return split_feature_types(X_train, feature_cols)


PROMOTED_POOL_A_NAMES: tuple[str, ...] = (
    "LogXGBRegressor",
    "LogXGBTE100Regressor",
    "LogLGBMRegressor",
    "HuberRegressor",
)
PROMOTED_POOL_B_NAMES: tuple[str, ...] = (
    "LogXGBRegressor",
    "LogXGBTE100Regressor",
    "LogLGBMRegressor",
    "DetrendedLGBMRegressor",
    "DetrendedXGBRegressor",
    "DetrendedXGBPHubRegressor",
)
PROMOTED_POOL_C_NAMES: tuple[str, ...] = (
    "LogXGBRegressor",
    "LogXGBTE100Regressor",
    "LogLGBMRegressor",
    "DetrendedLGBMRegressor",
    "DetrendedXGBRegressor",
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
    """Evaluate promoted balanced ensembles, forward-chain stacking, and shrunk L1 blending."""
    numeric_cols, categorical_cols = split_feature_types(X_train, feature_cols)
    factories = available_model_factories()
    results: dict[str, dict[str, Any]] = {}

    fast_models = {k: v for k, v in tuned_models.items() if k != "CatBoostRegressor"}
    if len(fast_models) < 2:
        fast_models = tuned_models
    fallback_top = _diverse_top_models(fast_models, k=4)
    if len(fallback_top) < 2:
        print("[ensemble] fewer than two tuned models available; skipping ensembles")
        return results

    def _pool_or_fallback(pool_names: tuple[str, ...]) -> dict[str, dict[str, Any]]:
        if all(n in tuned_models and n in factories for n in pool_names):
            return {n: tuned_models[n] for n in pool_names}
        return fallback_top

    pool_a = _pool_or_fallback(PROMOTED_POOL_A_NAMES)
    pool_b = _pool_or_fallback(PROMOTED_POOL_B_NAMES)
    pool_c = _pool_or_fallback(PROMOTED_POOL_C_NAMES)

    def _fresh_bases(pool: dict[str, dict[str, Any]]) -> list[tuple[str, Any]]:
        """Return new, unfitted pipelined instances of the selected pool."""
        return [
            (
                name,
                make_pipeline(
                    factories[name](**info["best_params"]),
                    numeric_cols,
                    categorical_cols,
                    model_name=name,
                ),
            )
            for name, info in pool.items()
        ]

    print(f"[ensemble] Pool B (K={len(pool_b)}, Voting/Median): {list(pool_b)}")
    print(f"[ensemble] Pool C (K={len(pool_c)}, TrimmedMean): {list(pool_c)}")
    print(f"[ensemble] Pool A (K={len(pool_a)}, Stacking/Blending): {list(pool_a)}")

    # Fit each unique base model strictly inside each CV fold once (and once on
    # full X_train) so Voting, MedianVoting, TrimmedMeanVoting, and Pool A OOF
    # reuse exact fold-local predictions without redundant refits or leakage.
    from hotel_booking.preprocessing.leakage import (
        ForwardChainingSplit as _FCS,
    )
    from hotel_booking.preprocessing.leakage import (
        arrival_dates_from_features as _dates,
    )

    dates = _dates(X_train)
    if dates is not None:
        splitter: Any = _FCS(dates, n_splits=n_splits)
    else:
        splitter = get_cv_splitter(
            "regression", n_splits=n_splits, seed=seed, group_aware=groups is not None
        )
    folds = list(splitter.split(X_train, y_train, groups))
    if groups is not None:
        for train_idx, val_idx in folds:
            assert_disjoint_splits(
                np.asarray(groups)[train_idx],
                np.asarray(groups)[val_idx],
                label_a="training fold",
                label_b="validation fold",
            )

    unique_bases: dict[str, dict[str, Any]] = {}
    for pool in (pool_b, pool_c, pool_a):
        for n, info in pool.items():
            unique_bases.setdefault(n, info)

    base_fold_preds: dict[str, list[np.ndarray]] = {}
    base_oof: dict[str, np.ndarray] = {}
    base_cv_times: dict[str, float] = {}
    base_fitted: dict[str, Any] = {}
    base_fit_times: dict[str, float] = {}

    print(
        f"[ensemble] caching fold-local base predictions for {len(unique_bases)} unique bases..."
    )
    for name, info in unique_bases.items():
        base_pipe = make_pipeline(
            factories[name](**info["best_params"]),
            numeric_cols,
            categorical_cols,
            model_name=name,
        )
        t0 = time.time()
        fold_preds: list[np.ndarray] = []
        oof_vec = np.full(len(X_train), np.nan, dtype="float64")
        for train_idx, val_idx in folds:
            fp = clone(base_pipe)
            fp.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
            pred = np.asarray(fp.predict(X_train.iloc[val_idx]), dtype="float64")
            fold_preds.append(pred)
            oof_vec[val_idx] = pred
        base_cv_times[name] = time.time() - t0
        base_fold_preds[name] = fold_preds
        base_oof[name] = oof_vec

        t1 = time.time()
        base_fitted[name] = clone(base_pipe).fit(X_train, y_train)
        base_fit_times[name] = time.time() - t1

    def _cv_summary_from_cache(
        pool_names: list[str],
        reducer: Callable[[np.ndarray], np.ndarray],
    ) -> dict[str, float]:
        fold_metrics: list[dict[str, float]] = []
        for fold_idx, (_tr, va) in enumerate(folds):
            mat = np.column_stack([base_fold_preds[n][fold_idx] for n in pool_names])
            fold_metrics.append(regression_metrics(y_train.iloc[va], reducer(mat)))
        summary: dict[str, float] = {}
        metric_names = list(fold_metrics[0]) if fold_metrics else []
        for metric in metric_names:
            values = np.array([m[metric] for m in fold_metrics], dtype="float64")
            summary[f"{metric}_cv_mean"] = float(np.nanmean(values))
            summary[f"{metric}_cv_std"] = float(np.nanstd(values))
        return summary

    def _trim1_reduce(mat: np.ndarray) -> np.ndarray:
        sorted_mat = np.sort(mat, axis=1)
        if sorted_mat.shape[1] > 2:
            return np.mean(sorted_mat[:, 1:-1], axis=1)
        return np.median(sorted_mat, axis=1)

    def _evaluate(
        name: str,
        model: Any,
        params: dict[str, Any],
        family: str,
        *,
        precomputed_cv: dict[str, float] | None = None,
        skip_fit: bool = False,
        extra_train_time_sec: float = 0.0,
    ) -> None:
        # Ensemble members are already full pipelines (each base carries its
        # own family preprocessor). Evaluate the ensemble directly on raw X.
        pipeline: Any = model
        started = time.time()
        if precomputed_cv is not None:
            cv_summary = precomputed_cv
        else:
            cv_summary, _ = cross_validate_pipeline(
                pipeline, X_train, y_train, n_splits, seed, groups=groups
            )
        if not skip_fit:
            pipeline.fit(X_train, y_train)
        train_time = (time.time() - started) + float(extra_train_time_sec)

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
            f"  CV MAE {cv_summary['mae_cv_mean']:.3f} ± {cv_summary['mae_cv_std']:.3f} | "
            f"holdout MAE {test_metrics['mae']:.3f}"
        )

    pool_b_names = list(pool_b)
    pool_c_names = list(pool_c)
    pool_b_cv_time = sum(base_cv_times[n] for n in pool_b_names)
    pool_c_cv_time = sum(base_cv_times[n] for n in pool_c_names)

    print("[ensemble] VotingRegressor")
    _evaluate(
        "VotingRegressor",
        VotingRegressor(estimators=_fresh_bases(pool_b), n_jobs=1),
        {"estimators": pool_b_names, "weights": None},
        model_family_from_name("VotingRegressor"),
        precomputed_cv=_cv_summary_from_cache(pool_b_names, lambda m: np.mean(m, axis=1)),
        skip_fit=False,
        extra_train_time_sec=pool_b_cv_time,
    )

    print("[ensemble] MedianVotingRegressor")
    _evaluate(
        "MedianVotingRegressor",
        MedianVotingRegressor.from_fitted(
            [(n, base_fitted[n]) for n in pool_b_names],
            n_features_in=X_train.shape[1],
        ),
        {"estimators": pool_b_names, "rule": "pointwise_median"},
        model_family_from_name("MedianVotingRegressor"),
        precomputed_cv=_cv_summary_from_cache(pool_b_names, lambda m: np.median(m, axis=1)),
        skip_fit=True,
        extra_train_time_sec=pool_b_cv_time + sum(base_fit_times[n] for n in pool_b_names),
    )

    print("[ensemble] TrimmedMeanVotingRegressor (trim_count=1)")
    _evaluate(
        "TrimmedMeanVotingRegressor",
        TrimmedMeanVotingRegressor.from_fitted(
            [(n, base_fitted[n]) for n in pool_c_names],
            n_features_in=X_train.shape[1],
            trim_count=1,
        ),
        {"estimators": pool_c_names, "rule": "trimmed_mean", "trim_count": 1},
        model_family_from_name("TrimmedMeanVotingRegressor"),
        precomputed_cv=_cv_summary_from_cache(pool_c_names, _trim1_reduce),
        skip_fit=True,
        extra_train_time_sec=pool_c_cv_time + sum(base_fit_times[n] for n in pool_c_names),
    )

    # Reuse exact cached forward-chaining OOF predictions for Pool A.
    oof_columns = [base_oof[name] for name in pool_a]
    oof_matrix = np.column_stack(oof_columns) if oof_columns else np.zeros((len(X_train), 0))
    target = np.asarray(y_train, dtype="float64")
    if oof_matrix.size:
        valid = np.isfinite(oof_matrix).all(axis=1) & np.isfinite(target)
    else:
        valid = np.zeros(len(X_train), dtype=bool)
    print(
        f"[ensemble] forward-chain OOF (Pool A): valid rows {int(valid.sum())}/{len(target)} "
        f"(first block excluded, no leakage)"
    )

    target_crc = _target_crc32(target) if oof_matrix.size else None
    inner_splits = min(int(n_splits), 3)

    print("[ensemble] StackingRegressor (forward-chain OOF, non-negative Ridge meta-learner)")
    stacking = _ForwardChainingOOFStacking(
        estimators=_fresh_bases(pool_a),
        final_estimator=Ridge(alpha=100.0, positive=True, random_state=seed),
        n_splits=inner_splits,
        seed=seed,
        groups=groups,
        oof_matrix=oof_matrix if oof_matrix.size else None,
        oof_valid_mask=valid if oof_matrix.size else None,
        oof_target_crc=target_crc,
    )
    _evaluate(
        "StackingRegressor",
        stacking,
        {
            "estimators": list(pool_a),
            "final_estimator": "Ridge(alpha=100.0, positive=True)",
            "cv": "forward_chaining_group_disjoint_oof",
            "inner_splits": inner_splits,
            "meta_rows": int(valid.sum()),
        },
        model_family_from_name("StackingRegressor"),
    )

    print("[ensemble] WeightedBlending (shrunk L1 simplex on forward-chain OOF)")
    weights = (
        _shrunk_l1_simplex_weights(oof_matrix, target, shrinkage=5.0)
        if int(valid.sum()) >= 15_000
        else np.full(len(pool_a), 1.0 / len(pool_a))
    )
    blender = ShrunkL1SimplexBlender(
        estimators=_fresh_bases(pool_a),
        n_splits=inner_splits,
        shrinkage=5.0,
        min_oof_rows=15_000,
        seed=seed,
        groups=groups,
        oof_matrix=oof_matrix if oof_matrix.size else None,
        oof_valid_mask=valid if oof_matrix.size else None,
        oof_target_crc=target_crc,
    )
    _evaluate(
        "WeightedBlending",
        blender,
        {
            "estimators": list(pool_a),
            "weights": [round(float(w), 6) for w in weights],
            "optimization": "shrunk_l1_simplex_on_forward_chain_oof",
            "shrinkage": 5.0,
            "min_oof_rows": 15_000,
            "inner_splits": inner_splits,
            "meta_rows": int(valid.sum()),
        },
        model_family_from_name("WeightedBlending"),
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
    tuning_folds: int = 5,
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
    # "ensemble" needs tuned bases: fall back to default-params bases from
    # the baseline registry when no tuning ran in this invocation.
    do_optimize = stage in {"all", "optimize", "ensemble"}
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
    ) if do_optimize else {}

    # Step 5 — Ensembles. Bases are the best-by-CV config per model across
    # baseline and optimized runs, so a baseline winner (e.g. XGB 14.869)
    # is never replaced by its worse tuned config or dropped.
    ensemble_bases = best_per_model_configs(baseline_result, optuna_results)
    if do_ensemble and not ensemble_bases and baseline_result:
        passed = {n: i for n, i in baseline_result.items() if i.get("status") != "FAILED"}
        ensemble_bases = _baseline_as_bases(passed)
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
