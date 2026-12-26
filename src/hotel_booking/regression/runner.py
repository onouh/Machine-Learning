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

import inspect
import json
import os
import time
import warnings
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.base import BaseEstimator, RegressorMixin, check_is_fitted, clone
from sklearn.dummy import DummyRegressor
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
    OTB_FEATURE_COLUMNS,
    PREDICTOR_FEATURE_COLUMNS,
    SETTLED_PRIOR_FEATURE_COLUMNS,
    TARGET_ENCODED_COLUMNS,
    CausalBookingLedger,
    CausalBookingPaceTransformer,
    FeatureEngineeringTransformer,
    FoldSafeTargetEncoder,
    ForwardChainingSplit,
    NativeCategoricalCaster,
    NativeToCatBoostText,
    SettledSeasonPriorTransformer,
    arrival_dates_from_features,
    assert_disjoint_splits,
    booking_dates_from_features,
    build_causal_booking_ledger,
    build_linear_preprocessor,
    build_native_preprocessor,
    build_pca_transformer,
    checkout_dates_from_features,
    compute_recency_weights,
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


def record_split_protocol(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    *,
    X_full: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Record how rows were split (booking-date + checkout embargo) for logs/reports."""
    SPLIT_PROTOCOL.clear()
    total_rows = int(len(X_full)) if X_full is not None else int(len(X_train) + len(X_test))
    pre_cutoff_train_rows = int(len(X_train))
    embargoed_train_rows = 0
    cutoff_booking_date: str | None = None

    train_book = booking_dates_from_features(X_train)
    test_book = booking_dates_from_features(X_test)
    train_chk = checkout_dates_from_features(X_train)
    test_chk = checkout_dates_from_features(X_test)

    if X_full is not None and test_book is not None and len(test_book) > 0:
        full_book = booking_dates_from_features(X_full)
        full_chk = checkout_dates_from_features(X_full)
        if full_book is not None and full_chk is not None:
            cut_ts = pd.Timestamp(test_book.min())
            cutoff_booking_date = cut_ts.strftime("%Y-%m-%d")
            pre_mask = full_book < cut_ts
            pre_cutoff_train_rows = int(pre_mask.sum())
            embargoed_train_rows = int((pre_mask & (full_chk >= cut_ts)).sum())
    elif test_book is not None and len(test_book) > 0:
        cutoff_booking_date = pd.Timestamp(test_book.min()).strftime("%Y-%m-%d")

    SPLIT_PROTOCOL.update(
        {
            "split_policy": "booking_date_holdout_with_checkout_embargo",
            "cv_policy": "booking_date_forward_chaining_with_checkout_embargo",
            "grouping": "near_duplicate_booking_key",
            "data_rows": total_rows,
            "pre_cutoff_train_rows": pre_cutoff_train_rows,
            "embargoed_train_rows": embargoed_train_rows,
            "train_rows": int(len(X_train)),
            "holdout_rows": int(len(X_test)),
        }
    )
    if cutoff_booking_date is not None:
        SPLIT_PROTOCOL["cutoff_booking_date"] = cutoff_booking_date
    if train_book is not None and test_book is not None and len(train_book) and len(test_book):
        SPLIT_PROTOCOL["train_window"] = (
            f"{train_book.min():%Y-%m-%d}..{train_book.max():%Y-%m-%d}"
        )
        SPLIT_PROTOCOL["holdout_window"] = (
            f"{test_book.min():%Y-%m-%d}..{test_book.max():%Y-%m-%d}"
        )
        SPLIT_PROTOCOL["train_booking_min"] = f"{train_book.min():%Y-%m-%d}"
        SPLIT_PROTOCOL["train_booking_max"] = f"{train_book.max():%Y-%m-%d}"
        SPLIT_PROTOCOL["holdout_booking_min"] = f"{test_book.min():%Y-%m-%d}"
        SPLIT_PROTOCOL["holdout_booking_max"] = f"{test_book.max():%Y-%m-%d}"
    if train_chk is not None and test_chk is not None and len(train_chk) and len(test_chk):
        SPLIT_PROTOCOL["train_checkout_window"] = (
            f"{train_chk.min():%Y-%m-%d}..{train_chk.max():%Y-%m-%d}"
        )
        SPLIT_PROTOCOL["holdout_checkout_window"] = (
            f"{test_chk.min():%Y-%m-%d}..{test_chk.max():%Y-%m-%d}"
        )
        SPLIT_PROTOCOL["train_checkout_min"] = f"{train_chk.min():%Y-%m-%d}"
        SPLIT_PROTOCOL["train_checkout_max"] = f"{train_chk.max():%Y-%m-%d}"
        SPLIT_PROTOCOL["holdout_checkout_min"] = f"{test_chk.min():%Y-%m-%d}"
        SPLIT_PROTOCOL["holdout_checkout_max"] = f"{test_chk.max():%Y-%m-%d}"
    return dict(SPLIT_PROTOCOL)


def compute_split_audit(
    X_full: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    *,
    n_splits: int = 4,
    min_train_checkout_days: int = 365,
    groups: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build a complete structured audit of the holdout split and all CV folds."""
    holdout_info = record_split_protocol(X_train, X_test, X_full=X_full)
    cv_policy = (
        "booking_date_forward_chaining_with_checkout_embargo_and_burn_in"
        if int(min_train_checkout_days) > 0
        else "booking_date_forward_chaining_with_checkout_embargo"
    )
    holdout_info["cv_policy"] = cv_policy
    holdout_info["cv_n_splits"] = int(n_splits)
    holdout_info["min_train_checkout_days"] = int(min_train_checkout_days)
    SPLIT_PROTOCOL["cv_policy"] = cv_policy
    SPLIT_PROTOCOL["cv_n_splits"] = int(n_splits)
    SPLIT_PROTOCOL["min_train_checkout_days"] = int(min_train_checkout_days)

    cv_folds: list[dict[str, Any]] = []
    train_book = booking_dates_from_features(X_train)
    train_chk = checkout_dates_from_features(X_train)
    if train_book is not None and train_chk is not None:
        splitter = ForwardChainingSplit(
            train_book,
            n_splits=n_splits,
            checkout_dates=train_chk,
            min_train_checkout_days=min_train_checkout_days,
        )
        grp = groups if groups is not None else near_duplicate_groups(X_train)
        list(splitter.split(X_train, None, grp))
        cv_folds = list(splitter.last_fold_diagnostics_)
    return {"holdout": holdout_info, "cv_folds": cv_folds}


def write_split_audit_reports(
    audit: dict[str, Any],
    report_dir: str | Path,
) -> tuple[Path, Path]:
    """Write structured split audit JSON and CSV to *report_dir*."""
    out_dir = Path(report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "regression_split_audit.json"
    csv_path = out_dir / "regression_split_audit.csv"
    json_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    holdout = audit.get("holdout") or {}
    h_chk_span: int | None = None
    if holdout.get("train_checkout_min") and holdout.get("train_checkout_max"):
        h_chk_span = int(
            (
                pd.Timestamp(holdout["train_checkout_max"])
                - pd.Timestamp(holdout["train_checkout_min"])
            ).days
        )
    rows: list[dict[str, Any]] = [
        {
            "partition": "holdout",
            "cutoff_booking_date": holdout.get("cutoff_booking_date"),
            "pre_embargo_train_rows": holdout.get("pre_cutoff_train_rows"),
            "embargoed_train_rows": holdout.get("embargoed_train_rows"),
            "train_rows": holdout.get("train_rows"),
            "val_or_holdout_rows": holdout.get("holdout_rows"),
            "train_booking_min": holdout.get("train_booking_min"),
            "train_booking_max": holdout.get("train_booking_max"),
            "train_checkout_min": holdout.get("train_checkout_min"),
            "train_checkout_max": holdout.get("train_checkout_max"),
            "train_checkout_span_days": h_chk_span,
            "min_train_checkout_days": holdout.get("min_train_checkout_days"),
            "burn_in_applied": None,
            "val_booking_min": holdout.get("holdout_booking_min"),
            "val_booking_max": holdout.get("holdout_booking_max"),
            "val_checkout_min": holdout.get("holdout_checkout_min"),
            "val_checkout_max": holdout.get("holdout_checkout_max"),
        }
    ]
    for fold_info in audit.get("cv_folds") or []:
        rows.append(
            {
                "partition": f"cv_fold_{fold_info['fold']}",
                "cutoff_booking_date": fold_info.get("cutoff_booking_date"),
                "pre_embargo_train_rows": fold_info.get("pre_embargo_train_rows"),
                "embargoed_train_rows": fold_info.get("embargoed_train_rows"),
                "train_rows": fold_info.get("train_rows"),
                "val_or_holdout_rows": fold_info.get("val_rows"),
                "train_booking_min": fold_info.get("train_booking_min"),
                "train_booking_max": fold_info.get("train_booking_max"),
                "train_checkout_min": fold_info.get("train_checkout_min"),
                "train_checkout_max": fold_info.get("train_checkout_max"),
                "train_checkout_span_days": fold_info.get("train_checkout_span_days"),
                "min_train_checkout_days": fold_info.get("min_train_checkout_days"),
                "burn_in_applied": fold_info.get("burn_in_applied"),
                "val_booking_min": fold_info.get("val_booking_min"),
                "val_booking_max": fold_info.get("val_booking_max"),
                "val_checkout_min": fold_info.get("val_checkout_min"),
                "val_checkout_max": fold_info.get("val_checkout_max"),
            }
        )
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return json_path, csv_path


def build_pre_cutoff_pms_ledger(
    X_full: pd.DataFrame,
    X_test: pd.DataFrame,
) -> CausalBookingLedger | None:
    """Build a non-target PMS booking ledger strictly before the holdout cutoff.

    Includes all gross bookings (settled and in-flight) created strictly before
    ``min(X_test.booking_date)`` using ONLY non-target booking attributes.
    Holdout rows, ``ADR``, ``IsCanceled``, and post-booking fields are never
    included.
    """
    if X_full is None or X_test is None or len(X_test) == 0:
        return None
    full_book = booking_dates_from_features(X_full)
    test_book = booking_dates_from_features(X_test)
    if full_book is None or test_book is None:
        return None
    cutoff = pd.Timestamp(test_book.min())
    pre_mask = full_book < cutoff
    if not pre_mask.any():
        return None
    allowed = [
        c
        for c in (
            "ArrivalDateYear",
            "ArrivalDateMonth",
            "ArrivalDateDayOfMonth",
            "LeadTime",
            "ReservedRoomType",
            "MarketSegment",
        )
        if c in X_full.columns
    ]
    return build_causal_booking_ledger(X_full.loc[pre_mask, allowed])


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
        "DummyRegressor": lambda **kw: DummyRegressor(strategy="median"),
        "Ridge": lambda **kw: Ridge(**{"alpha": 100.0, "random_state": SEED, **kw}),
        "Lasso": lambda **kw: Lasso(**{"random_state": SEED, "max_iter": 5000, **kw}),
        "ElasticNet": lambda **kw: ElasticNet(**{"random_state": SEED, "max_iter": 5000, **kw}),
        "LinearSVR": lambda **kw: LinearSVR(**{"random_state": SEED, "max_iter": 5000, **kw}),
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

    def _log_trend_factory(
        stage2_builder: Callable[..., Any], stage2_name: str
    ) -> Callable[..., Any]:
        def _build(**kw: Any) -> LogTrendDetrendedRegressor:
            defaults: dict[str, Any] = {
                "stage2_estimator": stage2_builder(),
                "stage2_name": stage2_name,
                "trend_alpha": 5.0,
                "max_annual_log_slope": 0.25,
                "y_clip_quantile": 0.995,
            }
            defaults.update(kw)
            return LogTrendDetrendedRegressor(**defaults)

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

        def _log_xgb_l1_factory(**kw: Any) -> LogTargetRegressor:
            defaults: dict[str, Any] = {"y_clip_quantile": 0.995, "calib_mode": "l1_calib"}
            defaults.update(kw)
            return LogTargetRegressor(
                estimator=_xgb_model(
                    n_estimators=600,
                    learning_rate=0.04,
                    max_depth=6,
                    min_child_weight=20,
                    colsample_bytree=0.75,
                    subsample=0.85,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    objective="reg:absoluteerror",
                ),
                **defaults,
            )

        factories["XGBRegressor"] = lambda **kw: _xgb_model(**kw)
        factories["LogXGBRegressor"] = _log_xgb_factory
        factories["LogXGBL1Regressor"] = _log_xgb_l1_factory
        factories["LogXGBTE100Regressor"] = _log_xgb_factory
        factories["LogTrendXGBRegressor"] = _log_trend_factory(
            lambda: _xgb_model(
                n_estimators=600,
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
                objective="reg:squarederror",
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
        factories["LogTrendLGBMRegressor"] = _log_trend_factory(
            lambda: _lgbm_model(
                objective="regression_l1",
                n_estimators=600,
                learning_rate=0.04,
                num_leaves=45,
                min_child_samples=40,
                colsample_bytree=0.75,
                subsample=0.85,
                subsample_freq=1,
                reg_alpha=1.0,
                reg_lambda=5.0,
            ),
            "LGBMRegressor",
        )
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
            CatBoostRegressor,
            random_seed=SEED,
            loss_function="MAE",
            iterations=600,
            depth=6,
            learning_rate=0.05,
            thread_count=-1,
            verbose=0,
        )
        factories["LogTrendCatBoostRegressor"] = _log_trend_factory(
            lambda: CatBoostRegressor(
                random_seed=SEED,
                loss_function="MAE",
                iterations=600,
                depth=6,
                learning_rate=0.05,
                bootstrap_type="Bernoulli",
                thread_count=-1,
                verbose=0,
            ),
            "CatBoostRegressor",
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


def _estimator_accepts_sample_weight(est: Any) -> bool:
    """Return True if *est.fit* accepts a ``sample_weight`` keyword argument."""
    try:
        sig = inspect.signature(est.fit)
    except (TypeError, ValueError):
        return False
    return "sample_weight" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _fit_with_optional_sample_weight(
    est: Any,
    X: Any,
    y: Any,
    sample_weight: np.ndarray | None,
) -> Any:
    """Call ``est.fit(X, y, sample_weight=...)`` only when supported and provided."""
    if sample_weight is not None and _estimator_accepts_sample_weight(est):
        return est.fit(X, y, sample_weight=sample_weight)
    return est.fit(X, y)


class RecencyWeightedPipeline(Pipeline):
    """Pipeline applying fold-local exponential recency weights strictly during ``fit``."""

    def __init__(
        self,
        steps: list[tuple[str, Any]],
        *,
        memory: Any = None,
        verbose: bool = False,
        recency_half_life_days: float | None = None,
    ) -> None:
        super().__init__(steps=steps, memory=memory, verbose=verbose)
        self.recency_half_life_days = recency_half_life_days

    def fit(self, X: Any, y: Any = None, **params: Any) -> RecencyWeightedPipeline:
        fit_params = dict(params)
        if self.recency_half_life_days is not None and isinstance(X, pd.DataFrame) and self.steps:
            last_name, last_est = self.steps[-1]
            sw_key = f"{last_name}__sample_weight"
            if sw_key not in fit_params and _estimator_accepts_sample_weight(last_est):
                w = compute_recency_weights(X, self.recency_half_life_days)
                if w is not None:
                    fit_params[sw_key] = w
        return super().fit(X, y, **fit_params)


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

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: np.ndarray | None = None,
    ) -> WinsorizedTargetRegressor:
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
        self.estimator_ = _fit_with_optional_sample_weight(
            clone(self.estimator), X, y_clipped, sample_weight
        )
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
        use_otb: bool = True,
        use_season_priors: bool = True,
        booking_ledger: Any = None,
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
        self.use_otb = use_otb
        self.use_season_priors = use_season_priors
        self.booking_ledger = booking_ledger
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
            use_otb=self.use_otb,
            use_season_priors=self.use_season_priors,
            booking_ledger=self.booking_ledger,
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
        dates = booking_dates_from_features(frame)
        chk_dates = checkout_dates_from_features(frame)
        if dates is not None and dates.notna().all():
            order = np.argsort(dates.to_numpy(dtype="datetime64[ns]"), kind="mergesort")
        else:
            order = np.arange(n_rows)
        split_at = max(1, min(n_rows - 1, int(round(n_rows * (1.0 - self.val_fraction)))))
        tr_pos = order[:split_at]
        va_pos = order[split_at:]
        if dates is not None and dates.notna().all():
            cut_date = dates.iloc[order[split_at]]
            prefix_mask = np.array((dates < cut_date).to_numpy(), dtype=bool, copy=True)
            if chk_dates is not None and chk_dates.notna().all():
                prefix_mask &= (chk_dates < cut_date).to_numpy()
            prefix = np.where(prefix_mask)[0]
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
        use_otb: bool = True,
        use_season_priors: bool = True,
        booking_ledger: Any = None,
        recency_half_life_days: float | None = None,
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
        self.use_otb = use_otb
        self.use_season_priors = use_season_priors
        self.booking_ledger = booking_ledger
        self.recency_half_life_days = recency_half_life_days
        self.use_target_encoding_stage1 = use_target_encoding_stage1
        self.use_target_encoding_stage2 = use_target_encoding_stage2
        self.te_smoothing = te_smoothing
        self.y_clip_quantile = y_clip_quantile

    def fit(self, X: Any, y: Any) -> DetrendedGBDTRegressor:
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
            use_otb=self.use_otb,
            use_season_priors=self.use_season_priors,
            booking_ledger=self.booking_ledger,
            recency_half_life_days=self.recency_half_life_days,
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
            use_otb=self.use_otb,
            use_season_priors=self.use_season_priors,
            booking_ledger=self.booking_ledger,
            recency_half_life_days=self.recency_half_life_days,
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


def _stage1_cat_matrix(
    frame: pd.DataFrame,
    cols: list[str],
    ohe: Any | None = None,
) -> tuple[np.ndarray, Any]:
    """Encode Stage-1 main-effect categoricals cleanly."""
    from sklearn.preprocessing import OneHotEncoder

    if not cols:
        return np.empty((len(frame), 0), dtype="float64"), None
    norm = pd.DataFrame(index=frame.index)
    for col in cols:
        s = frame[col].astype("string").str.strip().fillna("__MISSING__")
        norm[col] = s.replace({"": "__MISSING__", "NULL": "__MISSING__"}).astype("object")
    if ohe is None:
        ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)
        return ohe.fit_transform(norm), ohe
    return ohe.transform(norm), ohe


def _fit_mae_multiplicative_scale(y_true: np.ndarray, raw_pred: np.ndarray) -> float:
    """Tune scalar ``c in [0.85, 1.15]`` minimizing training-fold unweighted MAE."""
    from scipy.optimize import minimize_scalar

    valid = np.isfinite(y_true) & np.isfinite(raw_pred) & (raw_pred > 0.0)
    if not valid.any():
        return 1.0
    yt = y_true[valid]
    rp = raw_pred[valid]
    res = minimize_scalar(
        lambda c: float(np.mean(np.abs(yt - c * rp))),
        bounds=(0.85, 1.15),
        method="bounded",
    )
    if res.success and np.isfinite(res.x):
        return float(np.clip(res.x, 0.85, 1.15))
    return 1.0


class LogTrendDetrendedRegressor(RegressorMixin, BaseEstimator):
    """Multiplicative YoY inflation detrending + Stage-2 L1 GBDT on log residuals.

    Stage 1 fits a regularized ``HuberRegressor`` on ``log1p(ADR)`` using
    ``years_since_start`` (slope clamped to ``[-max_annual_log_slope, +max_annual_log_slope]``),
    Fourier seasonal harmonics (orders 1-3), and main-effect room/segment/meal
    indicators strictly inside the post-embargo training fold. Stage 2 trains a
    GBDT to predict ``log1p(ADR) - log_trend_pred``, and predictions invert via
    ``calib_scale_ * expm1(log_trend_pred + residual_pred)`` with ``calib_scale_``
    calibrated on training-fold MAE.
    """

    def __init__(
        self,
        numeric_cols: list[str] | tuple[str, ...] | None = None,
        categorical_cols: list[str] | tuple[str, ...] | None = None,
        stage2_estimator: Any = None,
        stage2_name: str = "XGBRegressor",
        trend_alpha: float = 5.0,
        max_annual_log_slope: float = 0.25,
        y_clip_quantile: float | None = 0.995,
        recency_half_life_days: float | None = None,
        include_interactions: bool = True,
        use_otb: bool = True,
        use_season_priors: bool = True,
        booking_ledger: Any = None,
        use_target_encoding: bool = False,
        te_smoothing: float = 50.0,
        s2_n_estimators: int | None = None,
        s2_learning_rate: float | None = None,
        s2_max_depth: int | None = None,
        s2_num_leaves: int | None = None,
        s2_min_child_weight: int | None = None,
        s2_min_child_samples: int | None = None,
        s2_subsample: float | None = None,
        s2_colsample_bytree: float | None = None,
        s2_reg_alpha: float | None = None,
        s2_reg_lambda: float | None = None,
        s2_l2_leaf_reg: float | None = None,
        s2_objective: str | None = None,
        s2_iterations: int | None = None,
        s2_depth: int | None = None,
        s2_random_strength: float | None = None,
        s2_bootstrap_type: str | None = None,
        s2_loss_function: str | None = None,
    ) -> None:
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.stage2_estimator = stage2_estimator
        self.stage2_name = stage2_name
        self.trend_alpha = trend_alpha
        self.max_annual_log_slope = max_annual_log_slope
        self.y_clip_quantile = y_clip_quantile
        self.recency_half_life_days = recency_half_life_days
        self.include_interactions = include_interactions
        self.use_otb = use_otb
        self.use_season_priors = use_season_priors
        self.booking_ledger = booking_ledger
        self.use_target_encoding = use_target_encoding
        self.te_smoothing = te_smoothing
        self.s2_n_estimators = s2_n_estimators
        self.s2_learning_rate = s2_learning_rate
        self.s2_max_depth = s2_max_depth
        self.s2_num_leaves = s2_num_leaves
        self.s2_min_child_weight = s2_min_child_weight
        self.s2_min_child_samples = s2_min_child_samples
        self.s2_subsample = s2_subsample
        self.s2_colsample_bytree = s2_colsample_bytree
        self.s2_reg_alpha = s2_reg_alpha
        self.s2_reg_lambda = s2_reg_lambda
        self.s2_l2_leaf_reg = s2_l2_leaf_reg
        self.s2_objective = s2_objective
        self.s2_iterations = s2_iterations
        self.s2_depth = s2_depth
        self.s2_random_strength = s2_random_strength
        self.s2_bootstrap_type = s2_bootstrap_type
        self.s2_loss_function = s2_loss_function

    def _build_stage1_design(self, frame: pd.DataFrame, *, fit: bool) -> np.ndarray:
        arrival = arrival_dates_from_features(frame)
        if fit:
            self.trend_origin_ = (
                pd.Timestamp(arrival.min())
                if arrival is not None and arrival.notna().any()
                else None
            )
            self.stage1_cat_cols_ = [
                c
                for c in ("ReservedRoomType", "MarketSegment", "Meal")
                if c in frame.columns
            ]
        if arrival is not None and self.trend_origin_ is not None:
            years = (arrival - self.trend_origin_).dt.days.to_numpy(dtype="float64") / 365.25
            doy = arrival.dt.day_of_year.to_numpy(dtype="float64")
        else:
            years = np.zeros(len(frame), dtype="float64")
            doy = np.ones(len(frame), dtype="float64")

        cols = [years]
        for k in (1, 2, 3):
            cols.append(np.sin(2.0 * np.pi * k * doy / 366.0))
            cols.append(np.cos(2.0 * np.pi * k * doy / 366.0))
        num_design = np.column_stack(cols)
        if fit:
            cat_mat, ohe = _stage1_cat_matrix(frame, self.stage1_cat_cols_, ohe=None)
            self.stage1_ohe_ = ohe
        else:
            cat_mat, _ = _stage1_cat_matrix(
                frame, self.stage1_cat_cols_, ohe=self.stage1_ohe_
            )
        if cat_mat.shape[1]:
            return np.hstack([num_design, cat_mat])
        return num_design

    def _configure_stage2_estimator(self) -> Any:
        if self.stage2_estimator is not None:
            est = clone(self.stage2_estimator)
        else:
            factories = available_model_factories()
            if self.stage2_name in factories:
                est = factories[self.stage2_name]()
            else:
                est = HistGradientBoostingRegressor(
                    loss="absolute_error",
                    random_state=SEED,
                    categorical_features="from_dtype",
                )
        accepted = set(est.get_params(deep=False))
        overrides: dict[str, Any] = {}
        is_cat = "catboost" in type(est).__name__.lower() or "catboost" in self.stage2_name.lower()
        bootstrap_val = self.s2_bootstrap_type
        if is_cat and bootstrap_val is None and self.s2_subsample is not None:
            bootstrap_val = "Bernoulli"
        mapping = {
            ("iterations" if is_cat else "n_estimators"): (
                self.s2_iterations
                if (is_cat and self.s2_iterations is not None)
                else self.s2_n_estimators
            ),
            "learning_rate": self.s2_learning_rate,
            ("depth" if is_cat else "max_depth"): (
                self.s2_depth if (is_cat and self.s2_depth is not None) else self.s2_max_depth
            ),
            "num_leaves": self.s2_num_leaves,
            "min_child_weight": self.s2_min_child_weight,
            "min_child_samples": self.s2_min_child_samples,
            "subsample": self.s2_subsample,
            "colsample_bytree": self.s2_colsample_bytree,
            "reg_alpha": self.s2_reg_alpha,
            "reg_lambda": self.s2_reg_lambda,
            "l2_leaf_reg": self.s2_l2_leaf_reg,
            "random_strength": self.s2_random_strength,
            "bootstrap_type": bootstrap_val,
            ("loss_function" if is_cat else "objective"): (
                self.s2_loss_function
                if (is_cat and self.s2_loss_function is not None)
                else self.s2_objective
            ),
        }
        for key, val in mapping.items():
            if val is not None and key in accepted:
                overrides[key] = val
        if overrides:
            est.set_params(**overrides)
        return est

    def fit(self, X: Any, y: Any) -> LogTrendDetrendedRegressor:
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

        Z_tr = self._build_stage1_design(frame, fit=True)
        weights = compute_recency_weights(frame, self.recency_half_life_days)
        s1 = HuberRegressor(alpha=float(self.trend_alpha), max_iter=1000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                _fit_with_optional_sample_weight(s1, Z_tr, y_log, weights)
            except ValueError:
                s1 = Ridge(alpha=max(float(self.trend_alpha), 1.0))
                _fit_with_optional_sample_weight(s1, Z_tr, y_log, weights)
        slope_cap = max(float(self.max_annual_log_slope), 0.0)
        if hasattr(s1, "coef_") and len(s1.coef_) > 0:
            s1.coef_[0] = float(np.clip(s1.coef_[0], -slope_cap, slope_cap))
        self.stage1_ = s1

        log_trend_tr = np.asarray(self.stage1_.predict(Z_tr), dtype="float64")
        log_resid_tr = y_log - log_trend_tr

        s2_est = self._configure_stage2_estimator()
        self.stage2_ = make_pipeline(
            s2_est,
            num_cols,
            cat_cols,
            model_name=self.stage2_name,
            include_interactions=self.include_interactions,
            use_otb=self.use_otb,
            use_season_priors=self.use_season_priors,
            booking_ledger=self.booking_ledger,
            recency_half_life_days=self.recency_half_life_days,
            use_target_encoding=self.use_target_encoding,
            te_smoothing=self.te_smoothing,
        )
        self.stage2_.fit(frame, log_resid_tr)

        resid_pred_tr = np.asarray(self.stage2_.predict(frame), dtype="float64")
        raw_pred_tr = np.expm1(np.clip(log_trend_tr + resid_pred_tr, -20.0, 20.0))
        self.calib_scale_ = _fit_mae_multiplicative_scale(yt, raw_pred_tr)
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["stage1_", "stage2_", "calib_scale_"])
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        Z = self._build_stage1_design(frame, fit=False)
        log_trend = np.asarray(self.stage1_.predict(Z), dtype="float64")
        resid_pred = np.asarray(self.stage2_.predict(frame), dtype="float64")
        raw = np.expm1(np.clip(log_trend + resid_pred, -20.0, 20.0))
        return np.clip(float(self.calib_scale_) * raw, 0.0, None)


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

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: np.ndarray | None = None,
    ) -> LogTargetRegressor:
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
        self.estimator_ = _fit_with_optional_sample_weight(
            clone(self.estimator), X, y_log, sample_weight
        )
        pred_log = np.asarray(self.estimator_.predict(X), dtype="float64")
        self.scale_ = _fit_log_calibration(y_clip, y_log, pred_log, self.calib_mode)
        if hasattr(X, "shape") and len(X.shape) > 1:
            self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["estimator_", "scale_"])
        pred_log = np.asarray(self.estimator_.predict(X), dtype="float64")
        return _invert_log_prediction(pred_log, self.calib_mode, self.scale_)


def _xgb_search_space(t: Any) -> dict[str, Any]:
    obj = t.suggest_categorical("objective", ["reg:absoluteerror", "reg:squarederror"])
    return {
        "n_estimators": t.suggest_int("n_estimators", 200, 900, step=100),
        "max_depth": t.suggest_int("max_depth", 4, 9),
        "learning_rate": t.suggest_float("learning_rate", 0.015, 0.15, log=True),
        "subsample": t.suggest_float("subsample", 0.65, 1.0),
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.50, 1.0),
        "min_child_weight": t.suggest_int("min_child_weight", 5, 60),
        "reg_alpha": t.suggest_float("reg_alpha", 1e-3, 20.0, log=True),
        "reg_lambda": t.suggest_float("reg_lambda", 1e-2, 50.0, log=True),
        "objective": obj,
        "recency_half_life_days": t.suggest_categorical(
            "recency_half_life_days", [None, 180, 270, 365, 540]
        ),
    }


def _lgbm_search_space(t: Any) -> dict[str, Any]:
    obj = t.suggest_categorical("objective", ["regression_l1", "huber"])
    params: dict[str, Any] = {
        "n_estimators": t.suggest_int("n_estimators", 200, 900, step=100),
        "num_leaves": t.suggest_int("num_leaves", 20, 127),
        "learning_rate": t.suggest_float("learning_rate", 0.015, 0.15, log=True),
        "min_child_samples": t.suggest_int("min_child_samples", 15, 100),
        "subsample": t.suggest_float("subsample", 0.65, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.50, 1.0),
        "reg_alpha": t.suggest_float("reg_alpha", 1e-3, 20.0, log=True),
        "reg_lambda": t.suggest_float("reg_lambda", 1e-2, 50.0, log=True),
        "objective": obj,
        "recency_half_life_days": t.suggest_categorical(
            "recency_half_life_days", [None, 180, 270, 365, 540]
        ),
    }
    if obj == "huber":
        params["alpha"] = t.suggest_float("alpha", 5.0, 30.0)
    return params


def _catboost_search_space(t: Any) -> dict[str, Any]:
    return {
        "iterations": t.suggest_int("iterations", 300, 900, step=100),
        "depth": t.suggest_int("depth", 5, 8),
        "learning_rate": t.suggest_float("learning_rate", 0.02, 0.15, log=True),
        "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
        "random_strength": t.suggest_float("random_strength", 0.5, 5.0),
        "subsample": t.suggest_float("subsample", 0.65, 1.0),
        "bootstrap_type": "Bernoulli",
        "loss_function": "MAE",
        "recency_half_life_days": t.suggest_categorical(
            "recency_half_life_days", [None, 180, 270, 365, 540]
        ),
    }


def _log_trend_xgb_search_space(t: Any) -> dict[str, Any]:
    return {
        "trend_alpha": t.suggest_float("trend_alpha", 0.5, 50.0, log=True),
        "recency_half_life_days": t.suggest_categorical(
            "recency_half_life_days", [None, 180, 270, 365, 540]
        ),
        "s2_n_estimators": t.suggest_int("s2_n_estimators", 200, 800, step=100),
        "s2_learning_rate": t.suggest_float("s2_learning_rate", 0.015, 0.12, log=True),
        "s2_max_depth": t.suggest_int("s2_max_depth", 4, 8),
        "s2_min_child_weight": t.suggest_int("s2_min_child_weight", 5, 50),
        "s2_subsample": t.suggest_float("s2_subsample", 0.65, 1.0),
        "s2_colsample_bytree": t.suggest_float("s2_colsample_bytree", 0.50, 1.0),
        "s2_reg_alpha": t.suggest_float("s2_reg_alpha", 1e-2, 10.0, log=True),
        "s2_reg_lambda": t.suggest_float("s2_reg_lambda", 0.1, 20.0, log=True),
        "s2_objective": t.suggest_categorical(
            "s2_objective", ["reg:absoluteerror", "reg:squarederror"]
        ),
    }


def _log_trend_lgbm_search_space(t: Any) -> dict[str, Any]:
    return {
        "trend_alpha": t.suggest_float("trend_alpha", 0.5, 50.0, log=True),
        "recency_half_life_days": t.suggest_categorical(
            "recency_half_life_days", [None, 180, 270, 365, 540]
        ),
        "s2_n_estimators": t.suggest_int("s2_n_estimators", 200, 800, step=100),
        "s2_learning_rate": t.suggest_float("s2_learning_rate", 0.015, 0.12, log=True),
        "s2_num_leaves": t.suggest_int("s2_num_leaves", 20, 95),
        "s2_min_child_samples": t.suggest_int("s2_min_child_samples", 15, 80),
        "s2_subsample": t.suggest_float("s2_subsample", 0.65, 1.0),
        "s2_colsample_bytree": t.suggest_float("s2_colsample_bytree", 0.50, 1.0),
        "s2_reg_alpha": t.suggest_float("s2_reg_alpha", 1e-2, 10.0, log=True),
        "s2_reg_lambda": t.suggest_float("s2_reg_lambda", 0.1, 20.0, log=True),
        "s2_objective": t.suggest_categorical("s2_objective", ["regression_l1", "huber"]),
    }


def _log_trend_catboost_search_space(t: Any) -> dict[str, Any]:
    return {
        "trend_alpha": t.suggest_float("trend_alpha", 0.5, 50.0, log=True),
        "recency_half_life_days": t.suggest_categorical(
            "recency_half_life_days", [None, 180, 270, 365, 540]
        ),
        "s2_iterations": t.suggest_int("s2_iterations", 300, 800, step=100),
        "s2_depth": t.suggest_int("s2_depth", 5, 8),
        "s2_learning_rate": t.suggest_float("s2_learning_rate", 0.02, 0.12, log=True),
        "s2_l2_leaf_reg": t.suggest_float("s2_l2_leaf_reg", 1.0, 30.0, log=True),
        "s2_random_strength": t.suggest_float("s2_random_strength", 0.5, 5.0),
        "s2_subsample": t.suggest_float("s2_subsample", 0.65, 1.0),
        "s2_bootstrap_type": "Bernoulli",
        "s2_loss_function": "MAE",
    }


def _log_xgb_search_space(t: Any) -> dict[str, Any]:
    return {
        "calib_mode": t.suggest_categorical("calib_mode", ["duan", "l1_calib", "median"]),
        "y_clip_quantile": t.suggest_categorical("y_clip_quantile", [0.99, 0.995, 0.999, None]),
        "recency_half_life_days": t.suggest_categorical(
            "recency_half_life_days", [None, 180, 270, 365, 540]
        ),
        "estimator__objective": t.suggest_categorical(
            "estimator__objective", ["reg:squarederror", "reg:absoluteerror"]
        ),
        "estimator__n_estimators": t.suggest_int("estimator__n_estimators", 300, 1000, step=100),
        "estimator__max_depth": t.suggest_int("estimator__max_depth", 4, 9),
        "estimator__learning_rate": t.suggest_float(
            "estimator__learning_rate", 0.015, 0.12, log=True
        ),
        "estimator__min_child_weight": t.suggest_int("estimator__min_child_weight", 5, 60),
        "estimator__subsample": t.suggest_float("estimator__subsample", 0.65, 1.0),
        "estimator__colsample_bytree": t.suggest_float("estimator__colsample_bytree", 0.50, 1.0),
        "estimator__reg_alpha": t.suggest_float("estimator__reg_alpha", 1e-3, 20.0, log=True),
        "estimator__reg_lambda": t.suggest_float("estimator__reg_lambda", 1e-2, 50.0, log=True),
    }


def _log_lgbm_search_space(t: Any) -> dict[str, Any]:
    obj = t.suggest_categorical("estimator__objective", ["regression", "regression_l1", "huber"])
    params: dict[str, Any] = {
        "calib_mode": t.suggest_categorical("calib_mode", ["duan", "l1_calib", "median"]),
        "y_clip_quantile": t.suggest_categorical("y_clip_quantile", [0.99, 0.995, 0.999, None]),
        "recency_half_life_days": t.suggest_categorical(
            "recency_half_life_days", [None, 180, 270, 365, 540]
        ),
        "estimator__objective": obj,
        "estimator__n_estimators": t.suggest_int("estimator__n_estimators", 300, 1000, step=100),
        "estimator__num_leaves": t.suggest_int("estimator__num_leaves", 20, 127),
        "estimator__learning_rate": t.suggest_float(
            "estimator__learning_rate", 0.015, 0.12, log=True
        ),
        "estimator__min_child_samples": t.suggest_int("estimator__min_child_samples", 15, 100),
        "estimator__subsample": t.suggest_float("estimator__subsample", 0.65, 1.0),
        "estimator__subsample_freq": 1,
        "estimator__colsample_bytree": t.suggest_float("estimator__colsample_bytree", 0.50, 1.0),
        "estimator__reg_alpha": t.suggest_float("estimator__reg_alpha", 1e-3, 20.0, log=True),
        "estimator__reg_lambda": t.suggest_float("estimator__reg_lambda", 1e-2, 50.0, log=True),
    }
    if obj == "huber":
        params["estimator__alpha"] = t.suggest_float("estimator__alpha", 0.15, 1.0)
    return params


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
        "alpha": t.suggest_float("alpha", 0.1, 50.0, log=True),
        "epsilon": t.suggest_float("epsilon", 1.05, 2.0),
        "recency_half_life_days": t.suggest_categorical(
            "recency_half_life_days", [None, 180, 270, 365, 540]
        ),
    },
    "HistGradientBoostingRegressor": lambda t: {
        "max_iter": t.suggest_int("max_iter", 150, 600, step=50),
        "learning_rate": t.suggest_float("learning_rate", 0.02, 0.15, log=True),
        "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 15, 95),
        "min_samples_leaf": t.suggest_int("min_samples_leaf", 15, 80),
        "l2_regularization": t.suggest_float("l2_regularization", 1e-6, 10.0, log=True),
        "recency_half_life_days": t.suggest_categorical(
            "recency_half_life_days", [None, 180, 270, 365, 540]
        ),
    },
    "XGBRegressor": _xgb_search_space,
    "LogXGBRegressor": _log_xgb_search_space,
    "LogXGBTE100Regressor": _log_xgb_search_space,
    "LGBMRegressor": _lgbm_search_space,
    "LogLGBMRegressor": _log_lgbm_search_space,
    "CatBoostRegressor": _catboost_search_space,
    "LogTrendXGBRegressor": _log_trend_xgb_search_space,
    "LogTrendLGBMRegressor": _log_trend_lgbm_search_space,
    "LogTrendCatBoostRegressor": _log_trend_catboost_search_space,
    "TrendResidualRegressor": lambda t: {
        "alpha": t.suggest_float("alpha", 1e-2, 100.0, log=True),
        "n_estimators": t.suggest_int("n_estimators", 100, 400, step=50),
        "learning_rate": t.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 15, 63),
    },
    # PCA component search (float = fraction of variance)
    "PCA": lambda t: {"n_components": t.suggest_float("n_components", 0.50, 0.99, step=0.05)},
    # SelectKBest k selection
    "SelectKBest": lambda t: {"k": t.suggest_int("k", 5, min(50, 200))},  # capped at reasonable max
}

# Families selected for Optuna tuning by default.
TUNING_ORDER = (
    "LogLGBMRegressor",
    "LogXGBTE100Regressor",
    "LogXGBRegressor",
    "LogTrendXGBRegressor",
    "LogTrendLGBMRegressor",
    "LogTrendCatBoostRegressor",
    "XGBRegressor",
    "LGBMRegressor",
    "CatBoostRegressor",
    "HistGradientBoostingRegressor",
    "HuberRegressor",
    "LinearSVR",
    "Ridge",
)

#: Families never tuned by default (baseline score only).
NEVER_TUNE_BY_DEFAULT = frozenset({"DummyRegressor", "TrendResidualRegressor"})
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
    # Guarantee diverse core families are offered tuning when scored.
    required_families = (
        "LogLGBMRegressor",
        "LogXGBTE100Regressor",
        "XGBRegressor",
        "LGBMRegressor",
        "CatBoostRegressor",
        "HistGradientBoostingRegressor",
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
    """Hold out the latest ~20% of bookings by ``booking_date`` with checkout embargo.

    Uses ``booking_date = arrival_date - LeadTime`` for the chronological cutoff
    (all rows sharing the cutoff booking day stay together in holdout) and
    embargoes training rows whose ``checkout_date >= holdout_booking_cutoff``
    because final ADR is settled at checkout. Preserves both exact-duplicate
    and near-duplicate booking-key group isolation across the boundary.

    Frames without complete date/stay columns (minimal synthetic fixtures) fall
    back to the deterministic grouped-random holdout.
    """
    set_global_seed(seed)

    groups = near_duplicate_groups(X)
    exact_groups = duplicate_groups(X)
    book_dates = booking_dates_from_features(X)
    chk_dates = checkout_dates_from_features(X)
    train_idx, test_idx = group_holdout_indices(
        groups,
        test_size=test_size,
        seed=seed,
        y=y,
        dates=book_dates,
        checkout_dates=chk_dates,
    )
    # Automated split-first guarantee: no near-duplicate or exact-duplicate
    # group may straddle the training set and the holdout.
    assert_disjoint_splits(
        groups[train_idx], groups[test_idx], label_a="train", label_b="holdout"
    )
    assert_disjoint_splits(
        exact_groups[train_idx],
        exact_groups[test_idx],
        label_a="train (exact)",
        label_b="holdout (exact)",
    )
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

    def fit(
        self,
        X: Any,
        y: Any = None,
        sample_weight: np.ndarray | None = None,
    ) -> _CatBoostCategoricalFit:
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
        cat_idx = [i for i, c in enumerate(frame.columns) if str(c).startswith("cat__")]
        self.model_ = clone(self.model)
        try:
            self.model_.set_params(cat_features=cat_idx)
        except Exception:
            pass
        if sample_weight is not None:
            self.model_.fit(frame, y, sample_weight=sample_weight)
        else:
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
    use_otb: bool = True,
    use_season_priors: bool = True,
    booking_ledger: Any = None,
    use_target_encoding: bool = False,
    target_encoded_cols: tuple[str, ...] = TARGET_ENCODED_COLUMNS,
    te_smoothing: float = 50.0,
) -> tuple[list[tuple[str, Any]], list[str], list[str]]:
    """Construct fold-local feature engineering, OTB, prior, TE, and prep steps."""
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
    if use_otb:
        steps.append(
            (
                "otb_pace",
                CausalBookingPaceTransformer(
                    booking_ledger=booking_ledger,
                    enabled=True,
                ),
            )
        )
        numeric_cols = list(dict.fromkeys([*numeric_cols, *OTB_FEATURE_COLUMNS]))
    if use_season_priors:
        steps.append(("season_priors", SettledSeasonPriorTransformer(enabled=True)))
        numeric_cols = list(
            dict.fromkeys([*numeric_cols, *SETTLED_PRIOR_FEATURE_COLUMNS])
        )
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
    use_otb: bool = True,
    use_season_priors: bool = True,
    booking_ledger: Any = None,
    recency_half_life_days: float | None = None,
    use_target_encoding: bool = False,
    target_encoded_cols: tuple[str, ...] = TARGET_ENCODED_COLUMNS,
    te_smoothing: float = 50.0,
) -> Pipeline:
    """Wrap *model* behind a leakage-free preprocessor inside one ``Pipeline``.

    The ``FeatureEngineeringTransformer`` is placed as the first step so that
    all feature engineering (sin/cos encodings, log-LeadTime, domain features,
    non-calendar categorical interactions), causal OTB booking-pace features,
    settled-checkout seasonal priors, and optional ``FoldSafeTargetEncoder``
    statistics are fit strictly inside each CV fold.

    Raw-DataFrame hybrid wrappers (``DetrendedGBDTRegressor``,
    ``LogTrendDetrendedRegressor``, and ``ChronologicalEarlyStoppingXGB``)
    construct their own fold-local pipelines internally and are wrapped directly
    without double transformation.
    """
    if isinstance(
        model,
        (DetrendedGBDTRegressor, LogTrendDetrendedRegressor, ChronologicalEarlyStoppingXGB),
    ):
        updated = clone(model)
        if hasattr(updated, "use_otb"):
            updated.set_params(use_otb=use_otb)
        if hasattr(updated, "use_season_priors"):
            updated.set_params(use_season_priors=use_season_priors)
        if hasattr(updated, "booking_ledger") and booking_ledger is not None:
            updated.set_params(booking_ledger=booking_ledger)
        if (
            hasattr(updated, "recency_half_life_days")
            and recency_half_life_days is not None
            and getattr(updated, "recency_half_life_days", None) is None
        ):
            updated.set_params(recency_half_life_days=recency_half_life_days)
        return Pipeline(steps=[("regressor", updated)])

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
        use_otb=use_otb,
        use_season_priors=use_season_priors,
        booking_ledger=booking_ledger,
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
    if recency_half_life_days is not None and float(recency_half_life_days) > 0.0:
        return RecencyWeightedPipeline(
            steps=steps,
            recency_half_life_days=float(recency_half_life_days),
        )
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


def _forward_chaining_splitter(
    dates: pd.Series,
    n_splits: int,
    *,
    checkout_dates: pd.Series | None = None,
    min_train_checkout_days: int = 365,
) -> Any:
    """Return a booking-date forward-chaining splitter instance."""
    return ForwardChainingSplit(
        dates,
        n_splits=n_splits,
        checkout_dates=checkout_dates,
        min_train_checkout_days=min_train_checkout_days,
    )


def cross_validate_pipeline(
    pipeline: Any,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 4,
    seed: int = SEED,
    groups: Any | None = None,
    *,
    min_train_checkout_days: int = 365,
    trial: Any = None,
) -> tuple[dict[str, float], np.ndarray]:
    """Run leakage-free booking-date CV; return aggregated metrics and OOF predictions.

    When booking-date and checkout-date columns are present, folds are
    expanding chronological windows keyed strictly on ``booking_date`` with a
    checkout label-availability embargo (``train_k.booking_date < t_k`` AND
    ``train_k.checkout_date < t_k``) and optional 12-month seasonality burn-in.
    Otherwise falls back to grouped K-fold.
    """
    book_dates = booking_dates_from_features(X)
    chk_dates = checkout_dates_from_features(X)
    if book_dates is not None:
        splitter: Any = ForwardChainingSplit(
            book_dates,
            n_splits=n_splits,
            checkout_dates=chk_dates,
            min_train_checkout_days=min_train_checkout_days,
        )
    else:
        splitter = get_cv_splitter(
            "regression", n_splits=n_splits, seed=seed, group_aware=groups is not None
        )

    exact_groups = duplicate_groups(X) if isinstance(X, pd.DataFrame) else None
    fold_metrics: list[dict[str, float]] = []
    oof = np.full(len(X), np.nan, dtype="float64")

    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(X, y, groups)):
        if groups is not None:
            assert_disjoint_splits(
                np.asarray(groups)[train_idx],
                np.asarray(groups)[val_idx],
                label_a="training fold",
                label_b="validation fold",
            )
        if exact_groups is not None:
            assert_disjoint_splits(
                exact_groups[train_idx],
                exact_groups[val_idx],
                label_a="training fold (exact)",
                label_b="validation fold (exact)",
            )
        fold_pipeline = clone(pipeline)
        fold_pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = np.asarray(fold_pipeline.predict(X.iloc[val_idx]), dtype="float64")
        oof[val_idx] = pred
        fold_metrics.append(regression_metrics(y.iloc[val_idx], pred))
        if trial is not None:
            running_mae = float(np.nanmean([m["mae"] for m in fold_metrics]))
            trial.report(running_mae, step=fold_idx)
            if trial.should_prune():
                import optuna

                raise optuna.TrialPruned()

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


def _call_cross_validate(
    pipeline: Any,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int,
    seed: int,
    *,
    groups: Any | None = None,
    min_train_checkout_days: int = 365,
    trial: Any = None,
) -> tuple[dict[str, float], np.ndarray]:
    """Invoke ``cross_validate_pipeline`` safely even when monkeypatched in tests."""
    try:
        params = inspect.signature(cross_validate_pipeline).parameters
    except (TypeError, ValueError):
        params = {}
    kw: dict[str, Any] = {"groups": groups}
    if "min_train_checkout_days" in params:
        kw["min_train_checkout_days"] = min_train_checkout_days
    if "trial" in params and trial is not None:
        kw["trial"] = trial
    return cross_validate_pipeline(pipeline, X, y, n_splits, seed, **kw)


def _coerce_mlflow_param(raw: Any) -> Any:
    """Convert MLflow stringified hyperparameter values back to Python primitives."""
    if not isinstance(raw, str):
        return raw
    stripped = raw.strip()
    if stripped in {"None", "null"}:
        return None
    if stripped == "True":
        return True
    if stripped == "False":
        return False
    try:
        return int(stripped)
    except ValueError:
        pass
    try:
        return float(stripped)
    except ValueError:
        return raw


def _load_completed_stage_runs(mlflow_uri: str, stage: str) -> dict[str, dict[str, Any]]:
    """Return best finished non-trial MLflow runs keyed by model name for resume."""
    try:
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=mlflow_uri)
        exp_id = os.getenv("MLFLOW_EXPERIMENT_ID")
        if not exp_id:
            exp = client.get_experiment_by_name("hotel-booking-regression")
            if exp is None:
                return {}
            exp_id = exp.experiment_id
        runs = client.search_runs(experiment_ids=[str(exp_id)], max_results=1000)
    except Exception:
        return {}

    reused: dict[str, dict[str, Any]] = {}
    for run in runs:
        if getattr(run.info, "status", None) != "FINISHED":
            continue
        if getattr(run.info, "lifecycle_stage", "active") != "active":
            continue
        tags = dict(run.data.tags or {})
        if tags.get("is_trial") == "true" or tags.get("stage") != stage:
            continue
        metrics = dict(run.data.metrics or {})
        mae = metrics.get("mae_cv_mean")
        if mae is None or not np.isfinite(float(mae)):
            continue
        model_name = str(
            tags.get("model_name") or (run.data.params or {}).get("model") or ""
        ).strip()
        if not model_name:
            continue

        raw_params: dict[str, Any] = {}
        hp_tag = tags.get("hyperparameters")
        if hp_tag:
            try:
                loaded = json.loads(hp_tag)
                if isinstance(loaded, dict):
                    raw_params = loaded
            except Exception:
                raw_params = {}
        if not raw_params:
            raw_params = {k: _coerce_mlflow_param(v) for k, v in (run.data.params or {}).items()}

        cv_metrics = {
            k: float(v) for k, v in metrics.items() if "_cv_" in k and np.isfinite(float(v))
        }
        test_metrics = {
            k: float(v)
            for k, v in metrics.items()
            if k in {"mae", "rmse", "medae", "r2", "mape", "p95_abs_error", "max_abs_error"}
            and np.isfinite(float(v))
        }
        in_sample_metrics = {
            k.removeprefix("in_sample_"): float(v)
            for k, v in metrics.items()
            if k.startswith("in_sample_") and np.isfinite(float(v))
        }
        entry = {
            "run_id": run.info.run_id,
            "model_family": str(tags.get("model_family") or model_family_from_name(model_name)),
            "params": raw_params,
            "cv_metrics": cv_metrics,
            "test_metrics": test_metrics,
            "in_sample_metrics": in_sample_metrics,
            "pipeline": None,
            "n_trials": int(round(float(metrics.get("n_trials", 0)))),
            "promotion": str(raw_params.get("promotion", "default")),
            "_start_time": int(getattr(run.info, "start_time", 0) or 0),
        }
        prev = reused.get(model_name)
        if prev is None or (
            float(cv_metrics["mae_cv_mean"]),
            -entry["_start_time"],
        ) < (
            float(prev["cv_metrics"]["mae_cv_mean"]),
            -int(prev["_start_time"]),
        ):
            reused[model_name] = entry

    for entry in reused.values():
        entry.pop("_start_time", None)
    return reused


def _instantiate_model_with_recency(
    factory: Callable[..., Any],
    params: dict[str, Any] | None,
    default_half_life: float | None = None,
) -> tuple[Any, float | None]:
    """Instantiate a factory while applying top-level & nested (``estimator__*``) kwargs."""
    raw = dict(params or {})
    hl = raw.pop("recency_half_life_days", default_half_life)
    probe = factory()
    accepted = set(probe.get_params(deep=False))
    deep_accepted = set(probe.get_params(deep=True))
    model_kw = {k: v for k, v in raw.items() if k in accepted}
    nested_kw = {
        k: v
        for k, v in raw.items()
        if k not in accepted and "__" in k and k in deep_accepted
    }
    if (
        "recency_half_life_days" in accepted
        and params is not None
        and "recency_half_life_days" in params
    ):
        model_kw["recency_half_life_days"] = hl
    est = factory(**model_kw)
    if nested_kw:
        est.set_params(**nested_kw)
    return est, hl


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
    n_splits: int = 4,
    seed: int = SEED,
    groups: Any | None = None,
    cv_only: bool = False,
    *,
    min_train_checkout_days: int = 365,
    use_otb: bool = True,
    use_season_priors: bool = True,
    booking_ledger: Any = None,
    recency_half_life_days: float | None = None,
    resume: bool = False,
) -> dict[str, dict[str, Any]]:
    """Train every candidate model with default parameters and log each run."""
    models = models if models is not None else available_model_factories()
    numeric_cols, categorical_cols = split_feature_types(X_train, feature_cols)
    completed = (
        _load_completed_stage_runs(mlflow_uri, ExperimentStage.BASELINE.value)
        if resume
        else {}
    )
    results: dict[str, dict[str, Any]] = {}

    for model_name, factory in models.items():
        if model_name in completed:
            reused = completed[model_name]
            reused_cv = reused["cv_metrics"]
            results[model_name] = {
                "run_id": reused["run_id"],
                "model_family": reused["model_family"],
                "params": clean_params(reused["params"]),
                "cv_metrics": reused_cv,
                "test_metrics": {} if cv_only else reused["test_metrics"],
                "in_sample_metrics": reused["in_sample_metrics"],
                "pipeline": None,
            }
            print(
                f"[baseline] {model_name} [resume] reused run {reused['run_id']} | "
                f"CV MAE {reused_cv['mae_cv_mean']:.3f} ± {reused_cv.get('mae_cv_std', 0.0):.3f}"
            )
            continue
        print(f"[baseline] {model_name}")
        try:
            model = factory()
            pipeline = make_pipeline(
                model,
                numeric_cols,
                categorical_cols,
                use_pca=False,
                use_select_k=False,
                model_name=model_name,
                use_otb=use_otb,
                use_season_priors=use_season_priors,
                booking_ledger=booking_ledger,
                recency_half_life_days=recency_half_life_days,
            )

            started = time.time()
            cv_summary, _ = _call_cross_validate(
                pipeline,
                X_train,
                y_train,
                n_splits,
                seed,
                groups=groups,
                min_train_checkout_days=min_train_checkout_days,
            )
            pipeline.fit(X_train, y_train)
            train_time = time.time() - started

            # In-sample fit quality. Diagnostics only: it is measured on the
            # rows the model was fitted on, so it is not comparable with CV or
            # the holdout and is never used for selection (audit M8).
            in_sample_metrics = compute_train_metrics(pipeline, X_train, y_train)

            if cv_only:
                inference_time = 0.0
                test_metrics: dict[str, float] = {}
            else:
                started = time.time()
                predictions = pipeline.predict(X_test)
                inference_time = time.time() - started
                # Scored once, on the unmodified holdout population.
                test_metrics = regression_metrics(y_test, predictions)

            params = _safe_model_params(model_name, model)
            params.update(
                {
                    "use_otb": use_otb,
                    "use_season_priors": use_season_priors,
                    "recency_half_life_days": recency_half_life_days,
                }
            )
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
            if cv_only:
                print(
                    f"  CV MAE {cv_summary['mae_cv_mean']:.3f} ± {cv_summary['mae_cv_std']:.3f}"
                    " | holdout SEALED (--cv-only)"
                )
            else:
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
    tuning_folds: int = 4,
    cv_folds: int = 4,
    seed: int = SEED,
    groups: Any | None = None,
    use_pca: bool = False,
    n_components: float | int = 0.95,
    use_select_k: bool = False,
    k: int = 20,
    baseline_cv_mae: dict[str, float] | None = None,
    cv_only: bool = False,
    *,
    min_train_checkout_days: int = 365,
    use_otb: bool = True,
    use_season_priors: bool = True,
    booking_ledger: Any = None,
    recency_half_life_days: float | None = None,
    resume: bool = False,
) -> dict[str, dict[str, Any]]:
    """Tune the top families with Optuna, minimizing CV MAE.

    Each study objective evaluates a full leakage-free CV pipeline, so
    preprocessing never sees the validation fold. The promoted run (parent
    MLflow run) is refit on the full training set after the study.
    """
    factories = available_model_factories()
    # Use all TUNING_ORDER models (no arbitrary truncation)
    candidates = [name for name in (model_names or TUNING_ORDER) if name in factories]
    numeric_cols, categorical_cols = split_feature_types(X_train, feature_cols)
    completed = (
        _load_completed_stage_runs(mlflow_uri, ExperimentStage.OPTIMIZED.value)
        if resume
        else {}
    )
    _art_raw = str(artifact_root or "")
    if _art_raw.startswith("file://"):
        _art_raw = _art_raw.removeprefix("file://")
    optuna_storage_uri = (
        f"sqlite:///{(Path(_art_raw).parent / 'optuna_studies.db').resolve()}"
        if _art_raw and "://" not in _art_raw
        else None
    )
    results: dict[str, dict[str, Any]] = {}

    def _guard_pipeline(params: dict[str, Any], name: str) -> Pipeline:
        model_obj, hl = _instantiate_model_with_recency(
            factory_for(name), params, recency_half_life_days
        )
        return make_pipeline(
            model_obj,
            numeric_cols,
            categorical_cols,
            use_pca=use_pca,
            n_components=n_components if use_pca else 0.95,
            use_select_k=use_select_k,
            k=k if use_select_k else 20,
            model_name=name,
            use_otb=use_otb,
            use_season_priors=use_season_priors,
            booking_ledger=booking_ledger,
            recency_half_life_days=hl,
        )

    def factory_for(name: str) -> Callable[..., Any]:
        return factories[name]

    for model_name in candidates:
        if model_name in completed:
            reused = completed[model_name]
            reused_cv = reused["cv_metrics"]
            reused_promotion = reused.get("promotion", "default")
            if reused_promotion == "tuned":
                deep_accepted = set(factories[model_name]().get_params(deep=True))
                reused_best = {
                    k: v
                    for k, v in _constructor_params(reused["params"]).items()
                    if k == "recency_half_life_days" or k in deep_accepted
                }
            else:
                reused_best = {}
            results[model_name] = {
                "run_id": reused["run_id"],
                "model_family": reused["model_family"],
                "params": clean_params(reused["params"]),
                "best_params": reused_best,
                "cv_metrics": reused_cv,
                "test_metrics": {} if cv_only else reused["test_metrics"],
                "pipeline": None,
                "n_trials": reused["n_trials"],
                "promotion": reused_promotion,
            }
            print(
                f"[tune] {model_name} [resume] reused run {reused['run_id']} | "
                f"CV MAE {reused_cv['mae_cv_mean']:.3f} ± {reused_cv.get('mae_cv_std', 0.0):.3f}"
            )
            continue
        if model_name not in TUNING_SPACES:
            print(f"[tune] skipping {model_name}: no search space registered")
            continue

        print(f"[tune] {model_name} ({n_trials} trials, {tuning_folds}-fold CV)")
        factory = factories[model_name]
        space = TUNING_SPACES[model_name]

        def objective(trial: Any, _X: Any = None, _y: Any = None) -> float:
            params = space(trial)
            model_obj, hl = _instantiate_model_with_recency(
                factory, params, recency_half_life_days
            )
            pipeline = make_pipeline(
                model_obj,
                numeric_cols,
                categorical_cols,
                use_pca=use_pca,
                model_name=model_name,
                n_components=n_components if use_pca else 0.95,
                use_select_k=use_select_k,
                k=k if use_select_k else 20,
                use_otb=use_otb,
                use_season_priors=use_season_priors,
                booking_ledger=booking_ledger,
                recency_half_life_days=hl,
            )

            summary, _ = _call_cross_validate(
                pipeline,
                X_train,
                y_train,
                tuning_folds,
                seed,
                groups=groups,
                min_train_checkout_days=min_train_checkout_days,
                trial=trial,
            )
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
            estimator_fn=lambda trial, _f=factory, _s=space: _instantiate_model_with_recency(
                _f, _s(trial), recency_half_life_days
            )[0],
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

            tuned_summary, _ = _call_cross_validate(
                _guard_pipeline(dict(tuning.best_params), model_name),
                X_train,
                y_train,
                cv_folds,
                seed,
                groups=groups,
                min_train_checkout_days=min_train_checkout_days,
            )
            default_summary, _ = _call_cross_validate(
                _guard_pipeline({}, model_name),
                X_train,
                y_train,
                cv_folds,
                seed,
                groups=groups,
                min_train_checkout_days=min_train_checkout_days,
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
                f"  {cv_folds}-fold guard CV MAE tuned {tuned_summary['mae_cv_mean']:.3f} vs "
                f"default {default_summary['mae_cv_mean']:.3f}"
                + (f" vs baseline {baseline_mae:.3f}" if baseline_mae is not None else "")
                + f" -> promoting {promotion}"
            )

            best_model, best_hl = _instantiate_model_with_recency(
                factory, chosen_params, recency_half_life_days
            )
            pipeline = make_pipeline(
                best_model,
                numeric_cols,
                categorical_cols,
                use_pca=use_pca,
                model_name=model_name,
                n_components=n_components if use_pca else 0.95,
                use_select_k=use_select_k,
                k=k if use_select_k else 20,
                use_otb=use_otb,
                use_season_priors=use_season_priors,
                booking_ledger=booking_ledger,
                recency_half_life_days=best_hl,
            )

            started = time.time()
            cv_summary, _ = _call_cross_validate(
                pipeline,
                X_train,
                y_train,
                cv_folds,
                seed,
                groups=groups,
                min_train_checkout_days=min_train_checkout_days,
            )
            pipeline.fit(X_train, y_train)
            train_time = time.time() - started

            if cv_only:
                inference_time = 0.0
                test_metrics: dict[str, float] = {}
            else:
                started = time.time()
                predictions = pipeline.predict(X_test)
                inference_time = time.time() - started
                test_metrics = regression_metrics(y_test, predictions)
            in_sample_metrics = compute_train_metrics(pipeline, X_train, y_train)

            tracker.log_params(
                clean_params(
                    {
                        **SPLIT_PROTOCOL,
                        "model": model_name,
                        "promotion": promotion,
                        "use_otb": use_otb,
                        "use_season_priors": use_season_priors,
                        **chosen_params,
                    }
                )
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
        if cv_only:
            print(
                f"  best CV MAE {tuning.best_score:.3f} | promoted CV "
                f"{cv_summary['mae_cv_mean']:.3f} | holdout SEALED (--cv-only)"
            )
        else:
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
    """Coarse diversity bucket for ensemble base selection."""
    low = name.lower()
    if low.startswith("logtrend"):
        if "catboost" in low:
            return "log_trend_catboost"
        if "lgbm" in low or "lightgbm" in low:
            return "log_trend_lgbm"
        return "log_trend_xgb"
    if "detrended" in low:
        return "detrended_hybrid"
    linear_keys = ("trend", "huber", "linearsvr", "ridge", "lasso", "elastic")
    if any(k in low for k in linear_keys):
        return "linear_trend"
    gbdt_keys = ("lightgbm", "lgbm", "xgboost", "xgb", "histgradient", "catboost", "gbdt")
    if low.startswith("log") and any(k in low for k in gbdt_keys):
        if "catboost" in low:
            return "log_catboost"
        if "lgbm" in low or "lightgbm" in low:
            return "log_lgbm"
        return "log_xgb"
    if "catboost" in low:
        return "catboost"
    if "lgbm" in low or "lightgbm" in low:
        return "lgbm"
    if "xgb" in low:
        return "xgb"
    if "histgradient" in low:
        return "histgradient"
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
    {
        "model",
        "promotion",
        "status",
        "n_splits",
        "cv_only",
        "locked_model",
        "split_policy",
        "cv_policy",
        "cv_n_splits",
        "min_train_checkout_days",
        "use_otb",
        "use_season_priors",
        "grouping",
        "data_rows",
        "pre_cutoff_train_rows",
        "embargoed_train_rows",
        "train_rows",
        "holdout_rows",
        "cutoff_booking_date",
        "train_window",
        "holdout_window",
        "train_booking_min",
        "train_booking_max",
        "holdout_booking_min",
        "holdout_booking_max",
        "train_checkout_window",
        "holdout_checkout_window",
        "train_checkout_min",
        "train_checkout_max",
        "holdout_checkout_min",
        "holdout_checkout_max",
    }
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
    """Forward-chaining, group-disjoint booking-date OOF predictions on *X*/*y* rows."""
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
    book_dates = booking_dates_from_features(frame) if isinstance(X, pd.DataFrame) else None
    chk_dates = checkout_dates_from_features(frame) if isinstance(X, pd.DataFrame) else None
    matrix = np.full((len(frame), len(estimators or [])), np.nan)
    if book_dates is not None:
        # Inner OOF runs inside outer folds that may already be at the burn-in floor,
        # so disable burn-in for inner OOF splitting while keeping strict embargo.
        splitter: Any = ForwardChainingSplit(
            book_dates,
            n_splits=int(n_splits),
            checkout_dates=chk_dates,
            min_train_checkout_days=0,
        )
    else:
        splitter = get_cv_splitter(
            "regression",
            n_splits=int(n_splits),
            seed=int(seed),
            group_aware=group_arr is not None,
        )
    for train_idx, val_idx in splitter.split(frame, target, group_arr):
        if len(train_idx) < 5 or len(val_idx) == 0:
            continue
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
        if self.oof_valid_rows_ >= 2:
            self.final_estimator_ = clone(self.final_estimator)
            self.final_estimator_.fit(matrix[valid], target[valid])
        else:
            # Tiny synthetic fold where checkout embargo leaves < 2 inner OOF
            # rows: fall back to uniform base averaging instead of crashing.
            self.final_estimator_ = None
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
        if self.final_estimator_ is None:
            return np.mean(base_preds, axis=1)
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
    n_splits: int = 4,
    seed: int = SEED,
    groups: Any | None = None,
    cv_only: bool = False,
    *,
    min_train_checkout_days: int = 365,
    use_otb: bool = True,
    use_season_priors: bool = True,
    booking_ledger: Any = None,
    recency_half_life_days: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate promoted balanced ensembles, forward-chain stacking, and shrunk L1 blending."""
    numeric_cols, categorical_cols = split_feature_types(X_train, feature_cols)
    factories = available_model_factories()
    results: dict[str, dict[str, Any]] = {}

    eligible_models = {
        k: v
        for k, v in tuned_models.items()
        if k in factories and (v.get("cv_metrics") or {}).get("mae_cv_mean") is not None
    }
    pool_b = _diverse_top_models(eligible_models, k=5, margin=1.5)
    if len(pool_b) < 2:
        print("[ensemble] fewer than two tuned models available; skipping ensembles")
        return results
    pool_c = _diverse_top_models(eligible_models, k=5, margin=1.5)
    pool_a = _diverse_top_models(eligible_models, k=4, margin=1.5)

    def _fresh_bases(pool: dict[str, dict[str, Any]]) -> list[tuple[str, Any]]:
        """Return new, unfitted pipelined instances of the selected pool."""
        bases: list[tuple[str, Any]] = []
        for name, info in pool.items():
            model_obj, hl = _instantiate_model_with_recency(
                factories[name], info.get("best_params"), recency_half_life_days
            )
            bases.append(
                (
                    name,
                    make_pipeline(
                        model_obj,
                        numeric_cols,
                        categorical_cols,
                        model_name=name,
                        use_otb=use_otb,
                        use_season_priors=use_season_priors,
                        booking_ledger=booking_ledger,
                        recency_half_life_days=hl,
                    ),
                )
            )
        return bases

    print(f"[ensemble] Pool B (K={len(pool_b)}, Voting/Median): {list(pool_b)}")
    print(f"[ensemble] Pool C (K={len(pool_c)}, TrimmedMean): {list(pool_c)}")
    print(f"[ensemble] Pool A (K={len(pool_a)}, Stacking/Blending): {list(pool_a)}")

    # Fit each unique base model strictly inside each booking-date CV fold once
    # (and once on full X_train) so Voting, MedianVoting, TrimmedMeanVoting,
    # and Pool A OOF reuse exact fold-local predictions without redundant refits
    # or leakage.
    book_dates = booking_dates_from_features(X_train)
    chk_dates = checkout_dates_from_features(X_train)
    if book_dates is not None:
        splitter: Any = ForwardChainingSplit(
            book_dates,
            n_splits=n_splits,
            checkout_dates=chk_dates,
            min_train_checkout_days=min_train_checkout_days,
        )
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
        model_obj, hl = _instantiate_model_with_recency(
            factories[name], info.get("best_params"), recency_half_life_days
        )
        base_pipe = make_pipeline(
            model_obj,
            numeric_cols,
            categorical_cols,
            model_name=name,
            use_otb=use_otb,
            use_season_priors=use_season_priors,
            booking_ledger=booking_ledger,
            recency_half_life_days=hl,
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
            cv_summary, _ = _call_cross_validate(
                pipeline,
                X_train,
                y_train,
                n_splits,
                seed,
                groups=groups,
                min_train_checkout_days=min_train_checkout_days,
            )
        if not skip_fit:
            pipeline.fit(X_train, y_train)
        train_time = (time.time() - started) + float(extra_train_time_sec)

        if cv_only:
            inference_time = 0.0
            test_metrics: dict[str, float] = {}
        else:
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
        if cv_only:
            print(
                f"  CV MAE {cv_summary['mae_cv_mean']:.3f} ± {cv_summary['mae_cv_std']:.3f} | "
                "holdout SEALED (--cv-only)"
            )
        else:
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
        f"(burn-in prefix excluded, no leakage)"
    )

    target_crc = _target_crc32(target) if oof_matrix.size else None
    inner_splits = min(int(n_splits), 3)
    blender_min_oof = 4_000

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
        if int(valid.sum()) >= blender_min_oof
        else np.full(len(pool_a), 1.0 / len(pool_a))
    )
    blender = ShrunkL1SimplexBlender(
        estimators=_fresh_bases(pool_a),
        n_splits=inner_splits,
        shrinkage=5.0,
        min_oof_rows=blender_min_oof,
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
            "min_oof_rows": blender_min_oof,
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


def write_regression_diagnostic_plots(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    figure_dir: str | Path,
) -> dict[str, Path]:
    """Save headless matplotlib predicted-vs-actual and residual diagnostic plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_path = Path(figure_dir)
    fig_path.mkdir(parents=True, exist_ok=True)
    yt = np.asarray(y_true, dtype="float64")
    yp = np.asarray(y_pred, dtype="float64")
    residuals = yt - yp
    metrics = regression_metrics(yt, yp)

    rng = np.random.default_rng(SEED)
    if len(yt) > 5000:
        idx = rng.choice(len(yt), size=5000, replace=False)
        yt_plot, yp_plot, res_plot = yt[idx], yp[idx], residuals[idx]
    else:
        yt_plot, yp_plot, res_plot = yt, yp, residuals

    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    ax.scatter(yt_plot, yp_plot, s=10, alpha=0.35)
    lo = float(min(np.min(yt_plot), np.min(yp_plot)))
    hi = float(max(np.max(yt_plot), np.max(yp_plot)))
    ax.plot([lo, hi], [lo, hi], "--", color="red", linewidth=1.2, label="y = x")
    ax.set_title(
        f"{model_name} — Predicted vs Actual ADR\n"
        f"(MAE={metrics['mae']:.2f}, RMSE={metrics['rmse']:.2f}, R²={metrics['r2']:.3f})"
    )
    ax.set_xlabel("Actual ADR (EUR)")
    ax.set_ylabel("Predicted ADR (EUR)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    pred_png = fig_path / "regression_pred_vs_actual.png"
    fig.savefig(pred_png, dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].scatter(yp_plot, res_plot, s=10, alpha=0.35)
    axes[0].axhline(0.0, linestyle="--", color="red", linewidth=1.2)
    axes[0].set_title("Residuals vs Predicted ADR")
    axes[0].set_xlabel("Predicted ADR (EUR)")
    axes[0].set_ylabel("Residual (Actual − Predicted)")
    axes[0].grid(alpha=0.3)

    axes[1].hist(residuals, bins=50, edgecolor="white", alpha=0.85)
    axes[1].axvline(0.0, linestyle="--", color="red", linewidth=1.2)
    axes[1].set_title(f"Residual Distribution (MedAE={metrics['medae']:.2f})")
    axes[1].set_xlabel("Residual (EUR)")
    axes[1].set_ylabel("Count")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    res_png = fig_path / "regression_residuals.png"
    fig.savefig(res_png, dpi=150)
    plt.close(fig)

    return {"pred_vs_actual_png": pred_png, "residuals_png": res_png}


def write_holdout_diagnostics(
    model_name: str,
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    report_dir: str | Path,
    figure_dir: str | Path | None = None,
    *,
    cv_summary: dict[str, Any] | None = None,
    split_audit: dict[str, Any] | None = None,
    baseline_metrics: dict[str, Any] | None = None,
) -> Path:
    """Write holdout residual slices, JSON metrics, and diagnostic PNGs for the best model."""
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
    test_book = booking_dates_from_features(X_test)
    if test_book is not None and test_book.notna().all():
        frame["booking_month"] = test_book.dt.strftime("%Y-%m").to_numpy()
    if "LeadTime" in X_test.columns:
        lt = pd.to_numeric(X_test["LeadTime"], errors="coerce").fillna(-1.0)
        frame["lead_time_bucket"] = pd.cut(
            lt,
            bins=[-np.inf, 0.5, 7.5, 30.5, 90.5, 180.5, np.inf],
            labels=["0", "1-7", "8-30", "31-90", "91-180", ">180"],
        ).astype(str)
    bands = pd.cut(
        frame["y_true"],
        bins=[-np.inf, 75, 125, 200, 500, np.inf],
        labels=["<=75", "75-125", "125-200", "200-500", ">500"],
    )
    frame["adr_band"] = bands.astype(str)
    slices: list[pd.DataFrame] = []
    for key in (
        "adr_band",
        "ReservedRoomType",
        "MarketSegment",
        "ArrivalDateMonth",
        "booking_month",
        "lead_time_bucket",
    ):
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

    metrics_json = Path(report_dir) / "regression_holdout_metrics.json"
    metrics_json.write_text(
        json.dumps(
            {
                "task": "regression",
                "selected_model": model_name,
                "cv_metrics": dict(cv_summary or {}),
                "holdout_metrics": overall,
                "baseline_comparison": baseline_metrics or {},
                "split_audit": split_audit or {},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    resolved_fig_dir = (
        Path(figure_dir) if figure_dir is not None else Path(report_dir) / "figures"
    )
    write_regression_diagnostic_plots(
        model_name, np.asarray(y_test, dtype="float64"), predictions, resolved_fig_dir
    )
    print(f"[report] holdout diagnostics -> {target}, {md_target}, and {metrics_json}")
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
            "split_policy": "booking_date_holdout_with_checkout_embargo",
        }
    }
    for arm, mask in (("A_zero_excluded", y_all > 0), ("B_zero_included", y_all >= 0)):
        X = X_all.loc[mask].reset_index(drop=True)
        y = y_all.loc[mask].reset_index(drop=True)
        groups = groups_all[mask.to_numpy()]
        numeric_cols, categorical_cols = split_feature_types(X, feature_cols)

        train_idx, test_idx = group_holdout_indices(
            groups,
            test_size=test_size,
            seed=seed,
            y=y,
            dates=booking_dates_from_features(X),
            checkout_dates=checkout_dates_from_features(X),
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

def _print_split_audit(audit: dict[str, Any]) -> None:
    """Print a concise structured summary of the holdout split and CV folds."""
    h = audit.get("holdout") or {}
    print(
        f"[split-audit] cutoff={h.get('cutoff_booking_date')} | "
        f"total={h.get('data_rows')} pre_cutoff_train={h.get('pre_cutoff_train_rows')} "
        f"embargoed={h.get('embargoed_train_rows')} final_train={h.get('train_rows')} "
        f"holdout={h.get('holdout_rows')}"
    )
    print(
        f"[split-audit] train booking={h.get('train_window')} "
        f"checkout={h.get('train_checkout_window')} | "
        f"holdout booking={h.get('holdout_window')} "
        f"checkout={h.get('holdout_checkout_window')}"
    )
    for f in audit.get("cv_folds") or []:
        print(
            f"[split-audit] fold={f['fold']} t_k={f['cutoff_booking_date']} "
            f"pre={f['pre_embargo_train_rows']} emb={f['embargoed_train_rows']} "
            f"train={f['train_rows']} val={f['val_rows']} "
            f"chk_span={f.get('train_checkout_span_days')}d burn_in={f.get('burn_in_applied')} | "
            f"tr_book={f['train_booking_min']}..{f['train_booking_max']} "
            f"tr_chk={f['train_checkout_min']}..{f['train_checkout_max']} | "
            f"va_book={f['val_booking_min']}..{f['val_booking_max']}"
        )


def _attach_booking_ledger_to_pipeline(
    pipeline: Any,
    booking_ledger: CausalBookingLedger | None,
) -> None:
    """Refresh pre-cutoff causal OTB ledger on cloned pipelines when OTB is enabled."""
    if booking_ledger is None:
        return
    if hasattr(pipeline, "steps"):
        for _, step in pipeline.steps:
            _attach_booking_ledger_to_pipeline(step, booking_ledger)
    if isinstance(pipeline, CausalBookingPaceTransformer):
        pipeline.booking_ledger = booking_ledger
    for attr in ("stage2_", "stage1_", "final_estimator_", "estimator", "model"):
        inner = getattr(pipeline, attr, None)
        if inner is not None and not isinstance(inner, type):
            _attach_booking_ledger_to_pipeline(inner, booking_ledger)
    for attr in ("estimators", "estimators_"):
        members = getattr(pipeline, attr, None)
        if isinstance(members, (list, tuple)):
            for m in members:
                est = m[1] if isinstance(m, tuple) and len(m) >= 2 else m
                _attach_booking_ledger_to_pipeline(est, booking_ledger)
    if hasattr(pipeline, "booking_ledger"):
        pipeline.booking_ledger = booking_ledger


@trace_stage
def run_locked_holdout_evaluation(
    *,
    locked_model: str,
    data_path: str | Path = str(default_data_path()),
    mlflow_uri: str = DEFAULT_TRACKING_URI,
    artifact_root: str = str(DEFAULT_ARTIFACT_DIR),
    output_dir: str = str(default_output_dir()),
    report_dir: str = str(default_report_dir()),
    figure_dir: str | Path | None = None,
    locked_artifact: str | Path | None = None,
    locked_cv_mae: float | None = None,
    locked_cv_std: float | None = None,
    seed: int = SEED,
    n_splits: int = 4,
    min_train_checkout_days: int = 365,
    use_otb: bool = True,
    use_season_priors: bool = True,
    recency_half_life_days: float | None = None,
    drop_zero_adr: bool = True,
) -> dict[str, Any]:
    """Phase B single-shot evaluation of the locked CV #1 winner on the sealed holdout.

    Fits the locked CV #1 pipeline fresh on the full post-embargo training set
    and evaluates it exactly once on the sealed booking-date holdout.
    """
    import joblib

    set_global_seed(seed)
    os.environ["MLFLOW_TRACKING_URI"] = str(mlflow_uri)
    print("=" * 70)
    print(f"REGRESSION LOCKED HOLDOUT EVALUATION — {locked_model}")
    print("=" * 70)

    X, y, feature_cols = load_and_prepare_data(data_path, drop_zero_adr=drop_zero_adr)
    X_train, X_test, y_train, y_test = split_data(X, y, seed=seed)
    groups = train_groups(X, X_train)
    audit = compute_split_audit(
        X,
        X_train,
        X_test,
        n_splits=n_splits,
        min_train_checkout_days=min_train_checkout_days,
        groups=groups,
    )
    _print_split_audit(audit)
    audit_json, audit_csv = write_split_audit_reports(audit, report_dir)
    pre_cutoff_ledger = build_pre_cutoff_pms_ledger(X, X_test) if use_otb else None

    if locked_artifact is not None:
        loaded = joblib.load(Path(locked_artifact))
        pipeline = clone(loaded)
        if use_otb and pre_cutoff_ledger is not None:
            _attach_booking_ledger_to_pipeline(pipeline, pre_cutoff_ledger)
        source_desc = str(locked_artifact)
    else:
        factories = available_model_factories()
        if locked_model not in factories:
            raise ValueError(
                f"Locked model {locked_model!r} not in available factories and "
                "no --locked-artifact path was supplied."
            )
        numeric_cols, categorical_cols = split_feature_types(X_train, feature_cols)
        pipeline = make_pipeline(
            factories[locked_model](),
            numeric_cols,
            categorical_cols,
            model_name=locked_model,
            use_otb=use_otb,
            use_season_priors=use_season_priors,
            booking_ledger=pre_cutoff_ledger,
            recency_half_life_days=recency_half_life_days,
        )
        source_desc = f"factory:{locked_model}"

    started = time.time()
    pipeline.fit(X_train, y_train)
    train_time = time.time() - started
    in_sample_metrics = compute_train_metrics(pipeline, X_train, y_train)

    started = time.time()
    predictions = np.asarray(pipeline.predict(X_test), dtype="float64")
    inference_time = time.time() - started
    test_metrics = regression_metrics(y_test, predictions)

    cv_summary: dict[str, float] = {}
    if locked_cv_mae is not None:
        cv_summary["mae_cv_mean"] = float(locked_cv_mae)
    if locked_cv_std is not None:
        cv_summary["mae_cv_std"] = float(locked_cv_std)

    run_id = log_run(
        stage=ExperimentStage.ENSEMBLE.value
        if "voting" in locked_model.lower()
        or "stacking" in locked_model.lower()
        or "blending" in locked_model.lower()
        else ExperimentStage.OPTIMIZED.value,
        model_name=locked_model,
        model_family=model_family_from_name(locked_model),
        params={
            "model": locked_model,
            "locked_holdout": True,
            "locked_source": source_desc,
            "use_otb": use_otb,
            "use_season_priors": use_season_priors,
            "recency_half_life_days": recency_half_life_days,
        },
        cv_summary=cv_summary,
        test_metrics=test_metrics,
        in_sample_metrics=in_sample_metrics,
        train_time_sec=train_time,
        inference_time_sec=inference_time,
        artifact=pipeline,
        artifact_name=f"regression_{locked_model}_locked_holdout.joblib",
        mlflow_uri=mlflow_uri,
        artifact_root=artifact_root,
    )

    diag_path = write_holdout_diagnostics(
        locked_model,
        pipeline,
        X_test,
        y_test,
        report_dir,
        figure_dir=figure_dir,
        cv_summary=cv_summary,
        split_audit=audit,
    )
    locked_report = {
        "locked_model": locked_model,
        "locked_source": source_desc,
        "run_id": run_id,
        "cv_metrics": cv_summary,
        "holdout_metrics": test_metrics,
        "in_sample_metrics": in_sample_metrics,
        "train_time_sec": float(train_time),
        "inference_time_sec": float(inference_time),
        "split_audit": audit,
    }
    locked_json = Path(report_dir) / "regression_locked_holdout.json"
    locked_json.parent.mkdir(parents=True, exist_ok=True)
    locked_json.write_text(json.dumps(locked_report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[locked-holdout] {locked_model} | "
        f"Holdout MAE={test_metrics['mae']:.4f} RMSE={test_metrics['rmse']:.4f} "
        f"MedAE={test_metrics['medae']:.4f} R2={test_metrics['r2']:.4f} "
        f"P95={test_metrics['p95_abs_error']:.4f}"
    )
    print(f"[locked-holdout] report -> {locked_json}")
    return {
        "locked_model": locked_model,
        "run_id": run_id,
        "holdout_metrics": test_metrics,
        "in_sample_metrics": in_sample_metrics,
        "split_audit": audit,
        "paths": {
            "locked_holdout_json": str(locked_json),
            "holdout_diagnostics_csv": str(diag_path),
            "split_audit_json": str(audit_json),
            "split_audit_csv": str(audit_csv),
        },
    }


def run_regression_pipeline(
    data_path: str | Path = str(default_data_path()),
    mlflow_uri: str = DEFAULT_TRACKING_URI,
    artifact_root: str = str(DEFAULT_ARTIFACT_DIR),
    output_dir: str = str(default_output_dir()),
    report_dir: str = str(default_report_dir()),
    figure_dir: str | Path | None = None,
    n_trials: int = 30,
    timeout_sec: int = 900,
    seed: int = SEED,
    n_splits: int = 4,
    tuning_folds: int = 4,
    min_train_checkout_days: int = 365,
    use_otb: bool = True,
    use_season_priors: bool = True,
    recency_half_life_days: float | None = None,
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
    tune_top_k: int | None = 7,
    cv_only: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Run the complete regression pipeline and write the tracked reports."""
    # Step 0 — Lock every random source so runs are reproducible.
    set_global_seed(seed)
    print("=" * 70)
    print("REGRESSION PIPELINE — ADR" + (" (CV-ONLY / HOLDOUT SEALED)" if cv_only else ""))
    print("=" * 70)

    # Step 1 — Load H2, validate the schema, drop target/leakage columns and
    # (iteration A) the zero-ADR rows.
    X, y, feature_cols = load_and_prepare_data(data_path, drop_zero_adr=drop_zero_adr)
    print(f"[data] rows={len(X)} features={len(feature_cols)} "
          f"ADR mean={y.mean():.2f} median={y.median():.2f} max={y.max():.2f}")

    # Step 2 — Hold out the evaluation split once; tuning never sees it again.
    X_train, X_test, y_train, y_test = split_data(X, y, seed=seed)
    groups = train_groups(X, X_train)
    audit = compute_split_audit(
        X,
        X_train,
        X_test,
        n_splits=n_splits,
        min_train_checkout_days=min_train_checkout_days,
        groups=groups,
    )
    _print_split_audit(audit)
    audit_json, audit_csv = write_split_audit_reports(audit, report_dir)
    print(f"[data] train={len(X_train)} test={len(X_test)}")

    # Build non-target pre-cutoff PMS ledger (strictly booking_date < holdout cutoff).
    pre_cutoff_ledger = build_pre_cutoff_pms_ledger(X, X_test) if use_otb else None

    # Step 3 — Baseline evaluation with the feature step
    baseline_result: dict[str, dict[str, Any]] = {}
    optuna_results: dict[str, dict[str, Any]] = {}
    ensemble_results: dict[str, dict[str, Any]] = {}
    if stage not in {"all", "baseline", "optimize", "ensemble"}:
        raise ValueError(f"stage must be baseline|optimize|ensemble|all, got {stage!r}")
    os.environ["MLFLOW_TRACKING_URI"] = str(mlflow_uri)
    do_baseline = stage in {"all", "baseline"}
    do_optimize = stage in {"all", "optimize", "ensemble"}
    do_ensemble = stage in {"all", "ensemble"} and run_ensemble
    if quick:
        n_trials = max(1, min(int(n_trials), 3))
    if do_baseline:
        baseline_result = run_baseline(
            X_train,
            X_test,
            y_train,
            y_test,
            feature_cols,
            mlflow_uri,
            artifact_root,
            models=baseline_models,
            n_splits=n_splits,
            seed=seed,
            groups=groups,
            cv_only=cv_only,
            min_train_checkout_days=min_train_checkout_days,
            use_otb=use_otb,
            use_season_priors=use_season_priors,
            booking_ledger=pre_cutoff_ledger,
            recency_half_life_days=recency_half_life_days,
            resume=resume,
        )

    # Step 4 — Optuna optimization.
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
    optuna_results = (
        run_optimization(
            X_train,
            X_test,
            y_train,
            y_test,
            feature_cols,
            mlflow_uri,
            artifact_root,
            n_trials=n_trials,
            timeout_sec=timeout_sec,
            model_names=effective_tuning_names,
            tuning_folds=tuning_folds,
            cv_folds=n_splits,
            seed=seed,
            groups=groups,
            use_pca=use_pca,
            n_components=n_components,
            use_select_k=use_select_k,
            k=k,
            baseline_cv_mae=baseline_cv_mae or None,
            cv_only=cv_only,
            min_train_checkout_days=min_train_checkout_days,
            use_otb=use_otb,
            use_season_priors=use_season_priors,
            booking_ledger=pre_cutoff_ledger,
            recency_half_life_days=recency_half_life_days,
            resume=resume,
        )
        if do_optimize
        else {}
    )

    # Step 5 — Ensembles.
    ensemble_bases = best_per_model_configs(baseline_result, optuna_results)
    if do_ensemble and not ensemble_bases and baseline_result:
        passed = {n: i for n, i in baseline_result.items() if i.get("status") != "FAILED"}
        ensemble_bases = _baseline_as_bases(passed)
    if do_ensemble and ensemble_bases:
        ensemble_results = run_ensembles(
            X_train,
            X_test,
            y_train,
            y_test,
            feature_cols,
            mlflow_uri,
            artifact_root,
            ensemble_bases,
            n_splits=n_splits,
            seed=seed,
            groups=groups,
            cv_only=cv_only,
            min_train_checkout_days=min_train_checkout_days,
            use_otb=use_otb,
            use_season_priors=use_season_priors,
            booking_ledger=pre_cutoff_ledger,
            recency_half_life_days=recency_half_life_days,
        )

    # Step 6 — Sensitivity analysis (skipped in --cv-only so holdout stays sealed)
    if run_sensitivity and not cv_only:
        adr_zero_sensitivity(data_path, n_splits=3, seed=seed)

    # Step 7 — Rank every promoted run in this tracking store and write the
    # tracked reports, then the holdout residual slices for the best model
    # (unless holdout is sealed via cv_only=True).
    promoted, csv_path, md_path = generate_leaderboard(
        task="regression",
        primary_metric=PRIMARY_METRIC,
        higher_is_better=False,
        raw_output_dir=output_dir,
        report_dir=report_dir,
    )
    summary_path = write_summary_csv("regression", promoted, report_dir)
    if not cv_only:
        best_name, best_pipeline = _best_fitted_pipeline(
            ensemble_results, optuna_results, baseline_result
        )
        if best_pipeline is not None:
            baseline_comp: dict[str, Any] = {}
            for ref_name in ("DummyRegressor", "Ridge"):
                ref_info = baseline_result.get(ref_name)
                if ref_info and ref_info.get("status") != "FAILED":
                    baseline_comp[ref_name] = ref_info.get("test_metrics", {})
            best_info = (
                ensemble_results.get(best_name)
                or optuna_results.get(best_name)
                or baseline_result.get(best_name)
                or {}
            )
            write_holdout_diagnostics(
                best_name,
                best_pipeline,
                X_test,
                y_test,
                report_dir,
                figure_dir=figure_dir,
                cv_summary=best_info.get("cv_metrics"),
                split_audit=audit,
                baseline_metrics=baseline_comp,
            )
    print(f"[report] {csv_path}")
    print(f"[report] {md_path}")
    print(f"[report] {summary_path}")
    print(f"[report] {audit_json}")
    print("REGRESSION PIPELINE COMPLETE")
    return {
        "baseline": baseline_result,
        "optimized": optuna_results,
        "optimization": optuna_results,
        "ensemble": ensemble_results,
        "split_audit": audit,
        "paths": {
            "all_runs_csv": str(csv_path),
            "leaderboard_md": str(md_path),
            "summary_csv": str(summary_path),
            "split_audit_json": str(audit_json),
            "split_audit_csv": str(audit_csv),
        },
    }
