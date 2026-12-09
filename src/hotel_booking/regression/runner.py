"""Regression task runner for predicting hotel booking ADR (Average Daily Rate).

Model selection (ML operation choice: regression)
-------------------------------------------------
This pipeline selects the best model for predicting ADR (continuous regression).
- Model families: Ridge, Lasso, ElasticNet, LinearSVR, RandomForest, ExtraTrees,
  HistGradientBoosting, MLP, XGBoost (optional), LightGBM (optional).
- Selection metric: RMSE (minimize) via Optuna hyperparameter search.
- Optuna tuning searches diverse model families; the best configuration is promoted
  based on CV RMSE, with a guard comparing tuned vs. default params.
- Ensembles: VotingRegressor, StackingRegressor (Ridge meta-learner), and
  NNLS-weighted blending over the top-3 tuned models.
- New: PCA feature reduction, SelectKBest feature selection, expanded hyperparameter
  spaces, and additional model families.

Target: ``ADR`` (booking-time prediction, per ``docs/leakage_audit.md``).

Stages
------
1. **Baseline** — every candidate family with default parameters, through the
   leakage-free preprocessing pipeline.
2. **Optimized** — Optuna tuning of the top diverse families, minimizing CV RMSE;
   the promoted tuned model is refit on the full training set and scored on the
   untouched holdout.
3. **Ensemble** — ``VotingRegressor``, ``StackingRegressor`` (Ridge meta-learner)
   and NNLS-weighted blending whose weights are fit strictly on out-of-fold CV
   predictions.
4. **PCA Optimized** — Optuna tuning with PCA dimensionality reduction inside CV.
5. **Feature Selected** — Optuna tuning with SelectKBest feature selection inside CV.

Every run is logged through the shared :class:`ExperimentTracker`. Preprocessing
(imputation, scaling, one-hot encoding) lives inside the scikit-learn
``Pipeline`` so it is refit inside every CV fold.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
    VotingRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVR
from sklearn.utils import get_tags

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
    assert_disjoint_splits,
    build_pca_transformer,
    build_preprocessor,
    deduplicate_train_data,
    duplicate_groups,
    get_cv_splitter,
    group_holdout_indices,
    leakage_columns_for_task,
    select_k_best_features,
)
from hotel_booking.reporting.leaderboard import generate_leaderboard, write_summary_csv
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
# MAE, not RMSE: one ADR=5400 row carries 20.4% of ADR variance and moved a CV
# fold from ~20 to 52 RMSE (audit C2). RMSE stays as a reported diagnostic.
PRIMARY_METRIC = "mae"
# Rows above this ADR are the sparse service-tier tail; reported separately.
CORE_ADR_CEILING = 500.0

# Split provenance attached to every logged run, so the tracked reports can
# state the protocol their numbers were produced under instead of leaving the
# reader to infer it (audit M5). Populated once per pipeline run.
SPLIT_PROTOCOL: dict[str, Any] = {}


def record_split_protocol(X_train: pd.DataFrame, X_test: pd.DataFrame) -> None:
    """Record how rows were split, for the run log and the report headers."""
    from hotel_booking.preprocessing.leakage import (
        arrival_dates_from_features as _dates,
    )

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
        "Ridge": lambda **kw: Ridge(random_state=SEED, **kw),
        "Lasso": lambda **kw: Lasso(random_state=SEED, max_iter=5000, **kw),
        "ElasticNet": lambda **kw: ElasticNet(random_state=SEED, max_iter=5000, **kw),
        "LinearSVR": lambda **kw: LinearSVR(random_state=SEED, max_iter=5000, **kw),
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
        "HistGradientBoostingRegressor": _factory(
            HistGradientBoostingRegressor, random_state=SEED
        ),
        "MLPRegressor": _factory(
            MLPRegressor,
            hidden_layer_sizes=(64, 32),
            max_iter=200,
            early_stopping=True,
            n_iter_no_change=5,
            random_state=SEED,
        ),
    }
    if _import_optional("xgboost") is not None:
        import xgboost as xgb

        factories["XGBRegressor"] = _factory(
            xgb.XGBRegressor,
            n_estimators=200,
            random_state=SEED,
            n_jobs=-1,
            tree_method="hist",
        )
    if _import_optional("lightgbm") is not None:
        import lightgbm as lgb

        factories["LGBMRegressor"] = _factory(
            lgb.LGBMRegressor,
            n_estimators=200,
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
        )
    # Optional boosted-tree family: registered only when catboost is installed.
    if _import_optional("catboost") is not None:
        from catboost import CatBoostRegressor

        factories["CatBoostRegressor"] = _factory(
            CatBoostRegressor,
            random_seed=SEED,
        )
    else:
        factories["CatBoostRegressor"] = lambda **kw: None

    return factories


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
    },
    "LGBMRegressor": lambda t: {
        "n_estimators": t.suggest_int("n_estimators", 100, 400, step=50),
        "num_leaves": t.suggest_int("num_leaves", 15, 127),
        "learning_rate": t.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "subsample": t.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_lambda": t.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    },
    # PCA component search (float = fraction of variance)
    "PCA": lambda t: {
        "n_components": t.suggest_float("n_components", 0.50, 0.99, step=0.05),
    },
    # SelectKBest k selection
    "SelectKBest": lambda t: {
        "k": t.suggest_int("k", 5, min(50, 200)),  # capped at reasonable max
    },
}

# Families selected for Optuna tuning (max 5, diverse).
TUNING_ORDER = (
    "Ridge",
    "RandomForestRegressor",
    "ExtraTreesRegressor",
    "HistGradientBoostingRegressor",
    "XGBRegressor",
    "LGBMRegressor",
)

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
    training rows, so every exact duplicate booking shares one id. Folds built
    from these ids cannot put a booking in both the fitting and validation part.
    """
    groups = duplicate_groups(X)
    return groups[X.index.get_indexer(X_train.index)]


def split_feature_types(
    X: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[list[str], list[str]]:
    """Split *feature_cols* into numeric and categorical column names."""
    numeric_cols = [c for c in feature_cols if is_numeric_dtype(X[c])]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]
    return numeric_cols, categorical_cols


def make_pipeline(
    model: Any,
    numeric_cols: list[str],
    categorical_cols: list[str],
    scaler: str = "robust",
    use_pca: bool = False,
    n_components: float | int = 0.95,
    use_select_k: bool = False,
    k: int = 20,
) -> Pipeline:
    """Wrap *model* behind a leakage-free preprocessor inside one ``Pipeline``.

    Parameters
    ----------
    use_pca : bool
        If True, add PCA reduction after the ColumnTransformer.
    n_components : float or int
        If float, fraction of variance to retain (e.g. 0.95).
        If int, number of components.
    use_select_k : bool
        If True, add SelectKBest feature selection after the ColumnTransformer.
    k : int
        Number of top features to select (only used if use_select_k=True).
    """
    # ``min_frequency=50`` folds rare ``Country`` / ``Agent`` levels into one
    # infrequent bucket instead of giving each a memorisation-sized dummy column
    # (audit M6). Recommendation is still by permutation, never by tree gain.
    preprocessor = build_preprocessor(
        numeric_cols, categorical_cols, numeric_scaler=scaler, min_frequency=50
    )
    if not get_tags(model).input_tags.sparse:
        # One-hot encoding can produce sparse output on real H2 data.
        preprocessor.set_params(sparse_threshold=0)
    steps = [("preprocessor", preprocessor)]
    if use_pca:
        steps.append(("pca", build_pca_transformer(n_components=n_components)))
    if use_select_k:
        steps.append(
            (
                "select_k",
                select_k_best_features(
                    X=None,  # placeholder; real X passed at fit time via Pipeline
                    y=None,  # placeholder; real y passed at fit time via Pipeline
                    k=k,
                    score_func="f_regression",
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


def cross_validate_pipeline(
    pipeline: Pipeline,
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
                    model, numeric_cols, categorical_cols, use_pca=False, use_select_k=False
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
                # Scored once, on the unmodified holdout population. The previous
                # version de-duplicated the test set after seeing it and reported
                # a second, smaller-population score (audit M9).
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
) -> dict[str, dict[str, Any]]:
    """Tune the top families with Optuna, minimizing CV RMSE.

    Each study objective evaluates a full leakage-free CV pipeline, so
    preprocessing never sees the validation fold. The promoted run (parent
    MLflow run) is refit on the full training set after the study.

    New parameters:
    - use_pca: if True, add PCA reduction inside each CV fold
    - use_select_k: if True, add SelectKBest feature selection inside each CV fold
    """
    factories = available_model_factories()
    candidates = [name for name in (model_names or TUNING_ORDER) if name in factories]
    if model_names is None:
        candidates = candidates[:5]
    numeric_cols, categorical_cols = split_feature_types(X_train, feature_cols)
    results: dict[str, dict[str, Any]] = {}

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
            primary_metric="rmse",
            # Score every trial on held-out folds, never on its own training rows.
            objective_fn=objective,
        )

        with tracker:
            tuning: TuningResult = tuner.run(X_train, y_train)
            if not tuning.best_params:
                print(f"  no completed trial for {model_name}; skipping promotion")
                continue

            # Guard against a depth-capped search space losing to the model's own
            # defaults: score both on the tuning CV and promote the better one.
            tuned_summary, _ = cross_validate_pipeline(
                make_pipeline(
                    factory(**tuning.best_params),
                    numeric_cols,
                    categorical_cols,
                    use_pca=use_pca,
                    n_components=n_components if use_pca else 0.95,
                    use_select_k=use_select_k,
                    k=k if use_select_k else 20,
                ),
                X_train,
                y_train,
                tuning_folds,
                seed,
                groups=groups,
            )
            default_summary, _ = cross_validate_pipeline(
                make_pipeline(factory(), numeric_cols, categorical_cols),
                X_train,
                y_train,
                tuning_folds,
                seed,
                groups=groups,
            )
            if default_summary["mae_cv_mean"] < tuned_summary["mae_cv_mean"]:
                chosen_params: dict[str, Any] = {}
                promotion = "default_params"
            else:
                chosen_params = dict(tuning.best_params)
                promotion = "tuned"
            print(
                f"  tuning CV MAE {tuned_summary['mae_cv_mean']:.3f} vs default "
                f"{default_summary['mae_cv_mean']:.3f} -> promoting {promotion}"
            )

            best_model = factory(**chosen_params)
            pipeline = make_pipeline(
                best_model,
                numeric_cols,
                categorical_cols,
                use_pca=use_pca,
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
                clean_params(
                    {"model": model_name, "promotion": promotion, **chosen_params}
                )
            )
            tracker.log_metrics(
                loggable_metrics(
                    {
                        **test_metrics,
                        **{
                            f"in_sample_{k}": v
                            for k, v in in_sample_metrics.items()
                        },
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
            "params": clean_params(
                {"model": model_name, "promotion": promotion, **chosen_params}
            ),
            "best_params": chosen_params,
            "cv_metrics": cv_summary,
            "test_metrics": test_metrics,
            "pipeline": pipeline,
            "n_trials": tuning.n_completed_trials,
        }
        print(
            f"  best CV RMSE {tuning.best_score:.3f} | promoted CV "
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


def _top_tuned_models(
    tuned_models: dict[str, dict[str, Any]],
    k: int = 3,
) -> dict[str, dict[str, Any]]:
    ordered = sorted(
        tuned_models.items(), key=lambda item: item[1]["cv_metrics"]["mae_cv_mean"]
    )
    return dict(ordered[:k])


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
    """Evaluate voting, stacking and OOF-weighted blending over the tuned top 3."""
    numeric_cols, categorical_cols = split_feature_types(X_train, feature_cols)
    factories = available_model_factories()
    results: dict[str, dict[str, Any]] = {}

    top = _top_tuned_models(tuned_models, k=3)
    if len(top) < 2:
        print("[ensemble] fewer than two tuned models available; skipping ensembles")
        return results

    def fresh_bases() -> list[tuple[str, Any]]:
        """Return new, unfitted instances of the tuned base models."""
        return [
            (name, factories[name](**info["best_params"])) for name, info in top.items()
        ]

    base_estimators = fresh_bases()
    print(f"[ensemble] base models: {[name for name, _ in base_estimators]}")

    def _evaluate(name: str, model: Any, params: dict[str, Any], family: str) -> None:
        pipeline = make_pipeline(
            model, numeric_cols, categorical_cols, use_pca=False, use_select_k=False
        )
        started = time.time()
        cv_summary, _ = cross_validate_pipeline(
            pipeline, X_train, y_train, n_splits, seed, groups=groups
        )
        pipeline.fit(X_train, y_train)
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
        # n_jobs=1: the base estimators already use every core, and nesting a
        # joblib process pool inside another one deadlocks on large datasets.
        VotingRegressor(estimators=fresh_bases(), n_jobs=1),
        {"estimators": [name for name, _ in base_estimators], "weights": None},
        model_family_from_name("VotingRegressor"),
    )

    print("[ensemble] StackingRegressor")
    _evaluate(
        "StackingRegressor",
        StackingRegressor(
            estimators=fresh_bases(),
            final_estimator=Ridge(random_state=seed),
            # Shuffled inner folds: the frame arrives in raw CSV order (duplicate
            # bookings sit in blocks), so an unshuffled 3-fold split would build
            # meta-features from distribution-shifted blocks and wreck the meta model.
            cv=KFold(n_splits=3, shuffle=True, random_state=seed),
            n_jobs=1,
        ),
        {
            "estimators": [name for name, _ in base_estimators],
            "final_estimator": "Ridge",
            "cv": 3,
        },
        model_family_from_name("StackingRegressor"),
    )

    print("[ensemble] WeightedBlending (NNLS on OOF predictions)")
    oof_columns = [
        cross_validate_pipeline(
            make_pipeline(
                factories[name](**info["best_params"]), numeric_cols, categorical_cols
            ),
            X_train,
            y_train,
            n_splits,
            seed,
            groups=groups,
        )[1]
        for name, info in top.items()
    ]
    oof_matrix = np.column_stack(oof_columns)
    target = np.asarray(y_train, dtype="float64")

    from scipy.optimize import nnls

    # Forward-chaining CV leaves the earliest block without an out-of-fold
    # prediction; fit the blend weights on the rows that have one.
    valid = np.isfinite(oof_matrix).all(axis=1) & np.isfinite(target)
    if int(valid.sum()) < 2:
        weights = np.full(oof_matrix.shape[1], 1.0 / oof_matrix.shape[1])
    else:
        weights, _ = nnls(oof_matrix[valid], target[valid])
        if weights.sum() <= 0:
            weights = np.full(len(weights), 1.0 / len(weights))
        else:
            weights = weights / weights.sum()

    blender = WeightedAverageRegressor(
        estimators=fresh_bases(), weights=[float(w) for w in weights]
    )
    _evaluate(
        "WeightedBlending",
        blender,
        {
            "estimators": list(top.keys()),
            "weights": [round(float(w), 6) for w in weights],
            "optimization": "nnls_on_oof",
        },
        model_family_from_name("WeightedBlending"),
    )

    return results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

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
        "[split] chronological holdout "
        f"{SPLIT_PROTOCOL.get('train_window')} -> {SPLIT_PROTOCOL.get('holdout_window')}; "
        "forward-chaining CV"
    )

    # Step 2b — Optional train-only deduplication (per duplicate_handling mode).
    if duplicate_handling in ("deduplicate_train", "deduplicate_and_group"):
        X_train, y_train, groups, dedup_telemetry = deduplicate_train_data(
            X_train, y_train, groups, duplicate_handling=duplicate_handling
        )
        print(
            f"[dedup] mode={dedup_telemetry['mode']} "
            f"raw={dedup_telemetry['raw_row_count']} "
            f"dedup={dedup_telemetry['deduplicated_row_count']} "
            f"removed={dedup_telemetry['exact_duplicates_removed']} "
            f"conflicts={dedup_telemetry['conflicting_label_duplicates']}"
        )

    # Step 3 — Baseline: every candidate family with default parameters.
    baseline_results = run_baseline(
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
    )

    # Step 4 — Optimize: Optuna tunes each selected family, minimizing CV MAE
    # (the ranking metric; RMSE is reported as a diagnostic).
    # Forward the reduction/selection flags to the tuner.
    tuned_results = run_optimization(
        X_train,
        X_test,
        y_train,
        y_test,
        feature_cols,
        mlflow_uri,
        artifact_root,
        n_trials=n_trials,
        timeout_sec=timeout_sec,
        model_names=tuning_model_names,
        tuning_folds=tuning_folds,
        cv_folds=n_splits,
        seed=seed,
        groups=groups,
        use_pca=use_pca,
        n_components=n_components,
        use_select_k=use_select_k,
        k=k,
    )

    # Step 5 — Ensembles over the tuned top-3 (voting, stacking, NNLS blending).
    ensemble_results: dict[str, dict[str, Any]] = {}
    if run_ensemble:
        ensemble_results = run_ensembles(
            X_train,
            X_test,
            y_train,
            y_test,
            feature_cols,
            mlflow_uri,
            artifact_root,
            tuned_results,
            n_splits=n_splits,
            seed=seed,
            groups=groups,
        )

    # Step 6 — Rank every promoted run and write the tracked reports.
    promoted, csv_path, md_path = generate_leaderboard(
        task="regression",
        primary_metric=PRIMARY_METRIC,
        higher_is_better=False,
        raw_output_dir=output_dir,
        report_dir=report_dir,
    )
    summary_path = write_summary_csv("regression", promoted, report_dir)

    # Step 7 — ADR=0 ablation (excluded vs. included), both with their own
    # group-aware holdout so the comparison never reuses the pipeline's test rows.
    sensitivity: dict[str, Any] = {}
    if run_sensitivity:
        sensitivity = adr_zero_ablation(data_path, seed=seed)
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        Path(output_dir, "regression_adr_zero_sensitivity.json").write_text(
            json.dumps(sensitivity, indent=2), encoding="utf-8"
        )
        print(f"[sensitivity] {json.dumps(sensitivity, indent=2)[:600]}")

    print(f"[report] {csv_path}")
    print(f"[report] {md_path}")
    print(f"[report] {summary_path}")
    print("REGRESSION PIPELINE COMPLETE")

    return {
        "baseline": baseline_results,
        "optimized": tuned_results,
        "ensemble": ensemble_results,
        "leaderboard": promoted,
        "paths": {
            "raw_csv": str(csv_path),
            "leaderboard": str(md_path),
            "summary_csv": str(summary_path),
        },
        "adr_zero_sensitivity": sensitivity,
    }
