"""Classification task runner for predicting hotel booking cancellations.

Model selection (ML operation choice: classification)
----------------------------------------------------
This pipeline selects the best model for predicting IsCanceled (binary classification).
- Model families: LogisticRegression, DecisionTree, RandomForest, ExtraTrees,
  HistGradientBoosting, MLP, XGBoost (optional), LightGBM (optional).
- Selection metric: ROC-AUC (maximize) via Optuna hyperparameter search.
- Optuna tuning searches diverse model families; the best configuration is promoted
  based on CV ROC-AUC, with a guard comparing tuned vs. default params.
- Ensembles: soft ``VotingClassifier``, ``StackingClassifier`` (logistic
  meta-learner) and an OOF-weighted probability blend.
- New: LDA dimensionality reduction, PCA feature reduction, SelectKBest feature
  selection, expanded hyperparameter spaces, and additional model families.

Target: ``IsCanceled`` (booking-creation prediction point, per
``docs/leakage_audit.md``).

Stages
------
1. **Baseline** — every candidate family with default parameters through the
   leakage-free preprocessing pipeline, scored with stratified 5-fold CV.
2. **Optimized** — Optuna tuning of five diverse families, maximizing CV ROC-AUC;
   the promoted model is refit on the full training set and scored once on the
   untouched holdout.
3. **Ensemble** — soft ``VotingClassifier``, ``StackingClassifier`` (logistic
   meta-learner) and an OOF-weighted probability blend.
4. **LDA Optimized** — Optuna tuning with LDA dimensionality reduction inside CV.
5. **PCA Optimized** — Optuna tuning with PCA dimensionality reduction inside CV.
6. **Feature Selected** — Optuna tuning with SelectKBest feature selection inside CV.

The decision threshold is tuned **only on out-of-fold training predictions** and
then frozen for the holdout evaluation, so the test set never influences it.
Preprocessing (median/most-frequent imputation, robust scaling, one-hot
encoding) lives inside the scikit-learn ``Pipeline`` and is refit per fold.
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
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import get_tags

from hotel_booking.data.load import load_dataset
from hotel_booking.data.validate import validate_schema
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
from hotel_booking.preprocessing.balancing import ResampledClassifier
from hotel_booking.preprocessing.leakage import (
    assert_disjoint_splits,
    build_lda_transformer,
    build_pca_transformer,
    build_preprocessor,
    duplicate_groups,
    get_cv_splitter,
    group_holdout_indices,
    leakage_columns_for_task,
    select_k_best_features,
)
from hotel_booking.reporting.leaderboard import generate_leaderboard, write_summary_csv
from hotel_booking.tuning.tuner import OptunaTuner, TuningResult

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TARGET_COLUMN = "IsCanceled"
LEAKAGE_COLS = leakage_columns_for_task("classification")
EXCLUDED_FEATURES = set(LEAKAGE_COLS)

SEED = 42
PRIMARY_METRIC = "roc_auc"
THRESHOLD_GRID = np.linspace(0.05, 0.95, 91)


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
        return cls(**_normalise_params(params))

    return build


def _normalise_params(params: dict[str, Any]) -> dict[str, Any]:
    """Map Optuna's string sentinels onto real parameter values.

    ``class_weight`` is searched as the categorical ``"none"``/``"balanced"``
    because Optuna cannot sample ``None`` directly next to a string.
    """
    cleaned = dict(params)
    if cleaned.get("class_weight") == "none":
        cleaned["class_weight"] = None
    return cleaned


def available_model_factories() -> dict[str, Callable[..., Any]]:
    """Return the ordered candidate-model registry for the classification task."""
    factories: dict[str, Callable[..., Any]] = {
        "LogisticRegression": _factory(
            LogisticRegression, max_iter=2000, random_state=SEED
        ),
        "DecisionTreeClassifier": _factory(
            DecisionTreeClassifier, random_state=SEED
        ),
        "RandomForestClassifier": _factory(
            RandomForestClassifier,
            n_estimators=120,
            max_features="sqrt",
            random_state=SEED,
            n_jobs=-1,
        ),
        "ExtraTreesClassifier": _factory(
            ExtraTreesClassifier,
            n_estimators=120,
            max_features="sqrt",
            random_state=SEED,
            n_jobs=-1,
        ),
        "HistGradientBoostingClassifier": _factory(
            HistGradientBoostingClassifier, random_state=SEED
        ),
        "MLPClassifier": _factory(
            MLPClassifier,
            hidden_layer_sizes=(64, 32),
            max_iter=200,
            early_stopping=True,
            n_iter_no_change=5,
            random_state=SEED,
        ),
    }
    if _import_optional("xgboost") is not None:
        import xgboost as xgb

        factories["XGBClassifier"] = _factory(
            xgb.XGBClassifier,
            n_estimators=200,
            eval_metric="logloss",
            tree_method="hist",
            random_state=SEED,
            n_jobs=-1,
        )
    if _import_optional("lightgbm") is not None:
        import lightgbm as lgb

        factories["LGBMClassifier"] = _factory(
            lgb.LGBMClassifier,
            n_estimators=200,
            random_state=SEED,
            verbose=-1,
        )
    # New: QuadraticDiscriminantAnalysis
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

    factories["QDA"] = lambda **kw: QuadraticDiscriminantAnalysis(**kw)
    # New: GaussianNB
    from sklearn.naive_bayes import GaussianNB

    factories["GaussianNB"] = lambda **kw: GaussianNB(**kw)
    # New: SGDClassifier
    from sklearn.linear_model import SGDClassifier

    factories["SGDClassifier"] = lambda **kw: SGDClassifier(random_state=SEED, **kw)
    return factories


# Hyperparameter search spaces for the diverse top families.
TUNING_SPACES: dict[str, Callable[[Any], dict[str, Any]]] = {
    "LogisticRegression": lambda t: {
        "C": t.suggest_float("C", 1e-2, 1e2, log=True),
        "max_iter": t.suggest_int("max_iter", 100, 2000),
        # Loss weighting, searched rather than assumed.
        "class_weight": t.suggest_categorical("class_weight", ["none", "balanced"]),
    },
    "DecisionTreeClassifier": lambda t: {
        "max_depth": t.suggest_int("max_depth", 2, 20),
        "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10),
        "criterion": t.suggest_categorical("criterion", ["gini", "entropy"]),
        "class_weight": t.suggest_categorical("class_weight", ["none", "balanced"]),
    },
    "RandomForestClassifier": lambda t: {
        "n_estimators": t.suggest_int("n_estimators", 100, 200, step=50),
        "max_depth": t.suggest_int("max_depth", 8, 30),
        "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10),
        "max_features": t.suggest_categorical("max_features", ["sqrt", "log2"]),
        "class_weight": t.suggest_categorical("class_weight", ["none", "balanced"]),
    },
    "ExtraTreesClassifier": lambda t: {
        "n_estimators": t.suggest_int("n_estimators", 100, 200, step=50),
        "max_depth": t.suggest_int("max_depth", 8, 30),
        "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10),
        "max_features": t.suggest_categorical("max_features", ["sqrt", "log2"]),
        "class_weight": t.suggest_categorical("class_weight", ["none", "balanced"]),
    },
    "HistGradientBoostingClassifier": lambda t: {
        "max_iter": t.suggest_int("max_iter", 100, 400, step=50),
        "learning_rate": t.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 15, 63),
        "min_samples_leaf": t.suggest_int("min_samples_leaf", 10, 50),
        "l2_regularization": t.suggest_float("l2_regularization", 1e-8, 1.0, log=True),
    },
    "XGBClassifier": lambda t: {
        "n_estimators": t.suggest_int("n_estimators", 100, 400, step=50),
        "max_depth": t.suggest_int("max_depth", 3, 10),
        "learning_rate": t.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "subsample": t.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": t.suggest_int("min_child_weight", 1, 20),
        # ``pos_weight`` equivalent for the boosting loss.
        "scale_pos_weight": t.suggest_float("scale_pos_weight", 1.0, 3.0),
    },
    "LGBMClassifier": lambda t: {
        "n_estimators": t.suggest_int("n_estimators", 100, 400, step=50),
        "num_leaves": t.suggest_int("num_leaves", 15, 127),
        "learning_rate": t.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "subsample": t.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_lambda": t.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "class_weight": t.suggest_categorical("class_weight", ["none", "balanced"]),
    },
    # New: LDA component search (integer, limited by n_classes - 1)
    "LDA": lambda t: {
        "n_components": t.suggest_int("n_components", 1, 5),
    },
    # New: PCA component search (float = fraction of variance)
    "PCA": lambda t: {
        "n_components": t.suggest_float("n_components", 0.50, 0.99, step=0.05),
    },
    # New: SelectKBest k selection
    "SelectKBest": lambda t: {
        "k": t.suggest_int("k", 5, min(30, 100)),
    },
}

# Families selected for Optuna tuning (max 5, diverse).
TUNING_ORDER = (
    "LogisticRegression",
    "RandomForestClassifier",
    "ExtraTreesClassifier",
    "HistGradientBoostingClassifier",
    "XGBClassifier",
    "LGBMClassifier",
)

ASYMMETRIC_CV_SPACE = {"RandomForestClassifier", "ExtraTreesClassifier"}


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
def load_and_prepare_data(data_path: str | Path) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load the dataset and return ``(X, y, feature_cols)`` for classification.

    Per the leakage audit, the H2 CSV has `ReservationStatus` which agrees exactly
    with `IsCanceled`; this column is excluded via EXCLUDED_FEATURES.
    """
    frame = load_dataset(data_path)
    issues = validate_schema(frame)
    if issues:
        raise ValueError(f"Schema validation failed: {issues}")

    feature_cols = get_feature_columns(frame)
    X = prepare_feature_frame(frame, feature_cols)
    y = frame[TARGET_COLUMN].astype("float64")

    return X, y, feature_cols


@trace_stage
def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Hold out a deterministic, group-aware 20% test set.

    Duplicate rows are grouped first, so an exact duplicate booking lands wholly
    in either the training set or the test set — never both. The holdout is
    evaluation-only.
    """
    set_global_seed(seed)
    from hotel_booking.preprocessing.leakage import duplicate_groups as _dg
    train_idx, test_idx = group_holdout_indices(
        _dg(X), test_size=test_size, seed=seed, y=y
    )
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
    use_lda: bool = False,
    n_lda_components: int | None = None,
    use_select_k: bool = False,
    k: int = 20,
    balance: str = "none",
    sampling_strategy: float = 1.0,
    random_state: int = SEED,
) -> Pipeline:
    """Wrap *model* behind a leakage-free preprocessor inside one ``Pipeline``.

    Parameters
    ----------
    use_pca : bool
        If True, add PCA reduction after the ColumnTransformer.
    n_components : float or int
        If float, fraction of variance to retain (e.g. 0.95).
        If int, number of components.
    use_lda : bool
        If True, add LDA reduction after the ColumnTransformer (classification only).
    n_lda_components : int or None
        Number of LDA components. If None, auto-determined by LDA (n_classes - 1).
        Only used if use_lda=True.
    use_select_k : bool
        If True, add SelectKBest feature selection after the ColumnTransformer.
    k : int
        Number of top features to select (only used if use_select_k=True).
    balance : {"none", "oversample", "undersample"}
        Resample the *training fold* only, inside the pipeline, before the
        classifier fits. ``"none"`` leaves the class distribution untouched.
    sampling_strategy : float
        Desired minority/majority ratio after resampling.
    """
    preprocessor = build_preprocessor(numeric_cols, categorical_cols, numeric_scaler=scaler)
    if not get_tags(model).input_tags.sparse:
        # One-hot encoding of H2's categorical columns stays sparse (132 columns
        # for a 3k-row sample), which HistGradientBoosting* and MLPClassifier
        # reject. Mirror the regression pipeline's dense-output guard.
        preprocessor.set_params(sparse_threshold=0)
    steps = [("preprocessor", preprocessor)]
    if use_lda:
        steps.append(
            (
                "lda",
                build_lda_transformer(n_components=n_lda_components),
            )
        )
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
                    score_func="mutual_info_classif",
                ),
            )
        )

    if balance != "none":
        # Resampling is a Pipeline step, so it runs on the transformed training
        # fold only; validation folds and the holdout are never resampled.
        model = ResampledClassifier(
            estimator=model,
            strategy=balance,
            sampling_strategy=sampling_strategy,
            random_state=random_state,
        )

    steps.append(("classifier", model))

    return Pipeline(steps=steps)


# ---------------------------------------------------------------------------
# Metrics & CV
# ---------------------------------------------------------------------------

def _positive_proba(estimator: Any, X: pd.DataFrame) -> np.ndarray:
    """Return P(class=1) for a fitted estimator.

    Ranking metrics (ROC-AUC, PR-AUC) and threshold selection are undefined or
    meaningless on hard 0/1 labels: with ``predict`` the ROC curve has a single
    interior point and ``roc_auc`` degenerates to balanced accuracy. Every
    caller in this module therefore scores probabilities, falling back to
    ``decision_function`` and finally to ``predict`` for estimators that expose
    neither.
    """
    if hasattr(estimator, "predict_proba"):
        proba = np.asarray(estimator.predict_proba(X), dtype="float64")
        if proba.ndim == 1:
            return proba
        if proba.shape[1] == 2:
            return proba[:, 1]
        return proba[:, -1]
    if hasattr(estimator, "decision_function"):
        scores = np.asarray(estimator.decision_function(X), dtype="float64")
        return 1.0 / (1.0 + np.exp(-scores))
    return np.asarray(estimator.predict(X), dtype="float64")


def classification_metrics(
    y_true: Any,
    y_score: Any,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Return threshold-free and thresholded classification metrics.

    ``y_score`` must be a probability (or a monotone score) for the positive
    class. ``roc_auc``, ``avg_precision`` and ``log_loss`` are computed from the
    scores themselves; everything else uses *threshold*, which callers set from
    out-of-fold predictions only.
    """
    yt = np.asarray(y_true, dtype="float64")
    ys = np.asarray(y_score, dtype="float64")
    yb = (ys >= float(threshold)).astype(int)
    return {
        "roc_auc": float(roc_auc_score(yt, ys)),
        "avg_precision": float(average_precision_score(yt, ys)),
        "accuracy": float(accuracy_score(yt, yb)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yb)),
        "precision": float(precision_score(yt, yb, zero_division=0)),
        "recall": float(recall_score(yt, yb, zero_division=0)),
        "f1": float(f1_score(yt, yb, zero_division=0)),
        "log_loss": float(log_loss(yt, np.clip(ys, 1e-15, 1 - 1e-15))),
        "decision_threshold": float(threshold),
    }


def compute_train_metrics_classification(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Compute classification metrics on full training data after fitting.

    y_true: actual labels (0/1)
    y_score: predicted probabilities for the positive class
    """
    yt = np.asarray(y_true, dtype="float64")
    ys = np.asarray(y_score, dtype="float64")
    # ROC-AUC and avg_precision use the raw scores (threshold-free)
    roc_auc = float(roc_auc_score(yt, ys))
    avg_precision = float(average_precision_score(yt, ys))
    # For thresholded metrics, use 0.5 threshold (same as holdout evaluation)
    yb = (ys >= 0.5).astype(int)
    accuracy = float(accuracy_score(yt, yb))
    balanced_accuracy = float(balanced_accuracy_score(yt, yb))
    precision = float(precision_score(yt, yb, zero_division=0))
    recall = float(recall_score(yt, yb, zero_division=0))
    f1 = float(f1_score(yt, yb, zero_division=0))
    # Log loss and brier score on training data
    log_loss_val = float(log_loss(yt, np.clip(ys, 1e-15, 1 - 1e-15)))
    brier_score = float(np.mean((yt - ys) ** 2))
    return {
        "roc_auc": roc_auc,
        "avg_precision": avg_precision,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "log_loss": log_loss_val,
        "brier_score": brier_score,
    }


def best_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    grid: np.ndarray,
) -> float:
    """Find the best threshold on *grid* that maximizes F1 score.

    Returns the threshold value itself (not an index).
    """
    best_f1 = -1.0
    best_thresh = grid[0]
    for t in grid:
        y_pred = (y_proba >= t).astype(int)
        try:
            f1 = f1_score(y_true, y_pred, zero_division=0)
        except Exception:
            continue
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = t
    return best_thresh
def cross_validate_pipeline(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    seed: int = SEED,
    groups: Any | None = None,
    threshold: float = 0.5,
) -> tuple[dict[str, float], np.ndarray]:
    """Run leakage-free stratified group K-fold CV.

    Every transformer (imputer, scaler, one-hot encoder, PCA/LDA, feature
    selector) and any fold-internal resampler lives in *pipeline*, so it is fit
    on the training fold only and merely applied to the validation fold.

    Passing *groups* (see :func:`train_groups`) switches to
    ``StratifiedGroupKFold`` and every fold is asserted to be group-disjoint,
    so no exact duplicate booking is fitted and scored in the same fold.

    Returns the aggregated metrics and the out-of-fold **probabilities**. The
    OOF vector is the only legitimate source for decision-threshold tuning.
    """
    splitter = get_cv_splitter(
        "classification",
        n_splits=n_splits,
        seed=seed,
        classification_stratify=True,
        group_aware=groups is not None,
    )
    fold_metrics: list[dict[str, float]] = []
    oof = np.full(len(X), np.nan, dtype="float64")

    for train_idx, val_idx in splitter.split(X, y, groups=groups):
        if groups is not None:
            assert_disjoint_splits(
                np.asarray(groups)[train_idx],
                np.asarray(groups)[val_idx],
                label_a="training fold",
                label_b="validation fold",
            )
        fold_pipeline = clone(pipeline)
        fold_pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
        proba = _positive_proba(fold_pipeline, X.iloc[val_idx])
        oof[val_idx] = proba
        fold_metrics.append(classification_metrics(y.iloc[val_idx], proba, threshold))

    summary: dict[str, float] = {}
    for metric in (
        "roc_auc",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "avg_precision",
        "log_loss",
    ):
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
    train_time_sec: float,
    inference_time_sec: float,
    artifact: Any | None,
    artifact_name: str,
    mlflow_uri: str,
    artifact_root: str,
) -> str | None:
    """Log one promoted run through the shared :class:`ExperimentTracker`."""
    tracker = ExperimentTracker(
        task="classification",
        stage=stage,
        model_name=model_name,
        model_family=model_family or model_family_from_name(model_name),
        uri=mlflow_uri,
        artifact_root=artifact_root,
    )
    metrics = {
        **{k: v for k, v in test_metrics.items()},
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
    balance: str = "none",
) -> dict[str, dict[str, Any]]:
    """Train every candidate model with default parameters and log each run."""
    models = models if models is not None else available_model_factories()
    numeric_cols, categorical_cols = split_feature_types(X_train, feature_cols)
    results: dict[str, dict[str, Any]] = {}

    for model_name, factory in models.items():
        print(f"[baseline] {model_name}")
        model = factory()
        pipeline = make_pipeline(
            model,
            numeric_cols,
            categorical_cols,
            use_pca=False,
            use_lda=False,
            use_select_k=False,
            balance=balance,
            random_state=seed,
        )

        started = time.time()
        cv_summary, _ = cross_validate_pipeline(
            pipeline, X_train, y_train, n_splits, seed, groups=groups
        )
        pipeline.fit(X_train, y_train)
        train_time = time.time() - started

        # Train Score: classification metrics on full training data after fitting
        proba = _positive_proba(pipeline, X_train)
        train_metrics = compute_train_metrics_classification(y_train.values, proba)

        started = time.time()
        proba = _positive_proba(pipeline, X_test)
        inference_time = time.time() - started
        test_metrics = classification_metrics(y_test, proba, threshold=0.5)

        # Train-CV Gap computation (for ROC-AUC, which is higher-is-better)
        # gap = train_roc_auc - cv_roc_auc_mean
        # Positive gap means train AUC is higher than CV (possible overoptimism)
        # Negative gap means train AUC is lower than CV (more realistic)
        cv_roc_auc_mean = cv_summary.get("roc_auc_cv_mean", float("nan"))
        train_roc_auc = train_metrics.get("roc_auc", float("nan"))
        train_cv_gap = train_roc_auc - cv_roc_auc_mean if not (pd.isna(train_roc_auc) or pd.isna(cv_roc_auc_mean)) else float("nan")

        # Overfit Flag: raise if |train_cv_gap| / |cv_roc_auc_mean| > 0.15
        # (15% gap threshold for classification ROC-AUC)
        overfit_flag = False
        if not (pd.isna(train_roc_auc) or pd.isna(cv_roc_auc_mean)) and cv_roc_auc_mean != 0:
            gap_ratio = abs(train_cv_gap) / abs(cv_roc_auc_mean)
            overfit_flag = gap_ratio > 0.15

        params = {
            "model": model_name,
            "decision_threshold": 0.5,
            "balance": balance,
            **model.get_params(deep=False),
        }
        run_id = log_run(
            stage=ExperimentStage.BASELINE.value,
            model_name=model_name,
            model_family=model_family_from_name(model_name),
            params=params,
            cv_summary=cv_summary,
            test_metrics=test_metrics,
            train_time_sec=train_time,
            inference_time_sec=inference_time,
            artifact=pipeline,
            artifact_name=f"classification_{model_name}_baseline.joblib",
            mlflow_uri=mlflow_uri,
            artifact_root=artifact_root,
        )

        results[model_name] = {
            "run_id": run_id,
            "model_family": model_family_from_name(model_name),
            "params": clean_params(params),
            "cv_metrics": cv_summary,
            "test_metrics": test_metrics,
            "train_metrics": train_metrics,
            "train_cv_gap": train_cv_gap,
            "overfit_flag": overfit_flag,
            "pipeline": pipeline,
        }
        print(
            f"  CV ROC-AUC {cv_summary['roc_auc_cv_mean']:.4f} ± {cv_summary['roc_auc_cv_std']:.4f}"
            f" | test ROC-AUC {test_metrics['roc_auc']:.4f}"
            f" | train ROC-AUC {train_metrics['roc_auc']:.4f} gap={train_cv_gap:+.4f} overfit={overfit_flag}"
        )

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
    use_lda: bool = False,
    n_lda_components: int | None = None,
    use_select_k: bool = False,
    k: int = 20,
    balance: str = "none",
) -> dict[str, dict[str, Any]]:
    """Tune the top families with Optuna, maximizing CV ROC-AUC.

    Each study objective evaluates a full leakage-free CV pipeline, so
    preprocessing never sees the validation fold. The promoted run (parent
    MLflow run) is refit on the full training set after the study.

    New parameters:
    - use_pca: if True, add PCA reduction inside each CV fold
    - use_lda: if True, add LDA reduction inside each CV fold (classification)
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

            # Build pipeline with optional PCA, LDA, and SelectKBest
            pipeline = make_pipeline(
                factory(**params),
                numeric_cols,
                categorical_cols,
                use_pca=use_pca,
                n_components=n_components if use_pca else 0.95,
                use_lda=use_lda,
                n_lda_components=(
                    n_lda_components if use_lda else None
                ),
                use_select_k=use_select_k,
                k=k if use_select_k else 20,
                balance=balance,
                random_state=seed,
            )

            summary, _ = cross_validate_pipeline(
                pipeline, X_train, y_train, tuning_folds, seed, groups=groups
            )
            trial.set_user_attr("mean_roc_auc", summary["roc_auc_cv_mean"])
            trial.set_user_attr("std_roc_auc", summary["roc_auc_cv_std"])
            return summary["roc_auc_cv_mean"]

        tracker = ExperimentTracker(
            task="classification",
            stage=ExperimentStage.OPTIMIZED.value,
            model_name=model_name,
            model_family=model_family_from_name(model_name),
            uri=mlflow_uri,
            artifact_root=artifact_root,
        )
        tuner = OptunaTuner(
            task="classification",
            model_family=model_family_from_name(model_name),
            model_name=model_name,
            estimator_fn=lambda trial, _f=factory, _s=space: _f(**_s(trial)),
            direction="maximize",
            n_trials=n_trials,
            timeout_sec=timeout_sec,
            seed=seed,
            tracker=tracker,
            primary_metric="roc_auc",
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
                    use_lda=use_lda,
                    n_lda_components=(
                        n_lda_components if use_lda else None
                    ),
                    use_select_k=use_select_k,
                    k=k if use_select_k else 20,
                    balance=balance,
                    random_state=seed,
                ),
                X_train,
                y_train,
                tuning_folds,
                seed,
                groups=groups,
            )
            default_summary, _ = cross_validate_pipeline(
                make_pipeline(
                    factory(),
                    numeric_cols,
                    categorical_cols,
                    balance=balance,
                    random_state=seed,
                ),
                X_train,
                y_train,
                tuning_folds,
                seed,
                groups=groups,
            )
            if default_summary["roc_auc_cv_mean"] < tuned_summary["roc_auc_cv_mean"]:
                chosen_params: dict[str, Any] = {}
                promotion = "default_params"
            else:
                chosen_params = dict(tuning.best_params)
                promotion = "tuned"
            print(
                f"  tuning CV {tuned_summary['roc_auc_cv_mean']:.4f} vs default "
                f"{default_summary['roc_auc_cv_mean']:.4f} -> promoting {promotion}"
            )

            best_model = factory(**chosen_params)
            pipeline = make_pipeline(
                best_model,
                numeric_cols,
                categorical_cols,
                use_pca=use_pca,
                n_components=n_components if use_pca else 0.95,
                use_lda=use_lda,
                n_lda_components=(
                    n_lda_components if use_lda else None
                ),
                use_select_k=use_select_k,
                k=k if use_select_k else 20,
                balance=balance,
                random_state=seed,
            )

            started = time.time()
            cv_summary, oof = cross_validate_pipeline(
                pipeline, X_train, y_train, cv_folds, seed, groups=groups
            )
            # Decision threshold is chosen on out-of-fold training predictions
            # only, then frozen for the holdout evaluation.
            decision_threshold = best_threshold(
                np.asarray(y_train, dtype="float64"), oof, THRESHOLD_GRID
            )
            pipeline.fit(X_train, y_train)
            train_time = time.time() - started

            started = time.time()
            proba = _positive_proba(pipeline, X_test)
            inference_time = time.time() - started
            test_metrics = classification_metrics(y_test, proba, threshold=decision_threshold)

            tracker.log_params(
                clean_params(
                    {
                        "model": model_name,
                        "promotion": promotion,
                        "decision_threshold": decision_threshold,
                        "balance": balance,
                        **chosen_params,
                    }
                )
            )
            tracker.log_metrics(
                loggable_metrics(
                    {
                        **test_metrics,
                        **cv_summary,
                        "train_time_sec": train_time,
                        "inference_time_sec": inference_time,
                        "n_trials": float(tuning.n_completed_trials),
                        "study_best_rmse": float(tuning.best_score),
                    }
                )
            )
            tracker.log_model_artifact(
                pipeline, f"classification_{model_name}_tuned.joblib"
            )

        results[model_name] = {
            "run_id": tracker.run_id,
            "model_family": model_family_from_name(model_name),
            "params": clean_params(
                {
                    "model": model_name,
                    "promotion": promotion,
                    "decision_threshold": decision_threshold,
                    "balance": balance,
                    **chosen_params,
                }
            ),
            "best_params": chosen_params,
            "decision_threshold": decision_threshold,
            "cv_metrics": cv_summary,
            "test_metrics": test_metrics,
            "pipeline": pipeline,
            "n_trials": tuning.n_completed_trials,
        }
        print(
            f"  best CV ROC-AUC {tuning.best_score:.4f} | promoted CV "
            f"{cv_summary['roc_auc_cv_mean']:.4f} | test ROC-AUC {test_metrics['roc_auc']:.4f}"
        )

    return results


# ---------------------------------------------------------------------------
# Ensembles
# ---------------------------------------------------------------------------

class WeightedAverageClassifier(ClassifierMixin, BaseEstimator):
    """Non-negative weighted average of fitted classifiers (sklearn-compatible)."""

    def __init__(self, estimators: list[tuple[str, Any]], weights: list[float]):
        self.estimators = estimators
        self.weights = weights

    def fit(self, X: Any, y: Any) -> WeightedAverageClassifier:
        for _, estimator in self.estimators:
            estimator.fit(X, y)
        # Fitted attribute required by sklearn's ``check_is_fitted``.
        self.estimators_ = list(self.estimators)
        self.n_features_in_ = np.asarray(X).shape[1]
        classes = getattr(self.estimators_[0][1], "classes_", None)
        self.classes_ = np.asarray(classes) if classes is not None else np.array([0, 1])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Weighted average of the base models' positive-class probabilities."""
        probabilities = np.column_stack(
            [
                np.asarray(estimator.predict_proba(X), dtype="float64")[:, -1]
                for _, estimator in self.estimators_
            ]
        )
        weights = np.asarray(self.weights, dtype="float64")
        positive = probabilities @ weights
        return np.column_stack([1.0 - positive, positive])

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, -1] >= 0.5).astype(int)


def _top_tuned_models(
    tuned_models: dict[str, dict[str, Any]],
    k: int = 3,
) -> dict[str, dict[str, Any]]:
    ordered = sorted(
        tuned_models.items(), key=lambda item: item[1]["cv_metrics"]["roc_auc_cv_mean"]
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
    balance: str = "none",
) -> dict[str, dict[str, Any]]:
    """Evaluate soft voting, stacking and OOF-weighted blending over the tuned top 3."""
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
            model,
            numeric_cols,
            categorical_cols,
            use_pca=False,
            use_lda=False,
            use_select_k=False,
            balance=balance,
            random_state=seed,
        )
        started = time.time()
        cv_summary, oof = cross_validate_pipeline(
            pipeline, X_train, y_train, n_splits, seed, groups=groups
        )
        # Same rule as the single models: the threshold is selected on
        # out-of-fold training predictions and then frozen for the holdout.
        decision_threshold = best_threshold(
            np.asarray(y_train, dtype="float64"), oof, THRESHOLD_GRID
        )
        pipeline.fit(X_train, y_train)
        train_time = time.time() - started

        started = time.time()
        proba = _positive_proba(pipeline, X_test)
        inference_time = time.time() - started
        test_metrics = classification_metrics(y_test, proba, threshold=decision_threshold)
        params = {**params, "decision_threshold": decision_threshold, "balance": balance}

        run_id = log_run(
            stage=ExperimentStage.ENSEMBLE.value,
            model_name=name,
            model_family=family,
            params=params,
            cv_summary=cv_summary,
            test_metrics=test_metrics,
            train_time_sec=train_time,
            inference_time_sec=inference_time,
            artifact=pipeline,
            artifact_name=f"classification_{name}_ensemble.joblib",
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
            f"  CV ROC-AUC {cv_summary['roc_auc_cv_mean']:.4f} | "
            f"test ROC-AUC {test_metrics['roc_auc']:.4f}"
        )

    print("[ensemble] VotingClassifier (soft)")
    _evaluate(
        "VotingClassifier",
        VotingClassifier(
            estimators=fresh_bases(),
            voting="soft",
            n_jobs=1,
        ),
        {"estimators": [name for name, _ in base_estimators], "voting": "soft"},
        model_family_from_name("VotingClassifier"),
    )

    print("[ensemble] StackingClassifier")
    _evaluate(
        "StackingClassifier",
        StackingClassifier(
            estimators=fresh_bases(),
            final_estimator=LogisticRegression(random_state=seed, max_iter=2000),
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=seed),
            n_jobs=1,
        ),
        {
            "estimators": [name for name, _ in base_estimators],
            "final_estimator": "LogisticRegression",
            "cv": 3,
        },
        model_family_from_name("StackingClassifier"),
    )

    print("[ensemble] WeightedBlending (OOF probabilities)")
    # Compute OOF probability predictions for each base model
    oof_matrix = np.column_stack(
        [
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
    )

    from scipy.optimize import nnls

    weights, _ = nnls(oof_matrix, np.asarray(y_train, dtype="float64"))
    if weights.sum() <= 0:
        weights = np.full(len(weights), 1.0 / len(weights))
    else:
        weights = weights / weights.sum()

    blender = WeightedAverageClassifier(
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

def class_balance_comparison(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_cols: list[str],
    *,
    model_name: str = "LogisticRegression",
    n_splits: int = 5,
    seed: int = SEED,
    groups: Any | None = None,
) -> dict[str, dict[str, float]]:
    """Compare class-balancing strategies under identical, fold-safe CV.

    All four arms use the same splitter and the same preprocessing pipeline;
    only the balancing mechanism changes:

    * ``unbalanced`` — no weighting, no resampling (reference arm).
    * ``class_weight_balanced`` — loss weighting (``class_weight="balanced"``).
    * ``random_oversample`` — minority rows duplicated inside the training fold.
    * ``random_undersample`` — majority rows dropped inside the training fold.

    Resampling is a Pipeline step (``ResampledClassifier``), so nothing leaks
    into the validation fold. The decision threshold is tuned on the resulting
    out-of-fold probabilities, never on the holdout.
    """
    factory = available_model_factories()[model_name]
    numeric_cols, categorical_cols = split_feature_types(X_train, feature_cols)
    arms: dict[str, dict[str, Any]] = {
        "unbalanced": {"balance": "none", "params": {}},
        "class_weight_balanced": {
            "balance": "none",
            "params": {"class_weight": "balanced"},
        },
        "random_oversample": {"balance": "oversample", "params": {}},
        "random_undersample": {"balance": "undersample", "params": {}},
    }

    results: dict[str, dict[str, float]] = {}
    for label, spec in arms.items():
        try:
            model = factory(**spec["params"])
        except TypeError:
            # The family does not accept this weighting argument; skip that arm.
            continue
        pipeline = make_pipeline(
            model,
            numeric_cols,
            categorical_cols,
            balance=spec["balance"],
            random_state=seed,
        )
        summary, oof = cross_validate_pipeline(
            pipeline, X_train, y_train, n_splits, seed, groups=groups
        )
        threshold = best_threshold(
            np.asarray(y_train, dtype="float64"), oof, THRESHOLD_GRID
        )
        labels = (oof >= threshold).astype(int)
        summary["decision_threshold_oof"] = float(threshold)
        summary["f1_at_tuned_threshold"] = float(
            f1_score(y_train, labels, zero_division=0)
        )
        summary["balanced_accuracy_at_tuned_threshold"] = float(
            balanced_accuracy_score(y_train, labels)
        )
        results[label] = summary
    return results


def run_classification_pipeline(
    data_path: str = "data/raw/H2.csv",
    mlflow_uri: str = "sqlite:///artifacts/metrics.db",
    artifact_root: str = "artifacts",
    output_dir: str = "outputs",
    report_dir: str = "docs/reports",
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
    use_lda: bool = False,
    n_lda_components: int | None = None,
    use_select_k: bool = False,
    k: int = 20,
    balance: str = "none",
) -> dict[str, Any]:
    """Run the complete classification pipeline and write the tracked reports.

    Parameters
    ----------
    use_pca : bool
        If True, apply PCA dimensionality reduction inside each CV fold (retain
        *n_components* fraction of variance or number of components).
    n_components : float or int
        Passed to ``build_pca_transformer`` when *use_pca* is True. If float,
        fraction of variance (e.g. 0.95). If int, absolute number of components.
    use_lda : bool
        If True, apply LDA dimensionality reduction inside each CV fold.
        LDA is supervised and requires class labels; fitted inside CV folds only.
    n_lda_components : int or None
        Number of LDA components. If None, auto-determined by LDA (n_classes - 1).
        Only used if use_lda=True.
    use_select_k : bool
        If True, apply SelectKBest feature selection inside each CV fold.
    k : int
        Number of top features to select when *use_select_k* is True.
    """
    # Step 0 — Lock every random source so runs are reproducible.
    set_global_seed(seed)
    print("=" * 70)
    print("CLASSIFICATION PIPELINE — IsCanceled")
    print("=" * 70)

    # Step 1 — Load H2, validate the schema, drop the target/leakage columns.
    X, y, feature_cols = load_and_prepare_data(data_path)
    print(f"[data] rows={len(X)} features={len(feature_cols)}")

    # Step 2 — Hold out the evaluation split once; tuning never sees it again.
    X_train, X_test, y_train, y_test = split_data(X, y, seed=seed)
    groups = train_groups(X, X_train)
    print(f"[data] train={len(X_train)} test={len(X_test)}")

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
        balance=balance,
    )

    # Step 4 — Optimize: Optuna tunes each selected family, maximizing CV ROC-AUC.
    # New: passes use_pca, use_lda, and use_select_k flags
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
        use_lda=use_lda,
        n_lda_components=n_lda_components,
        use_select_k=use_select_k,
        k=k,
        balance=balance,
    )

    # Step 5 — Ensembles over the tuned top-3 (voting, stacking, blending).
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
            balance=balance,
        )

    # Step 6 — Rank every promoted run and write the tracked reports.
    promoted, csv_path, md_path = generate_leaderboard(
        task="classification",
        primary_metric=PRIMARY_METRIC,
        higher_is_better=True,
        raw_output_dir=output_dir,
        report_dir=report_dir,
    )
    summary_path = write_summary_csv("classification", promoted, report_dir)

    # Step 7 — Threshold sweep and class-balancing comparison, both computed
    # from out-of-fold training predictions only.
    sensitivity: dict[str, Any] = {}
    if run_sensitivity:
        reference_name = next(iter(tuned_results or baseline_results))
        reference = (tuned_results or baseline_results)[reference_name]
        reference_pipeline = reference["pipeline"]
        _, oof_predictions = cross_validate_pipeline(
            reference_pipeline, X_train, y_train, n_splits, seed, groups=groups
        )
        y_train_array = np.asarray(y_train, dtype="float64")
        threshold_metrics = []
        for threshold in np.linspace(0.1, 0.9, 9):
            metrics = classification_metrics(
                y_train_array, oof_predictions, threshold=float(threshold)
            )
            threshold_metrics.append(
                {
                    "threshold": float(threshold),
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                }
            )

        balance_results = class_balance_comparison(
            X_train,
            y_train,
            feature_cols,
            n_splits=n_splits,
            seed=seed,
            groups=groups,
        )

        sensitivity = {
            "reference_model": reference_name,
            "threshold_metrics": threshold_metrics,
            "class_balance_comparison": balance_results,
        }
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        Path(output_dir, "classification_threshold_sensitivity.json").write_text(
            json.dumps(sensitivity, indent=2), encoding="utf-8"
        )
        print(
            f"[sensitivity] {len(threshold_metrics)} thresholds and "
            f"{len(balance_results)} balancing arms from OOF predictions"
        )

    print(f"[report] {csv_path}")
    print(f"[report] {md_path}")
    print(f"[report] {summary_path}")
    print("CLASSIFICATION PIPELINE COMPLETE")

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
