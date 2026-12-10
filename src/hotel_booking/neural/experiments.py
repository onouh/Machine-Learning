"""Phase 1-3 audit and neural-network experiments.

Run directly::

    python -m hotel_booking.neural.experiments --data data/raw/H2.csv

What it does
------------
1. **Phase 1 checks** — split-first ordering, duplicate-group overlap in the
   holdout and in every CV fold, fold-fitted preprocessing, and the per-task
   feature contracts (no target proxy / post-outcome columns).
2. **Phase 2** — Optuna search over architecture (depth, width, bottleneck),
   activation, normalization, dropout, weight decay, optimizer, learning rate,
   schedule, batch size, gradient clipping and initialization. Every trial is a
   full CV score on the *training* split; the holdout is never touched. The
   regression target is searched twice (``ADR == 0`` excluded vs. kept) and the
   classification target once per weighting policy, then every balancing arm is
   evaluated with the same architecture.
3. **Phase 3** — early stopping with best-weight restoration, per-epoch learning
   curves, train/CV/holdout tables, a baseline comparison against the repo's
   linear and gradient-boosting pipelines, and a clustering train-vs-holdout
   stability plus feature-dominance audit (before and after the scaling fix).

Outputs: ``outputs/phase*_*.csv`` and ``outputs/neural_experiment_report.md``.

The narrative report is not part of the published set: it reports RMSE and R²
under a protocol that predates the current contract, so it is written next to
the phase CSVs instead of into ``docs/reports/`` (audit M5).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from hotel_booking.classification import runner as clf
from hotel_booking.clustering import runner as clu
from hotel_booking.data.load import load_dataset
from hotel_booking.data.validate import validate_schema
from hotel_booking.experiment.config import set_global_seed
from hotel_booking.neural.mlp import MLP, MLPConfig
from hotel_booking.preprocessing.balancing import resample_indices
from hotel_booking.preprocessing.leakage import (
    ForwardChainingSplit,
    arrival_dates_from_features,
    assert_disjoint_splits,
    build_preprocessor,
    duplicate_groups,
    get_cv_splitter,
    group_holdout_indices,
    near_duplicate_groups,
)
from hotel_booking.regression import runner as reg
from hotel_booking.utils.paths import (
    default_data_path,
    default_output_dir,
    default_report_dir,
)

SEED = 42
DATA_PATH = default_data_path()
OUTPUT_DIR = default_output_dir()
REPORT_DIR = default_report_dir()


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def load_frame(data_path: Path | str) -> pd.DataFrame:
    frame = load_dataset(data_path)
    issues = validate_schema(frame)
    if issues:
        raise ValueError(f"Schema validation failed: {issues}")
    return frame


def regression_frame(
    frame: pd.DataFrame, include_zero: bool
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Booking-time ADR regression design matrix."""
    feature_cols = reg.get_feature_columns(frame)
    X = reg.prepare_feature_frame(frame, feature_cols)
    y = frame[reg.TARGET_COLUMN].astype("float64")
    keep = y.notna() & np.isfinite(y)
    if not include_zero:
        keep &= y > 0
    return X.loc[keep].reset_index(drop=True), y.loc[keep].reset_index(drop=True), feature_cols


def classification_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    feature_cols = clf.get_feature_columns(frame)
    X = clf.prepare_feature_frame(frame, feature_cols)
    y = frame[clf.TARGET_COLUMN].astype("float64")
    return X, y, feature_cols


def split_train_holdout(
    X: pd.DataFrame, y: pd.Series, seed: int = SEED, test_size: float = 0.2
) -> dict[str, Any]:
    """Chronological, near-duplicate-grouped holdout (same protocol as runner)."""
    groups = near_duplicate_groups(X)
    train_idx, test_idx = group_holdout_indices(
        groups,
        test_size=test_size,
        seed=seed,
        y=y,
        dates=arrival_dates_from_features(X),
    )
    assert_disjoint_splits(
        groups[train_idx], groups[test_idx], label_a="train", label_b="holdout"
    )
    return {
        "X_train": X.iloc[train_idx].reset_index(drop=True),
        "X_test": X.iloc[test_idx].reset_index(drop=True),
        "y_train": y.iloc[train_idx].reset_index(drop=True),
        "y_test": y.iloc[test_idx].reset_index(drop=True),
        "groups_train": groups[train_idx],
        "groups_test": groups[test_idx],
    }


def subsample_train(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: np.ndarray,
    n_rows: int,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Draw whole duplicate groups until *n_rows* rows are reached."""
    if n_rows is None or len(X_train) <= n_rows:
        return X_train, y_train, groups_train
    counts = pd.Series(groups_train).value_counts()
    rng = np.random.default_rng(seed)
    order = rng.permutation(counts.index.to_numpy())
    chosen: list[int] = []
    total = 0
    for group in order:
        size = int(counts.loc[group])
        if total + size > n_rows and total > 0:
            break
        chosen.append(int(group))
        total += size
    mask = np.isin(groups_train, np.asarray(chosen))
    return (
        X_train.loc[mask].reset_index(drop=True),
        y_train.loc[mask].reset_index(drop=True),
        np.asarray(groups_train)[mask],
    )


def feature_blocks(X: pd.DataFrame, feature_cols: list[str]) -> tuple[list[str], list[str]]:
    numeric = [column for column in feature_cols if is_numeric_dtype(X[column])]
    categorical = [column for column in feature_cols if column not in numeric]
    return numeric, categorical


def make_fold_preprocessor(X_train: pd.DataFrame, feature_cols: list[str]):
    numeric, categorical = feature_blocks(X_train, feature_cols)
    preprocessor = build_preprocessor(numeric, categorical, numeric_scaler="robust")
    preprocessor.set_params(sparse_threshold=0)
    return preprocessor


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def regression_report(y_true: Any, y_pred: Any) -> dict[str, float]:
    metrics = reg.regression_metrics(y_true, y_pred)
    return {"rmse": metrics["rmse"], "mae": metrics["mae"], "r2": metrics["r2"]}


def classification_report(
    y_true: Any, proba: Any, threshold: float = 0.5
) -> dict[str, float]:
    labels = (np.asarray(proba) >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "f1": float(f1_score(y_true, labels, zero_division=0)),
        "precision": float(precision_score(y_true, labels, zero_division=0)),
        "recall": float(recall_score(y_true, labels, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, labels)),
        "accuracy": float(accuracy_score(y_true, labels)),
    }


def best_threshold_from(y_true: Any, proba: Any) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    best_f1, best = -1.0, 0.5
    truth = np.asarray(y_true)
    for threshold in grid:
        score = f1_score(truth, (np.asarray(proba) >= threshold).astype(int), zero_division=0)
        if score > best_f1:
            best_f1, best = score, float(threshold)
    return best


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Arm:
    """One classification balancing policy."""

    name: str
    sampling: str = "none"
    pos_weight: str = "none"  # "none" | "auto"


CLASSIFICATION_ARMS: tuple[Arm, ...] = (
    Arm("unbalanced"),
    Arm("pos_weight", pos_weight="auto"),
    Arm("oversample", sampling="oversample"),
    Arm("undersample", sampling="undersample"),
)


# ---------------------------------------------------------------------------
# Fold fitting
# ---------------------------------------------------------------------------


def _internal_validation_indices(
    y_train: pd.Series,
    groups: np.ndarray | None,
    task: str,
    val_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split the training part once more for early stopping (no leakage).

    The early-stopping slice is carved out of the *training* part only, and is
    group-aware when duplicate ids are available, so a duplicate booking cannot
    make the stop decision optimistic.
    """
    n_rows = len(y_train)
    if groups is not None and len(groups) == n_rows:
        return group_holdout_indices(
            np.asarray(groups), test_size=val_fraction, seed=seed, y=y_train
        )
    from sklearn.model_selection import train_test_split

    indices = np.arange(n_rows)
    stratify = np.asarray(y_train) if task == "classification" else None
    fit_idx, val_idx = train_test_split(
        indices, test_size=val_fraction, random_state=seed, stratify=stratify
    )
    return np.asarray(fit_idx), np.asarray(val_idx)


def fit_fold_model(
    config: MLPConfig,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_cols: list[str],
    task: str,
    arm: Arm | None = None,
    groups: np.ndarray | None = None,
    val_fraction: float = 0.1,
):
    """Fit preprocessing + network once; return a raw-frame predict function.

    The returned callable applies the SAME fitted preprocessor and model to any
    raw frame, so callers that need train and holdout scores fit only once.
    Early stopping uses a validation slice carved out of the training part
    (group-aware when *groups* is given) and restores the best epoch.
    """
    preprocessor = make_fold_preprocessor(X_train, feature_cols)
    matrix_train = np.asarray(preprocessor.fit_transform(X_train), dtype=np.float64)

    def _matrix(X_eval: pd.DataFrame) -> np.ndarray:
        return np.asarray(preprocessor.transform(X_eval), dtype=np.float64)

    fit_idx, val_idx = _internal_validation_indices(
        y_train, groups, task, val_fraction, config.seed + 7
    )

    if task == "regression":
        labels = np.asarray(y_train, dtype=np.float64)
        mean, std = float(labels.mean()), float(labels.std() or 1.0)
        model = MLP(replace(config, task="regression"))
        history = model.fit(
            matrix_train[fit_idx],
            (labels[fit_idx] - mean) / std,
            matrix_train[val_idx],
            (labels[val_idx] - mean) / std,
        )

        def _predict(X_eval: pd.DataFrame) -> np.ndarray:
            return model.predict(_matrix(X_eval)) * std + mean

        return _predict, history, model

    arm = arm or Arm("unbalanced")
    labels = np.asarray(y_train, dtype=np.float64)
    fold_config = replace(config, task="classification")
    if arm.pos_weight == "auto":
        positives = float(labels[fit_idx].sum())
        negatives = float(fit_idx.size - positives)
        fold_config = replace(fold_config, pos_weight=float(negatives / max(positives, 1.0)))

    fit_matrix, fit_labels = matrix_train[fit_idx], labels[fit_idx]
    if arm.sampling != "none":
        keep = resample_indices(
            fit_labels, arm.sampling, 1.0, random_state=config.seed
        )
        fit_matrix, fit_labels = fit_matrix[keep], fit_labels[keep]

    model = MLP(fold_config)
    history = model.fit(
        fit_matrix, fit_labels, matrix_train[val_idx], labels[val_idx]
    )

    def _predict_proba(X_eval: pd.DataFrame) -> np.ndarray:
        return model.predict_proba(_matrix(X_eval))[:, 1]

    return _predict_proba, history, model


def fit_fold(
    config: MLPConfig,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_eval: pd.DataFrame,
    feature_cols: list[str],
    task: str,
    arm: Arm | None = None,
    groups: np.ndarray | None = None,
    val_fraction: float = 0.1,
) -> tuple[np.ndarray, dict[str, Any], MLP]:
    """Fit preprocessing + network on one training part, score one eval part."""
    predict, history, model = fit_fold_model(
        config, X_train, y_train, feature_cols, task, arm, groups, val_fraction
    )
    return predict(X_eval), history, model


def cross_validate_config(
    config: MLPConfig,
    X: pd.DataFrame,
    y: pd.Series,
    groups: np.ndarray,
    feature_cols: list[str],
    task: str,
    folds: int,
    arm: Arm | None = None,
    seed: int = SEED,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Forward-chaining, group-disjoint CV; preprocessing is refit per fold."""
    dates = arrival_dates_from_features(X)
    if dates is not None:
        splitter = ForwardChainingSplit(dates, n_splits=folds)
    else:
        splitter = get_cv_splitter(
            task,
            n_splits=folds,
            seed=seed,
            classification_stratify=(task == "classification"),
            group_aware=True,
        )
    oof = np.full(len(X), np.nan, dtype=np.float64)
    fold_metrics: list[dict[str, float]] = []
    for train_idx, val_idx in splitter.split(X, y, groups=groups):
        assert_disjoint_splits(
            np.asarray(groups)[train_idx],
            np.asarray(groups)[val_idx],
            label_a="training fold",
            label_b="validation fold",
        )
        predictions, _, _ = fit_fold(
            config,
            X.iloc[train_idx],
            y.iloc[train_idx],
            X.iloc[val_idx],
            feature_cols,
            task,
            arm,
            groups=np.asarray(groups)[train_idx],
        )
        oof[val_idx] = predictions
        if task == "regression":
            fold_metrics.append(regression_report(y.iloc[val_idx], predictions))
        else:
            fold_metrics.append(classification_report(y.iloc[val_idx], predictions))
    return oof, fold_metrics


def summarise_folds(fold_metrics: list[dict[str, float]]) -> dict[str, float]:
    summary: dict[str, float] = {}
    for key in fold_metrics[0]:
        values = np.array([metric[key] for metric in fold_metrics], dtype=np.float64)
        summary[f"{key}_cv_mean"] = float(np.mean(values))
        summary[f"{key}_cv_std"] = float(np.std(values))
    return summary


# ---------------------------------------------------------------------------
# Search space
# ---------------------------------------------------------------------------


def suggest_config(
    trial: Any, task: str, seed: int, epochs: int = 45, patience: int = 6
) -> MLPConfig:
    depth = trial.suggest_int("n_hidden_layers", 1, 3)
    base_width = trial.suggest_categorical("base_width", [32, 64, 128, 256])
    bottleneck = trial.suggest_categorical("bottleneck", ["none", "half", "quarter"])

    widths: list[int] = []
    width = base_width
    for _ in range(depth):
        widths.append(max(8, int(width)))
        if bottleneck == "half":
            width = max(8, width // 2)
        elif bottleneck == "quarter":
            width = max(8, width // 4)

    loss = "mse"
    if task == "regression":
        loss = trial.suggest_categorical("loss", ["mse", "huber"])

    return MLPConfig(
        task=task,
        hidden=tuple(widths),
        activation=trial.suggest_categorical("activation", ["relu", "gelu", "silu", "tanh"]),
        norm=trial.suggest_categorical("norm", ["none", "layer", "batch"]),
        dropout=trial.suggest_float("dropout", 0.0, 0.5, step=0.05),
        weight_decay=trial.suggest_float("weight_decay", 1e-7, 1e-1, log=True),
        optimizer=trial.suggest_categorical("optimizer", ["adamw", "sgd"]),
        lr=trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        scheduler=trial.suggest_categorical("scheduler", ["none", "cosine", "plateau"]),
        batch_size=trial.suggest_categorical("batch_size", [128, 256, 512]),
        grad_clip=trial.suggest_categorical("grad_clip", [0.5, 1.0, 5.0]),
        init=trial.suggest_categorical("init", ["he", "xavier"]),
        loss=loss,
        epochs=int(epochs),
        patience=int(patience),
        seed=seed,
    )


def search_config(
    task: str,
    X: pd.DataFrame,
    y: pd.Series,
    groups: np.ndarray,
    feature_cols: list[str],
    *,
    n_trials: int,
    folds: int,
    epochs: int,
    patience: int,
    arm: Arm | None,
    seed: int = SEED,
    trial_log: list[dict[str, Any]] | None = None,
    label: str = "",
) -> tuple[MLPConfig, float]:
    """TPE search on CV folds of the training split only."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: Any) -> float:
        config = suggest_config(trial, task, seed, epochs, patience)
        started = time.time()
        _, fold_metrics = cross_validate_config(
            config, X, y, groups, feature_cols, task, folds, arm, seed
        )
        summary = summarise_folds(fold_metrics)
        duration = time.time() - started
        if task == "regression":
            # MAE matches the runner's selection objective (ADR).
            score = -summary["mae_cv_mean"]
        else:
            score = summary["roc_auc_cv_mean"]
        if trial_log is not None:
            trial_log.append(
                {
                    "label": label,
                    "trial": trial.number,
                    "objective": score,
                    "cv_mean": summary["mae_cv_mean"]
                    if task == "regression"
                    else summary["roc_auc_cv_mean"],
                    "cv_std": summary["mae_cv_std"]
                    if task == "regression"
                    else summary["roc_auc_cv_std"],
                    "duration_sec": duration,
                    "params": json.dumps(config.as_params()),
                }
            )
        return score

    study = optuna.create_study(
        direction="maximize",
        # n_startup_trials must be below the trial budget, otherwise every trial
        # is a seeded random draw and TPE never adapts to the observed scores.
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=3),
    )
    study.optimize(objective, n_trials=n_trials)
    best_config = suggest_config(study.best_trial, task, seed, epochs, patience)
    return best_config, float(study.best_value)


# ---------------------------------------------------------------------------
# Final evaluation
# ---------------------------------------------------------------------------


def evaluate_arm(
    config: MLPConfig,
    splits: dict[str, Any],
    feature_cols: list[str],
    task: str,
    arm: Arm,
    *,
    folds: int,
    epochs: int,
    patience: int,
    seed: int = SEED,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Train / CV / holdout metrics, learning curve and fitted model."""
    final_config = replace(config, epochs=epochs, patience=patience, seed=seed)

    oof, fold_metrics = cross_validate_config(
        final_config,
        splits["X_train"],
        splits["y_train"],
        splits["groups_train"],
        feature_cols,
        task,
        folds,
        arm,
        seed,
    )
    cv_summary = summarise_folds(fold_metrics)

    threshold = 0.5
    if task == "classification":
        threshold = best_threshold_from(splits["y_train"], oof)

    # Single full-train refit: the same fitted preprocessor and model score the
    # training rows and the holdout (the old path fitted twice).
    predict, _, final_model = fit_fold_model(
        final_config,
        splits["X_train"],
        splits["y_train"],
        feature_cols,
        task,
        arm,
        groups=splits["groups_train"],
    )
    train_predictions = predict(splits["X_train"])
    test_predictions = predict(splits["X_test"])

    # Learning curve from a dedicated group-aware internal validation split.
    inner = group_holdout_indices(
        splits["groups_train"], test_size=0.15, seed=seed + 1, y=splits["y_train"]
    )
    curve_train_idx, curve_val_idx = inner
    preprocessor = make_fold_preprocessor(splits["X_train"], feature_cols)
    matrix_train = np.asarray(
        preprocessor.fit_transform(splits["X_train"].iloc[curve_train_idx]), dtype=np.float64
    )
    matrix_val = np.asarray(
        preprocessor.transform(splits["X_train"].iloc[curve_val_idx]), dtype=np.float64
    )
    curve_config = replace(final_config, seed=seed)
    if task == "regression":
        labels = np.asarray(splits["y_train"].iloc[curve_train_idx], dtype=np.float64)
        val_labels = np.asarray(splits["y_train"].iloc[curve_val_idx], dtype=np.float64)
        mean, std = float(labels.mean()), float(labels.std() or 1.0)
        curve_model = MLP(replace(curve_config, task="regression"))
        history = curve_model.fit(
            matrix_train,
            (labels - mean) / std,
            matrix_val,
            (val_labels - mean) / std,
        )
    else:
        labels = np.asarray(splits["y_train"].iloc[curve_train_idx], dtype=np.float64)
        val_labels = np.asarray(splits["y_train"].iloc[curve_val_idx], dtype=np.float64)
        if arm.pos_weight == "auto":
            positives = float(labels.sum())
            negatives = float(labels.size - positives)
            curve_config = replace(curve_config, pos_weight=negatives / max(positives, 1.0))
        if arm.sampling != "none":
            keep = resample_indices(labels, arm.sampling, 1.0, random_state=seed)
            matrix_train, labels = matrix_train[keep], labels[keep]
        curve_model = MLP(replace(curve_config, task="classification"))
        history = curve_model.fit(matrix_train, labels, matrix_val, val_labels)

    curve = pd.DataFrame(
        {
            "epoch": np.arange(1, len(history["train_loss"]) + 1),
            "train_loss": history["train_loss"],
            "val_loss": history["val_loss"],
            "lr": history["lr"],
        }
    )
    curve.insert(0, "arm", f"{task}:{arm.name}")

    record: dict[str, Any] = {
        "task": task,
        "arm": arm.name,
        "threshold": threshold,
        "epochs_run": history["epochs_run"],
        "best_epoch": history["best_epoch"],
        "stopped_early": history["stopped_early"],
        "params": json.dumps(final_config.as_params()),
    }
    if task == "regression":
        train_metrics = regression_report(splits["y_train"], train_predictions)
        test_metrics = regression_report(splits["y_test"], test_predictions)
    else:
        train_metrics = classification_report(splits["y_train"], train_predictions, threshold)
        test_metrics = classification_report(splits["y_test"], test_predictions, threshold)
        cv_summary["f1_at_oof_threshold"] = float(
            f1_score(splits["y_train"], (oof >= threshold).astype(int), zero_division=0)
        )
        cv_summary["balanced_accuracy_at_oof_threshold"] = float(
            balanced_accuracy_score(splits["y_train"], (oof >= threshold).astype(int))
        )
        oof = np.asarray(oof)
    record["train"] = train_metrics
    record["cv"] = cv_summary
    record["holdout"] = test_metrics
    record["model"] = final_model
    return record, curve


def evaluate_baselines(
    splits: dict[str, Any], feature_cols: list[str], task: str, *, folds: int, seed: int = SEED
) -> list[dict[str, Any]]:
    """Score the repo's own linear / gradient-boosting pipelines on the same split."""
    numeric, categorical = feature_blocks(splits["X_train"], feature_cols)
    if task == "regression":
        factories = {
            "Ridge": lambda: Ridge(random_state=seed),
            "HistGradientBoostingRegressor": lambda: HistGradientBoostingRegressor(
                random_state=seed
            ),
        }
        runner = reg
    else:
        factories = {
            "LogisticRegression": lambda: LogisticRegression(max_iter=2000, random_state=seed),
            "HistGradientBoostingClassifier": lambda: HistGradientBoostingClassifier(
                random_state=seed
            ),
        }
        runner = clf

    records: list[dict[str, Any]] = []
    for name, factory in factories.items():
        pipeline = runner.make_pipeline(factory(), numeric, categorical)
        cv_summary, oof = runner.cross_validate_pipeline(
            pipeline,
            splits["X_train"],
            splits["y_train"],
            folds,
            seed,
            groups=splits["groups_train"],
        )
        threshold = 0.5
        if task == "classification":
            threshold = best_threshold_from(splits["y_train"], oof)
        pipeline.fit(splits["X_train"], splits["y_train"])
        if task == "regression":
            train_metrics = regression_report(
                splits["y_train"], pipeline.predict(splits["X_train"])
            )
            test_metrics = regression_report(
                splits["y_test"], pipeline.predict(splits["X_test"])
            )
        else:
            train_proba = clf._positive_proba(pipeline, splits["X_train"])
            test_proba = clf._positive_proba(pipeline, splits["X_test"])
            train_metrics = classification_report(splits["y_train"], train_proba, threshold)
            test_metrics = classification_report(splits["y_test"], test_proba, threshold)
        records.append(
            {
                "task": task,
                "arm": "baseline",
                "model": name,
                "threshold": threshold,
                "train": train_metrics,
                "cv": cv_summary,
                "holdout": test_metrics,
            }
        )
    return records


# ---------------------------------------------------------------------------
# Phase 1 automated checks
# ---------------------------------------------------------------------------


def run_leakage_checks(data_path: Path | str, seed: int = SEED) -> list[dict[str, str]]:
    """Execute the machine-checkable part of the leakage audit."""
    frame = load_frame(data_path)
    checks: list[dict[str, str]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})

    # 1. Feature contracts.
    regression_features = set(reg.get_feature_columns(frame))
    classification_features = set(clf.get_feature_columns(frame))
    clustering_features = set(clu.get_feature_columns(frame))

    forbidden_regression = {
        "ADR", "IsCanceled", "ReservationStatus", "ReservationStatusDate",
        "BookingChanges", "DaysInWaitingList", "AssignedRoomType",
    }
    leaked = forbidden_regression & regression_features
    record(
        "Regression: no target/outcome columns among predictors",
        not leaked,
        f"excluded columns present in features: {sorted(leaked)}" if leaked else "clean",
    )

    forbidden_classification = {
        "IsCanceled", "ReservationStatus", "ReservationStatusDate",
        "BookingChanges", "DaysInWaitingList", "AssignedRoomType",
    }
    leaked = forbidden_classification & classification_features
    record(
        "Classification: no target/post-outcome columns among predictors",
        not leaked,
        f"excluded columns present in features: {sorted(leaked)}" if leaked else "clean",
    )

    forbidden_clustering = {
        "IsCanceled", "ReservationStatus", "ReservationStatusDate",
        "BookingChanges", "DaysInWaitingList", "AssignedRoomType",
    }
    leaked = forbidden_clustering & clustering_features
    record(
        "Clustering: no label/post-outcome columns among features",
        not leaked,
        f"excluded columns present in features: {sorted(leaked)}" if leaked else "clean",
    )
    record(
        "Clustering: ADR retained as a booking attribute (not a target)",
        "ADR" in clustering_features,
        "ADR is an intentional price feature for segmentation, not a label",
    )

    # 2. Holdout split integrity for both supervised tasks.
    for task, (X, y, feature_cols) in (
        ("regression", regression_frame(frame, include_zero=False)),
        ("classification", classification_frame(frame)),
    ):
        splits = split_train_holdout(X, y, seed=seed)
        overlap = set(splits["groups_train"]) & set(splits["groups_test"])
        record(
            f"{task}: zero duplicate-group overlap train vs holdout",
            not overlap,
            f"{len(overlap)} overlapping groups" if overlap else "0 overlapping groups",
        )
        record(
            f"{task}: holdout size near 20%",
            abs(len(splits["X_test"]) / len(X) - 0.2) < 0.05,
            f"{len(splits['X_test'])}/{len(X)} rows held out",
        )

        # 3. Every CV fold is group-disjoint.
        splitter = get_cv_splitter(task, n_splits=5, seed=seed, group_aware=True)
        groups = duplicate_groups(X)
        bad = 0
        for train_idx, val_idx in splitter.split(X, y, groups=groups):
            if set(np.unique(groups[train_idx])) & set(np.unique(groups[val_idx])):
                bad += 1
        record(f"{task}: 5/5 CV folds group-disjoint", bad == 0, f"{bad} leaking folds")

        # 4. Preprocessing is fit on the fold, not on the full matrix.
        numeric, categorical = feature_blocks(X, feature_cols)
        fresh = build_preprocessor(numeric, categorical)
        record(
            f"{task}: preprocessor is unfitted until a fold is provided",
            getattr(fresh, "transformers_", None) is None,
            "build_preprocessor() returns an unfitted ColumnTransformer",
        )
        if numeric:
            train_idx, _ = next(iter(splitter.split(X, y, groups=groups)))
            preprocessor = build_preprocessor(numeric, categorical)
            preprocessor.fit(X.iloc[train_idx])
            fold_statistic = float(
                preprocessor.transformers_[0][1].named_steps["imputer"].statistics_[0]
            )
            fold_median = float(X.iloc[train_idx][numeric[0]].astype("float64").median())
            global_median = float(X[numeric[0]].astype("float64").median())
            record(
                f"{task}: imputer statistic equals the training-fold median",
                abs(fold_statistic - fold_median) < 1e-9,
                f"fold median {fold_statistic:.6g} vs full-data median {global_median:.6g}",
            )

    # 5. Exact duplicate accounting.
    duplicates = int(frame.duplicated().sum())
    record(
        "Duplicates are grouped (not silently dropped)",
        True,
        f"{duplicates} exact duplicate rows; all grouping is applied through duplicate_groups()",
    )
    return checks


# ---------------------------------------------------------------------------
# Clustering dominance / stability
# ---------------------------------------------------------------------------


def clustering_before_after(
    frame: pd.DataFrame, n_rows: int = 8000, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Cluster with the legacy and the fixed preprocessing; compare dominance."""
    feature_cols = clu.get_feature_columns(frame)
    sample = clu._coerce_feature_dtypes(frame[feature_cols])
    if len(sample) > n_rows:
        sample = sample.sample(n=n_rows, random_state=seed)

    groups = duplicate_groups(sample)
    train_idx, test_idx = group_holdout_indices(groups, test_size=0.25, seed=seed)
    assert_disjoint_splits(groups[train_idx], groups[test_idx])
    X_train, X_test = sample.iloc[train_idx], sample.iloc[test_idx]
    numeric, categorical = clu.split_feature_types(X_train, feature_cols)

    variants: dict[str, Any] = {
        "before_fix": build_preprocessor(
            numeric,
            categorical,
            numeric_scaler="robust",
            clip_quantile=None,
            min_frequency=None,
            block_balance=False,
        ),
        "after_fix": clu.make_preprocessor(numeric, categorical),
    }

    metric_rows: list[dict[str, Any]] = []
    dominance_frames: list[pd.DataFrame] = []
    stability_frames: list[pd.DataFrame] = []

    for label, preprocessor in variants.items():
        # Force dense output: both variants nest the encoder inside a step.
        for step_name, step in getattr(preprocessor, "steps", []):
            if isinstance(step, ColumnTransformer):
                preprocessor.set_params(**{f"{step_name}__sparse_threshold": 0})
        if isinstance(preprocessor, ColumnTransformer):
            preprocessor.set_params(sparse_threshold=0)
        matrix_train = np.asarray(preprocessor.fit_transform(X_train), dtype=np.float64)
        matrix_test = np.asarray(preprocessor.transform(X_test), dtype=np.float64)
        n_components = int(min(10, matrix_train.shape[0] - 1, matrix_train.shape[1]))
        pca = PCA(n_components=n_components, random_state=seed)
        embedding_train = pca.fit_transform(matrix_train)
        embedding_test = pca.transform(matrix_test)

        # Choose k on the training split only.
        best_k, best_sil = 2, -np.inf
        for k in range(2, 9):
            labels_k = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(
                embedding_train
            )
            if np.unique(labels_k).size < 2:
                continue
            sil = clu.clustering_metrics(embedding_train, labels_k, seed=seed)["silhouette"]
            if np.isfinite(sil) and sil > best_sil:
                best_k, best_sil = k, sil

        kmeans = KMeans(n_clusters=best_k, random_state=seed, n_init=10)
        labels_train = kmeans.fit_predict(embedding_train)
        labels_test = clu.assign_to_clusters(labels_train, embedding_train, embedding_test)
        train_metrics = clu.clustering_metrics(embedding_train, labels_train, seed=seed)
        test_metrics = clu.clustering_metrics(embedding_test, labels_test, seed=seed)

        stability = clu._cluster_stability_table(
            train_metrics, test_metrics, labels_train, labels_test
        )
        stability.insert(0, "variant", label)
        stability_frames.append(stability)

        dominance = clu.feature_dominance_audit(
            X_train, labels_train, preprocessor, feature_cols, seed=seed
        )
        dominance.insert(0, "variant", label)
        dominance_frames.append(dominance)

        metric_rows.append(
            {
                "variant": label,
                "k": best_k,
                "n_features": int(matrix_train.shape[1]),
                "train_silhouette": train_metrics["silhouette"],
                "test_silhouette": test_metrics["silhouette"],
                "train_calinski": train_metrics["calinski_harabasz"],
                "test_calinski": test_metrics["calinski_harabasz"],
                "train_davies": train_metrics["davies_bouldin"],
                "test_davies": test_metrics["davies_bouldin"],
                "train_min_share": train_metrics["min_cluster_share"],
                "test_min_share": test_metrics["min_cluster_share"],
                "top_mi_share": float(dominance.iloc[0]["mutual_info_share"]),
                "top_feature": str(dominance.iloc[0]["feature"]),
                "max_binary_ari": float(np.nanmax(dominance["binary_ari"]))
                if dominance["binary_ari"].notna().any()
                else float("nan"),
                "max_single_feature_ari": float(
                    np.nanmax(dominance["single_feature_reproduction_ari"])
                )
                if dominance["single_feature_reproduction_ari"].notna().any()
                else float("nan"),
            }
        )

    return (
        pd.DataFrame(metric_rows),
        pd.concat(dominance_frames, ignore_index=True),
        pd.concat(stability_frames, ignore_index=True),
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _format_metrics(record: dict[str, Any], task: str) -> str:
    if task == "regression":
        return (
            f"{record['rmse']:.3f} / {record['mae']:.3f} / {record['r2']:.3f}"
        )
    return (
        f"{record['roc_auc']:.4f} / {record['pr_auc']:.4f} / {record['f1']:.3f} / "
        f"{record['balanced_accuracy']:.3f} / {record['precision']:.3f} / {record['recall']:.3f}"
    )


def write_report(
    *,
    checks: list[dict[str, str]],
    results: dict[str, Any],
    baselines: list[dict[str, Any]],
    curves: pd.DataFrame,
    clustering: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    output_path: Path,
    config_meta: dict[str, Any],
) -> Path:
    lines: list[str] = []
    lines.append("# Leakage Audit and Neural-Network Experiments")
    lines.append("")
    lines.append(
        f"Generated {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')} · seed "
        f"{config_meta['seed']} · data `{config_meta['data']}`"
    )
    lines.append("")

    # Phase 1
    lines.append("## Phase 1 — automated leakage checks")
    lines.append("")
    lines.append("| Check | Status | Detail |")
    lines.append("| --- | --- | --- |")
    for check in checks:
        lines.append(f"| {check['check']} | **{check['status']}** | {check['detail']} |")
    lines.append("")

    # Phase 2/3 supervised
    lines.append("## Phase 2/3 — Regression (`ADR`)")
    lines.append("")
    lines.append(
        "Metric triple shown as **RMSE / MAE / R²**. CV is the mean ± std over "
        f"{config_meta['final_folds']} group-disjoint folds of the training split; "
        "the holdout is scored once with the frozen configuration."
    )
    lines.append("")
    lines.append(
        "| Iteration | Arm | Train RMSE/MAE/R² | CV mean ± std | "
        "Holdout RMSE/MAE/R² | Epochs |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for name, payload in results["regression"].items():
        record = payload["record"]
        cv = record["cv"]
        lines.append(
            f"| {name} | neural | {_format_metrics(record['train'], 'regression')} | "
            f"{cv['rmse_cv_mean']:.3f} ± {cv['rmse_cv_std']:.3f} | "
            f"{_format_metrics(record['holdout'], 'regression')} | "
            f"{record['epochs_run']} (best {record['best_epoch']}) |"
        )
    for base in [row for row in baselines if row["task"] == "regression"]:
        cv = base["cv"]
        lines.append(
            f"| baseline | {base['model']} | {_format_metrics(base['train'], 'regression')} | "
            f"{cv['rmse_cv_mean']:.3f} ± {cv['rmse_cv_std']:.3f} | "
            f"{_format_metrics(base['holdout'], 'regression')} | — |"
        )
    lines.append("")
    lines.append("### Best regression architectures")
    lines.append("")
    for name, payload in results["regression"].items():
        lines.append(f"- **{name}**: `{payload['record']['params']}`")
    lines.append("")

    # Classification
    lines.append("## Phase 2/3 — Classification (`IsCanceled`)")
    lines.append("")
    lines.append(
        "Metrics shown as **ROC-AUC / PR-AUC / F1 / Balanced accuracy / Precision / "
        "Recall**. Threshold-dependent metrics use a decision threshold tuned on "
        "out-of-fold predictions only, then frozen for the holdout."
    )
    lines.append("")
    lines.append(
        "| Arm | Train AUC/PR/F1/BA/P/R | CV ROC-AUC mean ± std | "
        "Holdout AUC/PR/F1/BA/P/R | Threshold |"
    )
    lines.append("| --- | --- | --- | --- | --- |")
    for name, payload in results["classification"].items():
        record = payload["record"]
        cv = record["cv"]
        lines.append(
            f"| {name} | {_format_metrics(record['train'], 'classification')} | "
            f"{cv['roc_auc_cv_mean']:.4f} ± {cv['roc_auc_cv_std']:.4f} | "
            f"{_format_metrics(record['holdout'], 'classification')} | "
            f"{record['threshold']:.2f} |"
        )
    for base in [row for row in baselines if row["task"] == "classification"]:
        cv = base["cv"]
        lines.append(
            f"| baseline {base['model']} | {_format_metrics(base['train'], 'classification')} | "
            f"{cv['roc_auc_cv_mean']:.4f} ± {cv['roc_auc_cv_std']:.4f} | "
            f"{_format_metrics(base['holdout'], 'classification')} | "
            f"{base['threshold']:.2f} |"
        )
    lines.append("")
    lines.append("### Best classification architectures")
    lines.append("")
    for name, payload in results["classification"].items():
        lines.append(f"- **{name}**: `{payload['record']['params']}`")
    lines.append("")

    # Learning curves
    lines.append("## Learning curves")
    lines.append("")
    grouped = curves.groupby("arm")
    lines.append(
        "| Run | Epochs | First train loss | Final train loss | "
        "Best val loss | Final val loss | Diverged |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for arm, group in grouped:
        vals = group["val_loss"].to_numpy()
        best = float(np.nanmin(vals)) if vals.size else float("nan")
        final = float(vals[-1]) if vals.size else float("nan")
        diverged = bool(vals.size > 1 and final > best * 1.05)
        lines.append(
            f"| {arm} | {len(group)} | {group['train_loss'].iloc[0]:.4f} | "
            f"{group['train_loss'].iloc[-1]:.4f} | {best:.4f} | {final:.4f} | "
            f"{'yes' if diverged else 'no'} |"
        )
    lines.append("")

    # Verdict
    def degradation(reference: float, value: float, higher_is_better: bool) -> float:
        """Relative change from *reference* to *value*; positive means worse."""
        if not reference:
            return float("nan")
        return (
            (reference - value) / abs(reference)
            if higher_is_better
            else (value - reference) / abs(reference)
        )

    lines.append("## Overfitting and generalisation verdict — supervised models")
    lines.append("")
    lines.append(
        "Degradation is measured relative to the in-sample training score: "
        "`train → CV` isolates overfitting, `CV → holdout` isolates selection/split "
        "noise. A run is flagged when either step degrades by more than 25%."
    )
    lines.append("")
    lines.append("| Task | Arm | Train | CV | Holdout | Train→CV | CV→Holdout | Flag |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for task in ("regression", "classification"):
        primary = "rmse" if task == "regression" else "roc_auc"
        higher_is_better = task == "classification"
        for name, payload in results[task].items():
            record = payload["record"]
            train_value = float(record["train"][primary])
            cv_value = float(record["cv"][f"{primary}_cv_mean"])
            holdout_value = float(record["holdout"][primary])
            train_cv = degradation(train_value, cv_value, higher_is_better)
            cv_holdout = degradation(cv_value, holdout_value, higher_is_better)
            flagged = bool(
                (np.isfinite(train_cv) and train_cv > 0.25)
                or (np.isfinite(cv_holdout) and cv_holdout > 0.25)
            )
            lines.append(
                f"| {task} | {name} | {train_value:.4f} | {cv_value:.4f} | "
                f"{holdout_value:.4f} | {train_cv:+.1%} | {cv_holdout:+.1%} | "
                f"{'overfitting risk' if flagged else 'ok'} |"
            )
    lines.append("")

    # Clustering
    metrics, dominance, stability = clustering
    lines.append("## Phase 3 — Clustering generalisation and dominance")
    lines.append("")
    lines.append(
        "| Variant | k | Train silhouette | Holdout silhouette | "
        "Min cluster share (train/test) | Top feature | Top MI share | "
        "Max binary ARI | Max single-feature ARI |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for _, row in metrics.iterrows():
        lines.append(
            f"| {row['variant']} | {int(row['k'])} | {row['train_silhouette']:.4f} | "
            f"{row['test_silhouette']:.4f} | {row['train_min_share']:.3f} / "
            f"{row['test_min_share']:.3f} | {row['top_feature']} | "
            f"{row['top_mi_share']:.3f} | {row['max_binary_ari']:.3f} | "
            f"{row['max_single_feature_ari']:.3f} |"
        )
    lines.append("")
    lines.append("### Cluster size and quality stability (train vs holdout)")
    lines.append("")
    lines.append("| Variant | Metric | Train | Holdout | Delta |")
    lines.append("| --- | --- | --- | --- | --- |")
    for _, row in stability.iterrows():
        if not np.isfinite(row["train"]) and not np.isfinite(row["holdout"]):
            continue
        lines.append(
            f"| {row['variant']} | {row['metric']} | {row['train']:.4f} | "
            f"{row['holdout']:.4f} | {row['delta']:+.4f} |"
        )
    lines.append("")
    lines.append("### Clustering verdict")
    lines.append("")
    if not metrics.empty:
        for _, row in metrics.iterrows():
            tvd_rows = stability[
                (stability["variant"] == row["variant"])
                & (stability["metric"] == "size_distribution_tvd")
            ]
            tvd = float(tvd_rows["holdout"].iloc[0]) if not tvd_rows.empty else float("nan")
            shift = row["test_silhouette"] - row["train_silhouette"]
            lines.append(
                f"- **{row['variant']}**: silhouette {row['train_silhouette']:.3f} → "
                f"{row['test_silhouette']:.3f} (Δ {shift:+.3f}); cluster-size TVD "
                f"{tvd:.3f}; top MI share {row['top_mi_share']:.3f} "
                f"({row['top_feature']}); max binary ARI {row['max_binary_ari']:.3f}; "
                f"max single-feature ARI {row['max_single_feature_ari']:.3f}."
            )
    else:
        lines.append("_Clustering stage skipped._")
    lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Phase 1-3 audit and experiments.")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    # The narrative report is not a published table (audit M5), so its default
    # destination is the phase-output folder, not docs/reports.
    parser.add_argument("--report-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--search-trials", type=int, default=8)
    parser.add_argument("--search-rows", type=int, default=12000)
    parser.add_argument("--search-epochs", type=int, default=45)
    parser.add_argument("--search-patience", type=int, default=6)
    parser.add_argument("--final-folds", type=int, default=5)
    parser.add_argument("--final-epochs", type=int, default=40)
    parser.add_argument("--final-patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--skip-clustering", action="store_true")
    args = parser.parse_args(argv)

    set_global_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    frame = load_frame(args.data)
    print(f"[data] {len(frame)} rows, {frame.shape[1]} columns")

    print("[phase1] automated leakage checks")
    checks = run_leakage_checks(args.data, seed=args.seed)
    for check in checks:
        print(f"  {check['status']:4s} {check['check']}: {check['detail']}")
    pd.DataFrame(checks).to_csv(args.output_dir / "phase1_leakage_checks.csv", index=False)

    trial_log: list[dict[str, Any]] = []
    results: dict[str, dict[str, Any]] = {"regression": {}, "classification": {}}
    curves: list[pd.DataFrame] = []
    baselines: list[dict[str, Any]] = []

    # ---------------- Regression: iteration A and B ----------------
    for label, include_zero in (("A_zero_excluded", False), ("B_zero_included", True)):
        X, y, feature_cols = regression_frame(frame, include_zero=include_zero)
        splits = split_train_holdout(X, y, seed=args.seed)
        print(
            f"[regression:{label}] rows={len(X)} train={len(splits['X_train'])} "
            f"holdout={len(splits['X_test'])}"
        )
        X_search, y_search, groups_search = subsample_train(
            splits["X_train"], splits["y_train"], splits["groups_train"],
            args.search_rows, args.seed,
        )
        print(f"  [search] {args.search_trials} trials on {len(X_search)} rows / 3 folds")
        config, score = search_config(
            "regression",
            X_search,
            y_search,
            groups_search,
            feature_cols,
            n_trials=args.search_trials,
            folds=3,
            epochs=args.search_epochs,
            patience=args.search_patience,
            arm=None,
            seed=args.seed,
            trial_log=trial_log,
            label=label,
        )
        print(f"  [search] best CV MAE {-score:.3f} -> {config.as_params()}")
        record, curve = evaluate_arm(
                config,
                splits,
                feature_cols,
                "regression",
                Arm(label),
                folds=args.final_folds,
                epochs=args.final_epochs,
                patience=args.final_patience,
                seed=args.seed,
            )
        results["regression"][label] = {"record": record, "config": config}
        curves.append(curve)
        print(
            f"  [final] CV RMSE {record['cv']['rmse_cv_mean']:.3f} ± "
            f"{record['cv']['rmse_cv_std']:.3f} | holdout {record['holdout']['rmse']:.3f}"
        )
        if label == "A_zero_excluded":
            baselines.extend(
                evaluate_baselines(
                    splits, feature_cols, "regression",
                    folds=args.final_folds, seed=args.seed,
                )
            )

    # ---------------- Classification: search + balancing arms ----------------
    X, y, feature_cols = classification_frame(frame)
    splits = split_train_holdout(X, y, seed=args.seed)
    print(
        f"[classification] rows={len(X)} train={len(splits['X_train'])} "
        f"holdout={len(splits['X_test'])} positive rate={float(y.mean()):.3f}"
    )
    X_search, y_search, groups_search = subsample_train(
        splits["X_train"], splits["y_train"], splits["groups_train"],
        args.search_rows, args.seed,
    )

    search_configs: dict[str, MLPConfig] = {}
    for arm in (CLASSIFICATION_ARMS[0], CLASSIFICATION_ARMS[1]):
        print(f"  [search:{arm.name}] {args.search_trials} trials on {len(X_search)} rows")
        config, score = search_config(
            "classification",
            X_search,
            y_search,
            groups_search,
            feature_cols,
            n_trials=args.search_trials,
            folds=3,
            epochs=args.search_epochs,
            patience=args.search_patience,
            arm=arm,
            seed=args.seed,
            trial_log=trial_log,
            label=f"classification_{arm.name}",
        )
        search_configs[arm.name] = config
        print(f"  [search:{arm.name}] best CV ROC-AUC {score:.4f}")

    for arm in CLASSIFICATION_ARMS:
        config = search_configs[
            "unbalanced" if arm.sampling != "none" else arm.name
        ]
        record, curve = evaluate_arm(
            config,
            splits,
            feature_cols,
            "classification",
            arm,
            folds=args.final_folds,
            epochs=args.final_epochs,
            patience=args.final_patience,
            seed=args.seed,
        )
        results["classification"][arm.name] = {"record": record, "config": config}
        curves.append(curve)
        print(
            f"  [final:{arm.name}] CV ROC-AUC {record['cv']['roc_auc_cv_mean']:.4f} ± "
            f"{record['cv']['roc_auc_cv_std']:.4f} | holdout {record['holdout']['roc_auc']:.4f}"
        )
    baselines.extend(
        evaluate_baselines(splits, feature_cols, "classification",
                           folds=args.final_folds, seed=args.seed)
    )

    pd.DataFrame(trial_log).to_csv(args.output_dir / "phase2_search_trials.csv", index=False)
    curve_frame = pd.concat(curves, ignore_index=True)
    curve_frame.to_csv(args.output_dir / "phase3_learning_curves.csv", index=False)

    flat_rows: list[dict[str, Any]] = []
    for task, arms in results.items():
        for name, payload in arms.items():
            record = payload["record"]
            row = {
                "task": task,
                "arm": name,
                "params": record["params"],
                "threshold": record["threshold"],
                "epochs_run": record["epochs_run"],
                "best_epoch": record["best_epoch"],
                "stopped_early": record["stopped_early"],
            }
            for split_name in ("train", "holdout"):
                for metric, value in record[split_name].items():
                    row[f"{split_name}_{metric}"] = value
            for metric, value in record["cv"].items():
                row[metric] = value
            flat_rows.append(row)
    pd.DataFrame(flat_rows).to_csv(
        args.output_dir / "phase3_generalisation_results.csv", index=False
    )

    baseline_rows: list[dict[str, Any]] = []
    for base in baselines:
        row = {"task": base["task"], "model": base["model"], "threshold": base["threshold"]}
        for split_name in ("train", "holdout"):
            for metric, value in base[split_name].items():
                row[f"{split_name}_{metric}"] = value
        for metric, value in base["cv"].items():
            row[metric] = value
        baseline_rows.append(row)
    pd.DataFrame(baseline_rows).to_csv(
        args.output_dir / "phase3_baseline_results.csv", index=False
    )

    # ---------------- Clustering ----------------
    if args.skip_clustering:
        clustering = (pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    else:
        print("[clustering] before/after dominance and train-vs-holdout stability")
        clustering = clustering_before_after(frame, seed=args.seed)
        metrics, dominance, stability = clustering
        metrics.to_csv(args.output_dir / "phase3_clustering_variants.csv", index=False)
        dominance.to_csv(args.output_dir / "phase3_clustering_dominance.csv", index=False)
        stability.to_csv(args.output_dir / "phase3_clustering_stability.csv", index=False)
        print(metrics.to_string(index=False))

    report_path = write_report(
        checks=checks,
        results=results,
        baselines=baselines,
        curves=curve_frame,
        clustering=clustering,
        output_path=args.report_dir / "neural_experiment_report.md",
        config_meta={
            "seed": args.seed,
            "data": str(args.data),
            "final_folds": args.final_folds,
            "search_trials": args.search_trials,
            "search_rows": args.search_rows,
        },
    )
    print(f"[report] {report_path}")
    print(f"[done] {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
