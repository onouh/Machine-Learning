"""Regression task runner for predicting hotel booking ADR (Average Daily Rate).

Target: ``ADR`` (booking-time prediction, per leakage audit).

This module implements the full experimentation pipeline:
1. Baseline models with default parameters
2. Optuna hyperparameter optimization (top 4-5 diverse model families)
3. Ensemble models (voting + stacking + weighted blending)
4. Leaderboard generation

All runs are logged through the shared :class:`ExperimentTracker` and follow
the leakage-free preprocessing protocol from ``docs/leakage_audit.md``.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor,
    StackingRegressor,
    VotingRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import MAE, R2, RMSE
from sklearn.model_selection import KFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVR
from sklearn.ensemble import HistGradientBoostingRegressor

from hotel_booking.experiment.config import ExperimentStage, TaskType, set_global_seed
from hotel_booking.experiment.tracker import ExperimentTracker
from hotel_booking.preprocessing.leakage import (
    build_preprocessor,
    get_cv_splitter,
    leakage_columns_for_task,
)
from hotel_booking.tuning.tuner import OptunaTuner, TuningResult


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TARGET_COLUMN = "ADR"
LEAKAGE_COLS = leakage_columns_for_task("regression")

# Features to exclude based on leakage audit
EXCLUDED_FEATURES = LEAKAGE_COLS | {
    "ReservationStatus",
    "ReservationStatusDate",
}

# Candidate model families for regression
MODEL_FAMILIES = {
    "ridge": Ridge(random_state=42),
    "lasso": Lasso(random_state=42),
    "elastic_net": ElasticNet(random_state=42, max_iter=2000),
    "random_forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "extra_trees": ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "hist_gradient_boosting": HistGradientBoostingRegressor(random_state=42),
    "mlp": MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42, early_stopping=True),
}


def get_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Return feature columns excluding leakage columns and target."""
    exclude = EXCLUDED_FEATURES | {TARGET_COLUMN}
    return [col for col in frame.columns if col not in exclude]


def load_and_prepare_data(data_path: str | Path) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load dataset and prepare features/target for regression.

    Returns:
        X: DataFrame of features
        y: Series of target (ADR)
        feature_cols: list of feature column names
    """
    from hotel_booking.data.load import load_dataset

    frame = load_dataset(data_path)

    # Validate schema
    from hotel_booking.data.validate import validate_schema
    issues = validate_schema(frame)
    if issues:
        raise ValueError(f"Schema validation failed: {issues}")

    feature_cols = get_feature_columns(frame)
    X = frame[feature_cols].copy()
    y = frame[TARGET_COLUMN].astype(float)

    # Handle anomalous ADR values per docs/experiment_protocol.md
    # Remove negative rates (data errors)
    valid_mask = y >= 0
    if not valid_mask.all():
        print(f"  Removing { (~valid_mask).sum() } rows with negative ADR")
        X = X[valid_mask]
        y = y[valid_mask]

    return X, y, feature_cols


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, seed: int = 42) -> tuple:
    """Split data into train/test.

    Returns:
        X_train, X_test, y_train, y_test
    """
    set_global_seed(seed)
    return train_test_split(X, y, test_size=test_size, random_state=seed)


# ---------------------------------------------------------------------------
# Baseline evaluation
# ---------------------------------------------------------------------------


def run_baseline(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    feature_cols: list[str],
    mlflow_uri: str,
    artifact_root: str,
    output_dir: str = "outputs",
) -> dict[str, Any]:
    """Run all candidate models with default parameters as baseline.

    Returns dict with results for each model.
    """
    results = {}
    splitter = get_cv_splitter("regression", n_splits=5, seed=42)

    for model_name, model in MODEL_FAMILIES.items():
        model_family = model_name
        print(f"Running baseline: {model_name}")

        tracker = ExperimentTracker(
            task="regression",
            stage=ExperimentStage.BASELINE.value,
            model_name=model_name,
            model_family=model_family,
            uri=mlflow_uri,
            artifact_root=artifact_root,
        )

        with tracker:
            # Build pipeline with preprocessor
            numeric_cols = [c for c in feature_cols if X_train[c].dtype in ["int64", "float64", "Int64", "Float64"]]
            categorical_cols = [c for c in feature_cols if c not in numeric_cols]

            preprocessor = build_preprocessor(numeric_cols, categorical_cols)
            pipeline = Pipeline(steps=[
                ("preprocessor", preprocessor),
                ("regressor", model),
            ])

            # Log params
            tracker.log_params({
                "model_type": model_name,
                "n_estimators": getattr(model, "n_estimators", None),
            })

            # CV evaluation
            cv_scores = {"rmse": [], "mae": [], "r2": []}
            cv_start = time.time()
            for train_idx, val_idx in splitter.split(X_train, y_train):
                X_tr = X_train.iloc[train_idx]
                X_val = X_train.iloc[val_idx]
                y_tr = y_train.iloc[train_idx]
                y_val = y_train.iloc[val_idx]

                pipeline.fit(X_tr, y_tr)
                y_pred = pipeline.predict(X_val)

                cv_scores["rmse"].append(RMSE(y_val, y_pred))
                cv_scores["mae"].append(MAE(y_val, y_pred))
                cv_scores["r2"].append(R2(y_val, y_pred))

            cv_time = time.time() - cv_start

            # Aggregate CV metrics
            cv_metrics = {
                "rmse_cv_mean": np.mean(cv_scores["rmse"]),
                "rmse_cv_std": np.std(cv_scores["rmse"]),
                "mae_cv_mean": np.mean(cv_scores["mae"]),
                "mae_cv_std": np.std(cv_scores["mae"]),
                "r2_cv_mean": np.mean(cv_scores["r2"]),
                "r2_cv_std": np.std(cv_scores["r2"]),
            }

            # Test set evaluation
            pipeline.fit(X_train, y_train)
            test_start = time.time()
            y_pred = pipeline.predict(X_test)
            test_time = time.time() - test_start

            test_metrics = {
                "rmse_test": RMSE(y_test, y_pred),
                "mae_test": MAE(y_test, y_pred),
                "r2_test": R2(y_test, y_pred),
            }

            all_metrics = {**cv_metrics, **test_metrics}
            all_metrics["train_time_sec"] = cv_time
            all_metrics["inference_time_sec"] = test_time

            tracker.log_metrics(all_metrics)
            tracker.log_model_artifact(pipeline, f"regression_{model_name}_baseline.joblib")

            results[model_name] = {
                "model_family": model_family,
                "cv_metrics": cv_metrics,
                "test_metrics": test_metrics,
                "pipeline": pipeline,
            }

            print(f"  RMSE CV: {cv_metrics['rmse_cv_mean']:.2f} ± {cv_metrics['rmse_cv_std']:.2f}")
            print(f"  RMSE Test: {test_metrics['rmse_test']:.2f}")

    return results


# ---------------------------------------------------------------------------
# Optuna optimization
# ---------------------------------------------------------------------------


def run_optimization(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    feature_cols: list[str],
    mlflow_uri: str,
    artifact_root: str,
    n_trials: int = 30,
    timeout_sec: int = 1800,
) -> dict[str, TuningResult]:
    """Optimize top model families using Optuna.

    Returns dict mapping model_name to TuningResult.
    """
    results = {}

    # Top models to optimize (diverse families)
    models_to_optimize = {
        "xgb": "XGBRegressor",
        "lightgbm": "LightGBMRegressor",
        "random_forest": "RandomForestRegressor",
        "extra_trees": "ExtraTreesRegressor",
        "hist_gradient_boosting": "HistGradientBoostingRegressor",
    }

    for model_key, model_name in models_to_optimize.items():
        print(f"Optimizing {model_name}...")

        def estimator_fn(trial):
            if model_key == "xgb":
                import xgboost as xgb
                return xgb.XGBRegressor(
                    n_estimators=trial.suggest_int("n_estimators", 50, 300),
                    max_depth=trial.suggest_int("max_depth", 3, 10),
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    subsample=trial.suggest_float("subsample", 0.6, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                    random_state=42,
                    n_jobs=-1,
                    eval_metric="rmse",
                )
            elif model_key == "lightgbm":
                import lightgbm as lgb
                return lgb.LGBMRegressor(
                    n_estimators=trial.suggest_int("n_estimators", 50, 300),
                    max_depth=trial.suggest_int("max_depth", 3, 10),
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    subsample=trial.suggest_float("subsample", 0.6, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                    reg_alpha=trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                    reg_lambda=trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
                    random_state=42,
                    n_jobs=-1,
                    verbose=-1,
                )
            elif model_key == "random_forest":
                return RandomForestRegressor(
                    n_estimators=trial.suggest_int("n_estimators", 50, 300),
                    max_depth=trial.suggest_int("max_depth", 5, 20),
                    min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
                    min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
                    random_state=42,
                    n_jobs=-1,
                )
            elif model_key == "extra_trees":
                return ExtraTreesRegressor(
                    n_estimators=trial.suggest_int("n_estimators", 50, 300),
                    max_depth=trial.suggest_int("max_depth", 5, 20),
                    min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
                    min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
                    random_state=42,
                    n_jobs=-1,
                )
            elif model_key == "hist_gradient_boosting":
                return HistGradientBoostingRegressor(
                    max_iter=trial.suggest_int("max_iter", 50, 300),
                    max_depth=trial.suggest_int("max_depth", 3, 10),
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    random_state=42,
                )
            return None

        parent_tracker = ExperimentTracker(
            task="regression",
            stage=ExperimentStage.OPTIMIZED.value,
            model_name=model_name,
            model_family=model_key,
            uri=mlflow_uri,
            artifact_root=artifact_root,
        )

        tuner = OptunaTuner(
            task="regression",
            model_family=model_key,
            model_name=model_name,
            estimator_fn=estimator_fn,
            direction="minimize",  # RMSE is minimized
            n_trials=n_trials,
            timeout_sec=timeout_sec,
            seed=42,
            tracker=parent_tracker,
            primary_metric="rmse",
        )

        with parent_tracker:
            result = tuner.run(X_train, y_train)

        results[model_key] = result
        print(f"  Best RMSE: {result.best_score:.2f} with {result.best_params}")

    return results


# ---------------------------------------------------------------------------
# Ensemble models
# ---------------------------------------------------------------------------


def run_ensembles(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    feature_cols: list[str],
    mlflow_uri: str,
    artifact_root: str,
    tuned_models: dict[str, Any],
) -> dict[str, Any]:
    """Build and evaluate ensemble models.

    Args:
        tuned_models: dict of model_name -> TuningResult from optimization

    Returns dict with ensemble results.
    """
    results = {}
    numeric_cols = [c for c in feature_cols if X_train[c].dtype in ["int64", "float64", "Int64", "Float64"]]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    # Build preprocessor for ensembles
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)

    # Select top 3 diverse tuned models for ensembles
    sorted_models = sorted(tuned_models.items(), key=lambda x: x[1].best_score)
    top_models = sorted_models[:3]

    # Get the actual estimators (create with best params)
    ensemble_estimators = []
    for model_key, result in top_models:
        print(f"Adding {model_key} to ensemble (best RMSE: {result.best_score:.2f})")

        if model_key == "xgb":
            import xgboost as xgb
            est = xgb.XGBRegressor(**result.best_params, random_state=42, n_jobs=-1, eval_metric="rmse")
        elif model_key == "lightgbm":
            import lightgbm as lgb
            est = lgb.LGBMRegressor(**result.best_params, random_state=42, n_jobs=-1, verbose=-1)
        elif model_key == "random_forest":
            est = RandomForestRegressor(**result.best_params, random_state=42, n_jobs=-1)
        elif model_key == "extra_trees":
            est = ExtraTreesRegressor(**result.best_params, random_state=42, n_jobs=-1)
        elif model_key == "hist_gradient_boosting":
            est = HistGradientBoostingRegressor(**result.best_params, random_state=42)
        else:
            continue

        ensemble_estimators.append((model_key, est))

    if len(ensemble_estimators) < 2:
        print("Not enough diverse models for ensembles, skipping")
        return results

    splitter = get_cv_splitter("regression", n_splits=5, seed=42)

    # 1. Voting Regressor
    print("\nBuilding Voting Regressor...")
    voting = VotingRegressor(estimators=ensemble_estimators, n_jobs=-1)
    voting_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", voting),
    ])

    tracker = ExperimentTracker(
        task="regression",
        stage=ExperimentStage.ENSEMBLE.value,
        model_name="VotingRegressor",
        model_family="stacking",
        uri=mlflow_uri,
        artifact_root=artifact_root,
    )
    with tracker:
        tracker.log_params({
            "estimators": [name for name, _ in ensemble_estimators],
        })

        cv_scores = {"rmse": [], "mae": [], "r2": []}
        for train_idx, val_idx in splitter.split(X_train, y_train):
            X_tr = X_train.iloc[train_idx]
            X_val = X_train.iloc[val_idx]
            y_tr = y_train.iloc[train_idx]
            y_val = y_train.iloc[val_idx]
            voting_pipeline.fit(X_tr, y_tr)
            y_pred = voting_pipeline.predict(X_val)
            cv_scores["rmse"].append(RMSE(y_val, y_pred))
            cv_scores["mae"].append(MAE(y_val, y_pred))
            cv_scores["r2"].append(R2(y_val, y_pred))

        cv_metrics = {
            "rmse_cv_mean": np.mean(cv_scores["rmse"]),
            "rmse_cv_std": np.std(cv_scores["rmse"]),
            "mae_cv_mean": np.mean(cv_scores["mae"]),
            "mae_cv_std": np.std(cv_scores["mae"]),
            "r2_cv_mean": np.mean(cv_scores["r2"]),
            "r2_cv_std": np.std(cv_scores["r2"]),
        }

        voting_pipeline.fit(X_train, y_train)
        test_start = time.time()
        y_pred = voting_pipeline.predict(X_test)
        test_time = time.time() - test_start

        test_metrics = {
            "rmse_test": RMSE(y_test, y_pred),
            "mae_test": MAE(y_test, y_pred),
            "r2_test": R2(y_test, y_pred),
        }

        all_metrics = {**cv_metrics, **test_metrics, "train_time_sec": 0, "inference_time_sec": test_time}
        tracker.log_metrics(all_metrics)
        tracker.log_model_artifact(voting_pipeline, "regression_VotingRegressor_ensemble.joblib")

        results["voting"] = {
            "model_name": "VotingRegressor",
            "cv_metrics": cv_metrics,
            "test_metrics": test_metrics,
            "pipeline": voting_pipeline,
        }
        print(f"  RMSE Test: {test_metrics['rmse_test']:.2f}")

    # 2. Stacking Regressor
    print("\nBuilding Stacking Regressor...")
    stacking = StackingRegressor(
        estimators=ensemble_estimators,
        final_estimator=Ridge(random_state=42),
        cv=5,
        n_jobs=-1,
    )
    stack_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", stacking),
    ])

    tracker = ExperimentTracker(
        task="regression",
        stage=ExperimentStage.ENSEMBLE.value,
        model_name="StackingRegressor",
        model_family="stacking",
        uri=mlflow_uri,
        artifact_root=artifact_root,
    )
    with tracker:
        tracker.log_params({
            "estimators": [name for name, _ in ensemble_estimators],
            "final_estimator": "Ridge",
            "cv": 5,
        })

        stack_pipeline.fit(X_train, y_train)
        test_start = time.time()
        y_pred = stack_pipeline.predict(X_test)
        test_time = time.time() - test_start

        cv_scores = {"rmse": [], "mae": [], "r2": []}
        for train_idx, val_idx in splitter.split(X_train, y_train):
            X_tr = X_train.iloc[train_idx]
            X_val = X_train.iloc[val_idx]
            y_tr = y_train.iloc[train_idx]
            y_val = y_train.iloc[val_idx]
            stack_pipeline.fit(X_tr, y_tr)
            y_pred = stack_pipeline.predict(X_val)
            cv_scores["rmse"].append(RMSE(y_val, y_pred))
            cv_scores["mae"].append(MAE(y_val, y_pred))
            cv_scores["r2"].append(R2(y_val, y_pred))

        cv_metrics = {
            "rmse_cv_mean": np.mean(cv_scores["rmse"]),
            "rmse_cv_std": np.std(cv_scores["rmse"]),
            "mae_cv_mean": np.mean(cv_scores["mae"]),
            "mae_cv_std": np.std(cv_scores["mae"]),
            "r2_cv_mean": np.mean(cv_scores["r2"]),
            "r2_cv_std": np.std(cv_scores["r2"]),
        }

        test_metrics = {
            "rmse_test": RMSE(y_test, y_pred),
            "mae_test": MAE(y_test, y_pred),
            "r2_test": R2(y_test, y_pred),
        }

        all_metrics = {**cv_metrics, **test_metrics, "train_time_sec": 0, "inference_time_sec": test_time}
        tracker.log_metrics(all_metrics)
        tracker.log_model_artifact(stack_pipeline, "regression_StackingRegressor_ensemble.joblib")

        results["stacking"] = {
            "model_name": "StackingRegressor",
            "cv_metrics": cv_metrics,
            "test_metrics": test_metrics,
            "pipeline": stack_pipeline,
        }
        print(f"  RMSE Test: {test_metrics['rmse_test']:.2f}")

    # 3. Weighted Blending
    print("\nBuilding Weighted Blending...")

    # Compute out-of-fold predictions for weight optimization
    oof_preds = {name: np.zeros(len(X_train)) for name, _ in ensemble_estimators}
    for train_idx, val_idx in splitter.split(X_train, y_train):
        X_tr = X_train.iloc[train_idx]
        X_val = X_train.iloc[val_idx]
        y_tr = y_train.iloc[train_idx]
        y_val = y_train.iloc[val_idx]

        for name, est in ensemble_estimators:
            est_clone = type(est)(**est.get_params())
            est_clone.fit(X_tr, y_tr)
            oof_preds[name][val_idx] = est_clone.predict(X_val)

    # Optimize weights using non-negative least squares
    from scipy.optimize import nnls

    Y = y_train.values
    X_blend = np.column_stack([oof_preds[name] for name, _ in ensemble_estimators])
    weights, _ = nnls(X_blend, Y)
    weights = weights / weights.sum()  # normalize

    print(f"  Optimized weights: {dict(zip([n for n, _ in ensemble_estimators], weights.round(3)))}")

    # Create weighted predictor
    class WeightedBlender:
        def __init__(self, estimators, weights):
            self.estimators = estimators
            self.weights = weights

        def fit(self, X, y):
            for name, est in self.estimators:
                est.fit(X, y)
            return self

        def predict(self, X):
            preds = np.column_stack([est.predict(X) for _, est in self.estimators])
            return preds @ self.weights

    blender = WeightedBlender(ensemble_estimators, weights)
    blender_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", blender),
    ])

    tracker = ExperimentTracker(
        task="regression",
        stage=ExperimentStage.ENSEMBLE.value,
        model_name="WeightedBlending",
        model_family="stacking",
        uri=mlflow_uri,
        artifact_root=artifact_root,
    )
    with tracker:
        tracker.log_params({
            "estimators": [name for name, _ in ensemble_estimators],
            "weights": weights.tolist(),
            "optimization": "nnls",
        })

        blender_pipeline.fit(X_train, y_train)
        test_start = time.time()
        y_pred = blender_pipeline.predict(X_test)
        test_time = time.time() - test_start

        cv_scores = {"rmse": [], "mae": [], "r2": []}
        for train_idx, val_idx in splitter.split(X_train, y_train):
            X_tr = X_train.iloc[train_idx]
            X_val = X_train.iloc[val_idx]
            y_tr = y_train.iloc[train_idx]
            y_val = y_train.iloc[val_idx]
            blender_pipeline.fit(X_tr, y_tr)
            y_pred = blender_pipeline.predict(X_val)
            cv_scores["rmse"].append(RMSE(y_val, y_pred))
            cv_scores["mae"].append(MAE(y_val, y_pred))
            cv_scores["r2"].append(R2(y_val, y_pred))

        cv_metrics = {
            "rmse_cv_mean": np.mean(cv_scores["rmse"]),
            "rmse_cv_std": np.std(cv_scores["rmse"]),
            "mae_cv_mean": np.mean(cv_scores["mae"]),
            "mae_cv_std": np.std(cv_scores["mae"]),
            "r2_cv_mean": np.mean(cv_scores["r2"]),
            "r2_cv_std": np.std(cv_scores["r2"]),
        }

        test_metrics = {
            "rmse_test": RMSE(y_test, y_pred),
            "mae_test": MAE(y_test, y_pred),
            "r2_test": R2(y_test, y_pred),
        }

        all_metrics = {**cv_metrics, **test_metrics, "train_time_sec": 0, "inference_time_sec": test_time}
        tracker.log_metrics(all_metrics)
        tracker.log_model_artifact(blender_pipeline, "regression_WeightedBlending_ensemble.joblib")

        results["weighted_blending"] = {
            "model_name": "WeightedBlending",
            "cv_metrics": cv_metrics,
            "test_metrics": test_metrics,
            "pipeline": blender_pipeline,
        }
        print(f"  RMSE Test: {test_metrics['rmse_test']:.2f}")

    return results


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_regression_pipeline(
    data_path: str = "data/raw/H2.csv",
    mlflow_uri: str = "sqlite:///artifacts/metrics.db",
    artifact_root: str = "artifacts",
    output_dir: str = "outputs",
    report_dir: str = "docs/reports",
    n_trials: int = 30,
    timeout_sec: int = 1800,
) -> dict[str, Any]:
    """Run the complete regression pipeline.

    Args:
        data_path: Path to H2 CSV dataset
        mlflow_uri: MLflow tracking URI
        artifact_root: Root directory for artifacts
        output_dir: Directory for raw output CSVs
        report_dir: Directory for tracked reports
        n_trials: Number of Optuna trials per model
        timeout_sec: Timeout for Optuna optimization

    Returns:
        dict with all results
    """
    print("=" * 60)
    print("REGRESSION PIPELINE — ADR Prediction")
    print("=" * 60)

    # Load and prepare data
    print("\n1. Loading data...")
    X, y, feature_cols = load_and_prepare_data(data_path)
    print(f"   Dataset: {len(X)} rows, {len(feature_cols)} features")
    print(f"   Target stats: mean={y.mean():.2f}, std={y.std():.2f}, min={y.min():.2f}, max={y.max():.2f}")

    # Split data
    print("\n2. Splitting data (80/20)...")
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"   Train: {len(X_train)} rows")
    print(f"   Test: {len(X_test)} rows")

    all_results = {}

    # Run baselines
    print("\n3. Running baseline models...")
    baseline_results = run_baseline(
        X_train, X_test, y_train, y_test, feature_cols,
        mlflow_uri, artifact_root, output_dir,
    )
    all_results["baseline"] = baseline_results

    # Run optimization
    print("\n4. Running Optuna optimization...")
    optimized_results = run_optimization(
        X_train, X_test, y_train, y_test, feature_cols,
        mlflow_uri, artifact_root,
        n_trials=n_trials, timeout_sec=timeout_sec,
    )
    all_results["optimized"] = optimized_results

    # Run ensembles
    print("\n5. Building ensemble models...")
    ensemble_results = run_ensembles(
        X_train, X_test, y_train, y_test, feature_cols,
        mlflow_uri, artifact_root,
        optimized_results,
    )
    all_results["ensemble"] = ensemble_results

    # Generate leaderboard
    print("\n6. Generating leaderboard...")
    from hotel_booking.reporting.leaderboard import generate_leaderboard

    df, csv_path, md_path = generate_leaderboard(
        task="regression",
        primary_metric="rmse",
        higher_is_better=False,
        raw_output_dir=output_dir,
        report_dir=report_dir,
    )
    print(f"   CSV: {csv_path}")
    print(f"   Markdown: {md_path}")

    print("\n" + "=" * 60)
    print("REGRESSION PIPELINE COMPLETE")
    print("=" * 60)

    return all_results
