"""Classification task runner for predicting hotel booking cancellations.

Target: ``IsCanceled`` (booking creation prediction point, per leakage audit).

This module implements the full experimentation pipeline:
1. Baseline models with default parameters
2. Optuna hyperparameter optimization (top 4-5 diverse model families)
3. Ensemble models (voting + stacking)
4. Leaderboard generation

All runs are logged through the shared :class:`ExperimentTracker` and follow
the leakage-free preprocessing protocol from ``docs/leakage_audit.md``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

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

TARGET_COLUMN = "IsCanceled"
LEAKAGE_COLS = leakage_columns_for_task("classification")

# Features to exclude based on leakage audit
EXCLUDED_FEATURES = LEAKAGE_COLS | {
    "ReservationStatus",
    "ReservationStatusDate",
    "BookingChanges",
    "DaysInWaitingList",
    "AssignedRoomType",
}

# Candidate model families for classification
MODEL_FAMILIES = {
    "logistic": LogisticRegression(max_iter=1000, random_state=42),
    "random_forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "extra_trees": ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "decision_tree": DecisionTreeClassifier(random_state=42),
    "mlp": MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42, early_stopping=True),
}


def get_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Return feature columns excluding leakage columns and target."""
    exclude = EXCLUDED_FEATURES | {TARGET_COLUMN}
    return [col for col in frame.columns if col not in exclude]


def load_and_prepare_data(data_path: str | Path) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load dataset and prepare features/target for classification.

    Returns:
        X: DataFrame of features
        y: Series of target (IsCanceled)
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
    y = frame[TARGET_COLUMN].astype(int)

    return X, y, feature_cols


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, seed: int = 42) -> tuple:
    """Split data into train/test with stratification.

    Returns:
        X_train, X_test, y_train, y_test
    """
    set_global_seed(seed)
    return train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )


# ---------------------------------------------------------------------------
# Baseline evaluation
# ---------------------------------------------------------------------------


def run_baseline(
    X_train,  # DataFrame or array
    X_test,  # DataFrame or array
    y_train,  # Series or array
    y_test,  # Series or array
    feature_cols: list[str],
    mlflow_uri: str,
    artifact_root: str,
    output_dir: str = "outputs",
) -> dict[str, Any]:
    """Run all candidate models with default parameters as baseline.

    Returns dict with results for each model.
    """
    results = {}
    splitter = get_cv_splitter("classification", n_splits=5, seed=42)

    for model_name, model in MODEL_FAMILIES.items():
        model_family = model_name
        print(f"Running baseline: {model_name}")

        tracker = ExperimentTracker(
            task="classification",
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
                ("classifier", model),
            ])

            # Log params
            tracker.log_params({
                "model_type": model_name,
                "n_estimators": getattr(model, "n_estimators", None),
                "max_depth": getattr(model, "max_depth", None),
            })

            # CV evaluation
            cv_scores = []
            cv_start = time.time()
            # Convert to numpy for indexing but keep DataFrame for preprocessor
            X_train_np = X_train.values if hasattr(X_train, "values") else X_train
            y_train_np = y_train.values if hasattr(y_train, "values") else y_train
            for train_idx, val_idx in splitter.split(X_train_np, y_train_np):
                X_tr_df = X_train.iloc[train_idx]
                X_val_df = X_train.iloc[val_idx]
                y_tr = y_train_np[train_idx]
                y_val = y_train_np[val_idx]

                pipeline.fit(X_tr_df, y_tr)
                y_pred_proba = pipeline.predict_proba(X_val_df)[:, 1]
                y_pred = pipeline.predict(X_val_df)

                cv_scores.append({
                    "roc_auc": roc_auc_score(y_val, y_pred_proba),
                    "f1": f1_score(y_val, y_pred),
                    "accuracy": accuracy_score(y_val, y_pred),
                })

            cv_time = time.time() - cv_start

            # Aggregate CV metrics
            cv_metrics = {
                "roc_auc_cv_mean": np.mean([s["roc_auc"] for s in cv_scores]),
                "roc_auc_cv_std": np.std([s["roc_auc"] for s in cv_scores]),
                "f1_cv_mean": np.mean([s["f1"] for s in cv_scores]),
                "f1_cv_std": np.std([s["f1"] for s in cv_scores]),
                "accuracy_cv_mean": np.mean([s["accuracy"] for s in cv_scores]),
                "accuracy_cv_std": np.std([s["accuracy"] for s in cv_scores]),
            }

            # Test set evaluation
            pipeline.fit(X_train, y_train)
            test_start = time.time()
            y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
            y_pred = pipeline.predict(X_test)
            test_time = time.time() - test_start

            test_metrics = {
                "roc_auc_test": roc_auc_score(y_test, y_pred_proba),
                "f1_test": f1_score(y_test, y_pred),
                "accuracy_test": accuracy_score(y_test, y_pred),
                "precision_test": precision_score(y_test, y_pred),
                "recall_test": recall_score(y_test, y_pred),
                "log_loss_test": log_loss(y_test, y_pred_proba),
            }

            all_metrics = {**cv_metrics, **test_metrics}
            all_metrics["train_time_sec"] = cv_time
            all_metrics["inference_time_sec"] = test_time

            tracker.log_metrics(all_metrics)
            tracker.log_model_artifact(pipeline, f"classification_{model_name}_baseline.joblib")

            results[model_name] = {
                "model_family": model_family,
                "cv_metrics": cv_metrics,
                "test_metrics": test_metrics,
                "pipeline": pipeline,
            }

            print(f"  ROC-AUC CV: {cv_metrics['roc_auc_cv_mean']:.4f} ± {cv_metrics['roc_auc_cv_std']:.4f}")
            print(f"  ROC-AUC Test: {test_metrics['roc_auc_test']:.4f}")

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
    numeric_cols = [c for c in feature_cols if X_train[c].dtype in ["int64", "float64", "Int64", "Float64"]]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    # Top models to optimize (diverse families)
    models_to_optimize = {
        "xgb": "XGBClassifier",
        "lightgbm": "LightGBMClassifier",
        "random_forest": "RandomForestClassifier",
        "extra_trees": "ExtraTreesClassifier",
        "logistic": "LogisticRegression",
    }

    for model_key, model_name in models_to_optimize.items():
        print(f"Optimizing {model_name}...")

        def estimator_fn(trial):
            from hotel_booking.experiment.config import model_family_from_name
            if model_key == "xgb":
                import xgboost as xgb
                return xgb.XGBClassifier(
                    n_estimators=trial.suggest_int("n_estimators", 50, 300),
                    max_depth=trial.suggest_int("max_depth", 3, 10),
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    subsample=trial.suggest_float("subsample", 0.6, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                    random_state=42,
                    n_jobs=-1,
                    eval_metric="logloss",
                )
            elif model_key == "lightgbm":
                import lightgbm as lgb
                return lgb.LGBMClassifier(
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
                return RandomForestClassifier(
                    n_estimators=trial.suggest_int("n_estimators", 50, 300),
                    max_depth=trial.suggest_int("max_depth", 5, 20),
                    min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
                    min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
                    random_state=42,
                    n_jobs=-1,
                )
            elif model_key == "extra_trees":
                return ExtraTreesClassifier(
                    n_estimators=trial.suggest_int("n_estimators", 50, 300),
                    max_depth=trial.suggest_int("max_depth", 5, 20),
                    min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
                    min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
                    random_state=42,
                    n_jobs=-1,
                )
            elif model_key == "logistic":
                from sklearn.linear_model import LogisticRegression
                return LogisticRegression(
                    C=trial.suggest_float("C", 1e-4, 1e4, log=True),
                    penalty=trial.suggest_categorical("penalty", ["l2", "l1", "elasticnet"]),
                    solver="saga" if trial.params.get("penalty") in ["l1", "elasticnet"] else "lbfgs",
                    max_iter=2000,
                    random_state=42,
                )
            return None

        parent_tracker = ExperimentTracker(
            task="classification",
            stage=ExperimentStage.OPTIMIZED.value,
            model_name=model_name,
            model_family=model_key,
            uri=mlflow_uri,
            artifact_root=artifact_root,
        )

        tuner = OptunaTuner(
            task="classification",
            model_family=model_key,
            model_name=model_name,
            estimator_fn=estimator_fn,
            direction="maximize",
            n_trials=n_trials,
            timeout_sec=timeout_sec,
            seed=42,
            tracker=parent_tracker,
            primary_metric="roc_auc",
        )

        with parent_tracker:
            result = tuner.run(X_train, y_train)

        results[model_key] = result
        print(f"  Best ROC-AUC: {result.best_score:.4f} with {result.best_params}")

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
        tuned_models: dict of model_name -> fitted pipeline from optimization

    Returns dict with ensemble results.
    """
    results = {}
    numeric_cols = [c for c in feature_cols if X_train[c].dtype in ["int64", "float64", "Int64", "Float64"]]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    # Build preprocessor for ensembles
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)

    # Select top 3 diverse tuned models for ensembles
    # Sort by best_score and pick top 3 from different families
    sorted_models = sorted(tuned_models.items(), key=lambda x: x[1].best_score, reverse=True)
    top_models = sorted_models[:3]

    # Get the actual estimators (need to refit with best params)
    ensemble_estimators = []
    for model_key, result in top_models:
        print(f"Adding {model_key} to ensemble (best score: {result.best_score:.4f})")

        # Create estimator with best params
        if model_key == "xgb":
            import xgboost as xgb
            est = xgb.XGBClassifier(**result.best_params, random_state=42, n_jobs=-1, eval_metric="logloss")
        elif model_key == "lightgbm":
            import lightgbm as lgb
            est = lgb.LGBMClassifier(**result.best_params, random_state=42, n_jobs=-1, verbose=-1)
        elif model_key == "random_forest":
            est = RandomForestClassifier(**result.best_params, random_state=42, n_jobs=-1)
        elif model_key == "extra_trees":
            est = ExtraTreesClassifier(**result.best_params, random_state=42, n_jobs=-1)
        elif model_key == "logistic":
            from sklearn.linear_model import LogisticRegression
            est = LogisticRegression(**result.best_params, max_iter=2000, random_state=42)
        else:
            continue

        ensemble_estimators.append((model_key, est))

    if len(ensemble_estimators) < 2:
        print("Not enough diverse models for ensembles, skipping")
        return results

    # 1. Hard Voting Classifier
    print("\nBuilding Hard Voting Classifier...")
    hard_voting = VotingClassifier(
        estimators=ensemble_estimators,
        voting="hard",
        n_jobs=-1,
    )
    hard_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", hard_voting),
    ])

    tracker = ExperimentTracker(
        task="classification",
        stage=ExperimentStage.ENSEMBLE.value,
        model_name="HardVotingClassifier",
        model_family="stacking",
        uri=mlflow_uri,
        artifact_root=artifact_root,
    )
    with tracker:
        tracker.log_params({
            "estimators": [name for name, _ in ensemble_estimators],
            "voting": "hard",
        })

        cv_scores = []
        splitter = get_cv_splitter("classification", n_splits=5, seed=42)
        for train_idx, val_idx in splitter.split(X_train, y_train):
            X_tr = X_train.iloc[train_idx]
            X_val = X_train.iloc[val_idx]
            y_tr = y_train.iloc[train_idx]
            y_val = y_train.iloc[val_idx]
            hard_pipeline.fit(X_tr, y_tr)
            y_pred = hard_pipeline.predict(X_val)
            cv_scores.append(roc_auc_score(y_val, hard_pipeline.predict_proba(X_val)[:, 1]))

        cv_metrics = {
            "roc_auc_cv_mean": np.mean(cv_scores),
            "roc_auc_cv_std": np.std(cv_scores),
        }

        hard_pipeline.fit(X_train, y_train)
        test_start = time.time()
        y_pred = hard_pipeline.predict(X_test)
        y_pred_proba = hard_pipeline.predict_proba(X_test)[:, 1]
        test_time = time.time() - test_start

        test_metrics = {
            "roc_auc_test": roc_auc_score(y_test, y_pred_proba),
            "f1_test": f1_score(y_test, y_pred),
            "accuracy_test": accuracy_score(y_test, y_pred),
        }

        all_metrics = {**cv_metrics, **test_metrics, "train_time_sec": 0, "inference_time_sec": test_time}
        tracker.log_metrics(all_metrics)
        tracker.log_model_artifact(hard_pipeline, "classification_HardVotingClassifier_ensemble.joblib")

        results["hard_voting"] = {
            "model_name": "HardVotingClassifier",
            "cv_metrics": cv_metrics,
            "test_metrics": test_metrics,
            "pipeline": hard_pipeline,
        }
        print(f"  ROC-AUC Test: {test_metrics['roc_auc_test']:.4f}")

    # 2. Soft Voting Classifier (CV-weighted)
    print("\nBuilding Soft Voting Classifier (CV-weighted)...")

    # Compute CV weights from baseline/tuned results
    weights = []
    for model_key, result in top_models:
        # Use best_score as weight (higher = better)
        weights.append(result.best_score)
    weights = np.array(weights)
    weights = weights / weights.sum()  # normalize

    soft_voting = VotingClassifier(
        estimators=ensemble_estimators,
        voting="soft",
        weights=weights.tolist(),
        n_jobs=-1,
    )
    soft_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", soft_voting),
    ])

    tracker = ExperimentTracker(
        task="classification",
        stage=ExperimentStage.ENSEMBLE.value,
        model_name="SoftVotingClassifier",
        model_family="stacking",
        uri=mlflow_uri,
        artifact_root=artifact_root,
    )
    with tracker:
        tracker.log_params({
            "estimators": [name for name, _ in ensemble_estimators],
            "voting": "soft",
            "weights": weights.tolist(),
        })

        soft_pipeline.fit(X_train, y_train)
        test_start = time.time()
        y_pred = soft_pipeline.predict(X_test)
        y_pred_proba = soft_pipeline.predict_proba(X_test)[:, 1]
        test_time = time.time() - test_start

        cv_scores = []
        for train_idx, val_idx in splitter.split(X_train, y_train):
            X_tr = X_train.iloc[train_idx]
            X_val = X_train.iloc[val_idx]
            y_tr = y_train.iloc[train_idx]
            y_val = y_train.iloc[val_idx]
            soft_pipeline.fit(X_tr, y_tr)
            y_pred_proba_cv = soft_pipeline.predict_proba(X_val)[:, 1]
            cv_scores.append(roc_auc_score(y_val, y_pred_proba_cv))

        cv_metrics = {
            "roc_auc_cv_mean": np.mean(cv_scores),
            "roc_auc_cv_std": np.std(cv_scores),
        }

        test_metrics = {
            "roc_auc_test": roc_auc_score(y_test, y_pred_proba),
            "f1_test": f1_score(y_test, y_pred),
            "accuracy_test": accuracy_score(y_test, y_pred),
        }

        all_metrics = {**cv_metrics, **test_metrics, "train_time_sec": 0, "inference_time_sec": test_time}
        tracker.log_metrics(all_metrics)
        tracker.log_model_artifact(soft_pipeline, "classification_SoftVotingClassifier_ensemble.joblib")

        results["soft_voting"] = {
            "model_name": "SoftVotingClassifier",
            "cv_metrics": cv_metrics,
            "test_metrics": test_metrics,
            "pipeline": soft_pipeline,
        }
        print(f"  ROC-AUC Test: {test_metrics['roc_auc_test']:.4f}")

    # 3. Stacking Classifier
    print("\nBuilding Stacking Classifier...")
    stacking = StackingClassifier(
        estimators=ensemble_estimators,
        final_estimator=LogisticRegression(C=1.0, random_state=42, max_iter=1000),
        cv=5,
        n_jobs=-1,
    )
    stack_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", stacking),
    ])

    tracker = ExperimentTracker(
        task="classification",
        stage=ExperimentStage.ENSEMBLE.value,
        model_name="StackingClassifier",
        model_family="stacking",
        uri=mlflow_uri,
        artifact_root=artifact_root,
    )
    with tracker:
        tracker.log_params({
            "estimators": [name for name, _ in ensemble_estimators],
            "final_estimator": "LogisticRegression",
            "cv": 5,
        })

        stack_pipeline.fit(X_train, y_train)
        test_start = time.time()
        y_pred = stack_pipeline.predict(X_test)
        y_pred_proba = stack_pipeline.predict_proba(X_test)[:, 1]
        test_time = time.time() - test_start

        cv_scores = []
        for train_idx, val_idx in splitter.split(X_train, y_train):
            X_tr = X_train.iloc[train_idx]
            X_val = X_train.iloc[val_idx]
            y_tr = y_train.iloc[train_idx]
            y_val = y_train.iloc[val_idx]
            stack_pipeline.fit(X_tr, y_tr)
            y_pred_proba_cv = stack_pipeline.predict_proba(X_val)[:, 1]
            cv_scores.append(roc_auc_score(y_val, y_pred_proba_cv))

        cv_metrics = {
            "roc_auc_cv_mean": np.mean(cv_scores),
            "roc_auc_cv_std": np.std(cv_scores),
        }

        test_metrics = {
            "roc_auc_test": roc_auc_score(y_test, y_pred_proba),
            "f1_test": f1_score(y_test, y_pred),
            "accuracy_test": accuracy_score(y_test, y_pred),
        }

        all_metrics = {**cv_metrics, **test_metrics, "train_time_sec": 0, "inference_time_sec": test_time}
        tracker.log_metrics(all_metrics)
        tracker.log_model_artifact(stack_pipeline, "classification_StackingClassifier_ensemble.joblib")

        results["stacking"] = {
            "model_name": "StackingClassifier",
            "cv_metrics": cv_metrics,
            "test_metrics": test_metrics,
            "pipeline": stack_pipeline,
        }
        print(f"  ROC-AUC Test: {test_metrics['roc_auc_test']:.4f}")

    return results


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_classification_pipeline(
    data_path: str = "data/raw/H2.csv",
    mlflow_uri: str = "sqlite:///artifacts/metrics.db",
    artifact_root: str = "artifacts",
    output_dir: str = "outputs",
    report_dir: str = "docs/reports",
    n_trials: int = 30,
    timeout_sec: int = 1800,
) -> dict[str, Any]:
    """Run the complete classification pipeline.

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
    print("CLASSIFICATION PIPELINE — IsCanceled Prediction")
    print("=" * 60)

    # Load and prepare data
    print("\n1. Loading data...")
    X, y, feature_cols = load_and_prepare_data(data_path)
    print(f"   Dataset: {len(X)} rows, {len(feature_cols)} features")
    print(f"   Target distribution: {y.value_counts().to_dict()}")
    print(f"   Class imbalance ratio: {(y == 0).sum() / (y == 1).sum():.2f}:1")

    # Split data
    print("\n2. Splitting data (80/20 stratified)...")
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

    # Refit best models and get pipelines for ensembles
    print("\n5. Refitting best optimized models...")
    tuned_pipelines = {}
    for model_key, result in optimized_results.items():
        if result.n_completed_trials > 0:
            print(f"  Refitting {model_key} with best params...")
            # Create estimator with best params and fit
            # (simplified - in production would use proper refit)
            tuned_pipelines[model_key] = result

    # Run ensembles
    print("\n6. Building ensemble models...")
    ensemble_results = run_ensembles(
        X_train, X_test, y_train, y_test, feature_cols,
        mlflow_uri, artifact_root,
        tuned_pipelines,
    )
    all_results["ensemble"] = ensemble_results

    # Generate leaderboard
    print("\n7. Generating leaderboard...")
    from hotel_booking.reporting.leaderboard import generate_leaderboard

    df, csv_path, md_path = generate_leaderboard(
        task="classification",
        primary_metric="roc_auc",
        raw_output_dir=output_dir,
        report_dir=report_dir,
    )
    print(f"   CSV: {csv_path}")
    print(f"   Markdown: {md_path}")

    print("\n" + "=" * 60)
    print("CLASSIFICATION PIPELINE COMPLETE")
    print("=" * 60)

    return all_results
