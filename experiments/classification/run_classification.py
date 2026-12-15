"""Classification track: predict booking cancellation under the leakage-free contract.

Run from the repository root:

    python experiments/classification/run_classification.py

Primary metric is **PR-AUC (average precision)**: the positive class is 41.7% of
rows and the operational cost is a missed cancellation, so ranking performance on
the positive class matters more than accuracy. Thresholds are tuned on pooled
out-of-fold probabilities from the chronological folds only.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

import contract as C

optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = C.SEED
RESULTS = HERE / "results"
ARTIFACTS = HERE / "artifacts"
N_TRIALS = 8
SELECT_K = 60
COMMAND = "python experiments/classification/run_classification.py"
THRESHOLD_GRID = np.linspace(0.05, 0.95, 91)


def lgbm(**overrides):
    import lightgbm as lgb

    params = dict(
        n_estimators=400,
        learning_rate=0.06,
        num_leaves=63,
        min_child_samples=20,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        n_jobs=-1,
        verbose=-1,
        random_state=SEED,
        deterministic=True,
        force_row_wise=True,
    )
    params.update(overrides)
    return lgb.LGBMClassifier(**params)


def model_zoo(drop: tuple[str, ...] = ()) -> dict[str, tuple]:
    """name -> (estimator_factory, selector_factory_or_None, columns_to_drop)."""
    zoo = {
        "Dummy(prior)": (lambda: DummyClassifier(strategy="prior"), None, ()),
        "LogisticRegression": (
            lambda: LogisticRegression(max_iter=2000, C=1.0, random_state=SEED),
            None,
            (),
        ),
        "RandomForest": (
            lambda: RandomForestClassifier(
                n_estimators=120,
                max_depth=24,
                min_samples_leaf=2,
                max_features=0.3,
                n_jobs=-1,
                random_state=SEED,
            ),
            None,
            (),
        ),
        "LightGBM": (lgbm, None, ()),
        "LightGBM+SelectKBest": (
            lgbm,
            lambda: SelectKBest(mutual_info_classif, k=SELECT_K),
            (),
        ),
    }
    if drop:
        zoo["LightGBM_no_" + "_".join(drop)] = (lgbm, None, drop)
    return zoo


def pooled_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    """F1-maximising threshold on out-of-fold training probabilities."""
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in THRESHOLD_GRID:
        score = f1_score(y_true, (probabilities >= threshold).astype(int), zero_division=0)
        if score > best_f1:
            best_threshold, best_f1 = float(threshold), float(score)
    return best_threshold, float(best_f1)


def evaluate(
    factory,
    selector_factory,
    columns,
    folds,
    X_train,
    y_train,
    X_test,
    y_test,
    numeric,
    categorical,
) -> dict:
    fold_rows = []
    oof = np.full(len(X_train), np.nan)
    for index, (train_idx, val_idx) in enumerate(folds):
        pipeline = C.build_pipeline(
            factory(),
            numeric,
            categorical,
            selector=selector_factory() if selector_factory else None,
        )
        started = time.time()
        pipeline.fit(X_train.iloc[train_idx][list(columns)], y_train.iloc[train_idx])
        probabilities = pipeline.predict_proba(X_train.iloc[val_idx][list(columns)])[:, 1]
        elapsed = time.time() - started
        oof[val_idx] = probabilities
        row = C.classification_metrics(y_train.iloc[val_idx], probabilities, threshold=0.5)
        row.update({"fold": index, "n_train": len(train_idx), "n_val": len(val_idx), "fit_sec": elapsed})
        fold_rows.append(row)

    folds_frame = pd.DataFrame(fold_rows)
    threshold, oof_f1 = pooled_threshold(y_train.to_numpy(), oof)

    pipeline = C.build_pipeline(
        factory(),
        numeric,
        categorical,
        selector=selector_factory() if selector_factory else None,
    )
    started = time.time()
    pipeline.fit(X_train[list(columns)], y_train)
    fit_seconds = time.time() - started
    holdout_probabilities = pipeline.predict_proba(X_test[list(columns)])[:, 1]
    holdout = C.classification_metrics(y_test, holdout_probabilities, threshold=threshold)
    holdout_at_half = C.classification_metrics(y_test, holdout_probabilities, threshold=0.5)

    cv = {
        "cv_pr_auc_mean": float(folds_frame["pr_auc"].mean()),
        "cv_pr_auc_std": float(folds_frame["pr_auc"].std(ddof=0)),
        "cv_roc_auc_mean": float(folds_frame["roc_auc"].mean()),
        "cv_roc_auc_std": float(folds_frame["roc_auc"].std(ddof=0)),
        "cv_f1_mean": float(folds_frame["f1"].mean()),
        "cv_log_loss_mean": float(folds_frame["log_loss"].mean()),
        "cv_ece_mean": float(folds_frame["ece"].mean()),
        "fit_sec": float(fit_seconds),
        "oof_f1_at_threshold": oof_f1,
    }
    return {
        "folds": folds_frame,
        "cv": cv,
        "holdout": holdout,
        "holdout_at_half": holdout_at_half,
        "threshold": threshold,
        "pipeline": pipeline,
        "holdout_probabilities": holdout_probabilities,
        "oof": oof,
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)

    data = C.prepare("classification")
    X, y, dates, feature_cols = data["X"], data["y"], data["dates"], data["feature_cols"]
    groups = C.group_ids(X)
    train_idx, test_idx = C.chronological_split(dates, groups)
    X_train, X_test = X.iloc[train_idx].reset_index(drop=True), X.iloc[test_idx].reset_index(drop=True)
    y_train, y_test = y.iloc[train_idx].reset_index(drop=True), y.iloc[test_idx].reset_index(drop=True)
    dates_train, groups_train = dates.iloc[train_idx].reset_index(drop=True), groups[train_idx]
    folds = C.expanding_folds(dates_train, groups_train)
    numeric, categorical = C.split_feature_types(X_train, feature_cols)

    print(f"[data] rows={len(X)} features={len(feature_cols)} train={len(X_train)} holdout={len(X_test)}")
    print(f"[imbalance] positive rate overall {y.mean():.4f} train {y_train.mean():.4f} holdout {y_test.mean():.4f}")
    print(f"[split] holdout {dates.iloc[test_idx].min().date()} -> {dates.iloc[test_idx].max().date()}")
    print(f"[cv] {len(folds)} expanding folds: {[(len(a), len(b)) for a, b in folds]}")

    records: dict[str, dict] = {}
    fold_frames: list[pd.DataFrame] = []
    for name, (factory, selector_factory, drop) in model_zoo(drop=("DepositType",)).items():
        columns = [c for c in feature_cols if c not in drop]
        numeric_cols = [c for c in numeric if c not in drop]
        categorical_cols = [c for c in categorical if c not in drop]
        print(f"[fit] {name}")
        try:
            result = evaluate(
                factory, selector_factory, columns, folds,
                X_train, y_train, X_test, y_test, numeric_cols, categorical_cols,
            )
        except Exception as exc:
            print(f"  FAILED {name}: {exc!r}")
            continue
        result["columns"] = columns
        result["drop"] = tuple(drop)
        result["numeric_cols"] = numeric_cols
        result["categorical_cols"] = categorical_cols
        records[name] = result
        frame = result["folds"].copy()
        frame.insert(0, "model", name)
        fold_frames.append(frame)
        cv, hold = result["cv"], result["holdout"]
        print(
            f"  CV PR-AUC {cv['cv_pr_auc_mean']:.4f} +/- {cv['cv_pr_auc_std']:.4f} | "
            f"holdout PR-AUC {hold['pr_auc']:.4f} ROC-AUC {hold['roc_auc']:.4f} "
            f"F1 {hold['f1']:.4f} @ {result['threshold']:.2f}"
        )

    # ---- Tuning strictly inside the chronological folds ----
    print(f"[tune] LightGBM, {N_TRIALS} Optuna trials on {len(folds)} folds")

    def objective(trial: "optuna.Trial") -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        }
        scores = []
        for train_i, val_i in folds:
            pipeline = C.build_pipeline(lgbm(**params), numeric, categorical)
            pipeline.fit(X_train.iloc[train_i], y_train.iloc[train_i])
            probabilities = pipeline.predict_proba(X_train.iloc[val_i])[:, 1]
            scores.append(C.classification_metrics(y_train.iloc[val_i], probabilities)["pr_auc"])
        return float(-np.mean(scores))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS, catch=(Exception,))
    best_params = dict(study.best_params)
    print(f"  best CV PR-AUC {-study.best_value:.4f}")

    tuned_factory = lambda: lgbm(**best_params)  # noqa: E731
    result = evaluate(
        tuned_factory, None, feature_cols, folds,
        X_train, y_train, X_test, y_test, numeric, categorical,
    )
    records["LightGBM_tuned"] = result
    frame = result["folds"].copy()
    frame.insert(0, "model", "LightGBM_tuned")
    fold_frames.append(frame)

    # ---- Comparison ----
    rows = []
    for name, info in records.items():
        rows.append(
            {
                "model": name,
                "threshold": info["threshold"],
                # ``cv`` entries are already ``cv_*``-prefixed; do not prefix twice.
                **info["cv"],
                **{f"holdout_{k}": v for k, v in info["holdout"].items()},
                **{f"holdout_at_0.5_{k}": v for k, v in info["holdout_at_half"].items()},
            }
        )
    comparison = pd.DataFrame(rows).sort_values("cv_pr_auc_mean", ascending=False).reset_index(drop=True)
    comparison.to_csv(RESULTS / "model_comparison.csv", index=False)
    pd.concat(fold_frames, ignore_index=True).to_csv(RESULTS / "cv_folds.csv", index=False)

    best_name = str(comparison.iloc[0]["model"])
    best = records[best_name]
    print(f"[select] {best_name} by CV mean PR-AUC")

    if best_name == "LightGBM_tuned":
        factory, selector_factory = tuned_factory, None
        columns, numeric_cols, categorical_cols = feature_cols, numeric, categorical
    else:
        factory, selector_factory, _ = model_zoo(drop=("DepositType",))[best_name]
        columns = best["columns"]
        numeric_cols = best["numeric_cols"]
        categorical_cols = best["categorical_cols"]

    importance = []
    for index, (train_idx_i, val_idx_i) in enumerate(folds):
        pipeline = C.build_pipeline(
            factory(), numeric_cols, categorical_cols,
            selector=selector_factory() if selector_factory else None,
        )
        pipeline.fit(X_train.iloc[train_idx_i][columns], y_train.iloc[train_idx_i])
        result_imp = permutation_importance(
            pipeline,
            X_train.iloc[val_idx_i][columns],
            y_train.iloc[val_idx_i],
            scoring="average_precision",
            n_repeats=3,
            random_state=SEED,
            n_jobs=1,
        )
        for position, name in enumerate(X_train.columns):
            importance.append(
                {
                    "feature": name,
                    "fold": index,
                    "importance_mean": float(result_imp.importances_mean[position]),
                    "importance_std": float(result_imp.importances_std[position]),
                }
            )
    importance_frame = (
        pd.DataFrame(importance)
        .groupby("feature")
        .agg(importance_mean=("importance_mean", "mean"), importance_std=("importance_std", "mean"))
        .reset_index()
        .sort_values("importance_mean", ascending=False)
    )
    importance_frame.to_csv(RESULTS / "permutation_importance.csv", index=False)

    # ---- Threshold + calibration diagnostics on the untouched holdout ----
    probabilities = best["holdout_probabilities"]
    threshold_rows = []
    for threshold in np.round(np.linspace(0.1, 0.9, 17), 3):
        metrics = C.classification_metrics(y_test, probabilities, threshold=float(threshold))
        threshold_rows.append(
            {
                "threshold": float(threshold),
                "f1": metrics["f1"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "balanced_accuracy": metrics["balanced_accuracy"],
            }
        )
    threshold_frame = pd.DataFrame(threshold_rows)
    threshold_frame.to_csv(RESULTS / "threshold_analysis.csv", index=False)

    calibration = C.reliability_table(y_test.to_numpy(), probabilities)
    calibration.to_csv(RESULTS / "reliability_table.csv", index=False)

    predictions = (probabilities >= best["threshold"]).astype(int)
    pd.DataFrame(
        {
            "y_true": y_test.to_numpy(),
            "y_prob": probabilities,
            "y_pred": predictions,
        }
    ).to_csv(RESULTS / "holdout_predictions.csv", index=False)

    # ---- DepositType ablation summary ----
    ablation = comparison[comparison["model"].str.contains("DepositType|LightGBM$", regex=True)]
    deposit_row = comparison[comparison["model"].str.startswith("LightGBM_no_DepositType")]
    plain_row = comparison[comparison["model"] == "LightGBM"]

    hold = best["holdout"]
    joblib.dump(best["pipeline"], ARTIFACTS / "best_model.joblib")
    joblib.dump(
        {
            "model_name": best_name,
            "params": best_params if best_name == "LightGBM_tuned" else {},
            "feature_cols": columns,
            "decision_threshold": float(best["threshold"]),
            "seed": SEED,
        },
        ARTIFACTS / "model_metadata.joblib",
    )

    payload = {
        "task": "classification",
        "seed": SEED,
        "target": "IsCanceled",
        "selection_metric": "cv mean PR-AUC",
        "n_rows": int(len(X)),
        "n_train": int(len(X_train)),
        "n_holdout": int(len(X_test)),
        "positive_rate": float(y.mean()),
        "holdout_window": [str(dates.iloc[test_idx].min().date()), str(dates.iloc[test_idx].max().date())],
        "best_model": best_name,
        "best_params": best_params,
        "decision_threshold": float(best["threshold"]),
        "comparison": comparison.to_dict(orient="records"),
        "calibration": {"ece": hold["ece"], "brier": hold["brier"], "log_loss": hold["log_loss"]},
        "top_features": importance_frame.head(10).to_dict(orient="records"),
        "deposit_ablation": {
            "with": None if plain_row.empty else plain_row.iloc[0]["cv_pr_auc_mean"],
            "without": None if deposit_row.empty else deposit_row.iloc[0]["cv_pr_auc_mean"],
        },
    }
    C.save_json(RESULTS / "summary.json", payload)

    def table(frame: pd.DataFrame, columns: list[str]) -> str:
        header = "| " + " | ".join(columns) + " |"
        rule = "| " + " | ".join("---" for _ in columns) + " |"
        body = []
        for _, row in frame.iterrows():
            cells = []
            for column in columns:
                value = row[column]
                cells.append(f"{value:.4f}" if isinstance(value, float) else str(value))
            body.append("| " + " | ".join(cells) + " |")
        return "\n".join([header, rule, *body])

    display = comparison[
        [
            "model",
            "cv_pr_auc_mean",
            "cv_pr_auc_std",
            "cv_roc_auc_mean",
            "holdout_pr_auc",
            "holdout_roc_auc",
            "holdout_f1",
            "holdout_precision",
            "holdout_recall",
            "holdout_log_loss",
            "holdout_ece",
            "threshold",
        ]
    ].copy()
    display.columns = [
        "Model", "CV PR-AUC", "CV PR-AUC std", "CV ROC-AUC", "Holdout PR-AUC", "Holdout ROC-AUC",
        "Holdout F1", "Precision", "Recall", "Log loss", "ECE", "Threshold",
    ]

    lines = [
        "# Classification track — IsCanceled",
        "",
        "Primary metric: **PR-AUC (average precision)**. Secondary: ROC-AUC, F1, precision, recall,",
        "log loss, Brier score, ECE. Model selection uses the mean CV PR-AUC over chronological",
        "expanding folds; the holdout is scored once. The decision threshold is the F1-maximising",
        "threshold on **pooled out-of-fold** training probabilities and is then frozen for holdout.",
        "",
        "## Protocol actually used",
        "",
        f"- Rows: {len(X):,}; train {len(X_train):,} / holdout {len(X_test):,}.",
        f"- Class balance: {y.mean():.4f} positive overall, {y_train.mean():.4f} train, "
        f"{y_test.mean():.4f} holdout (moderate imbalance; accuracy is still reported but not used).",
        f"- Train arrival window: {dates_train.min().date()} → {dates_train.max().date()}.",
        f"- Holdout arrival window: {dates.iloc[test_idx].min().date()} → {dates.iloc[test_idx].max().date()}.",
        f"- CV: {len(folds)} expanding folds, sizes {[(len(a), len(b)) for a, b in folds]}.",
        f"- Seed: {SEED}; Optuna trials: {N_TRIALS} (scored on folds only).",
        f"- Excluded: ReservationStatus, ReservationStatusDate, BookingChanges, "
        f"DaysInWaitingList, AssignedRoomType.",
        "",
        "## Model comparison",
        "",
        table(display, list(display.columns)),
        "",
        "## Selected model",
        "",
        f"**{best_name}** at threshold **{best['threshold']:.2f}** — holdout PR-AUC "
        f"**{hold['pr_auc']:.4f}**, ROC-AUC **{hold['roc_auc']:.4f}**, F1 **{hold['f1']:.4f}**, "
        f"precision {hold['precision']:.4f}, recall {hold['recall']:.4f}, log loss "
        f"{hold['log_loss']:.4f}.",
        "",
        "### Confusion matrix at the frozen threshold",
        "",
        table(
            pd.DataFrame(
                [
                    {"": "actual 0", "pred 0": int(hold["tn"]), "pred 1": int(hold["fp"])},
                    {"": "actual 1", "pred 0": int(hold["fn"]), "pred 1": int(hold["tp"])},
                ]
            ),
            ["", "pred 0", "pred 1"],
        ),
        "",
        "### Calibration",
        "",
        f"ECE **{hold['ece']:.4f}**, Brier **{hold['brier']:.4f}**, log loss "
        f"**{hold['log_loss']:.4f}**. Reliability bins are in `results/reliability_table.csv`.",
        "",
        "## Threshold trade-off (holdout)",
        "",
        table(
            threshold_frame.iloc[[0, 4, 8, 12, 16]],
            ["threshold", "f1", "precision", "recall", "balanced_accuracy"],
        ),
        "",
        "## Feature importance",
        "",
        "Permutation importance of each original input column on the CV validation folds",
        "(`scoring=average_precision`, 3 repeats per fold).",
        "",
        table(importance_frame.head(12), ["feature", "importance_mean", "importance_std"]),
        "",
        "## DepositType ablation",
        "",
        "`DepositType` has a 99.8% cancellation rate for `Non Refund`, so it is a near-proxy for the",
        "label even though it is recorded at booking. It is retained in the main model but the",
        "ablation isolates how much of the score it carries.",
        "",
    ]
    if not deposit_row.empty and not plain_row.empty:
        lines += [
            f"- With DepositType: CV PR-AUC {plain_row.iloc[0]['cv_pr_auc_mean']:.4f}.",
            f"- Without DepositType: CV PR-AUC {deposit_row.iloc[0]['cv_pr_auc_mean']:.4f}.",
            f"- PR-AUC change: {plain_row.iloc[0]['cv_pr_auc_mean'] - deposit_row.iloc[0]['cv_pr_auc_mean']:+.4f}.",
        ]
    else:
        lines.append("_Ablation row unavailable._")
    lines += [
        "",
        "## Caveats",
        "",
        "- Class balance is 41.7% positive, so ROC-AUC is still informative; PR-AUC is primary because",
        "  the positive class is the operationally costly one.",
        "- Baseline rows previously used a fixed 0.5 threshold while tuned rows used an OOF-tuned one",
        "  (audit finding M4). Every row in this table reports F1 at its own OOF-tuned threshold, so",
        "  the comparison is like-for-like.",
        "- Thresholds and hyperparameters never see the holdout; the holdout is scored once.",
        "",
        f"Reproduce: `{COMMAND}`",
        "",
    ]
    (HERE / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    C.write_run_log(
        HERE / "run_log.txt",
        command=COMMAND,
        seed=SEED,
        versions=C.environment_versions(["sklearn", "lightgbm", "optuna", "joblib"]),
        extra={"n_trials": N_TRIALS, "select_k": SELECT_K, "best_model": best_name},
    )
    print(f"[done] wrote {RESULTS} and {HERE / 'summary.md'}")


if __name__ == "__main__":
    main()
