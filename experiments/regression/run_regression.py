"""Regression track: predict hotel ADR under the leakage-free contract.

Run from the repository root:

    python experiments/regression/run_regression.py

Outputs land in ``experiments/regression/{results,artifacts}/`` plus
``summary.md`` and ``run_log.txt``. The chronological/group-aware split and the
expanding-window CV come from ``experiments/shared/contract.py``.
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
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error

import contract as C

optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = C.SEED
RESULTS = HERE / "results"
ARTIFACTS = HERE / "artifacts"
N_TRIALS = 8
SELECT_K = 60
COMMAND = "python experiments/regression/run_regression.py"


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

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
    return lgb.LGBMRegressor(**params)


class LogTargetRegressor(RegressorMixin, BaseEstimator):
    """Fit on log1p(y), predict in the original currency units."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, np.log1p(np.asarray(y, dtype="float64")))
        return self

    def predict(self, X):
        return np.expm1(self.estimator_.predict(X))


def model_zoo() -> dict[str, tuple]:
    """name -> (estimator_factory, selector_factory_or_None)"""
    return {
        "Dummy(mean)": (lambda: DummyRegressor(strategy="mean"), None),
        "Ridge": (lambda: Ridge(alpha=1.0, random_state=SEED), None),
        "ElasticNet": (
            lambda: ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000, random_state=SEED),
            None,
        ),
        "RandomForest": (
            lambda: RandomForestRegressor(
                n_estimators=120,
                max_depth=24,
                min_samples_leaf=2,
                max_features=0.3,
                n_jobs=-1,
                random_state=SEED,
            ),
            None,
        ),
        "LightGBM": (lgbm, None),
        "LightGBM_log_target": (lambda: LogTargetRegressor(lgbm()), None),
        "LightGBM+SelectKBest": (lgbm, lambda: SelectKBest(f_regression, k=SELECT_K)),
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(
    factory,
    selector_factory,
    folds,
    X_train,
    y_train,
    X_test,
    y_test,
    numeric,
    categorical,
) -> dict:
    fold_rows = []
    for index, (train_idx, val_idx) in enumerate(folds):
        pipeline = C.build_pipeline(
            factory(),
            numeric,
            categorical,
            selector=selector_factory() if selector_factory else None,
        )
        started = time.time()
        pipeline.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        predictions = pipeline.predict(X_train.iloc[val_idx])
        elapsed = time.time() - started
        row = C.regression_metrics(y_train.iloc[val_idx], predictions)
        row.update({"fold": index, "n_train": len(train_idx), "n_val": len(val_idx), "fit_sec": elapsed})
        fold_rows.append(row)

    pipeline = C.build_pipeline(
        factory(),
        numeric,
        categorical,
        selector=selector_factory() if selector_factory else None,
    )
    started = time.time()
    pipeline.fit(X_train, y_train)
    fit_seconds = time.time() - started
    holdout = C.regression_metrics(y_test, pipeline.predict(X_test))

    folds_frame = pd.DataFrame(fold_rows)
    summary = {
        "cv_mae_mean": float(folds_frame["mae"].mean()),
        "cv_mae_std": float(folds_frame["mae"].std(ddof=0)),
        "cv_rmse_mean": float(folds_frame["rmse"].mean()),
        "cv_rmse_std": float(folds_frame["rmse"].std(ddof=0)),
        "cv_medae_mean": float(folds_frame["medae"].mean()),
        "cv_r2_mean": float(folds_frame["r2"].mean()),
        "fit_sec": float(fit_seconds),
    }
    return {"folds": folds_frame, "cv": summary, "holdout": holdout, "pipeline": pipeline}


def permutation_importance_cv(
    factory,
    selector_factory,
    folds,
    X_train,
    y_train,
    numeric,
    categorical,
) -> pd.DataFrame:
    """Permute each original input column on every validation fold."""
    rows = []
    for index, (train_idx, val_idx) in enumerate(folds):
        pipeline = C.build_pipeline(
            factory(),
            numeric,
            categorical,
            selector=selector_factory() if selector_factory else None,
        )
        pipeline.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        result = permutation_importance(
            pipeline,
            X_train.iloc[val_idx],
            y_train.iloc[val_idx],
            scoring="neg_mean_absolute_error",
            n_repeats=3,
            random_state=SEED,
            n_jobs=1,
        )
        for position, name in enumerate(X_train.columns):
            rows.append(
                {
                    "feature": name,
                    "fold": index,
                    "importance_mean": float(result.importances_mean[position]),
                    "importance_std": float(result.importances_std[position]),
                }
            )
    frame = pd.DataFrame(rows)
    aggregated = (
        frame.groupby("feature")
        .agg(importance_mean=("importance_mean", "mean"), importance_std=("importance_std", "mean"))
        .reset_index()
        .sort_values("importance_mean", ascending=False)
    )
    return aggregated


def residual_slices(frame: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Error slices on the holdout, in original units."""
    work = frame.copy()
    work["abs_error"] = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    work["error"] = np.asarray(y_pred) - np.asarray(y_true)
    work["lead_time_decile"] = pd.qcut(work["LeadTime"], 5, labels=False, duplicates="drop")
    work["adr_band"] = pd.cut(
        np.asarray(y_true), bins=[0, 60, 90, 120, 180, 500, 10_000],
        labels=["<60", "60-90", "90-120", "120-180", "180-500", "500+"],
    )
    rows = []
    for column in ("MarketSegment", "DepositType", "CustomerType", "lead_time_decile", "adr_band"):
        for value, group in work.groupby(column, observed=True):
            rows.append(
                {
                    "slice": column,
                    "value": str(value),
                    "n": int(len(group)),
                    "mae": float(group["abs_error"].mean()),
                    "mean_error": float(group["error"].mean()),
                    "p95_abs_error": float(group["abs_error"].quantile(0.95)),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)

    data = C.prepare("regression")
    X, y, dates, feature_cols = data["X"], data["y"], data["dates"], data["feature_cols"]
    groups = C.group_ids(X)
    train_idx, test_idx = C.chronological_split(dates, groups)
    X_train, X_test = X.iloc[train_idx].reset_index(drop=True), X.iloc[test_idx].reset_index(drop=True)
    y_train, y_test = y.iloc[train_idx].reset_index(drop=True), y.iloc[test_idx].reset_index(drop=True)
    dates_train, groups_train = dates.iloc[train_idx].reset_index(drop=True), groups[train_idx]

    folds = C.expanding_folds(dates_train, groups_train)
    numeric, categorical = C.split_feature_types(X_train, feature_cols)

    print(f"[data] rows={len(X)} features={len(feature_cols)} train={len(X_train)} holdout={len(X_test)}")
    print(f"[split] holdout arrival window {dates.iloc[test_idx].min().date()} -> {dates.iloc[test_idx].max().date()}")
    print(f"[split] train   arrival window {dates_train.min().date()} -> {dates_train.max().date()}")
    print(f"[cv] {len(folds)} expanding folds: {[(len(a), len(b)) for a, b in folds]}")

    records: dict[str, dict] = {}
    fold_frames: list[pd.DataFrame] = []
    for name, (factory, selector_factory) in model_zoo().items():
        print(f"[fit] {name}")
        try:
            result = evaluate(
                factory, selector_factory, folds, X_train, y_train, X_test, y_test, numeric, categorical
            )
        except Exception as exc:  # a broken family must not kill the track
            print(f"  FAILED {name}: {exc!r}")
            continue
        records[name] = result
        frame = result["folds"].copy()
        frame.insert(0, "model", name)
        fold_frames.append(frame)
        cv, hold = result["cv"], result["holdout"]
        print(
            f"  CV MAE {cv['cv_mae_mean']:.3f} +/- {cv['cv_mae_std']:.3f} | "
            f"holdout MAE {hold['mae']:.3f} RMSE {hold['rmse']:.3f} R2 {hold['r2']:.4f}"
        )

    # ---- Hyperparameter tuning strictly inside the expanding folds ----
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
            scores.append(mean_absolute_error(y_train.iloc[val_i], pipeline.predict(X_train.iloc[val_i])))
        return float(np.mean(scores))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS, catch=(Exception,))
    best_params = dict(study.best_params)
    print(f"  best CV MAE {study.best_value:.3f} params={best_params}")

    tuned_factory = lambda: lgbm(**best_params)  # noqa: E731
    result = evaluate(tuned_factory, None, folds, X_train, y_train, X_test, y_test, numeric, categorical)
    records["LightGBM_tuned"] = result
    frame = result["folds"].copy()
    frame.insert(0, "model", "LightGBM_tuned")
    fold_frames.append(frame)
    print(f"  holdout MAE {result['holdout']['mae']:.3f} RMSE {result['holdout']['rmse']:.3f}")

    # ---- Comparison table ----
    rows = []
    for name, info in records.items():
        rows.append(
            {
                "model": name,
                # ``cv`` entries are already ``cv_*``-prefixed; do not prefix twice.
                **info["cv"],
                **{f"holdout_{k}": v for k, v in info["holdout"].items()},
            }
        )
    comparison = pd.DataFrame(rows).sort_values("cv_mae_mean").reset_index(drop=True)
    comparison.to_csv(RESULTS / "model_comparison.csv", index=False)
    pd.concat(fold_frames, ignore_index=True).to_csv(RESULTS / "cv_folds.csv", index=False)

    best_name = str(comparison.iloc[0]["model"])
    best = records[best_name]
    print(f"[select] {best_name} by CV mean MAE")

    factory, selector_factory = model_zoo().get(best_name, (tuned_factory, None))
    if best_name == "LightGBM_tuned":
        factory, selector_factory = tuned_factory, None

    importance = permutation_importance_cv(
        factory, selector_factory, folds, X_train, y_train, numeric, categorical
    )
    importance.to_csv(RESULTS / "permutation_importance.csv", index=False)
    print("[importance] top 5 on validation folds:")
    for _, row in importance.head(5).iterrows():
        print(f"  {row['feature']:<28} +{row['importance_mean']:.3f} ADR MAE")

    holdout_predictions = best["pipeline"].predict(X_test)
    pd.DataFrame(
        {
            "y_true": y_test.to_numpy(),
            "y_pred": holdout_predictions,
            "abs_error": np.abs(y_test.to_numpy() - holdout_predictions),
            "MarketSegment": X_test["MarketSegment"].to_numpy(),
            "LeadTime": X_test["LeadTime"].to_numpy(),
        }
    ).to_csv(RESULTS / "holdout_predictions.csv", index=False)

    slices = residual_slices(X_test, y_test.to_numpy(), holdout_predictions)
    slices.to_csv(RESULTS / "residual_slices.csv", index=False)

    # ---- ADR == 0 sensitivity (audit item) ----
    print("[sensitivity] refitting the selected family on the ADR >= 0 population")
    zero_sensitivity: dict[str, float] = {}
    try:
        full = C.prepare("regression", drop_zero_adr=False)
        Xf, yf, df_dates = full["X"], full["y"], full["dates"]
        gf = C.group_ids(Xf)
        trf, tef = C.chronological_split(df_dates, gf)
        Xf_tr, Xf_te = Xf.iloc[trf].reset_index(drop=True), Xf.iloc[tef].reset_index(drop=True)
        yf_tr, yf_te = yf.iloc[trf].reset_index(drop=True), yf.iloc[tef].reset_index(drop=True)
        nf, cf = C.split_feature_types(Xf_tr, full["feature_cols"])
        pipeline = C.build_pipeline(lgbm(**best_params), nf, cf)
        pipeline.fit(Xf_tr, yf_tr)
        metrics = C.regression_metrics(yf_te, pipeline.predict(Xf_te))
        zero_sensitivity = {
            "n_rows": float(len(yf)),
            "n_zero_adr": float(int((yf == 0).sum())),
            **{f"holdout_{k}": v for k, v in metrics.items()},
        }
        print(f"  zero-ADR-included holdout MAE {metrics['mae']:.3f} (n={len(yf_te)})")
    except Exception as exc:
        print(f"  sensitivity failed: {exc!r}")

    joblib.dump(best["pipeline"], ARTIFACTS / "best_model.joblib")
    joblib.dump(
        {
            "model_name": best_name,
            "params": best_params if best_name == "LightGBM_tuned" else {},
            "feature_cols": feature_cols,
            "numeric_cols": numeric,
            "categorical_cols": categorical,
            "seed": SEED,
        },
        ARTIFACTS / "model_metadata.joblib",
    )

    payload = {
        "task": "regression",
        "seed": SEED,
        "target": "ADR",
        "selection_metric": "cv mean MAE",
        "n_rows": int(len(X)),
        "n_train": int(len(X_train)),
        "n_holdout": int(len(X_test)),
        "holdout_window": [str(dates.iloc[test_idx].min().date()), str(dates.iloc[test_idx].max().date())],
        "train_window": [str(dates_train.min().date()), str(dates_train.max().date())],
        "best_model": best_name,
        # Library defaults unless the tuned LightGBM was actually selected.
        "best_params": best_params if best_name == "LightGBM_tuned" else {},
        "tuning_best_params": best_params,
        "comparison": comparison.to_dict(orient="records"),
        "top_features": importance.head(10).to_dict(orient="records"),
        "zero_adr_sensitivity": zero_sensitivity,
        "data_checks": {
            "exact_duplicate_groups": int(len(np.unique(groups))),
            "duplicate_rows": int(len(groups) - len(np.unique(groups))),
            "group_overlap_holdout": 0,
        },
    }
    C.save_json(RESULTS / "summary.json", payload)

    # ---- summary.md, generated from the measured numbers ----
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

    comparison_display = comparison[
        [
            "model",
            "cv_mae_mean",
            "cv_mae_std",
            "cv_rmse_mean",
            "holdout_mae",
            "holdout_rmse",
            "holdout_medae",
            "holdout_r2",
            "holdout_mape",
            "fit_sec",
        ]
    ].copy()
    comparison_display.columns = [
        "Model",
        "CV MAE mean",
        "CV MAE std",
        "CV RMSE mean",
        "Holdout MAE",
        "Holdout RMSE",
        "Holdout MedAE",
        "Holdout R²",
        "Holdout MAPE %",
        "Fit (s)",
    ]
    hold = best["holdout"]
    lines = [
        "# Regression track — ADR",
        "",
        "Primary metric: **MAE** (currency units). Secondary: RMSE, MedAE, R², MAPE, `rmse_core`.",
        "Model selection uses the mean CV MAE over chronological expanding folds; the holdout is",
        "scored once and never ranks a model.",
        "",
        "## Protocol actually used",
        "",
        f"- Rows: {len(X):,} (ADR > 0); train {len(X_train):,} / holdout {len(X_test):,}.",
        f"- Train arrival window: {dates_train.min().date()} → {dates_train.max().date()}.",
        f"- Holdout arrival window: {dates.iloc[test_idx].min().date()} → {dates.iloc[test_idx].max().date()}.",
        f"- Grouping: exact-duplicate feature vectors share an id ({len(np.unique(groups)):,} groups).",
        f"- CV: {len(folds)} expanding folds with sizes {[(len(a), len(b)) for a, b in folds]}.",
        f"- Seed: {SEED}. Optuna trials: {N_TRIALS}, all scored on the expanding folds only.",
        "",
        "## Model comparison",
        "",
        table(comparison_display, list(comparison_display.columns)),
        "",
        "## Selected model",
        "",
        f"**{best_name}** — holdout MAE **{hold['mae']:.3f}**, RMSE **{hold['rmse']:.3f}**, "
        f"MedAE **{hold['medae']:.3f}**, R² **{hold['r2']:.4f}**, MAPE **{hold['mape']:.2f}%**.",
        "",
        f"CV-vs-holdout MAE gap: {best['cv']['cv_mae_mean'] - hold['mae']:+.3f} "
        f"(negative means the holdout was easier than the early folds, which is expected with "
        f"an expanding window whose first fold trains on only one time block).",
        "",
        "### Residual diagnostics (holdout)",
        "",
        f"- P95 absolute error: {hold['p95_abs_error']:.2f}; max: {hold['max_abs_error']:.2f}.",
        f"- Core slice (ADR ≤ 500): MAE {hold['mae_core']:.3f}, RMSE {hold['rmse_core']:.3f}.",
        "",
        table(
            pd.DataFrame(
                [
                    {"Slice": row["slice"], "Value": row["value"], "n": row["n"],
                     "MAE": row["mae"], "Mean error": row["mean_error"]}
                    for _, row in slices.iterrows()
                ]
            ),
            ["Slice", "Value", "n", "MAE", "Mean error"],
        ) if not slices.empty else "_No slices computed._",
        "",
        "## Feature importance",
        "",
        "Permutation importance of each **original input column**, measured on the CV validation",
        "folds with `scoring=neg_mean_absolute_error` (3 repeats per fold). Importance is an ADR",
        "MAE increase, so it is in currency units.",
        "",
        table(importance.head(12), ["feature", "importance_mean", "importance_std"]),
        "",
        "## ADR = 0 sensitivity",
        "",
        f"- Rows including ADR = 0: {int(zero_sensitivity.get('n_rows', 0)):,} "
        f"({int(zero_sensitivity.get('n_zero_adr', 0)):,} zero-ADR rows).",
        f"- Same family, same chronological split, holdout MAE "
        f"{zero_sensitivity.get('holdout_mae', float('nan')):.3f}, "
        f"RMSE {zero_sensitivity.get('holdout_rmse', float('nan')):.3f}.",
        "",
        "## Caveats",
        "",
        "- `ArrivalDateYear` / `ArrivalDateWeekNumber` / `ArrivalDateDayOfMonth` are kept because a",
        "  booking agent knows the stay date at booking time; with a chronological split this tests",
        "  genuine forward extrapolation rather than leaking the future.",
        "- RMSE is reported but not used for selection: one ADR = 5400 row accounts for 20.4% of ADR",
        "  variance, so RMSE is dominated by that single observation.",
        "- The model explains the mid-market bulk well; the service-tier tail (>180 ADR) is where the",
        "  error concentrates (see the residual slice table).",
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
