#!/usr/bin/env python3
"""Ablate the v2 feature / detrending / target-transform changes.

Every variant is scored on **forward-chaining, group-disjoint 5-fold CV MAE**
(selection metric) and then once on the chronological holdout (generalisation
check only). The holdout is never used to pick a variant.

Variants
--------
``raw``            original columns only (no feature engineering step)
``features``       the v2 engineered features + causal rate encoder
``features_no_rates`` features without the causal rate columns
``detrended``      features + DetrendedGBDTRegressor (Huber trend + L1 GBDT)
``log1p``          features + log1p target on the L1 HGB
``log1p_linear``   log1p target on Ridge (monotone-transform check)

Usage
-----
    python scripts/regression_v2_ablation.py --rows 12000 --folds 5
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hotel_booking.experiment.config import set_global_seed  # noqa: E402
from hotel_booking.preprocessing.leakage import (  # noqa: E402
    arrival_dates_from_features,
    near_duplicate_groups,
)
from hotel_booking.regression import runner as reg  # noqa: E402


def _subsample_groups(
    X: pd.DataFrame, y: pd.Series, groups: np.ndarray, n_rows: int, seed: int
):
    """Keep whole near-duplicate groups until *n_rows* is reached."""
    if n_rows <= 0 or len(X) <= n_rows:
        return X, y, groups
    counts = pd.Series(groups).value_counts()
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    total = 0
    for group in rng.permutation(counts.index.to_numpy()):
        size = int(counts.loc[group])
        if total + size > n_rows and total > 0:
            break
        chosen.append(int(group))
        total += size
    mask = np.isin(groups, np.asarray(chosen))
    return X.loc[mask].reset_index(drop=True), y.loc[mask].reset_index(drop=True), groups[mask]


def _variants() -> dict[str, dict]:
    """Variant name -> (model, make_pipeline kwargs)."""
    hgb = lambda: HistGradientBoostingRegressor(  # noqa: E731
        loss="absolute_error", categorical_features="from_dtype", random_state=42
    )
    log_hgb = lambda: TransformedTargetRegressor(  # noqa: E731
        regressor=HistGradientBoostingRegressor(
            loss="absolute_error", categorical_features="from_dtype", random_state=42
        ),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    log_ridge = lambda: TransformedTargetRegressor(  # noqa: E731
        regressor=Ridge(alpha=100.0, random_state=42), func=np.log1p, inverse_func=np.expm1
    )
    return {
        "raw": {
            "model": hgb(),
            "model_name": "HistGradientBoostingRegressor",
            "kwargs": {"include_engineered": False},
        },
        "features": {
            "model": hgb(),
            "model_name": "HistGradientBoostingRegressor",
            "kwargs": {},
        },
        "features_no_rates": {
            "model": hgb(),
            "model_name": "HistGradientBoostingRegressor",
            "kwargs": {"include_causal_rates": False},
        },
        "detrended": {
            "model": reg.DetrendedGBDTRegressor(model=hgb()),
            "model_name": "HistGradientBoostingRegressor",
            "kwargs": {},
        },
        "log1p": {
            "model": log_hgb(),
            "model_name": "HistGradientBoostingRegressor",
            "kwargs": {},
        },
        "log1p_linear": {
            "model": log_ridge(),
            "model_name": "Ridge",
            "kwargs": {},
        },
    }


def _monthly_bias(pipeline, X_test, y_test) -> pd.DataFrame:
    dates = arrival_dates_from_features(X_test)
    predictions = np.asarray(pipeline.predict(X_test), dtype="float64")
    frame = pd.DataFrame(
        {
            "date": dates,
            "signed_error": np.asarray(y_test, dtype="float64") - predictions,
            "abs_error": np.abs(np.asarray(y_test, dtype="float64") - predictions),
        }
    )
    frame["year"] = frame["date"].dt.year
    frame["month"] = frame["date"].dt.month
    summer = frame[(frame["year"] == 2017) & frame["month"].isin([6, 7, 8, 9])]
    return pd.DataFrame(
        [
            {
                "slice": "Summer2017",
                "n": int(len(summer)),
                "mae": float(summer["abs_error"].mean()),
                "bias": float(summer["signed_error"].mean()),
            }
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default="data/raw/H2.csv")
    parser.add_argument("--output-dir", default="docs/reports")
    parser.add_argument("--rows", type=int, default=12000, help="Training rows (0 = all).")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    set_global_seed(args.seed)
    X, y, feature_cols = reg.load_and_prepare_data(args.data_path)
    X_train, X_test, y_train, y_test = reg.split_data(X, y, seed=args.seed)
    groups_all = near_duplicate_groups(X_train)
    X_train, y_train, groups = _subsample_groups(
        X_train, y_train, groups_all, args.rows, args.seed
    )
    numeric_cols, categorical_cols = reg.split_feature_types(X_train, feature_cols)
    print(
        f"[ablation] train={len(X_train)} holdout={len(X_test)} folds={args.folds} "
        f"features={len(feature_cols)}"
    )

    rows: list[dict] = []
    monthly: list[pd.DataFrame] = []
    for name, spec in _variants().items():
        started = time.time()
        pipeline = reg.make_pipeline(
            spec["model"],
            numeric_cols,
            categorical_cols,
            model_name=spec["model_name"],
            **spec["kwargs"],
        )
        cv_summary, _ = reg.cross_validate_pipeline(
            pipeline, X_train, y_train, args.folds, args.seed, groups=groups
        )
        reg.fit_chronologically(pipeline, X_train, y_train)
        holdout = reg.regression_metrics(y_test, pipeline.predict(X_test))
        runtime = time.time() - started
        bias = _monthly_bias(pipeline, X_test, y_test)
        bias.insert(0, "variant", name)
        monthly.append(bias)
        rows.append(
            {
                "variant": name,
                "mae_cv_mean": cv_summary["mae_cv_mean"],
                "mae_cv_std": cv_summary["mae_cv_std"],
                "rmse_cv_mean": cv_summary["rmse_cv_mean"],
                "r2_cv_mean": cv_summary["r2_cv_mean"],
                "holdout_mae": holdout["mae"],
                "holdout_rmse": holdout["rmse"],
                "holdout_r2": holdout["r2"],
                "summer2017_bias": float(bias["bias"].iloc[0]),
                "summer2017_mae": float(bias["mae"].iloc[0]),
                "runtime_sec": runtime,
            }
        )
        print(
            f"  {name:<18} CV MAE {cv_summary['mae_cv_mean']:.3f} ± "
            f"{cv_summary['mae_cv_std']:.3f} | holdout MAE {holdout['mae']:.3f} | "
            f"Summer2017 bias {bias['bias'].iloc[0]:+.3f} | {runtime:.1f}s"
        )

    table = pd.DataFrame(rows).sort_values("mae_cv_mean")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "regression_v2_ablation.csv"
    table.to_csv(csv_path, index=False)

    lines = [
        "# Regression v2 ablation",
        "",
        f"Data `{args.data_path}`, training rows {len(X_train)} (whole duplicate groups), "
        f"holdout {len(X_test)} rows, {args.folds}-fold forward-chaining CV, seed {args.seed}.",
        "Selection is CV MAE; the holdout and Summer-2017 bias are reported, never used to pick.",
        "",
        "| Variant | CV MAE | CV std | Holdout MAE | Holdout RMSE | R2 "
        "| Summer2017 bias | Runtime (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in table.iterrows():
        lines.append(
            f"| {row['variant']} | {row['mae_cv_mean']:.3f} | {row['mae_cv_std']:.3f} | "
            f"{row['holdout_mae']:.3f} | {row['holdout_rmse']:.3f} | "
            f"{row['holdout_r2']:.4f} | {row['summer2017_bias']:+.3f} | "
            f"{row['runtime_sec']:.1f} |"
        )
    md_path = output / "regression_v2_ablation.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.concat(monthly, ignore_index=True).to_csv(
        output / "regression_v2_ablation_summer2017.csv", index=False
    )
    print(f"[ablation] wrote {csv_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
