#!/usr/bin/env python3
"""Strictly CV-only Phase A1 ablation ladder on the 12-month burn-in split.

Holdout rows are separated once via ``split_data`` solely to establish the
booking-date cutoff and construct the non-target pre-cutoff PMS ledger, then
immediately deleted. Holdout targets and holdout predictions are NEVER
evaluated or logged.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hotel_booking.preprocessing.leakage import (  # noqa: E402
    ForwardChainingSplit,
    assert_disjoint_splits,
    booking_dates_from_features,
    checkout_dates_from_features,
)
from hotel_booking.regression.runner import (  # noqa: E402
    SEED,
    LogTrendDetrendedRegressor,
    build_pre_cutoff_pms_ledger,
    cuda_available,
    load_and_prepare_data,
    make_pipeline,
    regression_metrics,
    split_data,
    split_feature_types,
    train_groups,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase A1 CV-only ablation ladder (holdout sealed)."
    )
    parser.add_argument("--data-path", default=str(PROJECT_ROOT / "data" / "raw" / "H2.csv"))
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "colab_runs" / "booking_split_v2_ablation"),
    )
    parser.add_argument("--n-splits", type=int, default=4)
    parser.add_argument("--min-train-checkout-days", type=int, default=365)
    return parser.parse_args()


def _make_ref_xgb(objective: str = "reg:absoluteerror", **extra: Any) -> Any:
    import xgboost as xgb

    params: dict[str, Any] = {
        "n_estimators": 400,
        "learning_rate": 0.05,
        "max_depth": 6,
        "min_child_weight": 20,
        "subsample": 0.85,
        "colsample_bytree": 0.75,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "tree_method": "hist",
        "enable_categorical": True,
        "objective": objective,
        "n_jobs": -1,
        "random_state": SEED,
    }
    if cuda_available():
        params["device"] = "cuda"
    params.update(extra)
    return xgb.XGBRegressor(**params)


def _make_ref_lgbm(objective: str = "regression_l1", **extra: Any) -> Any:
    import lightgbm as lgb

    params: dict[str, Any] = {
        "n_estimators": 400,
        "learning_rate": 0.05,
        "num_leaves": 45,
        "min_child_samples": 40,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "objective": objective,
        "n_jobs": -1,
        "verbose": -1,
        "random_state": SEED,
    }
    params.update(extra)
    return lgb.LGBMRegressor(**params)


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y, feature_cols = load_and_prepare_data(args.data_path, drop_zero_adr=True)
    X_train, X_holdout_sealed, y_train, _y_holdout_sealed = split_data(X, y, seed=SEED)
    pre_cutoff_ledger = build_pre_cutoff_pms_ledger(X, X_holdout_sealed)
    del X_holdout_sealed, _y_holdout_sealed  # Strictly sealed: never touched below.

    groups = train_groups(X, X_train)
    tr_book = booking_dates_from_features(X_train)
    tr_chk = checkout_dates_from_features(X_train)
    assert tr_book is not None and tr_chk is not None
    splitter = ForwardChainingSplit(
        tr_book,
        n_splits=args.n_splits,
        checkout_dates=tr_chk,
        min_train_checkout_days=args.min_train_checkout_days,
    )
    folds = list(splitter.split(X_train, y_train, groups))
    for tr_idx, va_idx in folds:
        assert_disjoint_splits(groups[tr_idx], groups[va_idx], label_a="tr", label_b="va")

    num_cols, cat_cols = split_feature_types(X_train, feature_cols)

    rungs: list[dict[str, Any]] = [
        {
            "rung": "0a_v1_l2_baseline",
            "description": "v1 22-feat L2 baseline on 4-fold burn-in split",
            "model_name": "XGBRegressor",
            "builder": lambda: _make_ref_xgb("reg:squarederror"),
            "use_otb": False,
            "use_season_priors": False,
            "recency_half_life_days": None,
        },
        {
            "rung": "0a_v1_l2_baseline",
            "description": "v1 22-feat L2 baseline on 4-fold burn-in split",
            "model_name": "LGBMRegressor",
            "builder": lambda: _make_ref_lgbm("regression"),
            "use_otb": False,
            "use_season_priors": False,
            "recency_half_life_days": None,
        },
        {
            "rung": "0b_v1_l1_baseline",
            "description": "v1 22-feat L1 baseline on 4-fold burn-in split",
            "model_name": "XGBRegressor",
            "builder": lambda: _make_ref_xgb("reg:absoluteerror"),
            "use_otb": False,
            "use_season_priors": False,
            "recency_half_life_days": None,
        },
        {
            "rung": "0b_v1_l1_baseline",
            "description": "v1 22-feat L1 baseline on 4-fold burn-in split",
            "model_name": "LGBMRegressor",
            "builder": lambda: _make_ref_lgbm("regression_l1"),
            "use_otb": False,
            "use_season_priors": False,
            "recency_half_life_days": None,
        },
        {
            "rung": "1_plus_otb",
            "description": "+ CausalBookingPaceTransformer (strictly < b gross OTB)",
            "model_name": "XGBRegressor",
            "builder": lambda: _make_ref_xgb("reg:absoluteerror"),
            "use_otb": True,
            "use_season_priors": False,
            "recency_half_life_days": None,
        },
        {
            "rung": "1_plus_otb",
            "description": "+ CausalBookingPaceTransformer (strictly < b gross OTB)",
            "model_name": "LGBMRegressor",
            "builder": lambda: _make_ref_lgbm("regression_l1"),
            "use_otb": True,
            "use_season_priors": False,
            "recency_half_life_days": None,
        },
        {
            "rung": "2_plus_season_priors",
            "description": "+ SettledSeasonPriorTransformer (post-embargo priors)",
            "model_name": "XGBRegressor",
            "builder": lambda: _make_ref_xgb("reg:absoluteerror"),
            "use_otb": True,
            "use_season_priors": True,
            "recency_half_life_days": None,
        },
        {
            "rung": "2_plus_season_priors",
            "description": "+ SettledSeasonPriorTransformer (post-embargo priors)",
            "model_name": "LGBMRegressor",
            "builder": lambda: _make_ref_lgbm("regression_l1"),
            "use_otb": True,
            "use_season_priors": True,
            "recency_half_life_days": None,
        },
        {
            "rung": "3a_plus_log_trend",
            "description": "+ LogTrendDetrendedRegressor (YoY log trend + L1 GBDT)",
            "model_name": "LogTrendXGBRegressor",
            "builder": lambda: LogTrendDetrendedRegressor(
                stage2_estimator=_make_ref_xgb("reg:absoluteerror"),
                stage2_name="XGBRegressor",
            ),
            "use_otb": True,
            "use_season_priors": True,
            "recency_half_life_days": None,
        },
        {
            "rung": "3a_plus_log_trend",
            "description": "+ LogTrendDetrendedRegressor (YoY log trend + L1 GBDT)",
            "model_name": "LogTrendLGBMRegressor",
            "builder": lambda: LogTrendDetrendedRegressor(
                stage2_estimator=_make_ref_lgbm("regression_l1"),
                stage2_name="LGBMRegressor",
            ),
            "use_otb": True,
            "use_season_priors": True,
            "recency_half_life_days": None,
        },
        {
            "rung": "3b_recency_270d",
            "description": "+ Exponential recency half_life=270d",
            "model_name": "XGBRegressor",
            "builder": lambda: _make_ref_xgb("reg:absoluteerror"),
            "use_otb": True,
            "use_season_priors": True,
            "recency_half_life_days": 270.0,
        },
        {
            "rung": "3b_recency_365d",
            "description": "+ Exponential recency half_life=365d",
            "model_name": "XGBRegressor",
            "builder": lambda: _make_ref_xgb("reg:absoluteerror"),
            "use_otb": True,
            "use_season_priors": True,
            "recency_half_life_days": 365.0,
        },
        {
            "rung": "3b_recency_540d",
            "description": "+ Exponential recency half_life=540d",
            "model_name": "XGBRegressor",
            "builder": lambda: _make_ref_xgb("reg:absoluteerror"),
            "use_otb": True,
            "use_season_priors": True,
            "recency_half_life_days": 540.0,
        },
        {
            "rung": "3b_recency_365d",
            "description": "+ Exponential recency half_life=365d",
            "model_name": "LGBMRegressor",
            "builder": lambda: _make_ref_lgbm("regression_l1"),
            "use_otb": True,
            "use_season_priors": True,
            "recency_half_life_days": 365.0,
        },
        {
            "rung": "3c_log_trend_recency_365d",
            "description": "+ LogTrend + recency half_life=365d",
            "model_name": "LogTrendXGBRegressor",
            "builder": lambda: LogTrendDetrendedRegressor(
                stage2_estimator=_make_ref_xgb("reg:absoluteerror"),
                stage2_name="XGBRegressor",
                recency_half_life_days=365.0,
            ),
            "use_otb": True,
            "use_season_priors": True,
            "recency_half_life_days": 365.0,
        },
        {
            "rung": "4_pseudohuber_or_huber",
            "description": "+ PseudoHuber / Huber objective vs L1",
            "model_name": "XGBRegressor",
            "builder": lambda: _make_ref_xgb("reg:pseudohubererror", huber_slope=25.0),
            "use_otb": True,
            "use_season_priors": True,
            "recency_half_life_days": None,
        },
        {
            "rung": "4_pseudohuber_or_huber",
            "description": "+ PseudoHuber / Huber objective vs L1",
            "model_name": "LGBMRegressor",
            "builder": lambda: _make_ref_lgbm("huber", alpha=10.0),
            "use_otb": True,
            "use_season_priors": True,
            "recency_half_life_days": None,
        },
    ]

    from sklearn.base import clone

    rows: list[dict[str, Any]] = []
    print(f"[ablation-v2] X_train={len(X_train)} | folds={len(folds)} | holdout=SEALED")
    for spec in rungs:
        t0 = time.time()
        pipe = make_pipeline(
            spec["builder"](),
            num_cols,
            cat_cols,
            model_name=spec["model_name"],
            use_otb=spec["use_otb"],
            use_season_priors=spec["use_season_priors"],
            booking_ledger=pre_cutoff_ledger if spec["use_otb"] else None,
            recency_half_life_days=spec["recency_half_life_days"],
        )
        fold_maes: list[float] = []
        fold_rmses: list[float] = []
        fold_r2s: list[float] = []
        for tr_idx, va_idx in folds:
            fp = clone(pipe)
            fp.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            pred = np.asarray(fp.predict(X_train.iloc[va_idx]), dtype="float64")
            m = regression_metrics(y_train.iloc[va_idx], pred)
            fold_maes.append(m["mae"])
            fold_rmses.append(m["rmse"])
            fold_r2s.append(m["r2"])
        elapsed = time.time() - t0
        mean_mae = float(np.mean(fold_maes))
        std_mae = float(np.std(fold_maes))
        row = {
            "rung": spec["rung"],
            "description": spec["description"],
            "model_name": spec["model_name"],
            "use_otb": spec["use_otb"],
            "use_season_priors": spec["use_season_priors"],
            "recency_half_life_days": spec["recency_half_life_days"],
            "mae_cv_mean": mean_mae,
            "mae_cv_std": std_mae,
            "rmse_cv_mean": float(np.mean(fold_rmses)),
            "r2_cv_mean": float(np.mean(fold_r2s)),
            "fold_maes": [round(float(v), 4) for v in fold_maes],
            "time_sec": round(elapsed, 2),
        }
        rows.append(row)
        folds_s = " ".join(f"{v:5.2f}" for v in fold_maes)
        print(
            f"  {spec['rung']:26s} | {spec['model_name']:20s} | "
            f"CV MAE {mean_mae:6.4f} +/- {std_mae:6.4f} | [{folds_s}] | {elapsed:5.1f}s"
        )

    df = pd.DataFrame(rows)
    csv_path = out_dir / "ablation_v2_results.csv"
    json_path = out_dir / "ablation_v2_results.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps({"folds": splitter.last_fold_diagnostics_, "results": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[ablation-v2] saved -> {csv_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
