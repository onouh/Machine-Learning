#!/usr/bin/env python3
"""Strictly training-only OOF error analysis for ADR regression.

Never inspects or evaluates on the chronological holdout split. Runs 5-fold
forward-chaining, near-duplicate group-disjoint CV on ``X_train, y_train``
to diagnose per-fold drift, signed bias, and worst residual slices.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hotel_booking.preprocessing.leakage import (  # noqa: E402
    ForwardChainingSplit,
    arrival_dates_from_features,
    assert_disjoint_splits,
)
from hotel_booking.regression.runner import (  # noqa: E402
    SEED,
    available_model_factories,
    load_and_prepare_data,
    make_pipeline,
    regression_metrics,
    split_data,
    split_feature_types,
    train_groups,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Training OOF error analysis (never holdout).")
    parser.add_argument(
        "--data-path",
        default=str(PROJECT_ROOT / "data" / "raw" / "H2.csv"),
        help="Path to H2.csv",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["XGBRegressor", "CatBoostRegressor", "HuberRegressor", "LGBMRegressor"],
        help="Models from registry to inspect.",
    )
    return parser.parse_args()


def print_slice_table(df_oof: pd.DataFrame, col: str, title: str, min_n: int = 20) -> None:
    grouped = (
        df_oof.groupby(col, dropna=False)
        .agg(
            n=("abs_err", "size"),
            mean_adr=("y_true", "mean"),
            mae=("abs_err", "mean"),
            bias=("signed_err", "mean"),
        )
        .reset_index()
    )
    grouped = grouped[grouped["n"] >= min_n].sort_values("mae", ascending=False)
    print(f"\n--- {title} (n >= {min_n}) ---")
    print(grouped.head(12).to_string(index=False))


def main() -> int:
    args = parse_args()
    X, y, feature_cols = load_and_prepare_data(args.data_path, drop_zero_adr=True)
    X_train, _X_holdout, y_train, _y_holdout = split_data(X, y, seed=SEED)
    del _X_holdout, _y_holdout  # Strictly isolated: never touch holdout here.

    groups = train_groups(X, X_train)
    dates = arrival_dates_from_features(X_train)
    assert dates is not None
    splitter = ForwardChainingSplit(dates, n_splits=5)
    num_cols, cat_cols = split_feature_types(X_train, feature_cols)
    factories = available_model_factories()

    oof_by_model: dict[str, np.ndarray] = {}

    for name in args.models:
        if name not in factories:
            print(f"[skip] {name} not installed")
            continue
        pipe = make_pipeline(factories[name](), num_cols, cat_cols, model_name=name)
        oof = np.full(len(X_train), np.nan, dtype="float64")
        print(f"\n=== {name} Per-Fold Forward-Chaining OOF ===")
        fold_maes: list[float] = []
        for fold_idx, (tr, va) in enumerate(splitter.split(X_train, y_train, groups), start=1):
            assert_disjoint_splits(groups[tr], groups[va], label_a="tr", label_b="va")
            fp = clone(pipe)
            fp.fit(X_train.iloc[tr], y_train.iloc[tr])
            pred = np.asarray(fp.predict(X_train.iloc[va]), dtype="float64")
            oof[va] = pred
            yt = y_train.iloc[va].to_numpy(dtype="float64")
            m = regression_metrics(yt, pred)
            bias = float(np.mean(yt - pred))
            fold_maes.append(m["mae"])
            print(
                f"  Fold {fold_idx}: n_tr={len(tr):5d} n_va={len(va):5d} "
                f"window={dates.iloc[va].min():%Y-%m-%d}..{dates.iloc[va].max():%Y-%m-%d} | "
                f"MAE={m['mae']:.3f} RMSE={m['rmse']:.3f} R2={m['r2']:.4f} "
                f"bias(true-pred)={bias:+.3f}"
            )
        print(f"  Summary CV MAE: {np.mean(fold_maes):.3f} +/- {np.std(fold_maes):.3f}")
        oof_by_model[name] = oof

    # Detailed residual slices for strongest GBDT and linear model
    for focus_name in ("XGBRegressor", "CatBoostRegressor", "HuberRegressor"):
        if focus_name not in oof_by_model:
            continue
        oof = oof_by_model[focus_name]
        valid = np.isfinite(oof)
        df_oof = X_train.loc[valid].copy()
        df_oof["y_true"] = y_train.loc[valid].to_numpy(dtype="float64")
        df_oof["y_pred"] = oof[valid]
        df_oof["signed_err"] = df_oof["y_true"] - df_oof["y_pred"]
        df_oof["abs_err"] = np.abs(df_oof["signed_err"])
        df_oof["adr_band"] = pd.cut(
            df_oof["y_true"],
            bins=[-np.inf, 75, 125, 200, 500, np.inf],
            labels=["<=75", "75-125", "125-200", "200-500", ">500"],
        ).astype(str)
        df_oof["agent_missing"] = df_oof["Agent"].isna().astype(str)

        print(f"\n================ OOF SLICES: {focus_name} (n={len(df_oof)}) ================")
        for col in (
            "adr_band",
            "ReservedRoomType",
            "MarketSegment",
            "Meal",
            "DistributionChannel",
            "ArrivalDateMonth",
            "agent_missing",
        ):
            if col in df_oof.columns:
                print_slice_table(df_oof, col, f"{focus_name} by {col}", min_n=10)

    if "XGBRegressor" in oof_by_model and "HuberRegressor" in oof_by_model:
        xgb_oof = oof_by_model["XGBRegressor"]
        hub_oof = oof_by_model["HuberRegressor"]
        both = np.isfinite(xgb_oof) & np.isfinite(hub_oof)
        yt = y_train.to_numpy(dtype="float64")[both]
        dx = np.abs(yt - xgb_oof[both])
        dh = np.abs(yt - hub_oof[both])
        print("\n=== XGB vs Huber OOF Complementarity ===")
        print(
            f"XGB wins on {(dx < dh).mean():.1%} of OOF rows; "
            f"Huber wins on {(dh < dx).mean():.1%}"
        )
        blend_50 = 0.5 * (xgb_oof[both] + hub_oof[both])
        print(f"Simple 50/50 OOF blend MAE: {np.mean(np.abs(yt - blend_50)):.3f}")
        for w in (0.3, 0.5, 0.7, 0.8):
            blend = w * xgb_oof[both] + (1.0 - w) * hub_oof[both]
            mae_b = float(np.mean(np.abs(yt - blend)))
            print(f"  weight XGB={w:.1f}/Huber={1-w:.1f} -> pooled OOF MAE={mae_b:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
