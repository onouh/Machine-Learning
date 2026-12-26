#!/usr/bin/env python3
"""Strictly training-CV-only ablation runner for ADR regression.

Evaluates models on ``X_train, y_train`` using the exact 5-fold
forward-chaining, near-duplicate group-disjoint CV protocol. Holdout rows
(``X_test, y_test``) are discarded immediately after ``split_data`` and are
never touched.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.base import clone

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hotel_booking.preprocessing.leakage import (  # noqa: E402
    TARGET_ENCODED_COLUMNS,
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
    parser = argparse.ArgumentParser(description="CV-only ablation benchmark (never holdout).")
    parser.add_argument(
        "--data-path",
        default=str(PROJECT_ROOT / "data" / "raw" / "H2.csv"),
        help="Path to H2.csv",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["XGBRegressor", "LGBMRegressor", "HuberRegressor", "LinearSVR"],
        help="Model names from available_model_factories() to evaluate.",
    )
    parser.add_argument(
        "--no-interactions",
        action="store_true",
        help="Disable categorical interaction columns in make_pipeline.",
    )
    parser.add_argument(
        "--target-encoding",
        action="store_true",
        help="Enable FoldSafeTargetEncoder inside make_pipeline.",
    )
    parser.add_argument(
        "--te-cols",
        nargs="+",
        default=list(TARGET_ENCODED_COLUMNS),
        help="Columns to target-encode when --target-encoding is set.",
    )
    parser.add_argument(
        "--tag",
        default="default",
        help="Label printed in the ablation header.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    X, y, feature_cols = load_and_prepare_data(args.data_path, drop_zero_adr=True)
    X_train, _X_holdout, y_train, _y_holdout = split_data(X, y, seed=SEED)
    del _X_holdout, _y_holdout

    groups = train_groups(X, X_train)
    dates = arrival_dates_from_features(X_train)
    assert dates is not None
    splitter = ForwardChainingSplit(dates, n_splits=5)
    num_cols, cat_cols = split_feature_types(X_train, feature_cols)
    factories = available_model_factories()

    print(
        f"[{args.tag}] CV Ablation on X_train={len(X_train)} rows, features={len(feature_cols)}, "
        f"interactions={not args.no_interactions}, target_encoding={args.target_encoding}"
        + (f" ({args.te_cols})" if args.target_encoding else "")
    )
    print(
        f"{'Model':30s} | {'CV MAE':16s} | {'CV RMSE':10s} | {'CV R2':8s} | "
        f"{'Folds':32s} | {'Time':6s}"
    )
    print("-" * 118)
    for name in args.models:
        if name not in factories:
            print(f"{name:30s} | SKIPPED (not installed)")
            continue
        t0 = time.time()
        pipe = make_pipeline(
            factories[name](),
            num_cols,
            cat_cols,
            model_name=name,
            include_interactions=not args.no_interactions,
            use_target_encoding=args.target_encoding,
            target_encoded_cols=tuple(args.te_cols),
        )
        fold_maes: list[float] = []
        fold_rmses: list[float] = []
        fold_r2s: list[float] = []
        for tr, va in splitter.split(X_train, y_train, groups):
            assert_disjoint_splits(groups[tr], groups[va], label_a="tr", label_b="va")
            fp = clone(pipe)
            fp.fit(X_train.iloc[tr], y_train.iloc[tr])
            pred = np.asarray(fp.predict(X_train.iloc[va]), dtype="float64")
            m = regression_metrics(y_train.iloc[va], pred)
            fold_maes.append(m["mae"])
            fold_rmses.append(m["rmse"])
            fold_r2s.append(m["r2"])
        elapsed = time.time() - t0
        folds_str = " ".join(f"{v:5.2f}" for v in fold_maes)
        print(
            f"{name:30s} | {np.mean(fold_maes):6.3f} +/- {np.std(fold_maes):5.3f} | "
            f"{np.mean(fold_rmses):10.3f} | {np.mean(fold_r2s):8.4f} | "
            f"{folds_str:32s} | {elapsed:5.1f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
