#!/usr/bin/env python3
"""CV-only feature sanity + ablation audit for the ADR regression pipeline.

1. Print the transformed design (columns, dtypes, NaN counts) before and after
   ``FeatureEngineeringTransformer``, plus min/median/max of the engineered
   temporal and ``LeadTime_log`` columns on the post-embargo training split.
2. Ablate raw features vs. engineered features on LinearSVR and
   RandomForestRegressor strictly on 5-fold booking-date forward-chaining CV
   (with checkout label-availability embargo). Holdout metrics are NEVER
   evaluated, displayed, or used as gates during feature audits.

Run:  .venv/bin/python scripts/regression_feature_audit.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hotel_booking.preprocessing.leakage import (  # noqa: E402
    ENGINEERED_FEATURE_COLUMNS,
    FeatureEngineeringTransformer,
    booking_dates_from_features,
    build_preprocessor,
    checkout_dates_from_features,
)
from hotel_booking.regression.runner import (  # noqa: E402
    cross_validate_pipeline,
    load_and_prepare_data,
    make_pipeline,
    split_data,
    split_feature_types,
    train_groups,
)

# Strictly CV-only governance: max allowed CV MAE regression (engineered vs raw)
# and fold-stability sanity bound. Holdout is sealed and never touched here.
MAX_CV_MAE_REGRESSION_VS_RAW = 1.5
MAX_CV_STD_RATIO = 0.50


def _describe(name: str, frame: pd.DataFrame) -> None:
    print(f"\n-- {name}: {frame.shape} --")
    print("columns:", list(frame.columns))
    print(frame.dtypes.to_string())
    print("NaN counts:")
    print(frame.isna().sum().to_string())


def _stats(name: str, frame: pd.DataFrame) -> None:
    print(f"\n-- {name} stats (min / median / max) --")
    for column in ("ArrivalDateYear", "days_since_start", "doy_sin1", "LeadTime_log"):
        if column in frame.columns:
            s = pd.to_numeric(frame[column], errors="coerce")
            print(f"  {column:20s} {s.min():10.3f} {s.median():10.3f} {s.max():10.3f}")


def evaluate_cv_gate(
    raw_cv: dict[str, float],
    eng_cv: dict[str, float],
    *,
    max_regression: float = MAX_CV_MAE_REGRESSION_VS_RAW,
    max_std_ratio: float = MAX_CV_STD_RATIO,
) -> tuple[bool, str]:
    """Evaluate a feature ablation strictly on CV MAE and fold stability."""
    raw_mae = float(raw_cv["mae_cv_mean"])
    eng_mae = float(eng_cv["mae_cv_mean"])
    eng_std = float(eng_cv["mae_cv_std"])
    if not (math.isfinite(raw_mae) and math.isfinite(eng_mae) and math.isfinite(eng_std)):
        return False, "non-finite CV metric"
    delta = eng_mae - raw_mae
    mae_ok = delta <= max_regression
    std_ok = eng_std <= max_std_ratio * max(eng_mae, 1e-6)
    passed = mae_ok and std_ok
    detail = (
        f"eng CV MAE {eng_mae:.3f} +/- {eng_std:.3f} vs raw {raw_mae:.3f} "
        f"(delta={delta:+.3f}, max_reg={max_regression:.2f}, "
        f"std_ratio={eng_std / max(eng_mae, 1e-6):.3f})"
    )
    return passed, detail


def main() -> int:
    X, y, feature_cols = load_and_prepare_data("data/raw/H2.csv")
    # Holdout is carved off once and left completely sealed (never scored).
    X_train, _X_holdout_sealed, y_train, _y_holdout_sealed = split_data(X, y)
    groups = train_groups(X, X_train)
    print(f"rows: total={len(X)} train_post_embargo={len(X_train)} (holdout sealed)")
    print("DepositType excluded:", "DepositType" not in X.columns)
    print("ArrivalDateMonth values:", sorted(X["ArrivalDateMonth"].dropna().unique())[:14])
    train_book = booking_dates_from_features(X_train)
    train_chk = checkout_dates_from_features(X_train)
    if train_book is not None and train_chk is not None:
        print(
            f"train booking window {train_book.min():%Y-%m-%d}..{train_book.max():%Y-%m-%d} | "
            f"train checkout window {train_chk.min():%Y-%m-%d}..{train_chk.max():%Y-%m-%d}"
        )
    print("ReservedRoomType kept:", "ReservedRoomType" in X.columns,
          "| ArrivalDateYear kept:", "ArrivalDateYear" in X.columns)

    _describe("before feature step (train)", X_train)

    step = FeatureEngineeringTransformer()
    X_train_eng = step.fit_transform(X_train)
    _describe("after feature step (train)", X_train_eng)
    _stats("train (engineered)", X_train_eng)
    missing_engineered = [c for c in ENGINEERED_FEATURE_COLUMNS if c not in X_train_eng.columns]
    print("\nengineered columns missing after transform:", missing_engineered or "none")

    numeric_cols, categorical_cols = split_feature_types(X_train, feature_cols)
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVR

    def raw_pipeline(model):  # preprocessor only, raw columns scored
        pre = build_preprocessor(
            numeric_cols, categorical_cols, numeric_scaler="robust", min_frequency=50
        )
        pre.set_params(sparse_threshold=0)
        return Pipeline([("preprocessor", pre), ("regressor", model)])

    factories = {
        "LinearSVR": lambda: LinearSVR(random_state=42, max_iter=5000),
        "RandomForestRegressor": lambda: RandomForestRegressor(
            n_estimators=80, max_features="sqrt", random_state=42, n_jobs=-1
        ),
    }
    print("\n-- CV-only ablation: raw features vs engineered pipeline (holdout sealed) --")
    failures = 0
    for name, factory in factories.items():
        cv_scores: dict[str, dict[str, float]] = {}
        for label, build in (
            ("raw", lambda m=factory: raw_pipeline(m())),
            ("engineered", lambda m=factory: make_pipeline(m(), numeric_cols, categorical_cols)),
        ):
            pipe = build()
            cv, _ = cross_validate_pipeline(pipe, X_train, y_train, 4, 42, groups=groups)
            cv_scores[label] = cv
            print(
                f"{name:22s} {label:11s} CV MAE {cv['mae_cv_mean']:7.3f} "
                f"+/- {cv['mae_cv_std']:6.3f}"
            )
        ok, detail = evaluate_cv_gate(cv_scores["raw"], cv_scores["engineered"])
        print(f"  -> CV gate: {'PASS' if ok else 'FAIL'} | {detail}")
        failures += 0 if ok else 1
    print("\nRESULT:", "FAIL" if failures else "PASS", f"({failures} CV gate breach(es))")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
