#!/usr/bin/env python3
"""Iteration 5 CV-only polish ablation (never touches holdout).

Evaluates 3 new full-fold candidates alongside Iteration 4's winners on the
exact 5-fold forward-chaining group-disjoint split of ``X_train``, then tests
balanced zero-overhead ensembles (EqualVote, MedianVote, TrimmedMeanVote) across
Log-space GBDTs and EUR-space Detrended hybrids.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import HuberRegressor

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
    DetrendedGBDTRegressor,
    LogTargetRegressor,
    available_model_factories,
    cuda_available,
    load_and_prepare_data,
    make_pipeline,
    regression_metrics,
    split_data,
    split_feature_types,
    train_groups,
)


def _header(title: str) -> None:
    print(f"\n=== {title} ===")
    print(
        f"{'Config':38s} | {'CV MAE':16s} | {'F1    F2    F3    F4    F5':30s} | "
        f"{'InMAE (Ratio)':15s} | {'RMSE':9s} | {'Time'}"
    )
    print("-" * 130)


def _xgb_kw(**overrides: Any) -> dict[str, Any]:
    kw: dict[str, Any] = {
        "tree_method": "hist",
        "enable_categorical": True,
        "n_jobs": -1,
        "random_state": SEED,
    }
    if cuda_available():
        kw["device"] = "cuda"
    kw.update(overrides)
    return kw


def _eval_pipeline(
    label: str,
    pipe: Any,
    X_train: Any,
    y_train: Any,
    splitter: ForwardChainingSplit,
    groups: np.ndarray,
    *,
    max_fold1_sec: float | None = None,
) -> dict[str, Any] | None:
    t0 = time.time()
    fold_maes: list[float] = []
    fold_rmses: list[float] = []
    train_maes: list[float] = []
    va_preds: list[np.ndarray] = []

    for fold_idx, (tr, va) in enumerate(splitter.split(X_train, y_train, groups)):
        assert_disjoint_splits(groups[tr], groups[va], label_a="tr", label_b="va")
        f_t0 = time.time()
        try:
            fp = clone(pipe)
            fp.fit(X_train.iloc[tr], y_train.iloc[tr])
        except Exception as exc:
            print(f"{label:38s} | SKIPPED (error on fold {fold_idx + 1}: {exc})")
            return None
        f_elapsed = time.time() - f_t0
        if fold_idx == 0 and max_fold1_sec is not None and f_elapsed > max_fold1_sec:
            print(
                f"{label:38s} | SKIPPED (Fold 1 took {f_elapsed:.1f}s > {max_fold1_sec:.1f}s)"
            )
            return None

        tr_pred = np.asarray(fp.predict(X_train.iloc[tr]), dtype="float64")
        va_pred = np.asarray(fp.predict(X_train.iloc[va]), dtype="float64")
        train_maes.append(regression_metrics(y_train.iloc[tr], tr_pred)["mae"])
        m = regression_metrics(y_train.iloc[va], va_pred)
        fold_maes.append(m["mae"])
        fold_rmses.append(m["rmse"])
        va_preds.append(va_pred)

    elapsed = time.time() - t0
    cv_mean = float(np.mean(fold_maes))
    cv_std = float(np.std(fold_maes))
    in_mean = float(np.mean(train_maes))
    overfit = cv_mean / max(in_mean, 1e-6)
    folds_str = " ".join(f"{v:5.2f}" for v in fold_maes)
    print(
        f"{label:38s} | {cv_mean:6.3f} +/- {cv_std:5.3f} | {folds_str:30s} | "
        f"in={in_mean:5.2f} ({overfit:4.2f}x) | rmse={np.mean(fold_rmses):5.2f} | "
        f"{elapsed:5.1f}s"
    )
    return {
        "label": label,
        "pipe": pipe,
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "folds": fold_maes,
        "rmse": float(np.mean(fold_rmses)),
        "elapsed": elapsed,
        "va_preds": va_preds,
    }


def _score_zero_overhead_pool(
    pool_name: str,
    members: list[dict[str, Any]],
    y_train: Any,
    splitter: ForwardChainingSplit,
    groups: np.ndarray,
    X_train: Any,
) -> list[dict[str, Any]]:
    t0 = time.time()
    print(f"\n[{pool_name}] members (K={len(members)}): {[m['label'] for m in members]}")
    rules: dict[str, list[float]] = {
        f"{pool_name}_EqualVote": [],
        f"{pool_name}_MedianVote": [],
        f"{pool_name}_TrimmedMeanVote": [],
    }
    rmses: dict[str, list[float]] = {k: [] for k in rules}

    for fold_idx, (_tr, va) in enumerate(splitter.split(X_train, y_train, groups)):
        y_va = y_train.iloc[va]
        mat = np.column_stack([m["va_preds"][fold_idx] for m in members])
        sorted_mat = np.sort(mat, axis=1)

        p_eq = mat.mean(axis=1)
        p_med = np.median(sorted_mat, axis=1)
        p_trim = (
            np.mean(sorted_mat[:, 1:-1], axis=1)
            if sorted_mat.shape[1] > 2
            else p_med
        )
        for key, pred in [
            (f"{pool_name}_EqualVote", p_eq),
            (f"{pool_name}_MedianVote", p_med),
            (f"{pool_name}_TrimmedMeanVote", p_trim),
        ]:
            m = regression_metrics(y_va, pred)
            rules[key].append(m["mae"])
            rmses[key].append(m["rmse"])

    elapsed = time.time() - t0
    summaries: list[dict[str, Any]] = []
    for key, fold_maes in rules.items():
        cv_mean = float(np.mean(fold_maes))
        cv_std = float(np.std(fold_maes))
        folds_str = " ".join(f"{v:5.2f}" for v in fold_maes)
        print(
            f"{key:38s} | {cv_mean:6.3f} +/- {cv_std:5.3f} | {folds_str:30s} | "
            f"{'n/a':15s} | rmse={np.mean(rmses[key]):5.2f} | {elapsed:5.2f}s"
        )
        summaries.append(
            {
                "label": key,
                "cv_mean": cv_mean,
                "cv_std": cv_std,
                "folds": fold_maes,
                "rmse": float(np.mean(rmses[key])),
                "members": [m["label"] for m in members],
            }
        )
    return summaries


def run_phase_a(
    X_train: Any,
    y_train: Any,
    num_cols: list[str],
    cat_cols: list[str],
    splitter: ForwardChainingSplit,
    groups: np.ndarray,
) -> None:
    factories = available_model_factories()
    recorded: dict[str, dict[str, Any]] = {}

    def _rec(res: dict[str, Any] | None) -> None:
        if res is not None:
            recorded[res["label"]] = res

    _header("ITERATION 5 BASE CANDIDATES (Full-Fold CV, Log-Duan + Detrended)")

    xgb_log_kw = _xgb_kw(
        n_estimators=600,
        learning_rate=0.04,
        max_depth=6,
        min_child_weight=20,
        colsample_bytree=0.80,
        subsample=0.85,
        reg_alpha=1.0,
        reg_lambda=5.0,
        objective="reg:squarederror",
    )
    if "XGBRegressor" in factories:
        _rec(
            _eval_pipeline(
                "LogXGB_L2_d6_mc20_n600",
                make_pipeline(
                    LogTargetRegressor(
                        factories["XGBRegressor"](**xgb_log_kw),
                        y_clip_quantile=0.995,
                        calib_mode="duan",
                    ),
                    num_cols,
                    cat_cols,
                    model_name="XGBRegressor",
                    include_interactions=True,
                    use_target_encoding=False,
                ),
                X_train,
                y_train,
                splitter,
                groups,
            )
        )
        _rec(
            _eval_pipeline(
                "LogXGB_L2_d6_mc20_n600_te100",
                make_pipeline(
                    LogTargetRegressor(
                        factories["XGBRegressor"](**xgb_log_kw),
                        y_clip_quantile=0.995,
                        calib_mode="duan",
                    ),
                    num_cols,
                    cat_cols,
                    model_name="XGBRegressor",
                    include_interactions=True,
                    use_target_encoding=True,
                    te_smoothing=100.0,
                ),
                X_train,
                y_train,
                splitter,
                groups,
            )
        )

    if "LGBMRegressor" in factories:
        _rec(
            _eval_pipeline(
                "LogLGBM_L2_l63_mc50_n500",
                make_pipeline(
                    LogTargetRegressor(
                        factories["LGBMRegressor"](
                            objective="regression",
                            n_estimators=500,
                            learning_rate=0.04,
                            num_leaves=63,
                            min_child_samples=50,
                            colsample_bytree=0.75,
                            subsample=0.85,
                            subsample_freq=1,
                            reg_alpha=1.0,
                            reg_lambda=5.0,
                            random_state=SEED,
                            n_jobs=-1,
                            verbose=-1,
                        ),
                        y_clip_quantile=0.995,
                        calib_mode="duan",
                    ),
                    num_cols,
                    cat_cols,
                    model_name="LGBMRegressor",
                    include_interactions=True,
                    use_target_encoding=False,
                ),
                X_train,
                y_train,
                splitter,
                groups,
            )
        )

    if "CatBoostRegressor" in factories and cuda_available():
        _rec(
            _eval_pipeline(
                "LogCatBoost_GPU_L2_d6_i800",
                make_pipeline(
                    LogTargetRegressor(
                        factories["CatBoostRegressor"](
                            task_type="GPU",
                            loss_function="RMSE",
                            depth=6,
                            iterations=800,
                            learning_rate=0.05,
                            random_seed=SEED,
                            verbose=0,
                        ),
                        y_clip_quantile=0.995,
                        calib_mode="duan",
                    ),
                    num_cols,
                    cat_cols,
                    model_name="CatBoostRegressor",
                    include_interactions=True,
                    use_target_encoding=False,
                ),
                X_train,
                y_train,
                splitter,
                groups,
                max_fold1_sec=60.0,
            )
        )
    else:
        print("LogCatBoost_GPU_L2_d6_i800             | SKIPPED (catboost or CUDA unavailable)")

    if "LGBMRegressor" in factories:
        for lbl, mcs in [
            ("DetrendedLGBM_Huber_te100", 40),
            ("DetrendedLGBM_Huber_te100_L1_strong", 50),
        ]:
            _rec(
                _eval_pipeline(
                    lbl,
                    make_pipeline(
                        DetrendedGBDTRegressor(
                            numeric_cols=num_cols,
                            categorical_cols=cat_cols,
                            stage1_estimator=HuberRegressor(alpha=10.0, max_iter=1000),
                            stage2_estimator=factories["LGBMRegressor"](
                                objective="regression_l1",
                                n_estimators=500,
                                learning_rate=0.04,
                                num_leaves=31,
                                min_child_samples=mcs,
                                colsample_bytree=0.75,
                                subsample=0.85,
                                subsample_freq=1,
                                reg_alpha=1.0,
                                reg_lambda=5.0,
                                random_state=SEED,
                                n_jobs=-1,
                                verbose=-1,
                            ),
                            stage2_name="LGBMRegressor",
                            include_interactions=True,
                            use_target_encoding_stage1=True,
                            te_smoothing=100.0,
                            y_clip_quantile=0.995,
                        ),
                        num_cols,
                        cat_cols,
                        model_name="DetrendedLGBM",
                    ),
                    X_train,
                    y_train,
                    splitter,
                    groups,
                )
            )

    if "XGBRegressor" in factories:
        for lbl, obj_kw in [
            (
                "DetrendedXGB_Huber_te100_L1",
                dict(objective="reg:absoluteerror"),
            ),
            (
                "DetrendedXGB_Huber_te100_PHub",
                dict(objective="reg:pseudohubererror", huber_slope=5.0),
            ),
        ]:
            _rec(
                _eval_pipeline(
                    lbl,
                    make_pipeline(
                        DetrendedGBDTRegressor(
                            numeric_cols=num_cols,
                            categorical_cols=cat_cols,
                            stage1_estimator=HuberRegressor(alpha=10.0, max_iter=1000),
                            stage2_estimator=factories["XGBRegressor"](
                                **_xgb_kw(
                                    n_estimators=500,
                                    learning_rate=0.04,
                                    max_depth=6,
                                    min_child_weight=20,
                                    colsample_bytree=0.75,
                                    subsample=0.85,
                                    reg_alpha=1.0,
                                    reg_lambda=5.0,
                                    **obj_kw,
                                )
                            ),
                            stage2_name="XGBRegressor",
                            include_interactions=True,
                            use_target_encoding_stage1=True,
                            te_smoothing=100.0,
                            y_clip_quantile=0.995,
                        ),
                        num_cols,
                        cat_cols,
                        model_name="DetrendedXGB",
                    ),
                    X_train,
                    y_train,
                    splitter,
                    groups,
                )
            )

    # Assemble balanced pools strictly from completed candidates
    log_xgb = recorded["LogXGB_L2_d6_mc20_n600"]
    log_xgb_te = recorded["LogXGB_L2_d6_mc20_n600_te100"]
    log_lgbm = recorded["LogLGBM_L2_l63_mc50_n500"]
    log_cb = recorded.get("LogCatBoost_GPU_L2_d6_i800")
    det_lgbm_cands = [
        recorded[k]
        for k in ("DetrendedLGBM_Huber_te100", "DetrendedLGBM_Huber_te100_L1_strong")
        if k in recorded
    ]
    best_det_lgbm = min(det_lgbm_cands, key=lambda r: r["cv_mean"])
    det_xgb_l1 = recorded["DetrendedXGB_Huber_te100_L1"]
    det_xgb_phub = recorded["DetrendedXGB_Huber_te100_PHub"]

    log_third = (
        log_cb if (log_cb is not None and log_cb["cv_mean"] < 15.5) else log_xgb_te
    )

    _header("ITERATION 5 ENSEMBLES (Zero-Overhead Balanced Pools)")
    all_ens: list[dict[str, Any]] = []
    pools: list[tuple[str, list[dict[str, Any]]]] = [
        ("PoolA_K4", [log_xgb, log_third, best_det_lgbm, det_xgb_l1]),
        ("PoolB_K6", [log_xgb, log_lgbm, log_third, best_det_lgbm, det_xgb_l1, det_xgb_phub]),
        ("PoolC_K5", [log_xgb, log_lgbm, log_third, best_det_lgbm, det_xgb_l1]),
    ]
    if log_third is not log_xgb_te:
        pools.append(
            ("PoolA_TE100_K4", [log_xgb, log_xgb_te, best_det_lgbm, det_xgb_l1])
        )
        pools.append(
            ("PoolD_K5", [log_xgb, log_xgb_te, log_cb, best_det_lgbm, det_xgb_l1])
        )

    for pname, members in pools:
        all_ens.extend(
            _score_zero_overhead_pool(pname, members, y_train, splitter, groups, X_train)
        )

    best_ens = min(all_ens, key=lambda s: (s["cv_mean"], s["cv_std"]))
    print(
        f"\n>>> PHASE A BEST CV ENSEMBLE: {best_ens['label']} | "
        f"CV MAE = {best_ens['cv_mean']:.3f} +/- {best_ens['cv_std']:.3f} | "
        f"RMSE = {best_ens['rmse']:.2f} | members = {best_ens['members']}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Iteration 5 CV-only polish ablation.")
    parser.add_argument(
        "--data-path",
        default=str(PROJECT_ROOT / "data" / "raw" / "H2.csv"),
        help="Path to H2.csv",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    X, y, feature_cols = load_and_prepare_data(args.data_path, drop_zero_adr=True)
    X_train, _X_ho, y_train, _y_ho = split_data(X, y, seed=SEED)
    del _X_ho, _y_ho

    groups = train_groups(X, X_train)
    dates = arrival_dates_from_features(X_train)
    assert dates is not None
    splitter = ForwardChainingSplit(dates, n_splits=5)
    num_cols, cat_cols = split_feature_types(X_train, feature_cols)

    print(
        f"Iteration 5 CV-Only Polish | X_train={len(X_train)} | cuda={cuda_available()} | "
        "holdout=SEALED"
    )
    run_phase_a(X_train, y_train, num_cols, cat_cols, splitter, groups)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
