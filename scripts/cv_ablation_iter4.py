#!/usr/bin/env python3
"""Iteration 4 CV-only ablation runner (never touches holdout).

Block 4A upgrades the three strongest Iteration 3 model families (100% of each
training fold, no dropped chronological tail):
  1. Log-space L2 back-transforms (median, L1-calib, Duan smearing) + lighter
     full-fold XGBoost/LightGBM/GPU-CatBoost regularization.
  2. Detrended & Log-Detrended Huber+GBDT hybrids combining linear drift/season
     extrapolation with multiplicative log-space or residual modeling.

Block 4B evaluates strictly leak-free ensembles (EqualVoting, MedianVoting,
ShrunkL1Simplex with >=15k OOF fallback, and InvVarWeighted) over the verified
top diverse Block 4A winners without weak or slow members.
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
    LogDetrendedGBDTRegressor,
    LogTargetRegressor,
    WinsorizedTargetRegressor,
    _compute_forward_chaining_oof,
    _shrunk_l1_simplex_weights,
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
        f"{'Config':34s} | {'CV MAE':16s} | {'F1    F2    F3    F4    F5':30s} | "
        f"{'InMAE (Ratio)':15s} | {'RMSE':9s} | {'Time'}"
    )
    print("-" * 126)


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
            print(f"{label:34s} | SKIPPED (error on fold {fold_idx + 1}: {exc})")
            return None
        f_elapsed = time.time() - f_t0
        if fold_idx == 0 and max_fold1_sec is not None and f_elapsed > max_fold1_sec:
            print(
                f"{label:34s} | SKIPPED (Fold 1 took {f_elapsed:.1f}s > {max_fold1_sec:.1f}s)"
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
        f"{label:34s} | {cv_mean:6.3f} +/- {cv_std:5.3f} | {folds_str:30s} | "
        f"in={in_mean:5.2f} ({overfit:4.2f}x) | rmse={np.mean(fold_rmses):5.2f} | "
        f"{elapsed:5.1f}s"
    )
    return {
        "label": label,
        "pipe": pipe,
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "folds": fold_maes,
        "in_mean": in_mean,
        "overfit": overfit,
        "rmse": float(np.mean(fold_rmses)),
        "elapsed": elapsed,
        "va_preds": va_preds,
    }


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


def _pick_best(candidates: list[dict[str, Any] | None]) -> dict[str, Any] | None:
    valid = [c for c in candidates if c is not None]
    if not valid:
        return None
    return min(valid, key=lambda c: c["cv_mean"])


def run_block_4a(
    X_train: Any,
    y_train: Any,
    num_cols: list[str],
    cat_cols: list[str],
    splitter: ForwardChainingSplit,
    groups: np.ndarray,
) -> dict[str, dict[str, Any]]:
    factories = available_model_factories()
    recorded: dict[str, dict[str, Any]] = {}

    def _record(res: dict[str, Any] | None) -> None:
        if res is not None:
            recorded[res["label"]] = res

    # --- Block 4A-1: Log-space back-transform alignment ---
    _header("BLOCK 4A-1: LogXGB_L2 Inverse-Transform Ablation (median vs l1_calib vs duan)")
    best_calib = "duan"
    if "XGBRegressor" in factories:
        base_log_kw = _xgb_kw(
            n_estimators=450,
            learning_rate=0.04,
            max_depth=6,
            min_child_weight=50,
            subsample=0.8,
            colsample_bytree=0.6,
            reg_alpha=2.0,
            reg_lambda=10.0,
            objective="reg:squarederror",
        )
        calib_runs: list[tuple[str, dict[str, Any]]] = []
        for mode, lbl in [
            ("median", "LogXGB_L2_Median"),
            ("l1_calib", "LogXGB_L2_L1Calib"),
            ("duan", "LogXGB_L2_DuanSmearing"),
        ]:
            pipe = make_pipeline(
                LogTargetRegressor(
                    factories["XGBRegressor"](**base_log_kw),
                    y_clip_quantile=0.995,
                    calib_mode=mode,
                ),
                num_cols,
                cat_cols,
                model_name="XGBRegressor",
                include_interactions=True,
                use_target_encoding=False,
            )
            res = _eval_pipeline(lbl, pipe, X_train, y_train, splitter, groups)
            if res is not None:
                _record(res)
                calib_runs.append((mode, res))
        if calib_runs:
            best_calib, best_mode_res = min(calib_runs, key=lambda item: item[1]["cv_mean"])
            print(
                f"-> Selected best back-transform: calib_mode={best_calib!r} "
                f"(CV MAE={best_mode_res['cv_mean']:.3f})"
            )

    # --- Block 4A-2: Lighter full-fold Log-L2 family ---
    _header(f"BLOCK 4A-2: Lighter Full-Fold Log-Space L2 Models (calib_mode={best_calib})")
    if "XGBRegressor" in factories:
        for lbl, kw in [
            (
                "LogXGB_L2_d6_mc10_n500",
                _xgb_kw(
                    n_estimators=500,
                    learning_rate=0.04,
                    max_depth=6,
                    min_child_weight=10,
                    colsample_bytree=0.75,
                    subsample=0.85,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    objective="reg:squarederror",
                ),
            ),
            (
                "LogXGB_L2_d7_mc10_n700",
                _xgb_kw(
                    n_estimators=700,
                    learning_rate=0.03,
                    max_depth=7,
                    min_child_weight=10,
                    colsample_bytree=0.70,
                    subsample=0.85,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    objective="reg:squarederror",
                ),
            ),
            (
                "LogXGB_L2_d6_mc20_n600",
                _xgb_kw(
                    n_estimators=600,
                    learning_rate=0.04,
                    max_depth=6,
                    min_child_weight=20,
                    colsample_bytree=0.80,
                    subsample=0.85,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    objective="reg:squarederror",
                ),
            ),
        ]:
            pipe = make_pipeline(
                LogTargetRegressor(
                    factories["XGBRegressor"](**kw),
                    y_clip_quantile=0.995,
                    calib_mode=best_calib,
                ),
                num_cols,
                cat_cols,
                model_name="XGBRegressor",
                include_interactions=True,
                use_target_encoding=False,
            )
            _record(_eval_pipeline(lbl, pipe, X_train, y_train, splitter, groups))

    if "LGBMRegressor" in factories:
        for lbl, kw in [
            (
                "LogLGBM_L2_l31_mc30_n500",
                dict(
                    objective="regression",
                    n_estimators=500,
                    learning_rate=0.04,
                    num_leaves=31,
                    min_child_samples=30,
                    colsample_bytree=0.75,
                    subsample=0.85,
                    subsample_freq=1,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    random_state=SEED,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
            (
                "LogLGBM_L2_l63_mc50_n500",
                dict(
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
            ),
        ]:
            pipe = make_pipeline(
                LogTargetRegressor(
                    factories["LGBMRegressor"](**kw),
                    y_clip_quantile=0.995,
                    calib_mode=best_calib,
                ),
                num_cols,
                cat_cols,
                model_name="LGBMRegressor",
                include_interactions=True,
                use_target_encoding=False,
            )
            _record(_eval_pipeline(lbl, pipe, X_train, y_train, splitter, groups))

    if "CatBoostRegressor" in factories and cuda_available():
        cb_d6 = _eval_pipeline(
            "LogCatBoost_GPU_L2_d6_i1000",
            make_pipeline(
                LogTargetRegressor(
                    factories["CatBoostRegressor"](
                        task_type="GPU",
                        loss_function="RMSE",
                        depth=6,
                        iterations=1000,
                        learning_rate=0.05,
                        random_seed=SEED,
                        verbose=0,
                    ),
                    y_clip_quantile=0.995,
                    calib_mode=best_calib,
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
            max_fold1_sec=15.0,
        )
        _record(cb_d6)
        if cb_d6 is not None:
            _record(
                _eval_pipeline(
                    "LogCatBoost_GPU_L2_d7_i1000",
                    make_pipeline(
                        LogTargetRegressor(
                            factories["CatBoostRegressor"](
                                task_type="GPU",
                                loss_function="RMSE",
                                depth=7,
                                iterations=1000,
                                learning_rate=0.05,
                                random_seed=SEED,
                                verbose=0,
                            ),
                            y_clip_quantile=0.995,
                            calib_mode=best_calib,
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
                    max_fold1_sec=15.0,
                )
            )
    else:
        print("LogCatBoost_GPU_L2_*               | SKIPPED (catboost or CUDA unavailable)")

    # --- Block 4A-3: Detrended & Log-Detrended Hybrids + Huber anchor ---
    _header(f"BLOCK 4A-3: Detrended & Log-Detrended Hybrids (calib_mode={best_calib})")
    _record(
        _eval_pipeline(
            "Huber_te100_q995",
            make_pipeline(
                WinsorizedTargetRegressor(
                    HuberRegressor(alpha=10.0, max_iter=1000), upper_quantile=0.995
                ),
                num_cols,
                cat_cols,
                model_name="HuberRegressor",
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

    if "XGBRegressor" in factories:
        _record(
            _eval_pipeline(
                "DetrendedXGB_Huber_te100_L1",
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
                                objective="reg:absoluteerror",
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
        _record(
            _eval_pipeline(
                "DetrendedXGB_Huber_te100_PHub",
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
                                objective="reg:pseudohubererror",
                                huber_slope=5.0,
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
        _record(
            _eval_pipeline(
                "LogDetrendedXGB_L2",
                make_pipeline(
                    LogDetrendedGBDTRegressor(
                        numeric_cols=num_cols,
                        categorical_cols=cat_cols,
                        stage1_estimator=HuberRegressor(alpha=10.0, max_iter=1000),
                        stage2_estimator=factories["XGBRegressor"](
                            **_xgb_kw(
                                n_estimators=500,
                                learning_rate=0.04,
                                max_depth=6,
                                min_child_weight=15,
                                colsample_bytree=0.75,
                                subsample=0.85,
                                reg_alpha=1.0,
                                reg_lambda=5.0,
                                objective="reg:squarederror",
                            )
                        ),
                        stage2_name="XGBRegressor",
                        include_interactions=True,
                        use_target_encoding_stage1=True,
                        te_smoothing=100.0,
                        y_clip_quantile=0.995,
                        calib_mode=best_calib,
                    ),
                    num_cols,
                    cat_cols,
                    model_name="LogDetrendedXGB",
                ),
                X_train,
                y_train,
                splitter,
                groups,
            )
        )

    if "LGBMRegressor" in factories:
        _record(
            _eval_pipeline(
                "DetrendedLGBM_Huber_te100",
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
                            min_child_samples=40,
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
        _record(
            _eval_pipeline(
                "LogDetrendedLGBM_L2",
                make_pipeline(
                    LogDetrendedGBDTRegressor(
                        numeric_cols=num_cols,
                        categorical_cols=cat_cols,
                        stage1_estimator=HuberRegressor(alpha=10.0, max_iter=1000),
                        stage2_estimator=factories["LGBMRegressor"](
                            objective="regression",
                            n_estimators=500,
                            learning_rate=0.04,
                            num_leaves=31,
                            min_child_samples=30,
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
                        calib_mode=best_calib,
                    ),
                    num_cols,
                    cat_cols,
                    model_name="LogDetrendedLGBM",
                ),
                X_train,
                y_train,
                splitter,
                groups,
            )
        )

    return recorded


def _score_ensemble_pool(
    pool_name: str,
    selected: list[dict[str, Any]],
    X_train: Any,
    y_train: Any,
    splitter: ForwardChainingSplit,
    groups: np.ndarray,
    inner_oofs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    min_oof_rows: int = 15_000,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    t0 = time.time()
    n_models = len(selected)
    est_pairs = [(r["label"], r["pipe"]) for r in selected]
    if inner_oofs is None:
        inner_oofs = []
        for tr, va in splitter.split(X_train, y_train, groups):
            X_tr, y_tr = X_train.iloc[tr], y_train.iloc[tr]
            y_tr_arr = np.asarray(y_tr, dtype="float64")
            if len(y_tr_arr) < min_oof_rows:
                inner_oofs.append(
                    (
                        np.empty((0, n_models), dtype="float64"),
                        np.empty(0, dtype=bool),
                        y_tr_arr,
                    )
                )
            else:
                mat, valid = _compute_forward_chaining_oof(
                    est_pairs, X_tr, y_tr, n_splits=3, seed=SEED
                )
                inner_oofs.append((mat, valid, y_tr_arr))

    strategies = {
        f"{pool_name}_EqualVote": [],
        f"{pool_name}_MedianVote": [],
        f"{pool_name}_ShrunkL1_lam5": [],
        f"{pool_name}_ShrunkL1_lam2": [],
        f"{pool_name}_InvVarWeight": [],
    }
    rmses: dict[str, list[float]] = {k: [] for k in strategies}
    weight_logs: dict[str, list[np.ndarray]] = {
        "lam5": [],
        "lam2": [],
        "inv": [],
    }

    for fold_idx, (_tr, va) in enumerate(splitter.split(X_train, y_train, groups)):
        y_va = y_train.iloc[va]
        va_preds = np.column_stack([r["va_preds"][fold_idx] for r in selected])
        oof_mat, valid, y_tr_arr = inner_oofs[fold_idx]
        uniform = np.full(n_models, 1.0 / n_models, dtype="float64")

        # 1. Uniform equal vote
        p_eq = va_preds.mean(axis=1)
        m_eq = regression_metrics(y_va, p_eq)
        strategies[f"{pool_name}_EqualVote"].append(m_eq["mae"])
        rmses[f"{pool_name}_EqualVote"].append(m_eq["rmse"])

        # 2. Pointwise median vote
        p_med = np.median(va_preds, axis=1)
        m_med = regression_metrics(y_va, p_med)
        strategies[f"{pool_name}_MedianVote"].append(m_med["mae"])
        rmses[f"{pool_name}_MedianVote"].append(m_med["rmse"])

        if int(valid.sum()) >= min_oof_rows:
            P = oof_mat[valid]
            t = y_tr_arr[valid]
            w_l5 = _shrunk_l1_simplex_weights(P, t, shrinkage=5.0)
            w_l2 = _shrunk_l1_simplex_weights(P, t, shrinkage=2.0)
            maes_j = np.mean(np.abs(P - t[:, None]), axis=0)
            inv_raw = 1.0 / np.maximum(maes_j * maes_j, 1e-6)
            w_inv = inv_raw / np.sum(inv_raw)
        else:
            w_l5 = uniform
            w_l2 = uniform
            w_inv = uniform

        weight_logs["lam5"].append(w_l5)
        weight_logs["lam2"].append(w_l2)
        weight_logs["inv"].append(w_inv)

        for key, w in [
            (f"{pool_name}_ShrunkL1_lam5", w_l5),
            (f"{pool_name}_ShrunkL1_lam2", w_l2),
            (f"{pool_name}_InvVarWeight", w_inv),
        ]:
            m = regression_metrics(y_va, va_preds @ w)
            strategies[key].append(m["mae"])
            rmses[key].append(m["rmse"])

    elapsed = time.time() - t0
    for key, fold_maes in strategies.items():
        folds_str = " ".join(f"{v:5.2f}" for v in fold_maes)
        print(
            f"{key:34s} | {np.mean(fold_maes):6.3f} +/- {np.std(fold_maes):5.3f} | "
            f"{folds_str:30s} | {'n/a':15s} | rmse={np.mean(rmses[key]):5.2f} | "
            f"{elapsed:5.1f}s"
        )
    print(f"Learned fold weights ({pool_name}, F1..F5; members={[r['label'] for r in selected]}):")
    for tag in ["lam5", "lam2", "inv"]:
        rows = ["[" + ", ".join(f"{x:.3f}" for x in w) + "]" for w in weight_logs[tag]]
        print(f"  {tag:4s}: " + " | ".join(rows))
    return inner_oofs


def run_block_4b(
    recorded: dict[str, dict[str, Any]],
    X_train: Any,
    y_train: Any,
    splitter: ForwardChainingSplit,
    groups: np.ndarray,
) -> None:
    _header("BLOCK 4B: Leak-Free Ensembling Over Verified Top Diverse Winners")

    def _by_prefix(prefixes: tuple[str, ...]) -> dict[str, Any] | None:
        return _pick_best(
            [v for k, v in recorded.items() if k.startswith(prefixes)]
        )

    best_log_xgb = _by_prefix(("LogXGB_L2_",))
    best_det_xgb = _by_prefix(("LogDetrendedXGB", "DetrendedXGB_"))
    best_det_lgbm = _by_prefix(("LogDetrendedLGBM", "DetrendedLGBM_"))
    best_cb_or_lgbm = _by_prefix(("LogCatBoost_GPU_L2_",))
    if best_cb_or_lgbm is None or best_cb_or_lgbm["cv_mean"] >= 15.5:
        best_cb_or_lgbm = _by_prefix(("LogLGBM_L2_",))
    huber_anchor = recorded.get("Huber_te100_q995")

    pool4: list[dict[str, Any]] = []
    seen: set[str] = set()
    for cand in [best_log_xgb, best_det_xgb, best_det_lgbm, best_cb_or_lgbm]:
        if cand is not None and cand["label"] not in seen:
            pool4.append(cand)
            seen.add(cand["label"])

    # If CatBoost GPU succeeded cleanly AND LogLGBM is also strong, keep LogLGBM too.
    best_log_lgbm = _by_prefix(("LogLGBM_L2_",))
    if (
        best_log_lgbm is not None
        and best_log_lgbm["label"] not in seen
        and len(pool4) < 5
    ):
        pool4.append(best_log_lgbm)
        seen.add(best_log_lgbm["label"])

    if len(pool4) < 2:
        print("Fewer than 2 valid ensemble candidates; skipping Block 4B.")
        return

    pool5 = list(pool4)
    if huber_anchor is not None and huber_anchor["label"] not in seen:
        pool5.append(huber_anchor)

    print("Selected Pool5 members:", [r["label"] for r in pool5])
    inner_oofs_5 = _score_ensemble_pool(
        "Pool5", pool5, X_train, y_train, splitter, groups, min_oof_rows=15_000
    )
    if len(pool5) > len(pool4):
        print("")
        print("Selected Pool4 (GBDT/Hybrid only) members:", [r["label"] for r in pool4])
        n4 = len(pool4)
        inner_oofs_4 = [(m[:, :n4], v, t) for (m, v, t) in inner_oofs_5]
        _score_ensemble_pool(
            "Pool4",
            pool4,
            X_train,
            y_train,
            splitter,
            groups,
            inner_oofs=inner_oofs_4,
            min_oof_rows=15_000,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Iteration 4 CV-only ablation.")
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
        f"Iteration 4 CV-Only Ablation | X_train={len(X_train)} | cuda={cuda_available()} | "
        "holdout=SEALED"
    )
    recorded = run_block_4a(X_train, y_train, num_cols, cat_cols, splitter, groups)
    run_block_4b(recorded, X_train, y_train, splitter, groups)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
