#!/usr/bin/env python3
"""Iteration 3 CV-only ablation runner (never touches holdout).

Evaluates pruned features, target-encoding smoothing, XGBoost regularization
with chronological group-disjoint early stopping, fold-local target
winsorization, log1p/smearing transforms, detrended GBDT hybrids, MLP, and
level-calibrated nested ensembles strictly on ``X_train, y_train``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.neural_network import MLPRegressor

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
    ChronologicalEarlyStoppingXGB,
    DetrendedGBDTRegressor,
    WinsorizedTargetRegressor,
    _compute_forward_chaining_oof,
    _l1_simplex_weights,
    available_model_factories,
    cuda_available,
    load_and_prepare_data,
    make_pipeline,
    regression_metrics,
    split_data,
    split_feature_types,
    train_groups,
)


def _safe_expm1(values: np.ndarray) -> np.ndarray:
    return np.clip(np.expm1(np.clip(values, -20.0, 20.0)), 0.0, None)


class LogSmearingRegressor(RegressorMixin, BaseEstimator):
    """Fit an L2 estimator on log1p(y) and invert via Duan smearing on fold."""

    def __init__(self, estimator: Any = None, y_clip_quantile: float | None = 0.995) -> None:
        self.estimator = estimator
        self.y_clip_quantile = y_clip_quantile

    def fit(self, X: Any, y: Any) -> LogSmearingRegressor:
        yt = np.asarray(y, dtype="float64")
        finite = np.isfinite(yt)
        q = self.y_clip_quantile
        if q is not None and 0.0 < float(q) < 1.0 and finite.any():
            self.upper_bound_ = float(np.quantile(yt[finite], float(q)))
            yt_clip = np.clip(yt, None, self.upper_bound_)
        else:
            self.upper_bound_ = np.inf
            yt_clip = yt
        y_log = np.log1p(np.clip(yt_clip, 0.0, None))
        self.estimator_ = clone(self.estimator).fit(X, y_log)
        resid = y_log - np.asarray(self.estimator_.predict(X), dtype="float64")
        self.smearing_ = float(np.clip(np.mean(np.exp(np.clip(resid, -5.0, 5.0))), 0.5, 5.0))
        return self

    def predict(self, X: Any) -> np.ndarray:
        pred_log = np.asarray(self.estimator_.predict(X), dtype="float64")
        raw = np.exp(np.clip(pred_log, -20.0, 20.0)) * self.smearing_ - 1.0
        return np.clip(raw, 0.0, None)


def _eval_pipeline(
    label: str,
    pipe: Any,
    X_train: Any,
    y_train: Any,
    splitter: ForwardChainingSplit,
    groups: np.ndarray,
) -> dict[str, Any]:
    t0 = time.time()
    fold_maes: list[float] = []
    fold_rmses: list[float] = []
    train_maes: list[float] = []
    best_iters: list[int] = []
    for tr, va in splitter.split(X_train, y_train, groups):
        assert_disjoint_splits(groups[tr], groups[va], label_a="tr", label_b="va")
        fp = clone(pipe)
        fp.fit(X_train.iloc[tr], y_train.iloc[tr])
        tr_pred = np.asarray(fp.predict(X_train.iloc[tr]), dtype="float64")
        va_pred = np.asarray(fp.predict(X_train.iloc[va]), dtype="float64")
        train_maes.append(regression_metrics(y_train.iloc[tr], tr_pred)["mae"])
        m = regression_metrics(y_train.iloc[va], va_pred)
        fold_maes.append(m["mae"])
        fold_rmses.append(m["rmse"])
        reg = fp.named_steps.get("regressor") if hasattr(fp, "named_steps") else None
        if reg is not None and hasattr(reg, "best_iteration_"):
            best_iters.append(int(reg.best_iteration_))

    elapsed = time.time() - t0
    cv_mean = float(np.mean(fold_maes))
    cv_std = float(np.std(fold_maes))
    in_mean = float(np.mean(train_maes))
    overfit = cv_mean / max(in_mean, 1e-6)
    folds_str = " ".join(f"{v:5.2f}" for v in fold_maes)
    extra = f" it~{int(round(np.mean(best_iters)))}" if best_iters else ""
    print(
        f"{label:32s} | {cv_mean:6.3f} +/- {cv_std:5.3f} | {folds_str:30s} | "
        f"in={in_mean:5.2f} ({overfit:4.2f}x) | rmse={np.mean(fold_rmses):5.2f} | "
        f"{elapsed:5.1f}s{extra}"
    )
    return {
        "label": label,
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "folds": fold_maes,
        "in_mean": in_mean,
        "overfit": overfit,
        "elapsed": elapsed,
    }


def _header(title: str) -> None:
    print(f"\n=== {title} ===")
    print(
        f"{'Config':32s} | {'CV MAE':16s} | {'F1    F2    F3    F4    F5':30s} | "
        f"{'InMAE (Ratio)':15s} | {'RMSE':9s} | {'Time'}"
    )
    print("-" * 124)


def run_block_3a(
    X_train: Any,
    y_train: Any,
    num_cols: list[str],
    cat_cols: list[str],
    splitter: ForwardChainingSplit,
    groups: np.ndarray,
) -> list[dict[str, Any]]:
    _header("BLOCK 3A: Pruned Features (No calendar concat) & FoldSafeTE Shrinkage")
    factories = available_model_factories()
    out: list[dict[str, Any]] = []

    configs = [
        ("pruned_noncal_base", False, 50.0),
        ("pruned_noncal_te50", True, 50.0),
        ("pruned_noncal_te100", True, 100.0),
    ]
    for tag, use_te, smooth in configs:
        for name in ["XGBRegressor", "LGBMRegressor", "HuberRegressor"]:
            if name not in factories:
                continue
            pipe = make_pipeline(
                factories[name](),
                num_cols,
                cat_cols,
                model_name=name,
                include_interactions=True,
                use_target_encoding=use_te,
                te_smoothing=smooth,
            )
            out.append(
                _eval_pipeline(f"{name}_{tag}", pipe, X_train, y_train, splitter, groups)
            )
        if not use_te:
            mlp = WinsorizedTargetRegressor(
                MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    alpha=1e-2,
                    early_stopping=True,
                    n_iter_no_change=5,
                    max_iter=200,
                    random_state=SEED,
                ),
                upper_quantile=0.995,
            )
            pipe_mlp = make_pipeline(
                mlp,
                num_cols,
                cat_cols,
                model_name="MLPRegressor",
                include_interactions=True,
                use_target_encoding=False,
            )
            out.append(
                _eval_pipeline(f"WinsorMLP64_{tag}", pipe_mlp, X_train, y_train, splitter, groups)
            )
    return out


def _xgb_es_presets(
    num_cols: list[str], cat_cols: list[str]
) -> list[tuple[str, dict[str, Any], bool, float]]:
    return [
        (
            "XGB_ES_d5_mc30_col06_lr04",
            dict(
                n_estimators=1500,
                learning_rate=0.04,
                max_depth=5,
                min_child_weight=30,
                subsample=0.8,
                colsample_bytree=0.6,
                reg_alpha=1.0,
                reg_lambda=5.0,
            ),
            False,
            50.0,
        ),
        (
            "XGB_ES_d6_mc50_col06_lr04",
            dict(
                n_estimators=1500,
                learning_rate=0.04,
                max_depth=6,
                min_child_weight=50,
                subsample=0.8,
                colsample_bytree=0.6,
                reg_alpha=2.0,
                reg_lambda=10.0,
            ),
            False,
            50.0,
        ),
        (
            "XGB_ES_d7_mc50_col05_lr03",
            dict(
                n_estimators=1500,
                learning_rate=0.03,
                max_depth=7,
                min_child_weight=50,
                subsample=0.8,
                colsample_bytree=0.5,
                reg_alpha=2.0,
                reg_lambda=10.0,
            ),
            False,
            50.0,
        ),
        (
            "XGB_ES_d4_mc20_col07_lr05",
            dict(
                n_estimators=1500,
                learning_rate=0.05,
                max_depth=4,
                min_child_weight=20,
                subsample=0.8,
                colsample_bytree=0.7,
                reg_alpha=0.5,
                reg_lambda=5.0,
            ),
            False,
            50.0,
        ),
        (
            "XGB_ES_d6_mc100_col06_lr03",
            dict(
                n_estimators=1500,
                learning_rate=0.03,
                max_depth=6,
                min_child_weight=100,
                subsample=0.8,
                colsample_bytree=0.6,
                reg_alpha=5.0,
                reg_lambda=20.0,
            ),
            False,
            50.0,
        ),
        (
            "XGB_ES_d6_mc50_te100",
            dict(
                n_estimators=1500,
                learning_rate=0.04,
                max_depth=6,
                min_child_weight=50,
                subsample=0.8,
                colsample_bytree=0.6,
                reg_alpha=2.0,
                reg_lambda=10.0,
            ),
            True,
            100.0,
        ),
    ]


def run_block_3b(
    X_train: Any,
    y_train: Any,
    num_cols: list[str],
    cat_cols: list[str],
    splitter: ForwardChainingSplit,
    groups: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    _header("BLOCK 3B: XGBoost Regularization + Chronological Group-Disjoint Early Stopping")
    factories = available_model_factories()
    out: list[dict[str, Any]] = []
    if "XGBRegressor" not in factories:
        print("XGBoost not installed; skipping Block 3B.")
        return out, {}

    presets = _xgb_es_presets(num_cols, cat_cols)
    best_cfg: dict[str, Any] = presets[1][1]
    best_mae = float("inf")
    best_te = False
    for name, params, use_te, smooth in presets:
        est = ChronologicalEarlyStoppingXGB(
            numeric_cols=num_cols,
            categorical_cols=cat_cols,
            xgb_params=params,
            val_fraction=0.15,
            early_stopping_rounds=50,
            include_interactions=True,
            use_target_encoding=use_te,
            te_smoothing=smooth,
            refit_full=True,
            random_state=SEED,
        )
        pipe = make_pipeline(est, num_cols, cat_cols, model_name="ChronoXGB")
        res = _eval_pipeline(name, pipe, X_train, y_train, splitter, groups)
        out.append(res)
        if res["cv_mean"] < best_mae:
            best_mae = res["cv_mean"]
            best_cfg = dict(params)
            best_te = use_te
    return out, {"params": best_cfg, "use_te": best_te}


def run_block_3c(
    X_train: Any,
    y_train: Any,
    num_cols: list[str],
    cat_cols: list[str],
    splitter: ForwardChainingSplit,
    groups: np.ndarray,
    best_xgb_info: dict[str, Any],
) -> None:
    _header("BLOCK 3C: Winsorization, Log-Target, Detrending, MLP & Level-Calibrated Ensembles")
    factories = available_model_factories()
    best_xgb_params = dict(best_xgb_info.get("params") or {})
    best_xgb_te = bool(best_xgb_info.get("use_te", False))

    huber_wins = make_pipeline(
        WinsorizedTargetRegressor(HuberRegressor(alpha=10.0, max_iter=1000), upper_quantile=0.995),
        num_cols,
        cat_cols,
        model_name="HuberRegressor",
        include_interactions=True,
        use_target_encoding=False,
    )
    _eval_pipeline("WinsorHuber_q995", huber_wins, X_train, y_train, splitter, groups)

    huber_wins_te = make_pipeline(
        WinsorizedTargetRegressor(HuberRegressor(alpha=10.0, max_iter=1000), upper_quantile=0.995),
        num_cols,
        cat_cols,
        model_name="HuberRegressor",
        include_interactions=True,
        use_target_encoding=True,
        te_smoothing=100.0,
    )
    _eval_pipeline("WinsorHuber_q995_te100", huber_wins_te, X_train, y_train, splitter, groups)

    ridge_wins = make_pipeline(
        WinsorizedTargetRegressor(
            Ridge(alpha=100.0, positive=False, random_state=SEED), upper_quantile=0.995
        ),
        num_cols,
        cat_cols,
        model_name="Ridge",
        include_interactions=True,
        use_target_encoding=False,
    )
    _eval_pipeline("WinsorRidge_q995", ridge_wins, X_train, y_train, splitter, groups)

    mlp_128 = make_pipeline(
        WinsorizedTargetRegressor(
            MLPRegressor(
                hidden_layer_sizes=(128, 64),
                alpha=1e-2,
                early_stopping=True,
                n_iter_no_change=5,
                max_iter=200,
                random_state=SEED,
            ),
            upper_quantile=0.995,
        ),
        num_cols,
        cat_cols,
        model_name="MLPRegressor",
        include_interactions=True,
        use_target_encoding=False,
    )
    _eval_pipeline("WinsorMLP_128_64_q995", mlp_128, X_train, y_train, splitter, groups)

    log_mlp = make_pipeline(
        TransformedTargetRegressor(
            regressor=MLPRegressor(
                hidden_layer_sizes=(64, 32),
                alpha=1e-2,
                early_stopping=True,
                n_iter_no_change=5,
                max_iter=200,
                random_state=SEED,
            ),
            func=np.log1p,
            inverse_func=_safe_expm1,
        ),
        num_cols,
        cat_cols,
        model_name="MLPRegressor",
        include_interactions=True,
        use_target_encoding=False,
    )
    _eval_pipeline("LogMLP_64_32", log_mlp, X_train, y_train, splitter, groups)

    if "LGBMRegressor" in factories:
        lgbm_reg = make_pipeline(
            factories["LGBMRegressor"](
                n_estimators=500,
                learning_rate=0.04,
                num_leaves=31,
                min_child_samples=50,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.6,
                reg_alpha=1.0,
                reg_lambda=5.0,
            ),
            num_cols,
            cat_cols,
            model_name="LGBMRegressor",
            include_interactions=True,
            use_target_encoding=False,
        )
        _eval_pipeline("LGBM_Reg_n500_mc50", lgbm_reg, X_train, y_train, splitter, groups)

        det_lgbm = make_pipeline(
            DetrendedGBDTRegressor(
                numeric_cols=num_cols,
                categorical_cols=cat_cols,
                stage1_estimator=HuberRegressor(alpha=10.0, max_iter=1000),
                stage2_estimator=factories["LGBMRegressor"](
                    n_estimators=500,
                    learning_rate=0.04,
                    num_leaves=31,
                    min_child_samples=50,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.6,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                ),
                stage2_name="LGBMRegressor",
                include_interactions=True,
                y_clip_quantile=0.995,
            ),
            num_cols,
            cat_cols,
            model_name="DetrendedLGBM",
        )
        _eval_pipeline("DetrendedLGBM_Huber_q995", det_lgbm, X_train, y_train, splitter, groups)

    if "XGBRegressor" in factories:
        log_xgb = make_pipeline(
            ChronologicalEarlyStoppingXGB(
                numeric_cols=num_cols,
                categorical_cols=cat_cols,
                xgb_params=best_xgb_params,
                val_fraction=0.15,
                early_stopping_rounds=50,
                include_interactions=True,
                use_target_encoding=best_xgb_te,
                te_smoothing=100.0,
                log_target=True,
                y_clip_quantile=0.995,
                refit_full=True,
                random_state=SEED,
            ),
            num_cols,
            cat_cols,
            model_name="LogXGB",
        )
        _eval_pipeline("LogXGB_ES_L1_q995", log_xgb, X_train, y_train, splitter, groups)

        xgb_l2_smear_params = {
            **best_xgb_params,
            "n_estimators": 450,
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "enable_categorical": True,
            "random_state": SEED,
            "n_jobs": -1,
        }
        if cuda_available():
            xgb_l2_smear_params["device"] = "cuda"
        log_smear_xgb = make_pipeline(
            LogSmearingRegressor(
                estimator=factories["XGBRegressor"](**xgb_l2_smear_params),
                y_clip_quantile=0.995,
            ),
            num_cols,
            cat_cols,
            model_name="XGBRegressor",
            include_interactions=True,
            use_target_encoding=best_xgb_te,
            te_smoothing=100.0,
        )
        _eval_pipeline("LogXGB_L2_DuanSmearing", log_smear_xgb, X_train, y_train, splitter, groups)

        det_xgb = make_pipeline(
            DetrendedGBDTRegressor(
                numeric_cols=num_cols,
                categorical_cols=cat_cols,
                stage1_estimator=HuberRegressor(alpha=10.0, max_iter=1000),
                stage2_estimator=ChronologicalEarlyStoppingXGB(
                    numeric_cols=num_cols,
                    categorical_cols=cat_cols,
                    xgb_params=best_xgb_params,
                    val_fraction=0.15,
                    early_stopping_rounds=50,
                    include_interactions=True,
                    use_target_encoding=best_xgb_te,
                    te_smoothing=100.0,
                    y_clip_quantile=None,
                    refit_full=True,
                    random_state=SEED,
                ),
                stage2_name="ChronoXGB",
                include_interactions=True,
                y_clip_quantile=0.995,
            ),
            num_cols,
            cat_cols,
            model_name="DetrendedXGB",
        )
        _eval_pipeline("DetrendedXGB_ES_Huber", det_xgb, X_train, y_train, splitter, groups)

        # Nested outer-CV ensemble comparisons over diverse 4-model pool.
        _run_nested_ensemble_ablation(
            X_train,
            y_train,
            splitter,
            groups,
            base_estimators=[
                (
                    "xgb_es",
                    make_pipeline(
                        ChronologicalEarlyStoppingXGB(
                            numeric_cols=num_cols,
                            categorical_cols=cat_cols,
                            xgb_params=best_xgb_params,
                            val_fraction=0.15,
                            early_stopping_rounds=50,
                            include_interactions=True,
                            use_target_encoding=best_xgb_te,
                            te_smoothing=100.0,
                            refit_full=True,
                            random_state=SEED,
                        ),
                        num_cols,
                        cat_cols,
                        model_name="ChronoXGB",
                    ),
                ),
                ("lgbm_reg", lgbm_reg),
                ("huber_wins", huber_wins),
                ("mlp_128", mlp_128),
            ],
        )


def _run_nested_ensemble_ablation(
    X_train: Any,
    y_train: Any,
    splitter: ForwardChainingSplit,
    groups: np.ndarray,
    base_estimators: list[tuple[str, Any]],
) -> None:
    _header("BLOCK 3C-ENS: Strictly Nested Outer-CV Ensembles (XGB_ES+LGBM+HuberW+MLP128)")
    t0 = time.time()
    strategies = {
        "Ens4_VotingEqual": [],
        "Ens4_L1Simplex": [],
        "Ens4_HuberIntercept_W": [],
        "Ens4_RidgePosIntercept_W": [],
    }
    rmses: dict[str, list[float]] = {k: [] for k in strategies}

    for tr, va in splitter.split(X_train, y_train, groups):
        assert_disjoint_splits(groups[tr], groups[va], label_a="tr", label_b="va")
        X_tr, y_tr = X_train.iloc[tr], y_train.iloc[tr]
        X_va, y_va = X_train.iloc[va], y_train.iloc[va]

        oof_mat, valid = _compute_forward_chaining_oof(
            base_estimators, X_tr, y_tr, n_splits=3, seed=SEED
        )
        y_tr_arr = np.asarray(y_tr, dtype="float64")
        va_preds = np.column_stack(
            [
                np.asarray(clone(est).fit(X_tr, y_tr).predict(X_va), dtype="float64")
                for _, est in base_estimators
            ]
        )

        # 1. Equal voting
        p_vote = va_preds.mean(axis=1)
        m_v = regression_metrics(y_va, p_vote)
        strategies["Ens4_VotingEqual"].append(m_v["mae"])
        rmses["Ens4_VotingEqual"].append(m_v["rmse"])

        # 2. Fold-local L1 simplex blend
        w_l1 = _l1_simplex_weights(oof_mat[valid], y_tr_arr[valid])
        p_l1 = va_preds @ w_l1
        m_l1 = regression_metrics(y_va, p_l1)
        strategies["Ens4_L1Simplex"].append(m_l1["mae"])
        rmses["Ens4_L1Simplex"].append(m_l1["rmse"])

        # 3. Level-calibrated Huber with intercept & winsorization
        meta_h = WinsorizedTargetRegressor(
            HuberRegressor(alpha=10.0, fit_intercept=True, max_iter=1000),
            upper_quantile=0.995,
        ).fit(oof_mat[valid], y_tr_arr[valid])
        p_h = meta_h.predict(va_preds)
        m_h = regression_metrics(y_va, p_h)
        strategies["Ens4_HuberIntercept_W"].append(m_h["mae"])
        rmses["Ens4_HuberIntercept_W"].append(m_h["rmse"])

        # 4. Level-calibrated positive Ridge with intercept & winsorization
        meta_r = WinsorizedTargetRegressor(
            Ridge(alpha=100.0, positive=True, fit_intercept=True),
            upper_quantile=0.995,
        ).fit(oof_mat[valid], y_tr_arr[valid])
        p_r = meta_r.predict(va_preds)
        m_r = regression_metrics(y_va, p_r)
        strategies["Ens4_RidgePosIntercept_W"].append(m_r["mae"])
        rmses["Ens4_RidgePosIntercept_W"].append(m_r["rmse"])

    elapsed = time.time() - t0
    for name, fold_maes in strategies.items():
        folds_str = " ".join(f"{v:5.2f}" for v in fold_maes)
        print(
            f"{name:32s} | {np.mean(fold_maes):6.3f} +/- {np.std(fold_maes):5.3f} | "
            f"{folds_str:30s} | {'n/a':15s} | rmse={np.mean(rmses[name]):5.2f} | "
            f"{elapsed:5.1f}s"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Iteration 3 CV-only ablation.")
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
        f"Iteration 3 CV-Only Ablation | X_train={len(X_train)} | cuda={cuda_available()} | "
        "holdout=SEALED"
    )
    run_block_3a(X_train, y_train, num_cols, cat_cols, splitter, groups)
    _, best_xgb_info = run_block_3b(X_train, y_train, num_cols, cat_cols, splitter, groups)
    run_block_3c(X_train, y_train, num_cols, cat_cols, splitter, groups, best_xgb_info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
