"""Standalone local ablation driver (v3)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from sklearn.base import clone

from hotel_booking.preprocessing.leakage import (
    ForwardChainingSplit,
    arrival_dates_from_features,
)
from hotel_booking.regression import runner as reg


def cv_of(pipeline, X, y, groups, splits=None):
    """5-fold forward-chaining CV MAE (mean, std) via the runner helper."""
    summary, oof = reg.cross_validate_pipeline(
        pipeline, X, y, n_splits=5, seed=reg.SEED, groups=groups, splits=splits
    )
    return float(summary["mae_cv_mean"]), float(summary["mae_cv_std"]), oof


def main() -> int:
    started = time.time()
    X, y, feature_cols = reg.load_and_prepare_data("data/raw/H2.csv", drop_zero_adr=True)
    X_train, _X_test, y_train, _y_test = reg.split_data(X, y, seed=reg.SEED)
    groups = reg.train_groups(X, X_train)
    numeric_cols, categorical_cols = reg.split_feature_types(X_train, feature_cols)
    factories = reg.available_model_factories()
    dates = arrival_dates_from_features(X_train)
    all_splits = list(ForwardChainingSplit(dates, n_splits=5).split(X_train, y_train, groups))
    tuning_splits = all_splits[-3:]
    print(f"train rows={len(X_train)} 5-fold splits={len(all_splits)} "
          f"tuning(last3) folds val sizes={[len(v) for _, v in tuning_splits]}", flush=True)

    results: dict[str, dict] = {}

    def run(label, pipe):
        t0 = time.time()
        try:
            mean, std, oof = cv_of(pipe, X_train, y_train, groups)
            results[label] = {"mae_mean": mean, "mae_std": std, "sec": time.time() - t0}
            print(f"{label:42s} CV MAE {mean:.3f} ± {std:.3f}  ({time.time()-t0:.0f}s)", flush=True)
            return oof
        except Exception as exc:
            results[label] = {"error": str(exc)}
            print(f"{label}: FAILED {exc}", flush=True)
            return None

    def pipe_xgb(variant_kwargs, **kw):
        model = factories["XGBRegressor"](**kw)
        return reg.make_pipeline(model, numeric_cols, categorical_cols,
                                 model_name="XGBRegressor", **variant_kwargs)

    def pipe_lgbm(variant_kwargs, **kw):
        model = factories["LGBMRegressor"](**kw)
        return reg.make_pipeline(model, numeric_cols, categorical_cols,
                                 model_name="LGBMRegressor", **variant_kwargs)

    # --- Upgrade 1: XGB / LGBM variants -------------------------------------
    # A: current v2 (native cat + all interactions, old defaults)
    run("XGB A native+interactions(old defaults)",
        pipe_xgb({"drop_high_cardinality": False},
                 n_estimators=200, max_cat_to_onehot=4, max_cat_threshold=32,
                 min_child_weight=1, reg_lambda=1.0))
    # B: native cat, no interactions, safer defaults (proposed default)
    run("XGB B native no-interactions(safe defaults)",
        pipe_xgb({"drop_high_cardinality": True}))
    # C: one-hot linear path, all non-string engineered features
    run("XGB C linear one-hot(min_freq=50)",
        pipe_xgb({"preprocessor_kind": "linear"}))
    # LGBM A/B/C analogs
    run("LGBM A native+interactions(old defaults)",
        pipe_lgbm({"drop_high_cardinality": False},
                  min_child_samples=20, reg_lambda=0.0))
    run("LGBM B native no-interactions(safe defaults)",
        pipe_lgbm({"drop_high_cardinality": True}))
    run("LGBM C linear one-hot(min_freq=50)",
        pipe_lgbm({"preprocessor_kind": "linear"}))

    # --- Upgrade 2: neural + LogHuber ---------------------------------------
    def pipe(name, **kw):
        m = factories[name](**kw)
        return reg.make_pipeline(m, numeric_cols, categorical_cols, model_name=name)

    run("MLPRegressor regularized(alpha=1.0)", pipe("MLPRegressor"))
    run("LogHuberRegressor", pipe("LogHuberRegressor"))
    run("HuberRegressor (reference)", pipe("HuberRegressor"))
    run("HuberMLP raw target", pipe("HuberMLPRegressor", log_target=False))
    run("HuberMLP log1p target", pipe("HuberMLPRegressor", log_target=True))

    # --- CatBoost reference (keeps interactions) ----------------------------
    run("CatBoostRegressor (reference)",
        reg.make_pipeline(factories["CatBoostRegressor"](), numeric_cols, categorical_cols,
                          model_name="CatBoostRegressor"))

    # --- Tuning-fold alignment check (Ridge, cheap) -------------------------
    ridge = reg.make_pipeline(factories["Ridge"](), numeric_cols, categorical_cols,
                              model_name="Ridge")
    full_mean, full_std, _ = cv_of(ridge, X_train, y_train, groups)
    tune_mean, tune_std, _ = cv_of(clone(ridge), X_train, y_train, groups, splits=tuning_splits)
    results["Ridge 5fold"] = {"mae_mean": full_mean, "mae_std": full_std}
    results["Ridge aligned tuning(last3)"] = {"mae_mean": tune_mean, "mae_std": tune_std}
    print(f"Ridge 5-fold {full_mean:.3f}±{full_std:.3f} | aligned last-3 "
          f"{tune_mean:.3f}±{tune_std:.3f}", flush=True)

    # --- Upgrade 3: ensembles on top diverse bases --------------------------
    # Choose bases by CV (train only): CatBoost, Huber, LogHuber/MLP best.
    cands = {}
    for label, name in [("CatBoost", "CatBoostRegressor"), ("Huber", "HuberRegressor"),
                        ("LogHuber", "LogHuberRegressor"), ("MLP", "MLPRegressor")]:
        if label in results and "mae_mean" in results[label]:
            cands[label] = results[label]["mae_mean"]
    # order by CV MAE, take top-3 diverse-ish (CatBoost + best two others)
    ordered = sorted(cands.items(), key=lambda kv: kv[1])
    print("ensemble base candidates (train CV):", ordered, flush=True)
    base_names = [n for n, _ in ordered[:3]]
    if "CatBoostRegressor" not in base_names and "CatBoost" in cands:
        base_names = (
            (base_names[:2] + ["CatBoost"])
            if len(base_names) >= 2
            else base_names + ["CatBoost"]
        )
    name_map = {"CatBoost": "CatBoostRegressor", "Huber": "HuberRegressor",
                "LogHuber": "LogHuberRegressor", "MLP": "MLPRegressor"}
    bases = []
    for label in base_names:
        real = name_map[label]
        bases.append((real, reg.make_pipeline(factories[real](), numeric_cols,
                                              categorical_cols, model_name=real)))
    print("bases:", [b[0] for b in bases], flush=True)

    # OOF matrix once (forward chaining, group-disjoint)
    oof_matrix = reg._forward_chain_oof_matrix(bases, X_train, y_train, 5, reg.SEED, groups=groups)
    valid = np.isfinite(oof_matrix).all(axis=1) & np.isfinite(np.asarray(y_train, dtype=float))
    target = np.asarray(y_train, dtype=float)
    print(f"OOF valid rows {int(valid.sum())}/{len(target)}", flush=True)

    # Voting CV
    from sklearn.ensemble import VotingRegressor
    vote_pipe = VotingRegressor(estimators=[(n, clone(p)) for n, p in bases], n_jobs=1)
    vmean, vstd, _ = cv_of(vote_pipe, X_train, y_train, groups)
    results["VotingRegressor"] = {"mae_mean": vmean, "mae_std": vstd}
    print(f"VotingRegressor CV {vmean:.3f}±{vstd:.3f}", flush=True)

    # Meta (stacking Ridge-positive + regularized blending) in-fold evaluation
    meta_summaries, _ = reg._meta_forward_chain_evaluation(
        bases, X_train, y_train, 5, reg.SEED, groups, oof_matrix, valid,
        reg._make_stacking_meta_learner(),
    )
    for key in ("StackingRegressor", "WeightedBlending"):
        s = meta_summaries[key]
        results[f"Ensemble {key}"] = {
            "mae_mean": float(s["mae_cv_mean"]),
            "mae_std": float(s["mae_cv_std"]),
        }
        print(f"{key} CV {s['mae_cv_mean']:.3f}±{s['mae_cv_std']:.3f}", flush=True)

    # In-sample sanity: fixed stacking fitted on full train
    stacking = reg._ForwardChainingOOFStacking(
        estimators=[(n, clone(p)) for n, p in bases],
        final_estimator=reg._make_stacking_meta_learner(),
        n_splits=5, seed=reg.SEED, groups=groups,
        oof_matrix=oof_matrix, oof_valid_mask=valid,
    )
    fit_predict = stacking.fit(X_train, y_train)
    coef = np.asarray(fit_predict.final_estimator_.coef_, dtype=float).ravel()
    in_pred = np.asarray(fit_predict.predict(X_train), dtype=float)
    in_mae = float(np.mean(np.abs(target - in_pred)))
    base_in = []
    for _n, est in fit_predict.estimators_:
        bp = np.asarray(est.predict(X_train), dtype=float)
        base_in.append(float(np.mean(np.abs(target - bp))))
    results["Stacking in-sample"] = {
        "mae": in_mae, "coef": [float(c) for c in coef],
        "base_in_sample_mae": base_in,
        "max_base_plus1": max(base_in) + 1.0,
        "bounded_ok": bool(in_mae <= max(base_in) + 1.0),
        "nonnegative_ok": bool((coef >= -1e-12).all()),
    }
    weights = reg._l1_simplex_weights(oof_matrix, target)
    results["Blending weights(full-train OOF, reporting)"] = [float(w) for w in weights]
    print(f"Stacking in-sample MAE {in_mae:.3f} bases {base_in} coef {coef} "
          f"blending weights {weights}", flush=True)

    out = {
        "train_rows": int(len(X_train)),
        "elapsed_sec": round(time.time() - started, 1),
        "results": results,
    }
    Path("/tmp/reg_v3_ablation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved /tmp/reg_v3_ablation.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
