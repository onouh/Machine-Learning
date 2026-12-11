# Regression v3 Ablation — Local 5-Fold Forward-Chaining CV

Branch: `regression-pipeline-v2-mae` (uncommitted working-tree changes).
Data: `data/raw/H2.csv`, train split only (62,430 rows; the chronological
holdout was never scored, fitted on, or tuned on). Every number below is
mean ± std MAE over the 5-fold `ForwardChainingSplit`, fitted strictly
inside each fold (group-disjoint near duplicates, chronological blocks).

Driver: `scripts/regression_v3_ablation.py` (+ `/tmp/v3_ens.py` for the
ensemble tail, run after a duplicate-kwarg crash in the first driver).

## Upgrade 1 — XGB / LGBM variants

| Model | Variant | CV MAE |
|---|---|---|
| XGB | A native + interactions, old defaults | 26.570 ± 12.583 |
| XGB | B native, no interactions, safe defaults | 18.723 ± 4.669 |
| XGB | **C linear one-hot (promoted)** | **18.166 ± 4.365** |
| LGBM | **A native + interactions, old defaults (promoted)** | **17.679 ± 3.134** |
| LGBM | A2 native + interactions, safe defaults (deconfounding) | 18.280 ± 3.439 |
| LGBM | B native, no interactions, safe defaults | 18.220 ± 5.329 |
| LGBM | C linear one-hot | 18.382 ± 4.824 |

Notes:

- XGB A reproduces the v2 collapse locally (26.570 vs run-v2-prod 26.069).
  Promoted default: **XGB → Variant C** (`preprocessor_kind="linear"` routing
  in `make_pipeline`, interactions dropped). XGB factory defaults kept the
  Variant B safe params (`max_cat_to_onehot=16`, `max_cat_threshold=8`,
  `min_child_weight=10`, `reg_lambda=5.0`) — inert on the linear path, but
  registered for tuning.
- LGBM's win was initially confounded (Variant A had old defaults, B had
  safe ones). The deconfounding run A2 (Variant A routing + safe defaults)
  scored 18.280 — so the **old defaults**
  (`min_child_samples=20`, `reg_lambda=0.0`), not the routing, drive the
  win. Promoted default: **LGBM → Variant A with old defaults**; tuning
  space still admits safe values.
- CatBoost neural-path interactions kept unchanged; local reference
  16.092 ± 4.185 (v2 prod 15.529 — different machine/defaults; not degraded
  by this change).

## Upgrade 2 — Neural / LogHuber (target < 16.5: **not met**)

| Config | CV MAE |
|---|---|
| HuberRegressor (reference) | 15.768 ± 2.211 |
| HuberMLP raw target | 19.628 ± 4.459 |
| HuberMLP log1p target (promoted registry default) | 18.349 ± 3.626 |
| MLPRegressor regularized (alpha=1.0, early stopping) | 23.175 ± 12.744 |
| LogMLPRegressor (log1p sklearn MLP) | 36.484 ± 36.285 |
| LogHuberRegressor (log1p Huber) | 24.173 ± 17.998 |

Honest result: **no neural or LogHuber config reached the < 16.5 target**
(best is HuberMLP-log at 18.349, still well above Huber 15.768 and CatBoost
16.092). None is promoted as a leader; they remain registered and tunable
(`TUNING_ORDER` includes them) because the promotion guard only ever
promotes on CV, so a bad config cannot displace Huber/CatBoost. The log
form is the HuberMLP registry default because raw-target training is
scale-broken (synthetic MAE 87.04 raw vs 8.37 log; real CV 19.628 vs
18.349). `LogHuberRegressor` is registered and ablated; standalone it is
poor (24.173) and the log transform hurts the early folds.

## Upgrade 3 — Ensembles (non-negative Ridge meta, regularized blending)

Bases (fixed diverse set): CatBoost, Huber, HuberMLP(log).
OOF valid rows: 52,018 / 62,430 (first forward block has no OOF prediction).

| Ensemble | CV MAE |
|---|---|
| WeightedBlending (regularized) | **15.220 ± 3.397** |
| VotingRegressor (equal weight) | 15.571 ± 2.955 |
| StackingRegressor (Ridge positive, alpha=10, no intercept) | 17.560 ± 6.244 |

- Blending weights: `[0.357, 0.543, 0.100]` — the floor (0.10) binds on the
  weakest base, shrinkage keeps weights off the simplex corners. The
  regularized blending now beats equal-weight voting, reversing the
  run-v2-prod ordering (15.686 vs 15.160).
- Stacking in-sample sanity (was 26.210 in v2): **fixed**. In-sample MAE
  10.901 ≤ max base in-sample (13.228), meta coefficients non-negative
  `[0.306, 0.686, 0.046]` (`bounded_ok=true`, `nonnegative_ok=true`).
  CV stacking (17.560) still does not beat blending/voting — reported as-is.
- `ENSEMBLE_CV_MARGIN = 1.5`, `k=4` diverse bases admitted by CV MAE only.

## Upgrade 4 — Aligned tuning folds

`tuning_folds` now scores trials on `splits[-tuning_folds:]` of the exact
5-fold forward-chaining splitter (same training windows as CV).

Ridge check: 5-fold 17.757 ± 3.616 vs aligned last-3 15.118 ± 1.537 —
the tuning signal no longer averages over the tiny, unrepresentative
first folds. Chronological + group-disjoint asserted in tests.

## CatBoost

Factory: `thread_count=-1`, `border_count=128`, `loss_function=MAE`.
GPU only if `_catboost_gpu_works()` probe fits cleanly — probe returns
False locally (no CUDA), so CPU multithreaded path stays the default.
Tuning space narrowed around baseline exactly as specified; tail early
stopping not applied to CatBoost (unchanged).

## Zero-leakage confirmation

- `split_data`, `ForwardChainingSplit`, `assert_disjoint_splits` unchanged.
- All preprocessors, causal rates, target transforms, and both meta-fit
  paths are fit inside each fold; ensemble weights/base fits reuse only
  in-fold OOF rows.
- Selection on 5-fold forward-chaining CV MAE only; holdout never touched
  in the ablation. Leakage columns remain excluded by
  `get_feature_columns`/`EXCLUDED_FEATURES`.

## Reproduce

```bash
.venv/bin/python scripts/regression_v3_ablation.py   # parts 1-2 (+ ensemble tail)
.venv/bin/python -m pytest tests/test_regression_v3.py -q
```

Python 3.13 compatibility: `from __future__ import annotations` in the new
module code; NumPy MLP backend needs no torch (torch absent locally, probe
falls back cleanly); the same code path runs on Colab Python 3.13.
