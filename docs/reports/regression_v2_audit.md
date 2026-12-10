# Regression pipeline v2 — audit report

Branch: `regression-pipeline-v2-mae` (from `machine-learning-trial-error`).
Data: `data/raw/H2.csv` (79,330 rows; 63,638 training / 15,692 holdout after the
chronological split). Protocol unchanged: chronological, near-duplicate-grouped
holdout (`split_data`), forward-chaining group-disjoint CV
(`ForwardChainingSplit` + `assert_disjoint_splits`), selection = 5-fold CV MAE.

The zero-leakage invariants were not touched: the holdout split, the fold
protocol, the leakage columns (`IsCanceled`, `ReservationStatus`,
`ReservationStatusDate`, `BookingChanges`, `DaysInWaitingList`,
`AssignedRoomType`, `Company`) and the "fit every transform inside the fold"
rule all still hold.

---

## (a) Bugs fixed

| # | Bug | Fix | Location |
|---|---|---|---|
| 1 | LightGBM `subsample` was ignored (`bagging_freq=0`) | `subsample=0.8, subsample_freq=1` in the factory; `subsample_freq=1` in the search space | `regression/runner.py` `available_model_factories`, `TUNING_SPACES["LGBMRegressor"]` |
| 2 | XGBoost received pandas `category` columns without enabling native categoricals | `enable_categorical=True` in `xgb_defaults` (valid with `tree_method="hist"`, CPU and CUDA) | `runner.py` `available_model_factories` |
| 3 | `TrendResidualRegressor._design` sliced `values[:, 0]` (LeadTime-like) and put harmonics on a scaled index; no price-group terms; ridge instead of L1 | New reusable `DetrendedGBDTRegressor` looks up `days_since_start` and `doy_sin1/cos1/sin2/cos2` **by name**, one-hot encodes `ReservedRoomType` + `MarketSegment`, fits a Huber (L1-ish) trend, fits the native-categorical L1 GBDT on residuals, sums at predict. `TrendResidualRegressor` now subclasses it | `runner.py` |
| 4 | `run_optimization` ran a third identical 5-fold CV on the promoted config, and re-ran the default 5-fold even when the baseline already had it | Promoted score reuses `tuned_summary`/`default_summary`; with `use_pca=False` and `use_select_k=False`, the baseline 5-fold summary is reused (`baseline_cv_mae` + new `baseline_cv_metrics`) instead of re-running | `runner.py` `run_optimization` |
| 5 | Stacking refit every base 5 outer × 5 inner × k bases under outer CV; blending weights were fit once on full-train OOF and reused on folds | `_meta_forward_chain_evaluation` fits each base **once per outer fold**, fits the meta-learner and the L1 simplex weights only on outer-train OOF rows (whose OOF predictions come from earlier windows inside that prefix), and scores the outer block. New `WeightedBlendingRegressor` refits its weights in every `fit` (precomputed OOF is used only when the row count matches, i.e. the final refit) | `runner.py` `run_ensembles`, `_meta_forward_chain_evaluation`, `WeightedBlendingRegressor` |
| 6 | `--stage ensemble` forced a fresh tuning study | `do_optimize` no longer includes `"ensemble"`; the stage loads the best-by-CV configs from the store via `load_best_configs_from_store` (and falls back to baseline factories) | `runner.py` `run_regression_pipeline`, `load_best_configs_from_store` |
| 7 | Pipeline metadata said `rmse` | `PIPELINES[REGRESSION].primary_metric = "mae"` | `pipeline.py` |
| 8 | MLP best-epoch restore did not roll back BatchNorm running stats; `_sigmoid`/`_activation_grad`/dropout masks hardcoded float64 | `running_mean`/`running_var` added to `state_keys`; dtype follows `self.dtype` | `neural/mlp.py` `MLP.fit`, `_sigmoid`, `_activation_grad`, `_forward`, `_backward` |
| 9 | Neural experiments used a shuffled grouped holdout, grouped K-fold, RMSE objective, and fitted twice (train + holdout) | `split_train_holdout` uses `near_duplicate_groups` + `arrival_dates_from_features`; CV uses `ForwardChainingSplit`; search objective is `mae`; `fit_fold_model` fits once and applies the same preprocessor + model to both frames | `neural/experiments.py` |
| 10 | Colab loop marked all three stages done unconditionally | `planned_stages()` skips only checkpointed stages under `--resume`; `main()` marks a stage only after it returned runs; a fully resumed run refreshes reports from the store | `colab_regression.py` |
| 11 | (pre-existing, found by the test run) `BlockVarianceBalancer.fit` used `self.numeric` instead of `self.n_numeric` → `AttributeError` on every clustering run | Corrected attribute | `preprocessing/leakage.py` |
| 12 | (pre-existing) `QuantileTransformer(n_quantiles=1000)` warned on small folds; imputer warned on all-NaN rate columns; pandas `.dt.dayofyear`/`.weekday` deprecations | `AdaptiveQuantileTransformer` caps quantiles at fit time; rate columns default to 0.0 when no date history exists; `day_of_year`/`day_of_week` | `preprocessing/leakage.py` |
| 13 | (pre-existing) synthetic frames without arrival-date columns crashed the preprocessor, which named engineered columns the feature step had not emitted | The feature step always emits every engineered column (0.0 / `__MISSING__` fallback) | `preprocessing/leakage.py` `FeatureEngineeringTransformer.transform` |

Phase-2 additions kept:

- Booking-time features: `booking_month_sin/cos`, `booking_dayofweek`,
  `is_last_minute`, `is_early_bird`, `weekend_share`, `total_guests`
  (`Children` null-safe), `guests_x_meal`, `room_x_month`, `segment_x_channel`.
- Fold-fitted causal rate encoder for `(ReservedRoomType, ArrivalDateMonth)` and
  `(Agent)`: per-key expanding sum/count over **strictly earlier** arrival
  dates, smoothed toward the **past** global median (expanding median). No row
  sees its own date or a later one.
- `DetrendedGBDTRegressor` (works with HistGradientBoosting, XGBoost, LightGBM
  and CatBoost), `TailEarlyStoppingRegressor` (50–100 rounds on a chronological
  ~12% in-fold tail; HGB uses its internal `validation_fraction`), expanded
  GBDT spaces (ceilings 1500–2500), Optuna fold reporting +
  `MedianPruner` (the tuner already installs `MedianPruner`).
- `make_pipeline(include_engineered=...)`, `include_causal_rates=...`,
  `early_stopping=...`, `log_target=...` so the ablation can switch each.

---

## (b) Ablation — 5-fold forward-chaining CV MAE

Source: `scripts/regression_v2_ablation.py`, results in
`docs/reports/regression_v2_ablation.{csv,md}`. 12,000 training rows (whole
near-duplicate groups), full 15,692-row chronological holdout, HistGradientBoosting
L1 base, seed 42. Selection is CV MAE; the holdout is a generalisation check.

| Variant | CV MAE | CV std | Holdout MAE | Holdout RMSE | R² | Summer-2017 bias | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `features` (v2 default) | **17.156** | 4.360 | 19.699 | 27.173 | 0.5205 | +16.33 | 46.1 |
| `features_no_rates` | 17.303 | 4.351 | 19.058 | 26.372 | 0.5484 | +14.86 | 72.0 |
| `log1p` | 17.328 | 4.212 | 20.086 | 27.464 | 0.5102 | +16.58 | 49.7 |
| `detrended` | 18.146 | 4.437 | 20.522 | 27.709 | 0.5014 | +17.02 | 80.7 |
| `raw` (no feature step) | 18.739 | 4.082 | 19.812 | 27.398 | 0.5126 | +15.78 | 26.6 |
| `log1p_linear` | 19.085 | 5.328 | 16.943 | 23.416 | 0.6440 | +6.59 | 15.3 |

Decisions (selection by CV MAE only):

- **Engineered features: kept.** 18.739 → 17.156 (−1.58 MAE, −8.4%).
- **Causal rate encoder: kept.** 17.303 → 17.156 (−0.15 MAE). It lowers CV MAE;
  it slightly raises the holdout MAE and Summer-2017 bias, so its holdout
  behaviour is reported, not used to choose.
- **Detrended GBDT: not in the default path.** 18.146 vs 17.156. The class is
  implemented, tested and available (`DetrendedGBDTRegressor`,
  `TrendResidualRegressor`), but it does not improve CV MAE here.
- **log1p target: not enabled by default.** 17.328 vs 17.156 on the L1 GBDT.
  `log1p_linear` has the smallest Summer-2017 bias (+6.59 vs +16.33) and the
  best holdout MAE (16.943), but its CV MAE is much worse (19.085), so it is
  reported as the bias-reduction candidate rather than promoted.

### Full-data baseline, before vs after

Old numbers: committed `docs/reports/regression_summary.csv` (previous branch
run). New numbers: the baseline smoke run below (`/tmp/reg_v2_smoke`,
13/13 models passed). Selection metric only.

| Model | CV MAE before | CV MAE after | Δ |
|---|---:|---:|---:|
| CatBoostRegressor | 19.058 | **15.529** | −3.53 |
| HuberRegressor | — | 15.768 | — |
| LinearSVR | **17.186** | 16.833 | −0.35 |
| HistGradientBoosting | 17.946 | 17.342 | −0.60 |
| LGBMRegressor | 17.916 | 17.679 | −0.24 |
| Ridge | 33.629 | 17.757 | −15.87 |
| RandomForest | 17.273 | 18.567 | +1.29 |
| ExtraTrees | 20.522 | 18.931 | −1.59 |
| MLPRegressor | 18.732 | 19.508 | +0.78 |
| Lasso | 23.340 | 19.473 | −3.87 |
| ElasticNet | 23.171 | 20.307 | −2.86 |
| XGBRegressor | 18.315 | 26.663 | +8.35 |
| TrendResidualRegressor | — | 17.848 | — |

Best baseline CV MAE: 17.186 → **15.529** (−9.6%). Caveat: the old CSV predates
the native-categorical pipeline, so the XGB row is not a like-for-like
comparison; XGB's default config (learning rate 0.3, 200 rounds) is weak on this
data and its fold MAEs are 28/17/37/31/18 on the ablation sample. It is tuned in
the optimize stage, where the new search space and early stopping apply.
RandomForest/MLP regressing slightly is consistent with the extra engineered
columns; neither was the best baseline.

---

## (c) Summer 2017 signed bias (true − prediction)

Holdout window is April–September 2017. Positive bias = under-prediction.

Pipeline holdout diagnostics (best baseline by CV MAE: CatBoost,
holdout MAE 18.024, RMSE 25.068, R² 0.5919), from
`docs/reports/regression_holdout_diagnostics.md`:

| Arrival month | n | MAE | Signed bias |
|---|---:|---:|---:|
| April | 606 | 12.198 | +3.76 |
| May | 4,512 | 18.848 | +14.15 |
| June | 3,930 | 17.810 | +14.08 |
| July | 3,537 | 15.165 | +10.30 |
| August | 3,107 | 21.489 | +17.03 |

Ablation Summer 2017 (June–September 2017, n=10,574):

| Variant | Summer-2017 MAE | Signed bias |
|---|---:|---:|
| `log1p_linear` | 16.652 | **+6.59** |
| `features_no_rates` | 19.199 | +14.86 |
| `raw` | 19.966 | +15.78 |
| `features` | 20.145 | +16.33 |
| `log1p` | 20.237 | +16.58 |
| `detrended` | 20.722 | +17.02 |

The holdout is still under-predicted by ~10–17 ADR units in summer. The
log-target linear model halves that bias but is worse on CV MAE, so it cannot
be promoted under the CV-only rule. This is the honest state: the bias is
measured and reported, not fixed by touching the holdout.

---

## (d) Verification

| Check | Result |
|---|---|
| `ruff check .` | passes (exit 0). `experiments/**` has a documented per-file ignore for E402/E501 (standalone drivers that bootstrap `sys.path` and embed long report lines); package, tests and scripts are fully linted. CI's `ruff check src tests main.py app.py` passes. |
| `pytest -q` | **100 passed** in 408 s. Warnings left: sklearn `ConvergenceWarning`/HDBSCAN `FutureWarning` from the clustering tests' small synthetic fixtures (pre-existing, library-side). |
| Colab baseline smoke | `python colab_regression.py --stage baseline --quick --output-root /tmp/reg_v2_smoke --data-path data/raw/H2.csv`: **13 passed, 0 failed out of 13**, exit 0, wall ~18.2 min, export zip 1.1 MB. `LinearSVR` holdout MAE 17.306 (ceiling 18.47). |
| Leakage assertions | `ForwardChainingSplit` + `assert_disjoint_splits` still run on the holdout and every fold; `tests/test_regression_v2.py::test_causal_rate_encoder_uses_only_earlier_arrivals` and `..._never_reads_its_own_row` prove the encoder sees only strictly earlier arrival dates (including same-date rows). |
| Detrended GBDT | `test_detrended_gbdt_clone_fit_predict_and_extrapolate` (clone, fit, predict, forward extrapolation) and `test_trend_residual_regressor_uses_the_time_column_by_name`. |
| MLP BatchNorm | `test_batchnorm_running_stats_are_snapshotted_and_restored`, `test_best_epoch_restore_includes_batchnorm_statistics`. |
| Colab resume | `test_resume_plan_skips_only_completed_stages` (checkpoint names `baseline`, `optimized`, `ensemble`; only completed stages skipped). |
| Optimisation guard | `test_run_optimization_reuses_baseline_cv` asserts exactly one 5-fold CV call and `promotion="tuned"`. |
| Blending weights | `test_weighted_blending_refits_weights_per_fit` (weights follow the rows handed to each `fit`). |

### Compute changes (not end-to-end benchmarked)

The old code no longer exists unmodified on this branch, so before/after wall
clock for the full pipeline was not measured. What changed structurally:

- `run_optimization`: 3 full 5-fold CVs per tuned family → 1 when the baseline
  summary is reusable (2 otherwise: tuned guard only; the promoted score is
  reused). The final fit is still one fit on the training set.
- Ensembles: stacking under outer CV went from `5 outer × 5 inner × k` base
  refits to `k` OOF runs + `5 × k` outer-fold base fits shared by stacking and
  blending (k=3: 30 fits instead of 75).
- Blending weights are refit per fold instead of once on full-train OOF.
- Colab `--resume` skips completed stages, so a disconnect costs only the
  running stage.
- Measured baseline wall clock for 13 models: 1,089 s. Per-model training
  (CV + final fit): CatBoost 472 s, MLP 179 s, Huber 125 s, ExtraTrees 67 s,
  RF 44 s, LinearSVR 41 s, HGB 39 s, TrendResidual 26 s, ElasticNet 21 s,
  Ridge 15 s, XGB 14 s, LGBM 10 s, Lasso 10 s.

---

## (e) Git

Branch: `regression-pipeline-v2-mae`. Untracked/generated outputs are covered by
`.gitignore` (`mlflow.db*`, `mlartifacts/`, `*.joblib`, `*.zip`, `colab_runs/`).

```
$ git status --short
 M .gitignore
 M colab_regression.py
 M experiments/classification/run_classification.py
 M experiments/clustering/run_clustering.py
 M experiments/regression/run_regression.py
 M experiments/shared/contract.py
 M notebooks/colab_regression.ipynb
 M pyproject.toml
 M scripts/verify_experiments.py
 M src/hotel_booking/neural/experiments.py
 M src/hotel_booking/neural/mlp.py
 M src/hotel_booking/pipeline.py
 M src/hotel_booking/preprocessing/leakage.py
 M src/hotel_booking/regression/runner.py
?? docs/reports/regression_holdout_diagnostics.{csv,md}
?? docs/reports/regression_v2_ablation.{csv,md}
?? docs/reports/regression_v2_ablation_summer2017.csv
?? scripts/regression_v2_ablation.py
?? tests/test_regression_v2.py
```

The `experiments/*` and `scripts/verify_experiments.py` edits are lint/import
fixes plus removal of two unused variables; no behaviour change.

## Colab command (GPU runtime, Drive persistence)

```bash
python colab_regression.py --stage all --n-trials 40 --tune-top-k 5 \
    --resume \
    --data-path /content/drive/MyDrive/hotel_booking/H2.csv \
    --output-root /content/drive/MyDrive/hotel_booking_runs/run-001
```

Run it again after a disconnect: completed stages are skipped, their promoted
configs are read from `mlflow.db` + `mlartifacts/`, and the remaining stage
continues. The notebook
(`notebooks/colab_regression.ipynb`) does the clone/branch checkout, dependency
install, Drive mount and passes `--resume`.
