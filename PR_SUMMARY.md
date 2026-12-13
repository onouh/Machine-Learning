# PR Summary: Leak-Free ADR Regression Promotion, Model Consolidation & Serving Cleanup

## Title & Objective

**Title:** Promote Leak-Free Log-Duan & Huber-Detrended ADR Regression Ensembles (`exp1_final_promoted`), Consolidate `regression/` + Neural Baseline, Fix `serving/` Lint, and Clean Repository

**Objective:** Consolidate all verified ADR regression models (including the `MLPRegressor` neural baseline and promoted Iteration 3–5 Log-Duan, Huber-Detrended, and robust Voting families) into `src/hotel_booking/regression/runner.py`, lock in the strictly leak-free chronological + near-duplicate group-disjoint evaluation benchmark (`exp1_final_promoted` vs. `exp0_baseline`), fix all pre-existing Ruff `E501` lint errors across `serving/` and `scripts/`, clean temporary ablation/sync artifacts, and verify the full test suite and leakage guards.

---

## Key Metric Improvements (`exp0_baseline` vs. `exp1_final_promoted`)

Evaluated under the locked protocol: **78,122** rows (`ADR > 0`), chronological holdout (`62,430` train `2015-07-01..2017-04-26` → `15,692` holdout `2017-04-27..2017-08-31`), and 5-fold forward-chaining, near-duplicate group-disjoint CV (primary selection metric: **CV MAE**, holdout scored once without ranking).

| Tier / Role | Experiment | Model (Stage / Pool) | CV MAE Mean ± Std | Holdout MAE | Holdout RMSE | Holdout R² | P95 Abs Error |
|---|---|---|---:|---:|---:|---:|---:|
| Baseline Best Overall | `exp0_baseline` | `VotingRegressor` (ensemble) | `14.4148 ± 2.4392` | `16.6697` | `23.516` | `0.6409` | `47.641` |
| Baseline Best Single | `exp0_baseline` | `XGBRegressor` (baseline) | `15.0018 ± 2.4776` | `16.3797` | `22.954` | `0.6579` | `45.924` |
| **Rank #1 CV (Promoted)** | `exp1_final_promoted` | **`TrimmedMeanVotingRegressor`** (`Pool C`, `trim_count=1`) | **`13.9865 ± 2.2787`** (`-0.4283`) | `15.9135` (`-0.7562`) | `22.547` | `0.6699` | `44.805` |
| **Recommended Deployment Artifact** | `exp1_final_promoted` | **`MedianVotingRegressor`** (`Pool B`) | **`14.0042 ± 2.0917`** (`-0.3475` std) | **`15.4493`** (`-1.2204`) | **`21.968`** | **`0.6866`** | **`43.518`** |
| Rank #3 CV Ensemble | `exp1_final_promoted` | `VotingRegressor` (`Pool B`) | `14.1843 ± 2.2838` | `15.3171` | `21.771` | `0.6922` | `42.735` |
| Best Single CV | `exp1_final_promoted` | `LogXGBRegressor` (baseline) | `14.3803 ± 2.2669` (`-0.6215`) | `17.3208` | `24.120` | `0.6222` | `47.113` |
| Low-Variance Detrended | `exp1_final_promoted` | `DetrendedLGBMRegressor` (baseline) | `14.7114 ± 1.8684` | `15.7437` | `22.029` | `0.6849` | `44.289` |
| Best Single Holdout | `exp1_final_promoted` | `DetrendedXGBPHubRegressor` (baseline) | `15.3060 ± 2.3707` | `14.4823` | `20.672` | `0.7225` | `40.037` |
| Neural Baseline | `exp1_final_promoted` | `MLPRegressor` (baseline, non-ensemble) | `19.2853 ± 2.6467` | `18.0453` | `23.755` | `0.6336` | `43.029` |

- **`Pool B` (`PROMOTED_POOL_B_NAMES`):** `LogXGBRegressor`, `LogXGBTE100Regressor`, `LogLGBMRegressor`, `DetrendedLGBMRegressor`, `DetrendedXGBRegressor`, `DetrendedXGBPHubRegressor`.
- **`Pool C` (`PROMOTED_POOL_C_NAMES`):** `LogXGBRegressor`, `LogXGBTE100Regressor`, `LogLGBMRegressor`, `DetrendedLGBMRegressor`, `DetrendedXGBRegressor`.
- **Drive Artifact Path:** `/content/drive/MyDrive/hotel_booking_runs/exp1_final_promoted`
- **Reproduction Command:**
  ```bash
  python colab_regression.py --stage all --n-trials 20 \
      --data-path /content/drive/MyDrive/hotel_booking/H2.csv \
      --output-root /content/drive/MyDrive/hotel_booking_runs/exp1_final_promoted
  ```
  *(Logged `exp1_final_promoted` Colab T4 run executed with `n_trials=3` per `colab_runs/exp1_final_promoted/run.log`.)*

---

## Data Leakage Audit & Guardrails Implemented

- **Strict Split & Group Isolation:** Chronological holdout split (`chronological_holdout_indices` / `split_data`) paired with 5-fold expanding-window `ForwardChainingSplit` and `near_duplicate_groups` disjointness assertions (`assert_disjoint_splits`) across every CV fold and inner OOF stacking/blending split.
- **Fold-Local Feature Engineering & Preprocessing:** `FeatureEngineeringTransformer` (cyclical calendar features, `log1p(LeadTime)`, booking-time ratios, categorical interactions), `FoldSafeTargetEncoder` (smoothed out-of-fold target encoding fit only inside training folds), `QuantileClipper`, `WinsorizedTargetRegressor`, and `LogTargetRegressor` (fold-local quantile clipping + Duan/L1/median calibration inside `.fit()`).
- **Neural Network Guardrails:** `MLPRegressor` in `available_model_factories()` uses `make_pipeline(..., model_name="MLPRegressor")` -> `FeatureEngineeringTransformer` + `build_linear_preprocessor` (fold-local median/constant imputation, `RobustScaler`, `StandardScaler` for `days_since_start`, `OneHotEncoder(min_frequency=50)`) and inner-fold `early_stopping=True` (`n_iter_no_change=5`) strictly inside `.fit()`. Kept out of `PROMOTED_POOL_A_NAMES`, `PROMOTED_POOL_B_NAMES`, and `PROMOTED_POOL_C_NAMES`.
- **Automated Leakage Guard Tests (`tests/test_leakage_guards.py`):** Verify `NotFittedError` before fit and after `clone()`, holdout/validation mutation canaries (confirming bit-identical fitted bounds and predictions when validation/holdout features or targets are poisoned), inner OOF isolation for `_ForwardChainingOOFStacking` and `ShrunkL1SimplexBlender`, `from_fitted` equivalence for `MedianVotingRegressor` / `TrimmedMeanVotingRegressor`, and neural pipeline + pool-exclusion checks (`test_mlp_regressor_unfitted_clone_canary_and_pool_exclusion`).

---

## Architecture & Code Consolidation

- **`src/hotel_booking/regression/runner.py` & `__init__.py`:**
  - Consolidated all existing models, Iteration 3–5 promoted wrappers (`LogTargetRegressor`, `DetrendedGBDTRegressor`, `WinsorizedTargetRegressor`, `ChronologicalEarlyStoppingXGB`, `TrendResidualRegressor`, `MedianVotingRegressor`, `TrimmedMeanVotingRegressor`, `ShrunkL1SimplexBlender`, `L1SimplexBlender`, `_ForwardChainingOOFStacking`), and `MLPRegressor` in one clean registry with cached fold-local base predictions in `run_ensembles`.
  - Pruned rejected experimental wrapper `LogDetrendedGBDTRegressor` from `runner.py` and `make_pipeline` after confirming zero references outside scratch scripts.
  - Added clean package exports (`__all__`) in `src/hotel_booking/regression/__init__.py`.
- **`src/hotel_booking/serving/` & `scripts/verify_experiments.py`:**
  - Included the `serving/` inference module (`__init__.py`, `discovery.py`, `loader.py`, `schemas.py`, `service.py`) and wrapped all pre-existing `E501` (`> 100` chars) lines in `serving/discovery.py:339`, `serving/schemas.py:230,418`, `serving/service.py:240`, and `scripts/verify_experiments.py` without changing runtime behavior.

---

## Verification Evidence

- **Ruff Lint (`.venv/bin/ruff check src/ tests/ scripts/ colab_regression.py`):** Exited `0` — `All checks passed!`.
- **Pytest Suite (`.venv/bin/pytest -q -rs`):** Exited `0` — `113 passed, 82 warnings in 359.65s (0:05:59)` (`0` failures, `0` skipped across the full suite including all 24 tests in `tests/test_leakage_guards.py`).
- **Colab `exp1_final_promoted` Run (`colab_runs/exp1_final_promoted/run.log`):**
  - `BASELINE ACCOUNTING: 19 passed, 0 failed out of 19 models`
  - `29` runs ranked (`19 baseline`, `5 optimized`, `5 ensemble`)
  - Export bundle: `/content/drive/MyDrive/hotel_booking_runs/exp1_final_promoted/hotel_booking_regression_20261212T234811Z.zip` (`13,163,972` bytes)
- **Colab Session Cleanup:** Verified `0` active sessions (`Active assignments: 0`, `Usage rate: 0.00/hr`, remaining balance `166.58` compute units).

---

## Cleanup & Artifact Checklist

- [x] Terminated active Colab GPU session (`Active assignments: 0`, `0.00/hr`).
- [x] Consolidated `src/hotel_booking/regression/runner.py` & `__init__.py`; retained `MLPRegressor` in baseline catalog and excluded it from `Pool A`/`B`/`C`.
- [x] Pruned dead experimental `LogDetrendedGBDTRegressor` and replaced its guard test with `test_mlp_regressor_unfitted_clone_canary_and_pool_exclusion`.
- [x] Removed one-off iteration ablation scripts (`scripts/cv_ablation_iter3.py`, `scripts/cv_ablation_iter4.py`, `scripts/cv_ablation_iter5.py`) while keeping reusable `scripts/cv_ablation.py`, `scripts/oof_error_analysis.py`, `scripts/regression_feature_audit.py`, and `scripts/verify_experiments.py`.
- [x] Updated `.gitignore` to ignore `repo_sync_iter*.tar.gz`, `*.tar.gz`, and `*.pid`.
- [x] Preserved locked benchmark artifacts under `colab_runs/exp0_baseline/reports/` and `colab_runs/exp1_final_promoted/reports/` untouched.
- [x] Fixed all `E501` lint errors in `src/hotel_booking/serving/` and `scripts/verify_experiments.py`.
- [x] Updated `README.md` and added `PR_SUMMARY.md`.
