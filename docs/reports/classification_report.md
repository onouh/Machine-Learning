# Classification Report: IsCanceled Prediction

**Generated:** 2026-12-04 03:36 UTC  
**Task:** Hotel booking cancellation prediction (classification)  
**Primary metric:** ROC-AUC  
**Data:** 79,330 rows, 25 features, cancel rate 0.4173

---

## Overview

The classification pipeline evaluated 16 model configurations across three stages (baseline, optimized, ensemble), using 5-fold cross-validation with holdout evaluation. Thresholds were tuned on out-of-fold predictions only to avoid leakage. A promotion guard re-scored tuned models against default parameters and promoted the better performer.

---

## Validation split: duplicate-grouped

The H2 export contains **25,902 exact duplicate rows** (same feature vector) covering **51,888 distinct feature-row groups**, with the largest group holding 138 rows. A row-level split would place identical bookings on both sides of the split, so both the CV folds and the holdout are built on duplicate groups:

- **Folds:** `StratifiedGroupKFold` over `leakage.duplicate_groups(...)`; a group never spans a train/validation boundary, and stratification keeps the cancel rate balanced per fold.
- **Holdout:** a group-aware 20% split — 63,463 train / 15,867 test rows, **zero shared groups** between the two sides (cancel rate 0.4173 on both).

The trained models are identical in shape to the previous row-level runs, but every score below is measured on unseen bookings rather than on memorised duplicates, so the numbers are systematically lower than the earlier (leaking) report. The ensemble stacker also uses a **shuffled** inner 3-fold splitter: the training frame arrives in raw CSV order, and an unshuffled inner split produced a degenerate meta-model (0.8275 test ROC-AUC) because its meta-features came from contiguous, distribution-shifted blocks.

---

## Stage Comparison

| Stage | Model | ROC-AUC | F1@threshold | Accuracy | CV ROC-AUC Mean ± Std |
|-------|-------|---------|--------------|----------|----------------------|
| baseline | LogisticRegression | 0.9019 | 0.7822 (@0.35) | 0.8035 | 0.8957 ± 0.0038 |
| baseline | DecisionTreeClassifier | 0.8117 | 0.7778 (@0.51) | 0.8141 | 0.8107 ± 0.0025 |
| baseline | RandomForestClassifier | 0.9371 | 0.8301 (@0.38) | 0.8532 | 0.9302 ± 0.0040 |
| baseline | ExtraTreesClassifier | 0.9269 | 0.8150 (@0.36) | 0.8367 | 0.9198 ± 0.0049 |
| baseline | HistGradientBoostingClassifier | 0.9350 | 0.8151 (@0.36) | 0.8365 | 0.9357 ± 0.0025 |
| baseline | MLPClassifier | 0.9310 | 0.8147 (@0.44) | 0.8438 | 0.9267 ± 0.0039 |
| baseline | XGBClassifier | 0.9395 | 0.8332 (@0.41) | 0.8581 | 0.9370 ± 0.0020 |
| baseline | LGBMClassifier | 0.9374 | 0.8229 (@0.39) | 0.8475 | 0.9369 ± 0.0023 |
| optimized | LogisticRegression (tuned) | 0.9018 | 0.7804 (@0.33) | 0.7990 | 0.8956 ± 0.0037 |
| optimized | RandomForestClassifier (tuned) | 0.9386 | 0.8272 (@0.41) | 0.8532 | 0.9361 ± 0.0020 |
| optimized | ExtraTreesClassifier (tuned) | 0.9385 | 0.8270 (@0.38) | 0.8487 | 0.9351 ± 0.0034 |
| optimized | HistGradientBoostingClassifier (default promoted) | 0.9350 | 0.8151 (@0.36) | 0.8365 | 0.9357 ± 0.0025 |
| optimized | XGBClassifier (tuned) | 0.9409 | 0.8315 (@0.39) | 0.8542 | 0.9362 ± 0.0027 |
| ensemble | **StackingClassifier** | **0.9417** | **0.8336 (@0.39)** | **0.8593** | **0.9386 ± 0.0023** |
| ensemble | WeightedBlending | 0.9416 | 0.8342 (@0.38) | 0.8556 | 0.9392 ± 0.0023 |
| ensemble | VotingClassifier (soft) | 0.9410 | 0.8326 (@0.40) | 0.8565 | 0.9393 ± 0.0022 |

---

## Key Results

- **Top performer:** StackingClassifier with test ROC-AUC **0.9417** — but the three ensembles are inside each other's noise band (0.9410–0.9417 test; WeightedBlending has the best CV, 0.9392)
- **Best baseline:** XGBClassifier with test ROC-AUC **0.9395** (F1@0.41 = 0.8332)
- **Best tuned single model:** XGBClassifier with test ROC-AUC **0.9409** (CV 0.9362)
- **Ensemble gain:** +0.08 pp over the best tuned single model (0.9409 → 0.9417) — statistically indistinguishable from zero at these fold spreads
- **Promotion outcomes:**
  - LogisticRegression: tuned promoted (CV 0.8950 vs 0.8950 default)
  - RandomForestClassifier: tuned promoted (CV 0.9340 vs 0.9290 default)
  - ExtraTreesClassifier: tuned promoted (CV 0.9342 vs 0.9185 default)
  - HistGradientBoostingClassifier: default_params promoted (CV 0.9318 tuned vs 0.9326 default)
  - XGBClassifier: tuned promoted (CV 0.9357 vs 0.9339 default)
- **Threshold tuning:** All decision thresholds tuned on out-of-fold predictions only

---

## Model Family Breakdown

| Family | Best ROC-AUC | Best Model | Stage |
|--------|--------------|------------|-------|
| forest | 0.9386 | RandomForestClassifier | optimized |
| gbdt | 0.9409 | XGBClassifier | optimized |
| linear | 0.9018 | LogisticRegression | optimized |
| neural | 0.9310 | MLPClassifier | baseline |
| other | 0.9416 | WeightedBlending | ensemble |
| stacking | 0.9417 | StackingClassifier | ensemble |

---

## leakage Audit Compliance

- ✅ All preprocessing fitted inside Pipeline/CV folds
- ✅ No target leakage (duplicate-grouped CV, group-aware holdout consistent across stages)
- ✅ Thresholds tuned on OOF preds only
- ✅ ADR/zero-price sensitivity not applicable (classification task)
- ✅ Feature unions and OneHotEncoder handled via Pipeline to avoid sparse/dtype issues

---

## Recommendations

1. **Deploy XGBClassifier (tuned)** as the production model: 0.9409 test / 0.9362 CV for a 0.37 s inference time, versus 1.26 s for StackingClassifier and 2.30 s for WeightedBlending, which buy at most +0.08 pp.
2. **Keep the ensemble rows as a reference**, not a default — the three ensemble variants are within noise of tuned XGB and each other.
3. **Monitor threshold drift** — thresholds are OOF-optimal (0.38–0.41 for the tree models); validate on fresh data before production use.
4. **Treat absolute scores as the post-deduplication baseline.** They are 1.5–2 pp below the earlier row-level-split report, which is the expected cost of honest evaluation, not a regression in model quality.

---

## Artifacts

- `docs/reports/classification_leaderboard.md` — ranked leaderboard CSV + markdown table
- `docs/reports/classification_summary.csv` — full run metadata with params
- `outputs/classification_all_runs.csv` — per-run details (CV scores, train/inference times)
- `outputs/classification_thresholds.json` — per-model decision thresholds

## Reproduce

```bash
python main.py run --task classification --n-trials 8 --timeout 120
```
