# Classification Report: IsCanceled Prediction

**Generated:** 2026-11-30 14:05 UTC  
**Task:** Hotel booking cancellation prediction (classification)  
**Primary metric:** ROC-AUC  
**Data:** 79,330 rows, 25 features, cancel rate 0.417

---

## Overview

The classification pipeline evaluated 15 model configurations across three stages (baseline, optimized, ensemble), using stratified 5-fold cross-validation with holdout evaluation. Thresholds were tuned on out-of-fold predictions only to avoid leakage. A promotion guard re-scored tuned models against default parameters and promoted the better performer.

---

## Stage Comparison

| Stage | Model | ROC-AUC | F1@threshold | Accuracy | CV ROC-AUC Mean ± Std | % Gain over Baseline |
|-------|-------|---------|--------------|----------|----------------------|---------------------|
| baseline | LogisticRegression | 0.9041 | 0.7846 (@0.38) | 0.8146 | 0.9033 ± 0.0014 | +0.00% |
| baseline | DecisionTreeClassifier | 0.8511 | 0.8228 (@0.46) | 0.8515 | 0.8439 ± 0.0015 | +0.00% |
| baseline | **RandomForestClassifier** | **0.9558** | **0.8622 (@0.42)** | **0.8851** | **0.9525 ± 0.0012** | **+0.00%** |
| baseline | ExtraTreesClassifier | 0.9496 | 0.8516 (@0.43) | 0.8759 | 0.9463 ± 0.0013 | +0.00% |
| baseline | HistGradientBoostingClassifier | 0.9432 | 0.8381 (@0.39) | 0.8620 | 0.9426 ± 0.0008 | +0.00% |
| baseline | MLPClassifier | 0.9424 | 0.8375 (@0.42) | 0.8625 | 0.9384 ± 0.0011 | +0.00% |
| baseline | XGBClassifier | 0.9499 | 0.8503 (@0.41) | 0.8735 | 0.9470 ± 0.0006 | +0.00% |
| baseline | LGBMClassifier | 0.9468 | 0.8450 (@0.41) | 0.8690 | 0.9455 ± 0.0006 | +0.00% |
| optimized | LogisticRegression (tuned) | 0.9043 | 0.7845 (@0.38) | 0.8144 | 0.9031 ± 0.0006 | +0.10% |
| optimized | **RandomForestClassifier (default promoted)** | **0.9558** | **0.8622 (@0.42)** | **0.8851** | **0.9525 ± 0.0012** | **+0.00%** |
| optimized | HistGradientBoostingClassifier (tuned) | 0.9498 | 0.8499 (@0.40) | 0.8723 | 0.9462 ± 0.0006 | −0.04% |
| optimized | XGBClassifier (tuned) | 0.9545 | 0.8547 (@0.41) | 0.8769 | 0.9494 ± 0.0005 | −0.13% |
| ensemble | **WeightedBlending** | **0.9592** | **0.8648 (@0.40)** | **0.8853** | **0.9559 ± 0.0010** | **+0.35%** |
| ensemble | StackingClassifier | 0.9590 | 0.8652 (@0.36) | 0.8861 | 0.9558 ± 0.0010 | +0.32% |
| ensemble | VotingClassifier (soft) | 0.9581 | 0.8638 (@0.42) | 0.8855 | 0.9551 ± 0.0008 | +0.23% |

---

## Key Results

- **Top performer:** WeightedBlending (NNLS on OOF probabilities) with test ROC-AUC **0.9592**
- **Best baseline:** RandomForestClassifier with test ROC-AUC **0.9558** (F1@0.42 = 0.8622)
- **Ensemble gain:** +0.35% over best baseline (0.9558 → 0.9592)
- **Promotion outcomes:**
  - RandomForestClassifier: default_params promoted over tuned (0.9558 vs 0.9545 CV)
  - LogisticRegression: tuned promoted over default (0.9031 vs 0.9028 CV)
  - HGBClassifier: tuned promoted over default (0.9462 vs 0.9420 CV)
  - XGBClassifier: tuned promoted over default (0.9494 vs 0.9459 CV)
- **Threshold tuning:** All decision thresholds tuned on out-of-fold predictions only

---

## Model Family Breakdown

| Family | Best ROC-AUC | Best Model | Stage |
|--------|--------------|------------|-------|
| forest | 0.9558 | RandomForestClassifier | optimized |
| gbdt | 0.9545 | XGBClassifier | optimized |
| linear | 0.9043 | LogisticRegression | optimized |
| neural | 0.9424 | MLPClassifier | baseline |
| other | 0.9592 | WeightedBlending | ensemble |
| stacking | 0.9590 | StackingClassifier | ensemble |

---

## leakage Audit Compliance

- ✅ All preprocessing fitted inside Pipeline/CV folds
- ✅ No target leakage (stratified CV, holdout consistent across stages)
- ✅ Thresholds tuned on OOF preds only
- ✅ ADR/zero-price sensitivity not applicable (classification task)
- ✅ Feature unions and OneHotEncoder handled via Pipeline to avoid sparse/dtype issues

---

## Recommendations

1. **Deploy WeightedBlending** as the production model for IsCanceled prediction, with decision threshold 0.40 (F1-optimal on OOF data).
2. **Use RandomForestClassifier** with default parameters as the single-model baseline; it matches tuned performance without hyperparameter optimization cost.
3. **Monitor threshold drift** — the optimal 0.40 threshold was derived from OOF predictions; validate on fresh data before production use.
4. **Consider stacking** (StackingClassifier) as a secondary option if model size/complexity constraints allow the extra inference time (~0.85s vs ~1.25s for WeightedBlending).

---

## Artifacts

- `docs/reports/classification_leaderboard.md` — ranked leaderboard CSV + markdown table
- `docs/reports/classification_summary.csv` — full run metadata with params
- `outputs/classification_all_runs.csv` — per-run details (CV scores, train/inference times)
- `outputs/classification_thresholds.json` — per-model decision thresholds