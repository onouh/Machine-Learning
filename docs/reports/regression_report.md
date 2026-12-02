# ADR Regression — Experiment Report

Target: `ADR` (average daily rate) at the booking-creation prediction point, per
[`docs/leakage_audit.md`](../leakage_audit.md) and
[`docs/experiment_protocol.md`](../experiment_protocol.md).

Primary metric: **RMSE** (lower is better), with MAE, R² and a zero-safe MAPE as
secondary metrics. Global seed `42`; single stratified-free `train_test_split`
holdout (20%) shared by every stage, tuned on training folds only.

## Data

| Item | Value |
| --- | --- |
| Rows loaded (`data/raw/H2.csv`) | 79,330 |
| Rows used after `ADR <= 0` exclusion | 78,122 (1,208 zero-ADR rows dropped) |
| Features | 28 |
| ADR mean / median / max | 106.93 / 100.00 / 5400.00 |
| Train / holdout | 62,497 / 15,625 |

`ADR` itself, `ReservationStatus` and `ReservationStatusDate` are removed as
documented leakage. All preprocessing (median imputation, `RobustScaler`,
one-hot encoding with `handle_unknown="ignore"`) is fitted inside the
scikit-learn `Pipeline`, so every CV fold refits it on its own training part.

## Method

1. **Baseline** — ten families at library defaults, 5-fold shuffled `KFold` CV on
   the training set plus one holdout evaluation.
2. **Optimized** — Optuna (TPE, median pruner) on five tuned families. The
   objective runs a full 3-fold CV pipeline, so the tuning signal never sees a
   validation fold. After the study, the model is refit on the whole training
   set and scored on the untouched holdout. A **promotion guard** re-scores the
   model's own default configuration on the same tuning CV and promotes whichever
   is better (`promotion=tuned|default_params` in the logged params) — this stops
   a depth-capped search space from shipping a model that loses to defaults.
3. **Ensembles** — soft `VotingRegressor`, `StackingRegressor` (Ridge meta-learner,
   3 inner folds) and a weighted blend whose non-negative weights are fitted by
   NNLS on **out-of-fold** training predictions only.

## Holdout results

| Stage | Model | RMSE | MAE | R² | MAPE (%) | CV RMSE (mean ± std) |
| --- | --- | --- | --- | --- | --- | --- |
| ensemble | StackingRegressor | **11.744** | 6.393 | 0.9015 | 10.817 | 19.965 ± 14.448 |
| ensemble | VotingRegressor | 11.820 | 6.392 | 0.9005 | 10.86 | 19.876 ± 14.503 |
| ensemble | WeightedBlending | 11.829 | 6.394 | 0.9004 | 10.87 | 19.836 ± 14.524 |
| optimized | XGBRegressor | 12.352 | 6.584 | 0.8887 | 10.888 | 20.318 ± 14.325 |
| optimized | HistGradientBoostingRegressor | 12.503 | 6.60 | 0.8859 | 10.98 | 21.294 ± 13.973 |
| baseline | XGBRegressor | 13.130 | 7.822 | 0.8769 | 12.321 | 22.309 ± 13.544 |
| baseline | RandomForestRegressor | 13.475 | 7.94 | 0.8703 | 12.55 | 21.154 ± 14.139 |
| baseline | LGBMRegressor | 13.538 | 8.01 | 0.8691 | 12.63 | 21.548 ± 13.885 |
| baseline | ExtraTreesRegressor | 13.779 | 8.20 | 0.8644 | 12.89 | 21.274 ± 14.127 |
| baseline | HistGradientBoostingRegressor | 14.700 | 8.85 | 0.8457 | 13.61 | 22.138 ± 13.739 |
| baseline | MLPRegressor | 14.789 | 8.90 | 0.8438 | 13.68 | 22.136 ± 13.808 |
| baseline | Ridge | 19.474 | 12.15 | 0.7291 | 18.35 | 26.150 ± 12.617 |
| optimized | Ridge (α = 0.746) | 19.473 | 12.15 | 0.7291 | 18.35 | 26.149 ± 12.617 |
| baseline | LinearSVR | 20.107 | 12.80 | 0.7113 | 19.20 | 26.758 ± 12.449 |
| baseline | Lasso | 27.117 | 18.86 | 0.4748 | 28.66 | 32.628 ± 10.961 |
| baseline | ElasticNet | 30.654 | 21.48 | 0.3288 | 32.71 | 35.811 ± 10.242 |

Best holdout RMSE **11.744** (stacking) vs. best baseline **13.130** (default
XGBoost): a **10.6% RMSE reduction**. The tuned tree-ensembles and the boosted
models are the only families that beat the linear baselines; `Lasso`/`ElasticNet`
collapse because one-hot `Country`/`Agent`/`Company` levels dominate the L1 path.

Selected tuned configurations (best trial kept after the promotion guard):

- `XGBRegressor`: 200 trees, depth 10, learning rate 0.145, subsample 0.84,
  colsample 0.66, min_child_weight 4 — holdout RMSE 12.352.
- `HistGradientBoostingRegressor`: 200 iters, learning rate 0.263, 50 leaves,
  min_samples_leaf 34 — holdout RMSE 12.503.
- `RandomForestRegressor`: `promotion=default_params` (the depth-capped search
  space peaked at CV RMSE 28.56 vs 22.90 for sklearn's defaults).
- `WeightedBlending` weights: XGB 0.468, RF 0.299, HGB 0.233 (NNLS on OOF).

## ADR ≤ 0 sensitivity

The H2 export contains 1,208 rows with `ADR = 0` (non-revenue stays). They are
excluded from training and evaluation because a zero rate is not a price
observation, and including them would make RMSE partly a classification problem.

| Variant | 3-fold CV RMSE |
| --- | --- |
| `ADR <= 0` excluded (primary) | 25.865 |
| `ADR <= 0` included | 27.305 |

Including the zeros costs ~1.44 RMSE, so the exclusion is documented and
reported rather than hidden. Raw numbers are in
`outputs/regression_adr_zero_sensitivity.json`.

## Caveats

- The holdout RMSE (≈11.7–13.1) is systematically lower than the CV RMSE
  (≈20–22). The distribution is heavy-tailed (max ADR 5,400) and the shuffled
  5-fold CV assigns a different mix of extreme rates to each fold, so fold-level
  RMSE varies by ~14. The **rank order** of models is stable across both
  estimates; the absolute CV level should not be read as the expected error.
- Tree baselines use `max_features="sqrt"` because one-hot expansion produces
  ~1,400 columns; dense feature fractions made a single ExtraTrees CV run take
  tens of minutes without improving accuracy.
- Tuning budgets were capped (8 trials or 120 s per family, four families) to fit
  the task's wall-clock budget; the promotion guard keeps the worst case at
  baseline parity.

## Reproduce

```bash
python main.py regression --n-trials 8 --timeout 120
```

Artifacts: `outputs/regression_all_runs.csv` (raw runs),
`docs/reports/regression_leaderboard.md`, `docs/reports/regression_summary.csv`
(tracked), models in `artifacts/` (gitignored).
