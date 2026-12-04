# ADR Regression — Experiment Report

Target: `ADR` (average daily rate) at the booking-creation prediction point, per
[`docs/leakage_audit.md`](../leakage_audit.md) and
[`docs/experiment_protocol.md`](../experiment_protocol.md).

Primary metric: **RMSE** (lower is better), with MAE, R² and a zero-safe MAPE as
secondary metrics. Global seed `42`; one duplicate-grouped 20% holdout shared by
every stage, tuned on training folds only.

## Data

| Item | Value |
| --- | --- |
| Rows loaded (`data/raw/H2.csv`) | 79,330 |
| Rows used after `ADR <= 0` exclusion | 78,122 (1,208 zero-ADR rows dropped) |
| Features | 28 |
| ADR mean / median / max | 106.93 / 100.00 / 5400.00 |
| Distinct feature-row groups in the used rows | 51,784 (26,338 duplicate rows, largest group 180) |
| Train / holdout | 61,921 / 16,201 (20.7%) |

`ADR` itself, `ReservationStatus` and `ReservationStatusDate` are removed as
documented leakage. All preprocessing (median imputation, `RobustScaler`,
one-hot encoding with `handle_unknown="ignore"`) is fitted inside the
scikit-learn `Pipeline`, so every CV fold refits it on its own training part.

## Validation split: duplicate-grouped

Duplicate bookings (identical feature vectors) cover more than a quarter of the
used rows. Both estimates below are built on `leakage.duplicate_groups(...)`, so
a group never spans a train/validation boundary:

- **Folds:** shuffled `GroupKFold` over the duplicate groups.
- **Holdout:** a group-aware 20% split with **zero shared groups** between train
  and test.

The models and hyperparameters are the same families as before, but every score
is measured on unseen bookings instead of memorised duplicates, so the numbers
sit below the earlier row-level-split report. `StackingRegressor` additionally
uses a shuffled inner 3-fold splitter, because the training frame arrives in raw
CSV order and an unshuffled inner split builds its meta-features from
contiguous, distribution-shifted blocks.

## Method

1. **Baseline** — ten families at library defaults, 5-fold grouped CV on the
   training set plus one holdout evaluation.
2. **Optimized** — Optuna (TPE, median pruner) on five tuned families. The
   objective runs a full 3-fold grouped CV pipeline, so the tuning signal never
   sees a validation fold. After the study, the model is refit on the whole
   training set and scored on the untouched holdout. A **promotion guard**
   re-scores the model's own default configuration on the same tuning CV and
   promotes whichever is better (`promotion=tuned|default_params` in the logged
   params) — this stops a depth-capped search space from shipping a model that
   loses to defaults.
3. **Ensembles** — soft `VotingRegressor`, `StackingRegressor` (Ridge
   meta-learner, 3 shuffled inner folds) and a weighted blend whose non-negative
   weights are fitted by NNLS on **out-of-fold** training predictions only.

## Holdout results

| Stage | Model | RMSE | MAE | R² | MAPE (%) | CV RMSE (mean ± std) |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | **MLPRegressor** | **17.299** | 11.419 | 0.7800 | 13.880 | 23.886 ± 13.142 |
| optimized | Ridge (default promoted) | 19.641 | 14.020 | 0.7164 | 16.440 | 26.563 ± 12.651 |
| baseline | Ridge | 19.641 | 14.020 | 0.7164 | 16.440 | 26.563 ± 12.651 |
| optimized | HistGradientBoostingRegressor | 19.686 | 11.743 | 0.7151 | 14.830 | 23.973 ± 13.373 |
| baseline | LinearSVR | 20.074 | 13.739 | 0.7037 | 15.863 | 27.060 ± 12.613 |
| optimized | XGBRegressor | 22.346 | 10.684 | 0.6329 | 13.272 | 22.942 ± 13.550 |
| optimized | ExtraTreesRegressor | 22.378 | 16.069 | 0.6318 | 19.181 | 28.492 ± 12.109 |
| baseline | Lasso | 26.117 | 19.249 | 0.4985 | 22.692 | 32.887 ± 11.098 |
| ensemble | WeightedBlending | 26.472 | 11.078 | 0.4848 | 13.878 | **22.716 ± 13.645** |
| ensemble | VotingRegressor | 28.143 | 11.582 | 0.4177 | 14.613 | 22.927 ± 13.617 |
| baseline | ElasticNet | 29.911 | 22.534 | 0.3422 | 26.176 | 36.015 ± 10.446 |
| baseline | HistGradientBoostingRegressor | 30.936 | 12.480 | 0.2964 | 15.536 | 23.631 ± 13.362 |
| ensemble | StackingRegressor | 37.236 | 12.122 | −0.0194 | 15.094 | 22.923 ± 13.527 |
| baseline | LGBMRegressor | 41.332 | 12.299 | −0.2559 | 15.424 | 24.126 ± 13.198 |
| optimized | RandomForestRegressor (default promoted) | 48.175 | 14.064 | −0.7063 | 17.481 | 24.620 ± 13.021 |
| baseline | RandomForestRegressor | 48.175 | 14.064 | −0.7063 | 17.481 | 24.620 ± 13.021 |
| baseline | ExtraTreesRegressor | 61.371 | 15.178 | −1.7690 | 19.074 | 26.314 ± 12.409 |
| baseline | XGBRegressor | 139.853 | 17.787 | −13.380 | 22.674 | 23.586 ± 13.511 |

Best holdout RMSE **17.299** (default `MLPRegressor`) vs. best default tree
baseline **48.175** (`RandomForestRegressor`) — but the ordering is not stable:
the CV column ranks `WeightedBlending` (22.716), `StackingRegressor` (22.923),
`VotingRegressor` (22.927) and tuned `XGBRegressor` (22.942) at the top while
`MLPRegressor` sits at 23.886. Holdout RMSE on this heavy-tailed target is
dominated by a handful of extreme ADR rows, so the ranking flips between the two
estimates. The safest reading is that MLP, Ridge, HGB and tuned XGB all sit in
the same band (≈17–22 RMSE); RandomForest, ExtraTrees, LGBM and default XGB
(139.9) generalise badly to the grouped holdout.

Selected tuned configurations (best trial kept after the promotion guard):

- `XGBRegressor` (tuned promoted, CV 24.894 vs 28.802 default): 100 trees, depth
  9, learning rate 0.102, subsample 0.88, colsample 0.61, min_child_weight 20 —
  holdout RMSE 22.346.
- `HistGradientBoostingRegressor` (tuned promoted, CV 25.492 vs 25.891 default):
  learning rate 0.023, 57 leaves, min_samples_leaf 34, l2 0.0046 — holdout RMSE
  19.686.
- `ExtraTreesRegressor` (tuned promoted, CV 29.623 vs 30.307 default): 150 trees,
  depth 29, min_samples_leaf 8, `max_features="sqrt"` — holdout RMSE 22.378.
- `RandomForestRegressor`: `promotion=default_params` (CV 29.213 tuned vs 27.534
  default).
- `Ridge`: `promotion=default_params` (CV 27.671 tuned vs 27.670 default).

## ADR ≤ 0 sensitivity

The H2 export contains 1,208 rows with `ADR = 0` (non-revenue stays). They are
excluded from training and evaluation because a zero rate is not a price
observation, and including them would make RMSE partly a classification problem.

| Variant | 3-fold grouped CV RMSE |
| --- | --- |
| `ADR <= 0` excluded (primary) | 26.331 |
| `ADR <= 0` included | 27.577 |

Including the zeros costs ~1.25 RMSE, so the exclusion is documented and
reported rather than hidden. Raw numbers are in
`outputs/regression_adr_zero_sensitivity.json`.

## Caveats

- The holdout RMSE (17.3–22.3 for the usable models) is systematically lower
  than the CV RMSE (≈22–27) and, for a few models, far worse (default XGB 139.9,
  RandomForest 48.2, baseline ExtraTrees 61.4, Stacking 37.2). The distribution
  is heavy-tailed (max ADR 5,400) and grouped folds still assign different mixes
  of extreme rates, so fold-level RMSE varies by ~13. Read the rank order as
  approximate and the absolute CV level as pessimistic; the holdout as
  high-variance.
- Ensembles no longer help on this split: `WeightedBlending`/`Voting`/`Stacking`
  land at 26.5/28.1/37.2 holdout despite the best CV scores, which is consistent
  with a few high-rate rows dominating the meta-model's test error.
- Tree baselines use `max_features="sqrt"` because one-hot expansion produces
  ~1,400 columns; dense feature fractions made a single ExtraTrees CV run take
  tens of minutes without improving accuracy.
- Tuning budgets were capped (8 trials or 120 s per family, five families) to fit
  the task's wall-clock budget; the promotion guard keeps the worst case at
  baseline parity.

## Reproduce

```bash
python main.py run --task regression --n-trials 8 --timeout 120
```

Artifacts: `outputs/regression_all_runs.csv` (raw runs),
`docs/reports/regression_leaderboard.md`, `docs/reports/regression_summary.csv`
(tracked), models in `artifacts/` (gitignored).
