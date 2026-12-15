# Regression (ADR) — Run Report

Generated from `docs/reports/regression_summary.csv`, which the pipeline writes
from its MLflow runs. Every value below is read from that table.
Do not edit by hand: re-run the pipeline to refresh this page.

## Contract

| Item | Value |
|------|-------|
| Primary metric | `mae` (lower is better) |
| Ranking metric | cross-validated mean (`mae_cv_mean`); the holdout column is a generalisation check only and never ranks a run |
| Split policy | `booking_date_holdout_with_checkout_embargo` |
| Cross-validation | `booking_date_forward_chaining_with_checkout_embargo` |
| Duplicate grouping | `near_duplicate_booking_key` |
| Rows | 78122 (train 51411, holdout 15707) |
| Arrival windows | train `2014-10-17..2017-01-09`, holdout `2017-01-11..2017-08-30` |
| Encoded width (H2) | `152` columns after rarity folding (`min_frequency=50`) |
| In-sample fit | stored as `in_sample_metrics`, written as `in_sample_*`; never ranked |
| Runs ranked | 31 (19 baseline, 7 optimized, 5 ensemble) |
| Commit | `29a3a6e` |

## Stage results

| Stage | Model | CV mean | CV std | Holdout | In-sample `mae` | Δ vs best baseline |
|-------|-------|---------|--------|---------|---------------|---------------------|
| baseline | LogXGBTE100Regressor | 21.6212 | 4.2635 | — | 6.6658 | +0.0000 |
| optimized | XGBRegressor | 21.1728 | 4.2785 | — | 8.9943 | -0.4485 |
| ensemble | TrimmedMeanVotingRegressor | 21.3277 | 3.0834 | — | 6.2256 | -0.2935 |

## Ensemble membership

| Ensemble | Base models | Meta-learner | CV mean | Holdout | Δ vs best single |
|----------|-------------|--------------|---------|---------|-------------------|
| TrimmedMeanVotingRegressor | LogXGBRegressor, LogXGBTE100Regressor, LogLGBMRegressor, DetrendedLGBMRegressor, DetrendedXGBRegressor | — | 21.3277 | — | -0.2935 |
| VotingRegressor | LogXGBRegressor, LogXGBTE100Regressor, LogLGBMRegressor, DetrendedLGBMRegressor, DetrendedXGBRegressor, DetrendedXGBPHubRegressor | — | 21.6406 | — | +0.0194 |
| WeightedBlending | LogXGBRegressor, LogXGBTE100Regressor, LogLGBMRegressor, HuberRegressor | — | 21.6708 | — | +0.0496 |
| MedianVotingRegressor | LogXGBRegressor, LogXGBTE100Regressor, LogLGBMRegressor, DetrendedLGBMRegressor, DetrendedXGBRegressor, DetrendedXGBPHubRegressor | — | 21.9097 | — | +0.2885 |
| StackingRegressor | LogXGBRegressor, LogXGBTE100Regressor, LogLGBMRegressor, HuberRegressor | Ridge(alpha=100.0, positive=True) (stacked on OOF) | 23.1199 | — | +1.4987 |

## Reading these numbers

- The holdout is one chronological block. It is reported, never used to rank.
- `in_sample_*` columns describe the fit on the training rows; they are
  not comparable to the CV mean or the holdout.
- The full metric set for every row is in `docs/reports/regression_leaderboard.md`
  and `docs/reports/ensemble_breakdown.csv`.
