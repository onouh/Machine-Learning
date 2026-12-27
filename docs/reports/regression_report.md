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
| Cross-validation | `booking_date_forward_chaining_with_checkout_embargo_and_burn_in` |
| Duplicate grouping | `near_duplicate_booking_key` |
| Rows | 78122 (train 51411, holdout 15707) |
| Booking windows | train `2014-10-17..2017-01-09`, holdout `2017-01-11..2017-08-30` |
| Encoded width (H2) | `94` columns after rarity folding (`min_frequency=50`) |
| In-sample fit | stored as `in_sample_metrics`, written as `in_sample_*`; never ranked |
| Runs ranked | 39 (24 baseline, 10 optimized, 5 ensemble) |
| Commit | `8fe3377` |

## Stage results

| Stage | Model | CV mean | CV std | Holdout | In-sample `mae` | Δ vs best baseline |
|-------|-------|---------|--------|---------|---------------|---------------------|
| baseline | LogLGBMRegressor | 16.4427 | 0.9370 | 19.0463 | 5.6098 | +0.0000 |
| optimized | LogXGBTE100Regressor | 15.8248 | 1.1964 | 18.1920 | 5.8878 | -0.6179 |
| ensemble | VotingRegressor | 15.7469 | 0.9274 | 17.6211 | 5.5965 | -0.6957 |

## Ensemble membership

| Ensemble | Base models | Meta-learner | CV mean | Holdout | Δ vs best single |
|----------|-------------|--------------|---------|---------|-------------------|
| VotingRegressor | LogXGBTE100Regressor, LogLGBMRegressor, XGBRegressor, LogTrendCatBoostRegressor, LogXGBRegressor | — | 15.7469 | 17.6211 | -0.0778 |
| TrimmedMeanVotingRegressor | LogXGBTE100Regressor, LogLGBMRegressor, XGBRegressor, LogTrendCatBoostRegressor, LogXGBRegressor | — | 15.7961 | 18.2118 | -0.0286 |
| MedianVotingRegressor | LogXGBTE100Regressor, LogLGBMRegressor, XGBRegressor, LogTrendCatBoostRegressor, LogXGBRegressor | — | 15.8525 | 18.3324 | +0.0278 |
| WeightedBlending | LogXGBTE100Regressor, LogLGBMRegressor, XGBRegressor, LogTrendCatBoostRegressor | — | 15.9120 | 17.0155 | +0.0872 |
| StackingRegressor | LogXGBTE100Regressor, LogLGBMRegressor, XGBRegressor, LogTrendCatBoostRegressor | Ridge(alpha=100.0, positive=True) (stacked on OOF) | 22.5474 | 16.0843 | +6.7226 |

## Reading these numbers

- The holdout is one chronological block. It is reported, never used to rank.
- `in_sample_*` columns describe the fit on the training rows; they are
  not comparable to the CV mean or the holdout.
- The full metric set for every row is in `docs/reports/regression_leaderboard.md`
  and `docs/reports/ensemble_breakdown.csv`.
