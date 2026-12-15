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
| Encoded width (H2) | not measured here (dataset absent); rarity folding is `min_frequency=50` |
| In-sample fit | stored as `in_sample_metrics`, written as `in_sample_*`; never ranked |
| Runs ranked | 36 (23 baseline, 8 optimized, 5 ensemble) |
| Commit | `unknown` |

## Stage results

| Stage | Model | CV mean | CV std | Holdout | In-sample `mae` | Δ vs best baseline |
|-------|-------|---------|--------|---------|---------------|---------------------|
| baseline | LogLGBMRegressor | 16.3540 | 1.0796 | — | 5.3326 | +0.0000 |
| optimized | LogLGBMRegressor | 15.8653 | 0.9039 | — | 5.3419 | -0.4887 |
| ensemble | TrimmedMeanVotingRegressor | 16.1666 | 1.0555 | — | 4.8030 | -0.1874 |

## Ensemble membership

| Ensemble | Base models | Meta-learner | CV mean | Holdout | Δ vs best single |
|----------|-------------|--------------|---------|---------|-------------------|
| TrimmedMeanVotingRegressor | LogLGBMRegressor, LogXGBRegressor, XGBRegressor, ExtraTreesRegressor, LogXGBTE100Regressor | — | 16.1666 | — | +0.3012 |
| VotingRegressor | LogLGBMRegressor, LogXGBRegressor, XGBRegressor, ExtraTreesRegressor, LogXGBTE100Regressor | — | 16.1793 | — | +0.3139 |
| MedianVotingRegressor | LogLGBMRegressor, LogXGBRegressor, XGBRegressor, ExtraTreesRegressor, LogXGBTE100Regressor | — | 16.2224 | — | +0.3570 |
| WeightedBlending | LogLGBMRegressor, LogXGBRegressor, XGBRegressor, ExtraTreesRegressor | — | 16.3743 | — | +0.5090 |
| StackingRegressor | LogLGBMRegressor, LogXGBRegressor, XGBRegressor, ExtraTreesRegressor | Ridge(alpha=100.0, positive=True) (stacked on OOF) | 24.1191 | — | +8.2537 |

## Reading these numbers

- The holdout is one chronological block. It is reported, never used to rank.
- `in_sample_*` columns describe the fit on the training rows; they are
  not comparable to the CV mean or the holdout.
- The full metric set for every row is in `docs/reports/regression_leaderboard.md`
  and `docs/reports/ensemble_breakdown.csv`.
