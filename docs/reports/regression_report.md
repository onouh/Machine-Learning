# Regression (ADR) — Run Report

Generated from `docs/reports/regression_summary.csv`, which the pipeline writes
from its MLflow runs. Every value below is read from that table.
Do not edit by hand: re-run the pipeline to refresh this page.

## Contract

| Item | Value |
|------|-------|
| Primary metric | `mae` (lower is better) |
| Ranking metric | cross-validated mean (`mae_cv_mean`); the holdout column is a generalisation check only and never ranks a run |
| Split policy | `chronological_holdout` |
| Cross-validation | `forward_chaining_group_disjoint` |
| Duplicate grouping | `near_duplicate_booking_key` |
| Rows | 78122 (train 62430, holdout 15692) |
| Arrival windows | train `2015-07-01..2017-04-26`, holdout `2017-04-27..2017-08-31` |
| Encoded width (H2) | `164` columns after rarity folding (`min_frequency=50`) |
| In-sample fit | stored as `in_sample_metrics`, written as `in_sample_*`; never ranked |
| Runs ranked | 19 (11 baseline, 5 optimized, 3 ensemble) |
| Commit | `d0ed589` |

## Stage results

| Stage | Model | CV mean | CV std | Holdout | In-sample `mae` | Δ vs best baseline |
|-------|-------|---------|--------|---------|---------------|---------------------|
| baseline | LinearSVR | 17.1862 | 3.9423 | 18.4664 | 12.9316 | +0.0000 |
| optimized | RandomForestRegressor | 16.9474 | 3.0923 | 23.7246 | 11.0836 | -0.2388 |
| ensemble | StackingRegressor | 16.6012 | 2.8377 | 20.6770 | 10.3251 | -0.5850 |

## Ensemble membership

| Ensemble | Base models | Meta-learner | CV mean | Holdout | Δ vs best single |
|----------|-------------|--------------|---------|---------|-------------------|
| StackingRegressor | RandomForestRegressor, ExtraTreesRegressor, XGBRegressor | Ridge (stacked on OOF) | 16.6012 | 20.6770 | -0.3463 |
| VotingRegressor | RandomForestRegressor, ExtraTreesRegressor, XGBRegressor | — | 16.6855 | 22.7895 | -0.2620 |
| WeightedBlending | RandomForestRegressor, ExtraTreesRegressor, XGBRegressor | NNLS weights on OOF | 16.8274 | 22.1867 | -0.1200 |

## Reading these numbers

- The holdout is one chronological block. It is reported, never used to rank.
- `in_sample_*` columns describe the fit on the training rows; they are
  not comparable to the CV mean or the holdout.
- The full metric set for every row is in `docs/reports/regression_leaderboard.md`
  and `docs/reports/ensemble_breakdown.csv`.
