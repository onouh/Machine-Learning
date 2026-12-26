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
| Encoded width (H2) | not measured here (dataset absent); rarity folding is `min_frequency=50` |
| In-sample fit | stored as `in_sample_metrics`, written as `in_sample_*`; never ranked |
| Runs ranked | 23 (13 baseline, 7 optimized, 3 ensemble) |
| Commit | `609d123` |

## Stage results

| Stage | Model | CV mean | CV std | Holdout | In-sample `mae` | Δ vs best baseline |
|-------|-------|---------|--------|---------|---------------|---------------------|
| baseline | CatBoostRegressor | 15.5287 | 3.7932 | 18.0241 | 7.6518 | +0.0000 |
| optimized | CatBoostRegressor | 15.5287 | 3.7932 | 18.0241 | 7.6518 | +0.0000 |
| ensemble | VotingRegressor | 15.1603 | 2.9190 | 17.4930 | 9.6200 | -0.3683 |

## Ensemble membership

| Ensemble | Base models | Meta-learner | CV mean | Holdout | Δ vs best single |
|----------|-------------|--------------|---------|---------|-------------------|
| VotingRegressor | CatBoostRegressor, HuberRegressor | — | 15.1603 | 17.4930 | -0.3683 |
| WeightedBlending | CatBoostRegressor, HuberRegressor | — | 15.6862 | 17.5020 | +0.1575 |
| StackingRegressor | CatBoostRegressor, HuberRegressor | HuberRegressor (stacked on OOF) | 17.1816 | 40.2072 | +1.6530 |

## Reading these numbers

- The holdout is one chronological block. It is reported, never used to rank.
- `in_sample_*` columns describe the fit on the training rows; they are
  not comparable to the CV mean or the holdout.
- The full metric set for every row is in `docs/reports/regression_leaderboard.md`
  and `docs/reports/ensemble_breakdown.csv`.
