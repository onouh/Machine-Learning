# Classification (is_Canceled) — Run Report

Generated from `docs/reports/classification_summary.csv`, which the pipeline writes
from its MLflow runs. Every value below is read from that table.
Do not edit by hand: re-run the pipeline to refresh this page.

## Contract

| Item | Value |
|------|-------|
| Primary metric | `avg_precision` (higher is better) |
| Ranking metric | cross-validated mean (`avg_precision_cv_mean`); the holdout column is a generalisation check only and never ranks a run |
| Split policy | `chronological_holdout` |
| Decision threshold | tuned per run on its own out-of-fold probabilities, baselines included |
| Cross-validation | `forward_chaining_group_disjoint` |
| Duplicate grouping | `near_duplicate_booking_key` |
| Rows | 79330 (train 63263, holdout 16067) |
| Arrival windows | train `2015-07-01..2017-04-25`, holdout `2017-04-26..2017-08-31` |
| Encoded width (H2) | `164` columns after rarity folding (`min_frequency=50`) |
| In-sample fit | stored as `in_sample_metrics`, written as `in_sample_*`; never ranked |
| Runs ranked | 19 (11 baseline, 5 optimized, 3 ensemble) |
| Commit | `d0ed589` |

## Stage results

| Stage | Model | CV mean | CV std | Holdout | In-sample `avg_precision` | Δ vs best baseline |
|-------|-------|---------|--------|---------|---------------|---------------------|
| baseline | ExtraTreesClassifier | 0.8677 | 0.0358 | 0.8564 | 0.9998 | +0.0000 |
| optimized | RandomForestClassifier | 0.8702 | 0.0395 | 0.8598 | 0.9547 | +0.0025 |
| ensemble | WeightedBlending | 0.8730 | 0.0387 | 0.8644 | 0.9513 | +0.0053 |

## Ensemble membership

| Ensemble | Base models | Meta-learner | CV mean | Holdout | Δ vs best single |
|----------|-------------|--------------|---------|---------|-------------------|
| WeightedBlending | RandomForestClassifier, XGBClassifier, HistGradientBoostingClassifier | NNLS weights on OOF | 0.8730 | 0.8644 | +0.0028 |
| VotingClassifier | RandomForestClassifier, XGBClassifier, HistGradientBoostingClassifier | soft voting | 0.8727 | 0.8647 | +0.0025 |
| StackingClassifier | RandomForestClassifier, XGBClassifier, HistGradientBoostingClassifier | LogisticRegression (stacked on OOF) | 0.8715 | 0.8624 | +0.0013 |

## Reading these numbers

- The holdout is one chronological block. It is reported, never used to rank.
- `in_sample_*` columns describe the fit on the training rows; they are
  not comparable to the CV mean or the holdout.
- The full metric set for every row is in `docs/reports/classification_leaderboard.md`
  and `docs/reports/ensemble_breakdown.csv`.
