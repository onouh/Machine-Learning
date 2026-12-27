# Classification (is_Canceled) — Run Report

Generated from `docs/reports/classification_summary.csv`, which the pipeline writes
from its MLflow runs. Every value below is read from that table.
Do not edit by hand: re-run the pipeline to refresh this page.

## Contract

| Item | Value |
|------|-------|
| Primary metric | `avg_precision` (higher is better) |
| Ranking metric | cross-validated mean (`avg_precision_cv_mean`); the holdout column is a generalisation check only and never ranks a run |
| Split policy | `booking_date_holdout_with_checkout_embargo` |
| Decision threshold | tuned per run on its own out-of-fold probabilities, baselines included |
| Cross-validation | `booking_date_forward_chaining_with_checkout_embargo` |
| Duplicate grouping | `near_duplicate_booking_key` |
| Rows | 79330 (train 52347, holdout 15948) |
| Booking windows | train `2014-10-17..2017-01-09`, holdout `2017-01-11..2017-08-30` |
| Encoded width (H2) | `94` columns after rarity folding (`min_frequency=50`) |
| In-sample fit | stored as `in_sample_metrics`, written as `in_sample_*`; never ranked |
| Runs ranked | 20 (12 baseline, 5 optimized, 3 ensemble) |
| Commit | `8fe3377` |

## Stage results

| Stage | Model | CV mean | CV std | Holdout | In-sample `avg_precision` | Δ vs best baseline |
|-------|-------|---------|--------|---------|---------------|---------------------|
| baseline | LGBMClassifier | 0.6501 | 0.0124 | 0.7634 | 0.9662 | +0.0000 |
| optimized | XGBClassifier | 0.6669 | 0.0229 | 0.7699 | 0.9403 | +0.0168 |
| ensemble | VotingClassifier | 0.6708 | 0.0228 | 0.7759 | 0.9472 | +0.0207 |

## Ensemble membership

| Ensemble | Base models | Meta-learner | CV mean | Holdout | Δ vs best single |
|----------|-------------|--------------|---------|---------|-------------------|
| VotingClassifier | XGBClassifier, HistGradientBoostingClassifier, RandomForestClassifier | soft voting | 0.6708 | 0.7759 | +0.0040 |
| WeightedBlending | XGBClassifier, HistGradientBoostingClassifier, RandomForestClassifier | — | 0.6644 | 0.7652 | -0.0025 |
| StackingClassifier | XGBClassifier, HistGradientBoostingClassifier, RandomForestClassifier | LogisticRegression (stacked on OOF) | 0.6628 | 0.7642 | -0.0041 |

## Reading these numbers

- The holdout is one chronological block. It is reported, never used to rank.
- `in_sample_*` columns describe the fit on the training rows; they are
  not comparable to the CV mean or the holdout.
- The full metric set for every row is in `docs/reports/classification_leaderboard.md`
  and `docs/reports/ensemble_breakdown.csv`.
