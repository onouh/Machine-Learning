# Final Recommendation per Mode

Generated from the tracked summary tables (`docs/reports/<task>_summary.csv`).
Every value below is read back from those files. Do not edit by hand:
re-run the pipeline to refresh this page.

| Mode | Winner | Stage | Ranking metric | CV mean (selection) | CV std | Holdout | Δ vs best baseline (metric units) |
|------|--------|-------|----------------|---------------------|--------|---------|------------------------------------|
| Regression (ADR) | StackingRegressor | ensemble | `mae` | 16.6012 | 2.8377 | 20.6770 | -0.5850 |
| Classification (is_Canceled) | WeightedBlending | ensemble | `avg_precision` | 0.8730 | 0.0387 | 0.8644 | +0.0053 |
| Clustering (Booking Segments) | KMeans | optimized | `composite` | 0.6463 | — | — | +0.1427 |

## Regression (ADR)

- Winner: **StackingRegressor** (ensemble stage, run `2d90339081eb45b1856c977392bcade8`, commit `d0ed589`).
- Ranking metric: `mae`. The cross-validated mean ranks the runs; the holdout value is a generalisation check only.
- Split: `chronological_holdout`, CV: `forward_chaining_group_disjoint`.

## Classification (is_Canceled)

- Winner: **WeightedBlending** (ensemble stage, run `026447992cee49bfa2d700f9a2264a46`, commit `d0ed589`).
- Ranking metric: `avg_precision`. The cross-validated mean ranks the runs; the holdout value is a generalisation check only.
- Split: `chronological_holdout`, CV: `forward_chaining_group_disjoint`.

## Clustering (Booking Segments)

- Winner: **KMeans** (optimized stage, run `aa720ce7912e435888ee7121014996ff`, commit `d0ed589`).
- Ranking metric: `composite`. The cross-validated mean ranks the runs; the holdout value is a generalisation check only.
- Split: `chronological_holdout`, CV: `bootstrap_ari_stability`.
- Partitions above 20% noise or with any cluster under 5% of the sample are ineligible and rank last (see the leaderboard).
