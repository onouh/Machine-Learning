# Final Recommendation per Mode

Generated from the tracked summary tables (`docs/reports/<task>_summary.csv`).
Every value below is read back from those files. Do not edit by hand:
re-run the pipeline to refresh this page.

| Mode | Winner | Stage | Ranking metric | CV mean (selection) | CV std | Holdout | Δ vs best baseline (metric units) |
|------|--------|-------|----------------|---------------------|--------|---------|------------------------------------|
| Regression (ADR) | VotingRegressor | ensemble | `mae` | 15.7469 | 0.9274 | 17.6211 | -0.6957 |
| Classification (is_Canceled) | VotingClassifier | ensemble | `avg_precision` | 0.6708 | 0.0228 | 0.7759 | +0.0207 |
| Clustering (Booking Segments) | GaussianMixture | optimized | `composite` | 0.7717 | — | — | +0.0500 |

## Regression (ADR)

- Winner: **VotingRegressor** (ensemble stage, run `be6c39a313be475aafcce5d307c9ecbb`, commit `8fe3377`).
- Ranking metric: `mae`. The cross-validated mean ranks the runs; the holdout value is a generalisation check only.
- Split: `booking_date_holdout_with_checkout_embargo`, CV: `booking_date_forward_chaining_with_checkout_embargo_and_burn_in`.

## Classification (is_Canceled)

- Winner: **VotingClassifier** (ensemble stage, run `27e8f1da80ae4c5788af58d8d116b80b`, commit `8fe3377`).
- Ranking metric: `avg_precision`. The cross-validated mean ranks the runs; the holdout value is a generalisation check only.
- Split: `booking_date_holdout_with_checkout_embargo`, CV: `booking_date_forward_chaining_with_checkout_embargo`.

## Clustering (Booking Segments)

- Winner: **GaussianMixture** (optimized stage, run `2a16bf888ce84dd8bd4210cc3f2fdf00`, commit `8fe3377`).
- Ranking metric: `composite`. The cross-validated mean ranks the runs; the holdout value is a generalisation check only.
- Split: `booking_date_chronological_holdout`, CV: `bootstrap_ari_stability`.
- Partitions above 20% noise or with any cluster under 5% of the sample are ineligible and rank last (see the leaderboard).
