# Final Recommendation per Mode

Generated from the tracked summary tables (`docs/reports/<task>_summary.csv`).
Every value below is read back from those files. Do not edit by hand:
re-run the pipeline to refresh this page.

| Mode | Winner | Stage | Ranking metric | CV mean (selection) | CV std | Holdout | Δ vs best baseline (metric units) |
|------|--------|-------|----------------|---------------------|--------|---------|------------------------------------|
| Regression (ADR) | VotingRegressor | ensemble | `mae` | 15.1603 | 2.9190 | 17.4930 | -0.3683 |

## Regression (ADR)

- Winner: **VotingRegressor** (ensemble stage, run `6a995e6951bf4e8082f81e1d1075f20c`, commit `609d123`).
- Ranking metric: `mae`. The cross-validated mean ranks the runs; the holdout value is a generalisation check only.
- Split: `chronological_holdout`, CV: `forward_chaining_group_disjoint`.

No fresh summary table for: `classification`, `clustering`.
