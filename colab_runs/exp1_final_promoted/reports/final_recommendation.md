# Final Recommendation per Mode

Generated from the tracked summary tables (`docs/reports/<task>_summary.csv`).
Every value below is read back from those files. Do not edit by hand:
re-run the pipeline to refresh this page.

| Mode | Winner | Stage | Ranking metric | CV mean (selection) | CV std | Holdout | Δ vs best baseline (metric units) |
|------|--------|-------|----------------|---------------------|--------|---------|------------------------------------|
| Regression (ADR) | TrimmedMeanVotingRegressor | ensemble | `mae` | 13.9865 | 2.2787 | 15.9135 | -0.3938 |

## Regression (ADR)

- Winner: **TrimmedMeanVotingRegressor** (ensemble stage, run `8c8e00501f284c81a6a907c27710a156`, commit `unknown`).
- Ranking metric: `mae`. The cross-validated mean ranks the runs; the holdout value is a generalisation check only.
- Split: `chronological_holdout`, CV: `forward_chaining_group_disjoint`.

No fresh summary table for: `classification`, `clustering`.

