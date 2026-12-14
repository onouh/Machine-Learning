# Final Recommendation per Mode

Generated from the tracked summary tables (`docs/reports/<task>_summary.csv`).
Every value below is read back from those files. Do not edit by hand:
re-run the pipeline to refresh this page.

| Mode | Winner | Stage | Ranking metric | CV mean (selection) | CV std | Holdout | Δ vs best baseline (metric units) |
|------|--------|-------|----------------|---------------------|--------|---------|------------------------------------|
| Regression (ADR) | LogLGBMRegressor | optimized | `mae` | 15.8653 | 0.9039 | — | -0.4887 |

## Regression (ADR)

- Winner: **LogLGBMRegressor** (optimized stage, run `1585f28f780a42d790dbbee49c5ddb15`, commit `unknown`).
- Ranking metric: `mae`. The cross-validated mean ranks the runs; the holdout value is a generalisation check only.
- Split: `booking_date_holdout_with_checkout_embargo`, CV: `booking_date_forward_chaining_with_checkout_embargo_and_burn_in`.

No fresh summary table for: `classification`, `clustering`.
