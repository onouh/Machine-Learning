# Final Recommendation per Mode

Generated from the tracked summary tables (`docs/reports/<task>_summary.csv`).
Every value below is read back from those files. Do not edit by hand:
re-run the pipeline to refresh this page.

| Mode | Winner | Stage | Ranking metric | CV mean (selection) | CV std | Holdout | Δ vs best baseline (metric units) |
|------|--------|-------|----------------|---------------------|--------|---------|------------------------------------|
| Regression (ADR) | XGBRegressor | optimized | `mae` | 21.1728 | 4.2785 | — | -0.4485 |

## Regression (ADR)

- Winner: **XGBRegressor** (optimized stage, run `dbb0a765a0ac437a999249e8f45f611a`, commit `29a3a6e`).
- Ranking metric: `mae`. The cross-validated mean ranks the runs; the holdout value is a generalisation check only.
- Split: `booking_date_holdout_with_checkout_embargo`, CV: `booking_date_forward_chaining_with_checkout_embargo`.

No fresh summary table for: `classification`, `clustering`.
