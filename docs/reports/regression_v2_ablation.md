# Regression v2 ablation

Data `data/raw/H2.csv`, training rows 12000 (whole duplicate groups), holdout 15692 rows, 5-fold forward-chaining CV, seed 42.
Selection is CV MAE; the holdout and Summer-2017 bias are reported, never used to pick.

| Variant | CV MAE | CV std | Holdout MAE | Holdout RMSE | R2 | Summer2017 bias | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| features | 17.156 | 4.360 | 19.699 | 27.173 | 0.5205 | +16.331 | 46.1 |
| features_no_rates | 17.303 | 4.351 | 19.058 | 26.372 | 0.5484 | +14.857 | 72.0 |
| log1p | 17.328 | 4.212 | 20.086 | 27.464 | 0.5102 | +16.580 | 49.7 |
| detrended | 18.146 | 4.437 | 20.522 | 27.709 | 0.5014 | +17.022 | 80.7 |
| raw | 18.739 | 4.082 | 19.812 | 27.398 | 0.5126 | +15.777 | 26.6 |
| log1p_linear | 19.085 | 5.328 | 16.943 | 23.416 | 0.6440 | +6.595 | 15.3 |
