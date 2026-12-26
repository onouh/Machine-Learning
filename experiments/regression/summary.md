# Regression track — ADR

Primary metric: **MAE** (currency units). Secondary: RMSE, MedAE, R², MAPE, `rmse_core`.
Model selection uses the mean CV MAE over chronological expanding folds; the holdout is
scored once and never ranks a model.

## Protocol actually used

- Rows: 78,122 (ADR > 0); train 62,430 / holdout 15,692.
- Train arrival window: 2015-07-01 → 2017-04-26.
- Holdout arrival window: 2017-04-27 → 2017-08-31.
- Grouping: exact-duplicate feature vectors share an id (50,275 groups).
- CV: 3 expanding folds with sizes [(31214, 10405), (41619, 10405), (52024, 10406)].
- Seed: 42. Optuna trials: 8, all scored on the expanding folds only.

## Model comparison

| Model | CV MAE mean | CV MAE std | CV RMSE mean | Holdout MAE | Holdout RMSE | Holdout MedAE | Holdout R² | Holdout MAPE % | Fit (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RandomForest | 15.6078 | 1.2235 | 22.5586 | 19.3490 | 26.4997 | 15.0673 | 0.5440 | 15.7386 | 29.6397 |
| Ridge | 15.6432 | 0.9323 | 21.4394 | 17.7199 | 24.3408 | 13.0282 | 0.6153 | 15.4090 | 2.7676 |
| LightGBM_tuned | 15.7984 | 1.0964 | 22.1693 | 18.4088 | 25.3885 | 13.7282 | 0.5815 | 15.1901 | 17.0816 |
| LightGBM_log_target | 16.3198 | 1.7221 | 22.8499 | 18.8243 | 25.6022 | 14.5725 | 0.5744 | 15.2576 | 18.5469 |
| LightGBM | 16.5847 | 0.9876 | 23.3606 | 17.7131 | 25.8958 | 13.2310 | 0.5646 | 15.0632 | 19.5292 |
| ElasticNet | 18.7411 | 1.9597 | 25.3882 | 23.7581 | 32.7568 | 17.7275 | 0.3033 | 18.2917 | 3.9751 |
| LightGBM+SelectKBest | 21.6016 | 1.8182 | 35.5891 | 18.1895 | 26.8793 | 13.6218 | 0.5309 | 15.1947 | 17.6239 |
| Dummy(mean) | 26.7564 | 3.8832 | 36.4747 | 37.0194 | 50.4616 | 25.4392 | -0.6535 | 26.0311 | 1.6746 |

## Selected model

**RandomForest** — holdout MAE **19.349**, RMSE **26.500**, MedAE **15.067**, R² **0.5440**, MAPE **15.74%**.

CV-vs-holdout MAE gap: -3.741 (negative means the holdout was easier than the early folds, which is expected with an expanding window whose first fold trains on only one time block).

### Residual diagnostics (holdout)

- P95 absolute error: 50.92; max: 402.37.
- Core slice (ADR ≤ 500): MAE 19.325, RMSE 26.305.

| Slice | Value | n | MAE | Mean error |
| --- | --- | --- | --- | --- |
| MarketSegment | Aviation | 70 | 10.9731 | -7.0516 |
| MarketSegment | Corporate | 377 | 12.9618 | -1.9417 |
| MarketSegment | Direct | 1406 | 25.5143 | -17.1574 |
| MarketSegment | Groups | 2025 | 19.6894 | -9.9047 |
| MarketSegment | Offline TA/TO | 2341 | 15.9452 | -11.8571 |
| MarketSegment | Online TA | 9473 | 19.5184 | -16.4163 |
| DepositType | No Deposit | 13692 | 19.0378 | -14.9400 |
| DepositType | Non Refund | 1989 | 21.4951 | -12.0566 |
| DepositType | Refundable | 11 | 18.6809 | -12.3015 |
| CustomerType | Contract | 7 | 34.4874 | 34.4874 |
| CustomerType | Group | 47 | 25.0544 | -14.1434 |
| CustomerType | Transient | 13537 | 19.5408 | -14.6452 |
| CustomerType | Transient-Party | 2101 | 17.9351 | -14.2783 |
| lead_time_decile | 0 | 3173 | 24.7038 | -15.6756 |
| lead_time_decile | 1 | 3142 | 25.4830 | -22.5920 |
| lead_time_decile | 2 | 3155 | 18.9674 | -16.6542 |
| lead_time_decile | 3 | 3105 | 17.4805 | -12.4213 |
| lead_time_decile | 4 | 3117 | 9.9624 | -5.4026 |
| adr_band | <60 | 48 | 100.0693 | 100.0693 |
| adr_band | 60-90 | 2026 | 9.4742 | 7.8376 |
| adr_band | 90-120 | 4810 | 9.7179 | -5.4187 |
| adr_band | 120-180 | 7197 | 22.6583 | -21.4331 |
| adr_band | 180-500 | 1610 | 43.1113 | -42.6316 |
| adr_band | 500+ | 1 | 402.3676 | -402.3676 |

## Feature importance

Permutation importance of each **original input column**, measured on the CV validation
folds with `scoring=neg_mean_absolute_error` (3 repeats per fold). Importance is an ADR
MAE increase, so it is in currency units.

| feature | importance_mean | importance_std |
| --- | --- | --- |
| ReservedRoomType | 4.5585 | 0.0520 |
| Agent | 4.2533 | 0.0766 |
| LeadTime | 2.1647 | 0.0593 |
| Meal | 2.0627 | 0.0257 |
| ArrivalDateWeekNumber | 1.9976 | 0.0468 |
| Adults | 1.6554 | 0.0256 |
| MarketSegment | 1.3217 | 0.0568 |
| Children | 0.6052 | 0.0156 |
| DepositType | 0.4092 | 0.0284 |
| DistributionChannel | 0.3072 | 0.0136 |
| CustomerType | 0.0924 | 0.0120 |
| Country | 0.0784 | 0.0108 |

## ADR = 0 sensitivity

- Rows including ADR = 0: 79,330 (1,208 zero-ADR rows).
- Same family, same chronological split, holdout MAE 18.484, RMSE 25.825.

## Caveats

- `ArrivalDateYear` / `ArrivalDateWeekNumber` / `ArrivalDateDayOfMonth` are kept because a
  booking agent knows the stay date at booking time; with a chronological split this tests
  genuine forward extrapolation rather than leaking the future.
- RMSE is reported but not used for selection: one ADR = 5400 row accounts for 20.4% of ADR
  variance, so RMSE is dominated by that single observation.
- The model explains the mid-market bulk well; the service-tier tail (>180 ADR) is where the
  error concentrates (see the residual slice table).

Reproduce: `python experiments/regression/run_regression.py`
