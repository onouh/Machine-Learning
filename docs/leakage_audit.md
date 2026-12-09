# Leakage audit

Status: preliminary; update after feature availability and prediction timing are confirmed. This is not evidence that a model has been trained.

## Regression: ADR

- Target: `ADR`.
- Confirm the prediction point (for example, booking creation) before choosing predictors. A feature recorded after rate assignment or after booking changes may not be available then.
- Never include `ADR` itself, or transformations derived from it, among predictors.
- `ReservationStatus` and `ReservationStatusDate` describe a later reservation outcome/status process and should not be used for a booking-time ADR estimate without a justified use case.
- Compare analyses with ADR=0 included and excluded; the business meaning of these 1,208 records is unresolved.

## Classification: IsCanceled

- Assumed prediction point: booking creation; verify this against the PMS workflow.
- `ReservationStatus` is direct outcome leakage: in the supplied CSV it agrees exactly with `IsCanceled` (`Check-Out` corresponds to 0; `Canceled` and `No-Show` correspond to 1).
- Exclude `ReservationStatusDate` from booking-creation prediction.
- Exclude fields that can accrue or change after creation from the creation-time baseline, including `BookingChanges`, `DaysInWaitingList`, and `AssignedRoomType`, unless source timing proves they are already available at the defined prediction point.
- Check availability timing for `ADR`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests`, and other operational fields before including them.

## Clustering

- Keep the process unsupervised: do not include `IsCanceled`, `ReservationStatus`, or `ReservationStatusDate` in the feature representation used to discover booking segments.
- Exclude future/post-booking outcomes and document any timing assumptions for booking attributes.
- The data has no customer key; interpret clusters as booking profiles, not longitudinal customer segments.

## Workflow controls (implemented)

Status: implemented and verified on 2026-12-06. The machine-checkable subset is
`neural.experiments.run_leakage_checks`, which writes
`outputs/phase1_leakage_checks.csv`. The 15-check pass/fail write-up from that date
is kept in
[`outputs/quarantine/legacy_docs/leakage_audit_report.md`](../outputs/quarantine/legacy_docs/leakage_audit_report.md);
it quotes pre-fix line numbers, so it records the repair and is not a current
result.

- [x] Imputers, encoders, scalers, feature selection, PCA/LDA and numeric clipping are fit on training data only, as steps of a per-fold cloned `Pipeline` (`preprocessing/leakage.py`).
- [x] Tuning stays inside training/CV. The leaderboard ranks on the CV mean; the holdout is a report-only column (`reporting/leaderboard.py`). Supervised Optuna objectives are CV-based (`tuning/tuner.py`).
- [x] Exact duplicate rows are hashed into groups (`preprocessing.leakage.duplicate_groups`) and both CV and the 20% holdout use `StratifiedGroupKFold`/`GroupKFold`. `assert_disjoint_splits` raises if a group ever spans a split, and it is called on the holdout and on every fold.
- [x] Resampling for imbalanced classification happens inside the training fold only (`preprocessing/balancing.py`); `pos_weight` is recomputed per fold.
- [x] Clustering never uses labels, fits preprocessing/PCA on the training split, assigns the holdout by nearest train centroid, and reports a per-feature dominance audit (`clustering/runner.py`).
- [x] Excluded fields per task are declared once in `preprocessing/leakage.py` and re-checked automatically before any training run.
