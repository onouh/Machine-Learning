# Leakage Audit

Status: **implemented and enforced across Regression, Classification, and Clustering** on `main` (verified by static tests in `tests/test_booking_leakage_remediation.py`, `tests/test_leakage_guards.py`, `tests/test_classification.py`, and `tests/test_clustering.py`).

## Shared Temporal & Duplicate-Group Controls

- **Chronological split timestamp:** `booking_date = arrival_date - LeadTime` (used strictly for split ordering and audit metadata; never passed as a raw leakage feature).
- **Label-availability embargo:** Every supervised holdout split and forward-chaining CV fold enforces `booking_date < cutoff` **and** `checkout_date < cutoff` (`arrival_date + total_nights < cutoff`) on training rows so in-flight stays whose final outcomes are unknown at the cutoff never enter training.
- **Near-duplicate isolation:** `near_duplicate_groups` hashes the 14-column stay key (`BOOKING_KEY_COLUMNS`) and `assert_disjoint_splits` rejects any train/validation/holdout overlap.
- **Fold-local preprocessing:** Imputers, scalers, encoders, `QuantileClipper`, `FoldSafeTargetEncoder`, `CausalBookingPaceTransformer`, `FeatureEngineeringTransformer`, `PCA`, `LDA`, and `SelectKBest` are fit strictly inside `sklearn.pipeline.Pipeline` / `ColumnTransformer` objects on training folds only.
- **Optuna tuning CV:** `OptunaTuner._supervised_cv_objective` uses `ForwardChainingSplit` with checkout-date embargo and `near_duplicate_groups` whenever booking dates are reconstructible (no random shuffling across time).

## Regression (`ADR`)

- **Target:** `ADR` (EUR/night; `ADR > 0` primary track, zero-ADR sensitivity ablation tracked separately).
- **Excluded features (`REGRESSION_LEAKAGE_COLUMNS | {"Company"}`):** `ADR`, `IsCanceled`, `ReservationStatus`, `ReservationStatusDate`, `BookingChanges`, `DaysInWaitingList`, `AssignedRoomType`, `DepositType`, `Company`.
- **Why `DepositType` is excluded:** Post-booking payment field (`Non Refund` reflects payments recorded after booking creation compared against stay cost / `ADR`).
- **Baseline & ensembles:** Includes `DummyRegressor(strategy="median")` baseline (excluded from tuning and promoted pools) and strictly fold-local `_ForwardChainingOOFStacking` / `ShrunkL1SimplexBlender` wrappers.

## Classification (`IsCanceled`)

- **Target:** `IsCanceled` (booking-creation prediction point).
- **Excluded features (`CLASSIFICATION_LEAKAGE_COLUMNS | {"Company"}`):** `ReservationStatus` (exact outcome mirror), `ReservationStatusDate`, `BookingChanges`, `DaysInWaitingList`, `AssignedRoomType`, `DepositType`, `Company`.
- **Split & CV:** Strict `booking_date` chronological holdout with checkout-date embargo and expanding-window `ForwardChainingSplit` (`min_train_checkout_days=365` burn-in, falling back gracefully on tiny synthetic frames).
- **Decision threshold:** Tuned exclusively on out-of-fold training probabilities (`best_threshold`), frozen for single-shot holdout evaluation.
- **Ensembles:** `VotingClassifier` (soft), `_ForwardChainingOOFStackingClassifier`, and `_ForwardChainingOOFBlenderClassifier` each wrap per-base-model `Pipeline` objects so every preprocessor and meta-learner fits strictly inside fold-local forward-chaining splits.
- **Naive comparator:** Includes `DummyClassifier(strategy="prior")` baseline.

## Clustering (Booking Segments)

- **Unsupervised rule:** No outcome labels or target fields enter embeddings or hyperparameter selection.
- **Excluded features (`CLUSTERING_LEAKAGE_COLUMNS`):** `IsCanceled`, `ReservationStatus`, `ReservationStatusDate`, `ADR`, `BookingChanges`, `DaysInWaitingList`, `AssignedRoomType`, `DepositType`.
- **Non-stationary column exclusion:** `ArrivalDateYear` (`CLUSTERING_NON_STATIONARY_COLUMNS`) is retained solely to reconstruct `booking_date` for chronological holdout splitting, then dropped **before** fitting the unified `Pipeline([preprocessor, PCA])` on training rows only.
- **Train-only deduplication:** Optional `deduplicate_train` / `deduplicate_and_group` runs strictly on `X_train` after splitting, leaving the chronological holdout unmodified.
- **Segment profiling:** Reports `MarketSegment`, `DistributionChannel`, and `CustomerType` (no `DepositType`). No customer key exists in `H2.csv`, so clusters represent booking profiles rather than longitudinal customer segments.

## Known Dataset Snapshot Limitation

`H2.csv` (António et al., 2019) stores day-before-arrival PMS snapshots rather than immutable booking-creation event logs. Retained attributes (`ReservedRoomType`, `Meal`, `Adults`, `Children`, `Babies`) may therefore reflect pre-arrival amendments. Results should be interpreted as booking-creation approximations bounded by `H2.csv` snapshot semantics.
