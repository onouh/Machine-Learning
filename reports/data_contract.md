# Data contract — leakage-free specification for all modelling tracks

**Version:** 1.0 · **Effective:** 2026-12-08
**Executable form:** [`experiments/shared/contract.py`](../experiments/shared/contract.py)
**Supersedes:** the split/preprocessing behaviour in
`src/hotel_booking/preprocessing/leakage.py` for all benchmark comparisons.

This document is binding for `experiments/regression/`, `experiments/classification/`
and `experiments/clustering/`. Any number quoted in `reports/final_summary.md`
was produced under this contract. A result that violates any clause below is
not comparable to the results in this repository.

---

## 1. Dataset and population

| Item | Value |
|---|---|
| Source | `data/raw/H2.csv` (City Hotel only; H1 is never merged) |
| Rows × columns | 79,330 × 31 |
| Arrival-date range | 2015-07-01 → 2017-08-31 |
| Positive class (`IsCanceled = 1`) | 33,102 rows (41.73%) |
| Exact duplicate rows | 25,902 (31,748 rows sit in a duplicate group) |
| Missing after `NULL`/`NA` normalisation | `Company` 75,641 (95.34%), `Agent` 8,131 (10.25%), `Country` 24 (0.03%), `Children` 4 (0.01%) |

**Regression population.** `ADR > 0` and finite → 78,122 rows. The 1,208
`ADR = 0` rows are excluded from the primary population because they are
complimentary/comped stays with no meaningful nightly rate; the exclusion is a
population definition, not a target-based split, and the sensitivity arm
(`drop_zero_adr=False`, 79,330 rows) is always reported alongside.

**Classification population.** All 79,330 rows.

**Clustering population.** A deterministic sample of **whole duplicate groups**
(6,000 rows, seed 42) drawn before splitting. Sampling by group prevents a
booking from appearing twice with different sampling outcomes.

---

## 2. Targets and leakage exclusions

### 2.1 Targets

| Track | Target | Prediction point |
|---|---|---|
| Regression | `ADR` | Booking creation (rate is contracted when the reservation is made) |
| Classification | `IsCanceled` | Booking creation |
| Clustering | *none* | *n/a — strictly unsupervised* |

### 2.2 Excluded columns (declared once, in `contract.LEAKAGE`)

| Column | Regression | Classification | Clustering | Reason |
|---|:--:|:--:|:--:|---|
| `IsCanceled` | ✗ | target | ✗ | Label; known only after the stay |
| `ReservationStatus` | ✗ | ✗ | ✗ | **Agrees exactly** with `IsCanceled` in H2 (`Check-Out`→0, `Canceled`/`No-Show`→1). Direct target leakage. |
| `ReservationStatusDate` | ✗ | ✗ | ✗ | Recorded after the booking; also encodes the outcome date |
| `ADR` | target | kept | ✗ | Known at booking, so valid for classification; but it is the *regression target*, so reusing it in clustering makes the "unsupervised" partition a rediscovery of another track's label |
| `BookingChanges` | ✗ | ✗ | ✗ | Accrues after creation |
| `DaysInWaitingList` | ✗ | ✗ | ✗ | Accrues after creation |
| `AssignedRoomType` | ✗ | ✗ | ✗ | Assigned at/after check-in |
| `Company` | ✗ | ✗ | ✗ | 95.34% missing; one-hot of 208 levels is a constant "missing" dummy plus memorisation |

`ArrivalDateYear`, `ArrivalDateMonth`, `ArrivalDateWeekNumber` and
`ArrivalDateDayOfMonth` **are** retained: a booking agent knows the stay date at
booking time. With a chronological split they test forward extrapolation rather
than leaking the future. This is a deliberate, documented decision — see
`reports/audit_report.md` §C1.

`ADR` and `IsCanceled` may be joined back for **post-hoc profiling only**. In the
clustering output they appear exclusively as columns prefixed `post_hoc_`.

---

## 3. Splitting

### 3.1 Duplicate grouping

Every exact duplicate **feature vector** shares one integer group id
(`contract.group_ids`, hashing the feature frame, excluding the target). The id
is used by both the holdout and every CV fold. A group that appears on both
sides of any boundary is a hard error (`AssertionError`), not a warning.

*Consequence:* duplicate bookings can never be fitted and scored in the same
fold. Near-duplicates (rows that differ in one field) are **not** grouped; the
audit measures this residual (332 groups / 2,190 rows) and accepts it as a
documented limitation.

### 3.2 Holdout — chronological and group-aware

1. Order groups by their **earliest arrival date**.
2. Take the last 20% of **rows** as the holdout.
3. Snap the cut to a calendar date so the holdout begins **strictly after** the
   last training arrival day (no arrival day straddles the boundary).

*Consequence:* no future booking is used to predict a past booking, and no
duplicate group straddles the split.

Resulting supervised split: train 62,500 rows (2015-07-01 → 2017-04-26),
holdout 15,622 rows (2017-04-27 → 2017-08-31).

### 3.3 Cross-validation — forward chaining

The training period is cut into 6 contiguous blocks of roughly equal row count
(groups kept whole). Fold *i* trains on every block before block *i* and
validates on block *i*; three folds are produced with training sizes
31,249 / 41,657 / 52,083 rows and validation ≈10,400 rows each.

*Consequence:* training data always precedes validation data. No fold trains on
the future.

### 3.4 What the holdout is used for

Exactly once, for the final score of the already-selected model. It never
participates in hyperparameter search, feature selection, threshold selection,
cluster-count selection or model ranking. Model selection uses the **mean over
the three CV folds**.

---

## 4. Preprocessing

All transforms are steps of a scikit-learn `Pipeline`, therefore fitted
**inside each training fold** and merely applied to validation/holdout rows.

| Block | Transform | Rationale |
|---|---|---|
| Numeric (14 cols) | `SimpleImputer(median)` → `RobustScaler` | Median is robust to H2's heavy tails; IQR scaling keeps `LeadTime` from dominating distances |
| Categorical (9 cols) | `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore", min_frequency=50)` | Rare `Country`/`Agent` levels are folded into one bucket instead of creating hundreds of near-unique dummies |
| Output | Dense (~164 columns) | Required by `HistGradientBoosting*` / `MLP`; width stays manageable because of rare-level folding |

Clustering adds `min_frequency=0.01`, then `PCA(n_components=10)` fitted on the
training split only (45–60% of variance retained; the exact figure is logged per
run).

**Never done:** global imputation, global scaling, target encoding, target
statistics computed on train+test, PCA/LDA fitted outside a fold, or
winsorisation using full-dataset quantiles.

---

## 5. Feature selection

Selection is a **pipeline step**, never a pre-pass:

```python
Pipeline([
    ("preprocessor", build_preprocessor(...)),
    ("selector", SelectKBest(score_func, k=60)),
    ("model", estimator),
])
```

- Regression: `f_regression`.
- Classification: `mutual_info_classif`.

The selected-k model is benchmarked **against the identical model without
selection** on the same folds, so the benefit is measurable rather than assumed.
`k` is fixed a priori (60 of ~164 encoded columns); it is not tuned on the
holdout.

**Importance reporting.** Permutation importance of each *original input column*
is computed on each CV **validation fold** (`n_repeats=3`), then averaged:

- regression scoring: `neg_mean_absolute_error` (importance = ADR MAE increase);
- classification scoring: `average_precision` (importance = PR-AUC decrease).

Tree `feature_importances_` (gain) is not used for reporting: it is biased toward
high-cardinality splits, and `Agent`/`Country` are exactly that.

---

## 6. Metrics

### 6.1 Regression — primary MAE

| Role | Metric | Why |
|---|---|---|
| **Primary** | MAE | Currency units; insensitive to the single `ADR = 5400` row that carries 20.4% of ADR variance |
| Secondary | MedAE | Typical error without tail influence |
| Secondary | RMSE | Kept for comparability with historical reports; explicitly not used for selection |
| Secondary | R², MAPE | Variance explained / relative error |
| Diagnostic | `rmse_core`, `mae_core` | Restricted to `ADR ≤ 500` to expose tail sensitivity |
| Diagnostic | `p95_abs_error`, `max_abs_error` | Error distribution tail |
| Diagnostic | Residual slices | By `MarketSegment`, `DepositType`, `CustomerType`, lead-time quintile, ADR band |

### 6.2 Classification — primary PR-AUC, calibrated

| Role | Metric | Why |
|---|---|---|
| **Primary** | PR-AUC (average precision) | Positive class is 41.7%; the costly error is a missed cancellation, so ranking the positive class matters more than accuracy |
| Secondary | ROC-AUC | Prior-insensitive ranking check, comparable to historical reports |
| Secondary | F1 @ OOF-tuned threshold | Operational decision quality |
| Secondary | Precision, recall, balanced accuracy | Threshold trade-off |
| Secondary | Log loss, Brier | Probability quality |
| Diagnostic | ECE + reliability table | Calibration check |
| Diagnostic | Confusion matrix @ frozen threshold | Concrete error counts |

**Threshold rule.** The decision threshold maximises F1 on **pooled
out-of-fold** training probabilities and is then frozen for the holdout. Every
model row gets its own OOF-tuned threshold (the previous code compared a 0.5
baseline against a tuned-threshold optimized row — see audit M4).

### 6.3 Clustering — coverage-gated internal validity

| Role | Metric | Why |
|---|---|---|
| **Primary** | Silhouette (training split) | Standard separation measure, reported on the PCA embedding |
| Secondary | Davies-Bouldin (↓), Calinski-Harabasz (↑) | Corroborating geometry |
| **Gate** | `noise_share ≤ 0.20` | A partition may not buy its score by discarding rows |
| **Gate** | `min_cluster_share ≥ 0.05` | Rejects degenerate "one giant cluster + dust" splits |
| **Gate** | ARI stability `≥ 0.55` across 3 seeds + 3 bootstrap refits | Rejects partitions that are artefacts of one initialisation |
| Secondary | Holdout silhouette (nearest-centroid assignment) | Generalisation to later bookings |

The composite score used by the legacy leaderboard is **not** used: min-max
normalisation makes it set-relative (adding a candidate changes everyone's
score) and it never penalised noise. Selection order is: gates → silhouette.

---

## 7. Reproducibility

Every run records, in `<track>/run_log.txt`:

- the exact command, working directory, git commit and data path;
- `SEED = 42` for Python, NumPy, scikit-learn, LightGBM (`deterministic=True`,
  `force_row_wise=True`) and Optuna's `TPESampler`;
- library versions (Python, NumPy, pandas, scikit-learn, LightGBM, Optuna, joblib);
- the tuning budget (8 Optuna trials) and `k = 60`.

Artifacts: `<track>/artifacts/best_model.joblib` (full pipeline: preprocessing +
model) and `model_metadata.joblib` (feature list, threshold, seed).

Results: `<track>/results/*.csv`, `<track>/results/summary.json`,
`<track>/summary.md`.

---

## 8. Compliance checklist

| Requirement | Regression | Classification | Clustering |
|---|:--:|:--:|:--:|
| Split before any fit | ✓ | ✓ | ✓ |
| Chronological holdout | ✓ | ✓ | ✓ |
| Duplicate groups never straddle a boundary | ✓ | ✓ | ✓ |
| Forward-chaining CV | ✓ | ✓ | n/a |
| Preprocessing inside pipeline | ✓ | ✓ | ✓ (train-fit, transform-only on holdout) |
| Selection uses CV/train only | ✓ | ✓ | ✓ |
| Threshold tuned on OOF only | n/a | ✓ | n/a |
| No labels in features | ✓ | ✓ | ✓ |
| Holdout scored once | ✓ | ✓ | ✓ |
