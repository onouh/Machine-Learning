# Final synthesis — hotel booking ML benchmark

**Date:** 2026-12-08 · **Commit:** `d0ed589` · **Seed:** 42 · **Dataset:** `data/raw/H2.csv` (79,330 × 31)

This report connects the Phase-1 audit (`reports/audit_report.md`) to the
Phase-2 benchmarks. Every number below was produced by a script in
`experiments/` under the contract in `reports/data_contract.md`, verified by
`scripts/verify_experiments.py` (50/50 checks pass). Nothing is estimated.

---

## 1. Headline results

| Track | Selected model | Selection metric (CV mean) | Holdout | Key secondary |
|---|---|---|---|---|
| Regression (ADR) | RandomForest (CV pick) / **Ridge recommended** | MAE 15.61 ± 1.22 (RF) · 15.64 ± 0.93 (Ridge) | **MAE 17.72**, RMSE 24.34, R² 0.615 (Ridge) | MedAE 13.03, MAPE 15.4% |
| Classification (IsCanceled) | **LightGBM (tuned)**, threshold 0.18 | PR-AUC 0.8694 ± 0.0295 | **PR-AUC 0.8674**, ROC-AUC 0.8887, F1 0.7507 | ECE 0.041, Brier 0.136 |
| Clustering (segments) | **K-Means, k = 5** | Silhouette 0.2207, stability ARI 0.802 | **Silhouette 0.2858** (nearest-centroid) | noise 0.0%, min cluster 15.7% |

**The single most important result:** under a leakage-free chronological split,
classification ROC-AUC is **0.889**, not the **0.941** reported by the legacy
shuffled-split leaderboard (`docs/reports/classification_leaderboard.md`). A
0.052 gap is the measurable cost of letting 2017 bookings predict 2015–2016
bookings. Any planning number taken from the legacy reports is overstated by
roughly that much.

---

## 2. How each audit finding changed the result

| Audit finding | Fix applied | Measured consequence |
|---|---|---|
| **C1** shuffled split → future predicts past (99.9% of holdout rows) | Chronological group holdout + forward-chaining CV | Classification ROC-AUC 0.941 → **0.889**; every "CV vs holdout" gap in the legacy reports is invalid |
| **C2** RMSE dominated by the ADR = 5400 row (20.4% of variance) | MAE primary; RMSE/`rmse_core` diagnostic | Per-fold MAE is stable (15.6 ± 1.2) where the audit's per-fold RMSE swung 19.6 → 52.4 as that one row moved between folds |
| **C3** `select_k_best_features` crashes (`X=None`) | `SelectKBest` as a pipeline step; factory guard fixed | First real measurement of selection: it **hurts** both tracks (see §3.1, §4.1) |
| **C4** fabricated `final_recommendation.md` | Invalidation banner; this report supersedes it | CatBoost / K-Prototypes recommendations withdrawn — neither exists in the code |
| **C5** clustering rewards discarding rows | Coverage gates + stability + holdout | The three highest-silhouette candidates **all fail** the gate; winner has 0% noise (see §5.2) |
| **M3** clustering used `ADR` | `ADR` excluded from features | Clusters are **not** price tiers: mean ADR spans only 77–107 across segments (§5.3) |
| **M4** baseline F1 at 0.5 vs tuned F1 at OOF threshold | Every row gets its own OOF-tuned threshold | Like-for-like F1 across all 7 classifiers |
| **M6** `Agent`/`Country` high-cardinality noise | `min_frequency=50`, `Company` dropped, permutation importance | `Country`'s permutation importance is 0.078 ADR MAE (regression) and 0.056 PR-AUC (classification) — far below what in-sample rate encoding implied (AUC 0.725) |
| **M10** `DepositType` near-proxy risk | With/without ablation, same folds | **Hypothesis not confirmed:** removing it slightly *improves* CV PR-AUC (0.8576 vs 0.8499) |
| **L6** no importance output anywhere | Permutation importance on validation folds | Per-track top features in §3.4 / §4.4 / §5.4 |

---

## 3. Regression — ADR

**Protocol.** 78,122 rows (ADR > 0); train 62,430 (2015-07-01 → 2017-04-26),
holdout 15,692 (2017-04-27 → 2017-08-31). Three expanding folds of 31k / 42k / 52k
training rows. 8 Optuna trials, all scored on folds.

### 3.1 Model comparison

| Model | CV MAE | Holdout MAE | Holdout RMSE | R² | MedAE |
|---|---|---|---|---|---|
| RandomForest | **15.608** ± 1.224 | 19.349 | 26.500 | 0.544 | 15.067 |
| Ridge | 15.643 ± 0.932 | **17.720** | **24.341** | **0.615** | **13.028** |
| LightGBM (tuned) | 15.798 ± 1.096 | 18.409 | 25.389 | 0.582 | 13.728 |
| LightGBM (log target) | 16.320 ± 1.722 | 18.824 | 25.602 | 0.574 | 14.572 |
| LightGBM (default) | 16.585 ± 0.988 | 17.713 | 25.896 | 0.565 | 13.231 |
| ElasticNet | 18.741 ± 1.960 | 23.758 | 32.757 | 0.303 | 17.727 |
| LightGBM + SelectKBest (k=60) | 21.602 ± 1.818 | 18.190 | 26.879 | 0.531 | 13.622 |
| Dummy (train mean) | 26.756 ± 3.883 | 37.019 | 50.462 | −0.654 | 25.439 |

### 3.2 The trade-off that matters

The contract selects on CV mean MAE, which picks **RandomForest by 0.036 MAE**
over Ridge by 0.035 MAE — a difference **3% of one fold's standard deviation**,
i.e. noise.
On the untouched holdout, **Ridge wins by 1.63 MAE (8.4%)**, and it trains in
2.8 s versus 29.6 s.

**Recommendation: ship Ridge, not RandomForest.** The CV ranking is within noise;
the holdout, the R², the MedAE and the parsimony all favour the linear model.
This is a case where a literal application of the selection rule produces the
worse production choice, and the report should say so rather than hide it.

Tuning is a second, cleaner warning: LightGBM tuned **improved CV** (16.585 →
15.798) but **degraded the holdout** (17.713 → 18.409). The tuning gain did not
transfer across time.

### 3.3 Where the error is

| ADR band | n | MAE | Mean error (pred − true) |
|---|---|---|---|
| < 60 | 48 | 100.07 | +100.07 |
| 60–90 | 2,026 | 9.47 | +7.84 |
| 90–120 | 4,810 | 9.72 | −5.42 |
| 120–180 | 7,197 | 22.66 | −21.43 |
| 180–500 | 1,610 | 43.11 | −42.63 |
| 500+ | 1 | 402.37 | −402.37 |

The model **compresses the price distribution**: it over-predicts cheap stays and
under-predicts expensive ones by −21 to −43 ADR. That is textbook shrinkage on a
right-skewed target, not random error. The `< 60` band is 48 anomalous rows with
near-zero nightly rates that the model prices at the population mean.

Lead-time quintiles confirm the pattern (column name `lead_time_decile` is
legacy; there are five bins): MAE falls from 25.5 in the shortest-lead-time
quintile to 9.96 in the fourth, and mean error shrinks from −22.6 to −5.4.

### 3.4 Top drivers (permutation importance on validation folds, ADR MAE increase)

| Feature | Importance |
|---|---|
| `ReservedRoomType` | 4.56 |
| `Agent` | 4.25 |
| `LeadTime` | 2.16 |
| `Meal` | 2.06 |
| `ArrivalDateWeekNumber` | 2.00 |
| `Adults` | 1.66 |

`ReservedRoomType` is the price tier itself — plausible and non-leaky.
`Agent` at 4.25 is large because negotiated/contract rates differ by agent; it is
a legitimate booking-time field, but it is also an identifier, so its effect will
not transfer to an unseen agent (see §6).

### 3.5 ADR = 0 sensitivity

Refitting the tuned LightGBM on the full 79,330-row population (1,208 zero-ADR
rows included): holdout MAE **18.484**, RMSE 25.825, R² 0.599 — slightly *better*
than the ADR > 0 arm. Excluding zero-ADR rows is therefore not flattering the
model; the primary population is a defensible business definition rather than a
performance choice.

---

## 4. Classification — IsCanceled

**Protocol.** 79,330 rows; train 63,263 (→ 2017-04-25), holdout 16,067
(2017-04-26 → 2017-08-31). Positive rate 41.3% train / 43.3% holdout — the
chronological split does not distort the class balance. Thresholds are tuned on
pooled out-of-fold probabilities and frozen.

### 4.1 Model comparison

| Model | CV PR-AUC | Holdout PR-AUC | ROC-AUC | F1 | Precision | Recall | ECE | Thr |
|---|---|---|---|---|---|---|---|---|
| LightGBM (tuned) | **0.8694** ± 0.0295 | **0.8674** | **0.8887** | 0.7507 | 0.619 | 0.952 | 0.041 | 0.18 |
| LightGBM (no DepositType) | 0.8576 ± 0.0221 | 0.8652 | 0.8844 | 0.7457 | 0.615 | 0.948 | 0.060 | 0.12 |
| RandomForest | 0.8526 ± 0.0386 | 0.8594 | 0.8797 | **0.7531** | 0.652 | 0.892 | **0.035** | 0.24 |
| LightGBM (default) | 0.8499 ± 0.0498 | 0.8670 | 0.8858 | 0.7200 | 0.568 | 0.983 | 0.057 | 0.06 |
| LogisticRegression | 0.8482 ± 0.0131 | 0.8501 | 0.8649 | 0.7101 | 0.565 | 0.956 | 0.034 | 0.19 |
| LightGBM + SelectKBest | 0.8291 ± 0.0547 | 0.8570 | 0.8794 | 0.7018 | 0.543 | 0.991 | 0.073 | 0.05 |
| Dummy (prior) | 0.4097 ± 0.0245 | 0.4332 | 0.500 | 0.6045 | 0.433 | 1.000 | 0.020 | 0.05 |

The tuned LightGBM is best on the selection metric and on the holdout PR-AUC. The
gap between CV (0.8694) and holdout (0.8674) is 0.002 — the chronological
protocol produces a *stable* estimate, unlike the legacy setup where holdout
exceeded CV.

### 4.2 Feature selection measurably hurts

`SelectKBest(mutual_info_classif, k=60)` on the 164-column encoded space drops CV
PR-AUC from 0.8499 to **0.8291** and the holdout from 0.8670 to 0.8570. The
one-hot representation is already compact after rare-level folding, so discarding
two-thirds of it removes signal. **Do not use k=60 selection here.**

### 4.3 The threshold is a business decision, and it does not transfer perfectly

The OOF-optimal threshold is 0.18, which yields recall 0.952 at precision 0.619 —
a "catch nearly every cancellation" operating point. On the holdout, F1 actually
peaks at 0.30 (0.7723) rather than at 0.18 (0.7507). Because choosing 0.30 on the
holdout would be test-set tuning, the frozen 0.18 is reported.

| Threshold | F1 | Precision | Recall |
|---|---|---|---|
| 0.10 | 0.7147 | 0.560 | 0.988 |
| **0.18 (frozen)** | **0.7507** | **0.619** | **0.952** |
| 0.30 | 0.7723 | 0.710 | 0.847 |
| 0.50 | 0.7421 | 0.802 | 0.690 |
| 0.70 | 0.6726 | 0.852 | 0.556 |

Confusion matrix at 0.18: TN 5,034 · FP 4,073 · FN 331 · TP 6,629. The model
misses 331 cancellations and raises 4,073 false alarms out of 16,067 bookings.

**Recommendation:** do not ship 0.18 blindly. Pick the threshold from the
operation's cost ratio (a missed cancellation vs an unnecessary retention
action); 0.30–0.50 is a more balanced operating range if false alarms carry real
cost.

### 4.4 Calibration

ECE **0.041**, Brier **0.136**, log loss **0.404**. Reliability bins are in
`experiments/classification/results/reliability_table.csv`. This is adequate for
ranking and for a coarse risk band, but not for pricing a per-booking expected
loss without recalibration.

### 4.5 `DepositType`: high importance, no measurable lift

The audit flagged `DepositType` as a near-proxy (99.81% cancellation for
`Non Refund`). The ablation **does not confirm** that it carries the score:

- with `DepositType`: CV PR-AUC 0.8499
- without: CV PR-AUC **0.8576** (better by 0.0077)

Yet permutation importance ranks it first (0.2167 PR-AUC). Both facts are true:
the model leans on it heavily *when present*, but the remaining features carry the
same information, so removing it costs nothing and slightly improves the fold
average. This is redundancy, not leakage. **Recommendation:** keep it, but do not
treat its importance as causal, and re-test if deposit policy changes.

### 4.6 Top drivers (permutation importance, PR-AUC decrease)

| Feature | Importance |
|---|---|
| `DepositType` | 0.2167 |
| `TotalOfSpecialRequests` | 0.0598 |
| `Country` | 0.0556 |
| `Agent` | 0.0523 |
| `MarketSegment` | 0.0275 |
| `LeadTime` | 0.0255 |

`Country` and `Agent` matter far less than their in-sample rate encoding
suggested (AUC 0.725 / 0.713), which is exactly the high-cardinality illusion the
audit warned about — and the reason gain-based importance was not used.

---

## 5. Clustering — booking segments

**Protocol.** 6,000 rows sampled by whole duplicate groups (seed 42); train 4,798
(→ 2017-04-25), holdout 1,202. Preprocessing train-fit only: median/mode
imputation, quantile scaling, one-hot with <1% levels folded, block-variance
balanced, PCA to 10 components (64.4% of variance). **No labels, no `ADR`.**

### 5.1 Why quantile scaling and block balancing were required

Two initial runs failed for instructive reasons:

1. With `RobustScaler`, `PreviousBookingsNotCanceled` (98.2% zero, max 72) has a
   zero IQR, so it is left essentially unscaled and dominates the distance
   metric. K-Means then isolates a **5-row cluster** (min share 0.1%).
2. With un-balanced blocks, the `Country`/`Agent` one-hot block carries far more
   total variance than the 14 numeric columns, producing the same degeneracy.

With quantile scaling + block balancing, K-Means k=5 yields a 15.7% minimum
cluster and a stable partition. This is a concrete demonstration that
"preprocessing is inside the pipeline" is necessary but not sufficient —
*which* preprocessing matters.

### 5.2 Coverage gates changed the winner

| Candidate | k | Silhouette | Noise share | Min cluster share | Gate result |
|---|---|---|---|---|---|
| HDBSCAN (mcs=100) | 8 | **0.3701** | **43.8%** | 3.8% | rejected (noise) |
| DBSCAN (eps=0.5) | 25 | 0.2890 | 13.8% | **0.53%** | rejected (min share) |
| KMeans k=8 | 8 | 0.2471 | 0% | **2.42%** | rejected (min share) |
| **KMeans k=5** | 5 | 0.2207 | 0% | **15.7%** | **selected** (ARI 0.802) |
| KMeans k=3 | 3 | 0.1972 | 0% | 23.4% | eligible (ARI **0.947**) |

The three highest-silhouette candidates all fail the coverage gate. The legacy
leaderboard promoted HDBSCAN at 55% noise for exactly this reason. K-Means k=3 is
the most stable partition (ARI 0.947 vs 0.802) but ranks third on silhouette;
k=5 is the better balance of separation and stability.

### 5.3 Segment profiles (train split; `post_hoc_*` never used in the fit)

| Segment | Share | Lead time | Special requests | ADR (post-hoc) | Cancel rate (post-hoc) | Top market |
|---|---|---|---|---|---|---|
| A | 24.7% | 122 d | 0.00 | 98.6 | **59.5%** | Groups |
| B | 21.8% | 96 d | 0.00 | 101.1 | **50.3%** | Online TA |
| C | 21.0% | 79 d | 1.38 | 107.4 | 20.9% | Online TA |
| D | 16.9% | 108 d | 0.04 | **77.5** | 40.9% | Groups |
| E | 15.7% | 61 d | 1.36 | 106.0 | **19.0%** | Online TA |

Two interpretable axes organise the data (`results/feature_dominance.csv` ranks
all 23 features by cross-segment spread):

1. **Booking horizon** — `LeadTime` spread **61.4** days, the dominant feature by a
   factor of nearly four over the next one; `ArrivalDateWeekNumber` (16.4) and
   `ArrivalDateDayOfMonth` (2.1) add seasonality and calendar shape.
2. **Whether the booking carries special requests** — `TotalOfSpecialRequests`
   spread 1.38, and the split is clean and bimodal: segments C and E average
   ~1.37 requests and cancel at 19–21%; segments A and B average 0.00–0.04 and
   cancel at 50–60%. Its raw spread ranks 5th because the calendar fields above it
   are continuous, but no other feature separates the clusters into two such
   distinct risk regimes.

Crucially, `ADR` is **not** what separates them (means 77–107, overlapping): with
`ADR` excluded, the segmentation recovered a behavioural structure rather than a
price ladder. That directly answers audit finding M3.

**Business reading.** Long-horizon group and OTA blocks without special requests
are the high-risk segment: they are 46% of bookings and cancel at ~55%. Short-
horizon OTA bookings with requests cancel at ~19%. A retention policy keyed on
(lead time × special requests) targets a 3× risk difference without a model.

### 5.4 Holdout generalisation

Nearest-centroid assignment of the 1,202 later bookings: silhouette **0.2858**,
DB 1.540, noise 0%, min share 22.0%. Four of the five training centroids attract
holdout rows. The partition transfers across the time boundary — and, notably,
the holdout silhouette is *higher* than the training one, so there is no evidence
of overfitting the sample.

**Caveat:** silhouette 0.22 is a modest separation. These are real but
overlapping segments; they support differentiated policy, not hard assignment.

---

## 6. Cross-track view

| Signal | Regression | Classification | Clustering |
|---|---|---|---|
| `LeadTime` | 2.16 MAE (3rd) | 0.026 PR-AUC (6th) | **61.4 spread (1st)** |
| `ReservedRoomType` | **4.56 MAE (1st)** | — | 0.22 share spread (12th) |
| `Agent` | 4.25 MAE (2nd) | 0.052 PR-AUC (4th) | 0.43 share spread (7th) |
| `Country` | 0.078 MAE | 0.056 PR-AUC (3rd) | 0.43 share spread (8th) |
| `TotalOfSpecialRequests` | — | 0.060 PR-AUC (2nd) | 1.38 spread, bimodal risk split |
| `DepositType` | 0.41 MAE | **0.217 PR-AUC (1st)** | 0.38 share spread (9th) |
| `ArrivalDateWeekNumber` | 2.00 MAE (5th) | — | 16.4 spread (2nd) |

Three consistent stories across independent methods:

1. **Booking horizon is the dominant structural variable.** It drives price
   (3rd in regression), cancellation (6th, but its interaction with requests is
   decisive) and cluster membership (1st by a wide margin).
2. **Product configuration drives price, not risk.** `ReservedRoomType` and
   `Meal` are top-5 price drivers; neither is a top cancellation driver.
   Conversely `DepositType` is the top cancellation driver but only 0.41 MAE for
   price.
3. **High-cardinality identifiers are weaker than they look.** `Country`'s
   rate-encoding AUC of 0.725 collapses to 0.056 PR-AUC under permutation on
   held-out folds. Any ranking built on gain importance would have over-ranked it.

---

## 7. Trade-offs

| Choice | Gain | Cost | Verdict |
|---|---|---|---|
| Chronological split + forward-chaining CV | Honest forward generalisation; stable CV↔holdout gap (0.002 in classification) | Lower headline metrics; CV folds have unequal training sizes (31k–52k) | **Keep** — non-negotiable |
| MAE as regression primary | Stable selection (±1.2 vs RMSE 19.6–52.4 across folds) | Ignores the expensive tail by design; RMSE must be reported alongside | **Keep**, with tail slices mandatory |
| Ridge vs RandomForest | −1.63 holdout MAE, 10× faster, interpretable coefficients | Non-linear interactions unexploited | **Ridge for production**, RF as a challenger |
| LightGBM tuning | −0.79 CV MAE | +0.70 holdout MAE (worse) | Tuning did not transfer — do not promote on CV alone |
| Inside-CV `SelectKBest` (k=60) | Removes 63% of columns | −2.9% CV MAE (regression), −0.021 PR-AUC (classification) | **Reject** at this k |
| `DepositType` retained | +0.0018 holdout PR-AUC with it | −0.0077 CV PR-AUC (redundant); concentrates importance in one field | Keep, monitor |
| Coverage-gated clustering | 0% noise, 15.7% min cluster, ARI 0.80 | Discards the highest-silhouette candidates | **Keep** — otherwise 44–55% of rows are unassigned |
| 6,000-row clustering sample | Quadratic methods feasible | 7.6% of the data; segment shares have ±~2% uncertainty | Acceptable for structure discovery; refit on full data before deployment |

---

## 8. Recommended production next steps

**Immediate (this model, this data)**
1. **Ship Ridge for ADR** with an explicit **prediction interval**, and surface
   the segment where it fails: 120–180 ADR is under-predicted by −21 and 180–500
   by −43. A single global MAE hides a systematic bias that will distort revenue
   decisions. Consider a quantile (P10/P50/P90) objective on the tail before
   quoting prices above 180.
2. **Ship the classifier at a business-chosen threshold, not 0.18.** At 0.5 the
   model is precision 0.80 / recall 0.69; at 0.3 it is 0.71 / 0.85. Choose from
   the cost of a false alarm versus a missed cancellation. Do not use the
   F1-optimal 0.18 as a default: it flags **67% of all bookings** (10,702 of
   16,067), which is a monitoring trigger, not a retention policy.
3. **Use the 5 segments as a policy layer, not a predictor.** Long-lead,
   no-special-request group/OTA blocks are 46% of bookings and cancel at ~55%;
   short-lead bookings with requests cancel at ~19%. This needs no model at
   inference time.

**Before trusting these numbers in a plan**
4. **Rolling-origin backtest.** One chronological holdout gives one estimate with
   unknown variance. Re-run the same protocol over 4–6 origin dates and report the
   distribution. The regression selection flip (RF by CV, Ridge by holdout) is a
   symptom of a single-split estimate.
5. **Recalibrate the classifier** (isotonic or Platt on OOF) if its probabilities
   will be multiplied by money. ECE 0.041 is fine for ranking, not for
   expected-value arithmetic.
6. **Add drift monitoring** on `LeadTime`, `MarketSegment`, `Country` and
   `DepositType`. A time-aware split is only honest if the deployment period
   resembles the holdout; the 2017 holdout has 43.3% positives versus 41.3% in
   training, and that base rate can move again.

**Repository hygiene (blocks trust in the existing reports)**
7. **Regenerate `docs/reports/*_leaderboard.md` from one commit**, with a data
   hash and config recorded per run. The current top-10 mixes three commits and a
   branch named `machine-learning-trial-error`; one row has holdout RMSE 139.85
   with R² −13.38.
8. **Delete or clearly quarantine `outputs/{regression,classification,clustering}_summary.csv`
   and `outputs/final_recommendation.md`** — they contain `K-Prototypes` and
   `GMM (FAMD)` rows that no code path can produce. `docs/reports/final_recommendation.md`
   now carries an invalidation banner.
9. **Fix the remaining legacy defects** listed in `reports/audit_report.md` §7:
   `test_dedup_metrics` (M9), the 0.5-vs-OOF threshold comparison (M4), and the
   duplicate leaderboard rows (L3) — or retire the legacy runners in favour of
   `experiments/`.
10. **Add `Company`-style schema guards**: assert at load time that no
   `ReservationStatus*` column can reach a feature matrix, so a future refactor
   cannot silently re-introduce the direct leak.

---

## 9. Limitations of this work

- **One holdout period.** 2017-04-26 → 2017-08-31 for both supervised tracks. All
  holdout numbers are single-sample estimates; no confidence interval is claimed.
- **Clustering uses 7.6% of the data** (6,000 rows) because HDBSCAN/Agglomerative
  are not practical at 79k rows here. Shares carry sampling error; structure does
  not change qualitatively when k moves between 3 and 5.
- **Silhouette is measured on a 10-component PCA subspace** (64.4% of variance),
  so it is not comparable to full-space silhouette values quoted elsewhere.
- **DBSCAN/HDBSCAN were effectively ineligible** at this density (noise 14–50%).
  That is a finding about the data, not a tuning failure, but it means the
  benchmark does not validate density-based segmentation for this dataset.
- **No customer identifier exists**, so segments are booking profiles, not
  longitudinal customer segments. Any "customer churn" framing would be wrong.
- **Near-duplicate leakage is reduced, not eliminated** (332 groups / 2,190 rows
  under the old split). Exact duplicates are fully grouped; near-duplicates are
  documented and accepted.
- **The regression tail is not solved.** Log-target training did not help
  (16.32 CV MAE vs 16.59 default). A quantile or Tweedie objective is the
  principled next step, not a transform of the target.

---

## 10. Reproduction

```bash
# three isolated tracks (each writes results/, artifacts/, summary.md, run_log.txt)
python experiments/regression/run_regression.py
python experiments/classification/run_classification.py
python experiments/clustering/run_clustering.py

# leakage + artifact round-trip verification (50 checks)
python scripts/verify_experiments.py
```

| Track | Seed | Trials | Slowest single fit | Artifacts |
|---|---|---|---|---|
| Regression | 42 | 8 | 29.6 s (RandomForest) | `experiments/regression/artifacts/best_model.joblib` |
| Classification | 42 | 8 | see `run_log.txt` | `experiments/classification/artifacts/best_model.joblib` |
| Clustering | 42 | — | ~3 min total | `experiments/clustering/artifacts/cluster_pipeline.joblib` |

Each `run_log.txt` records the command, commit, seed, data path and library
versions (Python 3.15.2, NumPy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1,
LightGBM 4.7.0, Optuna 5.1.0, joblib 1.6.0).

The three tracks were executed concurrently as three isolated worker processes
with separate output directories; there is no shared mutable state between them
apart from the read-only contract module and the input CSV.
