# ML audit — City Hotel H2 (regression / classification / clustering)

**Audit date:** 2026-12-08
**Scope:** `src/hotel_booking/**`, `scripts/**`, `docs/**`, `outputs/**`, `data/**`
**Dataset:** `data/raw/H2.csv` — 79,330 × 31, arrivals 2015-07-01 → 2017-08-31
**Method:** static reading of every runner, splitter and reporting module, plus
executed measurements against the real CSV (no synthetic data, no estimated
numbers). Every figure below was produced by a command that is reproducible from
this report.

**Findings:** 5 Critical · 11 Moderate · 6 Low.

---

## 0. Executive summary

The repository already implements more leakage discipline than most student
projects: preprocessing lives in scikit-learn `Pipeline`s, duplicate rows are
hashed into groups, tuning is CV-based, and the holdout is report-only. Those
controls are real and were verified.

They are undermined by five defects that make the published benchmark numbers
unusable as decisions:

1. **Splits are shuffled in time.** 99.9% of the supervised holdout rows arrive
   before the latest training arrival date. The model is trained on 2017 stays to
   predict 2015–2016 stays.
2. **RMSE selection is driven by one row.** A single `ADR = 5400` booking carries
   20.4% of total ADR variance and swings one CV fold from ~20 to 52 RMSE.
3. **The feature-selection stage cannot run.** `select_k_best_features` is called
   with `X=None` and raises `AttributeError`; every "feature selected" result in
   the reports is therefore impossible.
4. **`docs/reports/final_recommendation.md` recommends models and metrics that do
   not exist** in the code or the leaderboards (CatBoost for classification,
   K-Prototypes for clustering, LGBM numbers that belong to XGBoost).
5. **Clustering ranks a partition that discards 55% of the data as noise**, tuned
   and scored on the same rows.

Phase 2 was executed under a new contract (`reports/data_contract.md`,
`experiments/shared/contract.py`) that fixes 1–3 and 5 for all three tracks.

**Update (remediation pass).** Findings 1–5 and every Moderate/Low item except
those explicitly documented as accepted trade-offs are now fixed **in `src/`**,
not only in `experiments/`. The legacy runners, the leaderboard ranking rule and
the clustering selection score were corrected; see §7 for the per-item status
and the verification that was run.

---

## 1. Severity-ranked findings

### CRITICAL

---

#### C1 — Temporal leakage: shuffled splits let the future predict the past

**Files**
- `src/hotel_booking/preprocessing/leakage.py:140–175` — `group_holdout_indices`
- `src/hotel_booking/regression/runner.py:311–333` — `split_data`
- `src/hotel_booking/classification/runner.py:350–372` — `split_data`
- `src/hotel_booking/preprocessing/leakage.py:692–740` — `get_cv_splitter` (`shuffle=True`)

**What the code does.** Both supervised runners call `group_holdout_indices`,
which takes the first fold of a **shuffled** `StratifiedGroupKFold`/`GroupKFold`.
Grouping prevents duplicate rows from straddling the split, but the split is
otherwise random across the whole 2015-07 → 2017-08 window. CV folds are shuffled
the same way.

**Measured evidence (`drop_zero_adr=True`, seed 42, n = 78,122):**

| Quantity | Value |
|---|---|
| Old holdout rows | 15,603 |
| Holdout rows arriving **before** the latest training arrival date | **15,584 (99.9%)** |
| Training arrival range | 2015-07-01 → 2017-08-31 |
| Holdout arrival range | 2015-07-01 → 2017-08-31 |

**Why it matters.** `ArrivalDateYear` correlates 0.249 with `ADR` and
`ArrivalDateMonth` carries seasonality; cancellation behaviour also drifts by
year. A random split lets the model read the future year's rate level while
scoring the past, so the reported generalisation is not the deployment
generalisation. It also explains the impossible pattern in
`docs/reports/classification_summary.csv`: RandomForest scores **0.9356 ROC-AUC on
the holdout but only 0.8722 on its own training rows** — unseen data is "easier"
than seen data because the split is not exchangeable.

**Remediation (implemented in Phase 2).** Chronological, group-aware holdout plus
forward-chaining CV: order duplicate groups by earliest arrival date, hold out
the last 20% of rows, snap the cut to a calendar date, and train each fold only
on earlier blocks. See `experiments/shared/contract.py::chronological_split` and
`::expanding_folds`; specification in `reports/data_contract.md` §3.

*Accepted trade-off:* arrival-date components stay as features (an agent knows
the stay date at booking time). With a chronological split they test forward
extrapolation rather than leaking the future.

---

#### C2 — Regression selects on RMSE, which one observation controls

**Files**
- `src/hotel_booking/regression/runner.py:103` — `PRIMARY_METRIC = "rmse"`
- `src/hotel_booking/regression/runner.py:409–425` — `regression_metrics`
- `src/hotel_booking/reporting/leaderboard.py:47–52` — ranks on `rmse_cv_mean`

**Measured evidence (n = 78,122, ADR > 0):**

| Quantity | Value |
|---|---|
| ADR mean / median / max | 105.85 / 99.9 / 5400 |
| ADR skew / excess kurtosis | **26.61** / **3257.4** |
| Rows with ADR > 500 / > 1000 / > 2000 | 2 / 1 / 1 |
| Share of total ADR variance contributed by the single ADR = 5400 row | **20.42%** |
| Ridge per-fold RMSE (5 shuffled group folds) | 19.58, 20.26, **52.36**, 21.55, 19.56 |
| Per-fold MAE, same folds | 14.00, 14.17, 14.40, 14.63, 13.90 |

The ADR = 5400 row lands in exactly one fold. That fold's RMSE is 2.4–2.7× the
others, which is why the tracked leaderboard reports `rmse_cv = 22.94 ± 13.55`:
the "±" is one observation, not model variance.

**Why it matters.** Model ranking on the leaderboard turns on differences of
0.2–0.7 RMSE — smaller than the influence of a single row. The derived
`train_cv_gap` and `overfit_flag` columns (`regression_summary.csv`) inherit the
same noise and are not interpretable.

**Remediation.** Primary metric is **MAE** (per-fold MAE is stable at 13.9–14.6),
with MedAE, `mae_core`/`rmse_core` (ADR ≤ 500), P95 absolute error and RMSE
reported as secondary/diagnostic. A log-target variant is benchmarked explicitly
(`LightGBM_log_target`) rather than assumed to help. See
`reports/data_contract.md` §6.1.

---

#### C3 — The feature-selection stage is dead code and crashes when enabled

**Files**
- `src/hotel_booking/preprocessing/leakage.py:591–640` — `select_k_best_features`
- `src/hotel_booking/regression/runner.py:388–399` — call site
- `src/hotel_booking/classification/runner.py:461–472` — call site

**What the code does.**

```python
def select_k_best_features(X, y, k, score_func="f_regression"):
    if not (1 <= k <= X.shape[1]):        # line 614
        raise ValueError(...)
```

Both call sites pass `X=None, y=None` (the real matrix only exists at `fit`
time inside the `Pipeline`), so the guard dereferences `None`.

**Measured evidence.** Executing the factory exactly as the runners call it:

```
>>> select_k_best_features(None, None, 20, "f_regression")
AttributeError: 'NoneType' object has no attribute 'shape'
```

**Why it matters.** `use_select_k=True` / the documented "Feature Selected"
stage raises before a single model is fitted. Any result attributed to that
stage — in a report, a summary CSV or a prose claim — cannot have come from this
code. It also means the project has **no working feature-selection comparison**,
one of the explicit assignment requirements.

**Remediation.** Validate `k ≥ 1` in the factory and drop the `X.shape` check
(the selector validates at `fit`). Phase 2 uses `SelectKBest` as a pipeline step
and benchmarks it against the identical model without selection. Fix applied to
`src/hotel_booking/preprocessing/leakage.py` — see §7.

---

#### C4 — Tracked recommendation contains fabricated models and metrics

**File:** `docs/reports/final_recommendation.md` (duplicated at
`outputs/final_recommendation.md`)

| Claim in the file | Line | Reality |
|---|---|---|
| "Winner: LGBMRegressor … CV RMSE 22.94 (mean ± 1.12) … Holdout 22.35" | 5–7 | 22.9417 / 22.3461 are the **XGBRegressor optimized** row (`docs/reports/regression_leaderboard.md:12`). `LGBMRegressor`'s actual best is CV 24.1263 / holdout **41.3315** (`:18`). The logged `rmse_cv_std` is **13.55**, not 1.12 — and "implied from run data" signals it was not read from the store. |
| "Winner: CatBoost Classifier … CV ROC-AUC 0.891 … Holdout 0.878" | 13–20 | **No CatBoostClassifier exists** in `available_model_factories` (`classification/runner.py:156–230`). The leaderboard winner is `VotingClassifier` at 0.9393 / 0.9410, and the worst listed family (LogisticRegression) is 0.8297 — 0.891 matches nothing. |
| "Winner: K-Prototypes (optimized, k=5)" | 20–26 | **K-Prototypes is not implemented anywhere.** `grep -rn "K-Prototypes\|KPrototypes"` matches only these two markdown files. Actual winner: `HDBSCAN` (baseline) on the legacy composite. |
| "Feature dominance audit shows the top feature carries only 12% of mutual information" | 26 | No such number exists in `docs/reports/clustering_feature_dominance.md`. |

**Also affected:** `outputs/regression_summary.csv`,
`outputs/classification_summary.csv` and `outputs/clustering_summary.csv`
contain rows (`K-Prototypes`, `GMM (FAMD)`, `K-Means`) and round metric values
(0.42 / 452.3 / 1.85) that no code path in this repository can emit. They
contradict the generated `docs/reports/*_leaderboard.md` files in the same
repository.

**Why it matters.** These are the reader-facing conclusions. A reviewer who reads
only `final_recommendation.md` is told to deploy three models, two of which do
not exist in the codebase.

**Remediation.** A dated invalidation banner was added at the top of
`docs/reports/final_recommendation.md` pointing to `reports/final_summary.md`.
Fabricated `outputs/*_summary.csv` files are left in place (they are generated
output, not source) but are explicitly marked untrusted here. Regenerate reports
only from a single commit's MLflow store.

---

#### C5 — Clustering selects on the same rows it scores, and the score ignores noise

**Files**
- `src/hotel_booking/clustering/runner.py:728–765` — `run_optimization` objective
- `src/hotel_booking/reporting/leaderboard.py:77–111` — `composite_scores`
- `src/hotel_booking/clustering/runner.py:262–307` — `clustering_metrics`

**What the code does.** The Optuna objective calls
`estimator.fit_predict(embedding)` and returns the silhouette of those same
labels on that same embedding — no held-out fold, no resample. The leaderboard's
composite min-max normalises silhouette, Calinski-Harabasz and Davies-Bouldin
across the candidate set and applies only a `min_cluster_share` penalty; there is
no term for `noise_share`, and `clustering_metrics` computes silhouette **only on
rows with `label ≥ 0`** (line 296–304).

**Measured evidence (from the tracked leaderboard):**

| Rank | Model | Composite | Silhouette | Noise share |
|---|---|---|---|---|
| 1 | HDBSCAN (baseline) | 0.8366 | 0.3740 | **0.5514** |
| 2 | KMeans_k3 | 0.6230 | 0.1797 | 0.0000 |

**Why it matters.** The winner is a partition that leaves 55% of bookings
unassigned and is then scored on the 45% it kept. A min-max composite is also
set-relative: adding one candidate changes every other candidate's score, so
scores are not comparable across runs or report versions.

**Remediation.** Coverage gates (`noise_share ≤ 0.20`, `min_cluster_share ≥
0.05`), ARI stability across seeds and bootstrap refits, silhouette-only ranking
among survivors, holdout evaluated by nearest-centroid assignment. See
`reports/data_contract.md` §6.3 and `experiments/clustering/run_clustering.py`.

---

### MODERATE

---

#### M1 — Near-duplicate rows still cross the split

**File:** `src/hotel_booking/preprocessing/leakage.py:121–137` — `duplicate_groups`

The hash covers the **full** feature vector. Rows that differ in one field are
separate groups.

**Measured evidence.** Grouping on a 14-field booking key (`LeadTime`,
arrival Y/M/D, both stay lengths, adults/children/babies, country, market
segment, channel, reserved room type, ADR): 49,815 groups, 6,323 multi-row
groups, and **332 groups (2,190 rows) straddle the old train/holdout boundary**.

**Impact.** A small optimism in the holdout; far smaller than C1 but not zero.

**Remediation.** Phase 2 keeps exact grouping and reports the residual. A future
improvement is fuzzy grouping on stable keys (stay dates + stay lengths +
country), accepting that it also collapses genuinely distinct bookings.

---

#### M2 — Holdout and CV folds are not exchangeable

**File:** `src/hotel_booking/preprocessing/leakage.py:140–175`

`group_holdout_indices` returns "the first fold" of a shuffled group K-fold. With
duplicate groups clustered in arrival-time blocks, one fold absorbs the
`ADR = 5400` row and the rest do not.

**Measured evidence.** Per-fold Ridge RMSE 19.58 / 20.26 / **52.36** / 21.55 /
19.56. The old holdout's maximum ADR is **510** while training's is **5400**. In
classification, every row of `docs/reports/classification_summary.csv` shows
holdout ROC-AUC **above** CV, and RandomForest's holdout (0.9356) is above its
training score (0.8722).

**Impact.** "CV vs holdout gap" and `overfit_flag` measure fold composition, not
generalisation.

**Remediation.** Fixed by C1's chronological split and forward-chaining folds,
where fold *i* is always a later time block than its training data.

---

#### M3 — Clustering includes `ADR`, the regression target

**Files**
- `src/hotel_booking/preprocessing/leakage.py:90–102` — `CLUSTERING_LEAKAGE_COLUMNS`
- `src/hotel_booking/clustering/runner.py:109, 131–133`

`CLUSTERING_LEAKAGE_COLUMNS` lists five fields but **not `ADR`**, so
`get_feature_columns` returns it and the segmentation is partly a price
partition. `ADR` is the supervised target of the regression track in the same
project.

**Impact.** "Unsupervised structure" partly re-derives another track's label,
and any cross-track comparison of important features is circular.

**Remediation.** Phase 2 excludes `ADR` from clustering features and reports it
only as `post_hoc_mean_adr` in the profile table.

---

#### M4 — Baseline and tuned F1 use different decision rules

**Files**
- `src/hotel_booking/classification/runner.py:754` — baseline `threshold=0.5`
- `src/hotel_booking/classification/runner.py:779` — baseline dedup `threshold=0.5`
- `src/hotel_booking/classification/runner.py:1063` — tuned `best_threshold(OOF)`
- `src/hotel_booking/classification/runner.py:1226` — ensembles `best_threshold(OOF)`

Baseline rows are scored at a fixed 0.5; optimized and ensemble rows at their
OOF-optimal threshold. The leaderboard prints F1 for both without flagging the
difference.

**Impact.** Baseline F1 is systematically understated relative to tuned F1, which
inflates the apparent gain from tuning.

**Remediation.** Phase 2 tunes the threshold for **every** row from its own OOF
probabilities before computing F1.

---

#### M5 — The leaderboard mixes runs from different commits, branches and data versions

**Files:** `docs/reports/regression_leaderboard.md:9–20`,
`docs/reports/classification_leaderboard.md:9–20`

The top-10 tables mix commits `1dff925`, `f190752` and `d0ed589`; every run is
tagged `branch = machine-learning-trial-error`. The logged XGBoost baseline
params include `"enable_categorical": true`, which the current factory never
sets, so that row came from different code.

**Measured evidence.** That stale run's holdout RMSE is **139.85** with
`R² = −13.38` on a holdout whose maximum ADR is 510 — a model failure, sitting at
rank 5 of the current leaderboard.

**Impact.** Ranks and "% gain over baseline" combine non-comparable
measurements.

**Remediation.** Regenerate from one commit; record data hash, seed and config
next to every number. Phase 2 writes `run_log.txt` with commit, seed, versions
and command for each track.

**Remediation (done).** All three pipelines were re-run end to end on H2 from the
current `src/` (commit `d0ed589`) into a **fresh** MLflow store
(`artifacts/regen_docs/metrics.db`), because `ExperimentTracker.fetch_runs_df`
reads every run in a store and would otherwise mix pre-fix rows. Every published
table is generated from that store, not typed by hand: `*_leaderboard.md`
(rankings), `*_summary.csv` (the flat run table), `*_report.md` (contract, stage
results, ensemble membership), `ensemble_breakdown.csv`, `clustering_segments.md`
and `final_recommendation.md`. `README.md` links all of them. The shipped
registries are larger than this section's earlier "4-model baseline" wording:
11 baselines and 5 tuned families per supervised task, and every classification
baseline tunes its own decision threshold from its OOF probabilities (M4). The
reports state the counts they actually ranked rather than repeating the older
wording.

**Three files in `docs/reports/` were not part of the published set.** Neither
`README.md` nor this report cites `neural_experiment_report.md`,
`leakage_audit_report.md` or `seed_optimization_benchmark.csv`, and each one
states figures the current contract no longer uses: the neural report was written
against the pre-fix split (15,603 / 78,122 rows) with RMSE and R² primaries; the
leakage write-up quotes pre-fix line numbers and the old 15,867-row holdout; the
seed table is a synthetic-data sweep with RMSE columns, not H2. They moved to
`outputs/quarantine/legacy_docs/` with the reasons recorded in
`outputs/quarantine/README.md`. `docs/leakage_audit.md`, the one tracked page that
cited the leakage write-up, now points to the quarantined copy and names the
machine-checkable subset (`outputs/phase1_leakage_checks.csv`, written by
`neural.experiments.run_leakage_checks`). `docs/reports/` now holds only files the
pipeline writes from the regenerated store. `neural.experiments` now defaults its
narrative report to `outputs/`, so a re-run does not put it back in the published
directory; an explicit `--report-dir docs/reports` still would.

**Why the narrative reports are generated, not retired.** The audit never calls
`*_report.md` or `ensemble_breakdown.csv` superseded. C4 names
`final_recommendation.md` as the fabricated file, and M5 requires each published
table to match the code, so those files stay in the published set and are now
written by `write_task_report` / `write_ensemble_breakdown` from the summary
CSVs. Their pre-fix versions are kept in `outputs/quarantine/legacy_docs/` for
traceability: they stated "primary metric: RMSE", quoted the 61,921 / 16,201
split and listed `CatBoost` and `K-Prototypes` as ensemble members.

Three defects surfaced only under the real data and were fixed in `src/`:
`ResampledClassifier._take` passed the pipeline's **sparse** matrix through
`np.asarray`, which gives a 0-d object array, so `np.take` raised
`IndexError: index 1 is out of bounds for axis 0 with size 1` and aborted the
classification run in its class-balancing step; the clustering ranker fed
`composite_scores` only the three geometry columns, so the coverage gate never
saw `noise_share` and a 58%-noise HDBSCAN partition was promoted; and `log_run`
dropped the `in_sample_metrics` the runners computed, so M8 held in the code but
not in the store (the published `in_sample_*` columns were empty). They are now
logged under that prefix and read back by the summary writer.

---

#### M6 — High-cardinality quasi-identifiers dominate single-feature signal

**Files:** `src/hotel_booking/regression/runner.py:261–265`,
`src/hotel_booking/classification/runner.py:313–317`,
`src/hotel_booking/preprocessing/leakage.py:500–560` (`OneHotEncoder` without
`min_frequency` in every supervised runner call)

**Measured cardinality:** `Country` 166, `Agent` 224, `Company` 208.

**Measured single-feature AUC vs `IsCanceled`** (in-sample rate encoding, a
diagnostic upper bound): `Country` **0.7250**, `Agent` **0.7129**,
`DepositType` 0.6939, `LeadTime` 0.6903.

`Agent` is an identifier, and agent `9` alone accounts for **40.3%** of rows.
One-hot encoding it without rare-level folding produces ~224 dummies whose splits
are agent memorisation, and tree gain importance rewards exactly that.

**Impact.** Inflated apparent signal, brittle extrapolation to unseen agents,
and misleading feature-importance rankings.

**Remediation.** `min_frequency=50` folds rare levels in the shared preprocessor;
`Company` is dropped (95.3% missing); importance is reported by **permutation on
original columns**, not gain. Phase 2 applies all three.

---

#### M7 — Near-zero-variance columns

**Measured dominant-value share:** `Babies` **0.996**, `PreviousBookingsNotCanceled`
**0.982**, `IsRepeatedGuest` **0.979**, `RequiredCarParkingSpaces` **0.976**.

No column is exactly constant (`nunique = 1` count is zero), and none is a
constant after one-hot encoding.

**Impact.** Low. These columns contribute almost no signal but their gain
importance is unstable and they add four near-constant dimensions.

**Remediation.** Keep them (cost is negligible, and `Babies`/`RequiredCarParkingSpaces`
are semantically meaningful), but do not interpret their importance. A
`VarianceThreshold(0.0)` remains only in the QDA branch, where it is required for
numerical stability.

---

#### M8 — In-sample "train" metrics sit next to CV and holdout in the same table

**Files**
- `src/hotel_booking/regression/runner.py:427–442` — `compute_train_metrics`
- `src/hotel_booking/classification/runner.py:543–576` — `compute_train_metrics_classification`
- `src/hotel_booking/clustering/runner.py:686–700` — `train_metrics = dict(metrics)`

Model selection does not use them (selection is CV-based — verified), but
`docs/reports/regression_summary.csv` prints `train_rmse`, `train_r2`,
`train_cv_gap` and `overfit_flag` as if they were comparable quantities, and the
clustering version literally copies the training metrics under a second name.

**Impact.** Readers compare in-sample R² 0.71 against CV R² 0.72 and conclude
"no overfitting" when the comparison is between different populations.

**Remediation.** Phase 2 reports per-fold validation metrics and one holdout
score, and computes no in-sample metric for selection.

---

#### M9 — The test set is de-duplicated for reporting

**File:** `src/hotel_booking/regression/runner.py:570–590` (`test_dedup_metrics`)

After scoring the holdout, the runner hashes `X_test`, drops all but the first
row of each duplicate group and recomputes RMSE, R², MAE and MAPE.

**Impact.** This changes the evaluation population *after* seeing it. The
deduplicated number describes a population the model will not be deployed on and
cannot be compared with the non-deduplicated holdout of another model.

**Remediation.** Report the unmodified holdout. Deduplication belongs in
training only (where it already exists as `duplicate_handling`). Phase 2 does not
de-duplicate evaluation data.

---

#### M10 — `DepositType` is a near-proxy for the label

**File:** `src/hotel_booking/preprocessing/leakage.py:59–70` (kept, correctly, as a
booking-time field)

**Measured:** `Non Refund` → **99.81%** cancellation (12,868 rows); `No Deposit`
→ 30.47% (66,442 rows); `Refundable` → 70% (20 rows). Single-feature AUC 0.6939.

The field is present at booking time, so excluding it would not be
"leakage-free" — it would be dropping a legitimate business signal. But its
near-determinism means a model can reach high PR-AUC without learning anything
about booking behaviour, and the score will not transfer to a market where
deposit policy differs.

**Impact.** Reported classification performance overstates transferable skill.

**Remediation.** Phase 2 keeps it and reports an explicit **with/without
ablation** on the same folds, so the share of the score it carries is a measured
number rather than a claim.

---

#### M11 — Exploratory figures are computed on the full dataset

**File:** `src/hotel_booking/data/eda.py` (whole-column profiles, correlations,
target balance)

EDA is diagnostic and does not feed a model, so this is **not** leakage into any
fit. It is listed because the EDA outputs are cited in reports as evidence about
the modelling population, and they include the rows the models exclude (ADR = 0,
leakage columns).

**Remediation.** Label EDA outputs as full-population diagnostics; recompute the
figures the reports rely on against the analysis population.

---

### LOW

| ID | Finding | File:line | Remediation |
|---|---|---|---|
| L1 | `set_global_seed` sets `PYTHONHASHSEED` at runtime, which has no effect on the running interpreter | `experiment/config.py:44–54` | Set it in the launcher/CI environment, not in-process |
| L2 | `_set_lightgbm_seed` calls `lgb.global_setting("random_state", …)` (not a documented API) and swallows every exception | `experiment/config.py:71–86` | Pass `random_state` per estimator (Phase 2 does) |
| L3 | Duplicate leaderboard rows: identical metrics logged twice as `baseline` and `optimized` when tuning promotes `default_params` | `regression/runner.py:800–815`; visible in `docs/reports/regression_summary.csv` rows 6/7 and 11/12 | Tag the promoted row as `optimized(default_params)` and de-duplicate on metrics hash |
| L4 | Composite-score docstring/leaderboard text says "− 0.2·Davies-Bouldin" while the code applies a 0.2 weight to the inverted DB series | `reporting/leaderboard.py:77–111` | Align the printed rule with the arithmetic (Phase 2 drops the composite) |
| L5 | `docs/data_dictionary.md` still calls the per-column profile "future work" although `outputs/eda/column_summary.csv` exists; `TASK.md`/`MEMORY.md` describe modelling as future work | `docs/data_dictionary.md:17`, `TASK.md:3` | Refresh both from the current state |
| L6 | No feature-importance output is produced anywhere (`grep -rn "feature_importances_\|permutation_importance" src/` → no matches) | `src/hotel_booking/**` | Phase 2 adds permutation importance on validation folds for regression and classification |

---

## 2. Performance metrics audit

### 2.1 What the existing metrics get wrong

| Task | Current primary | Problem | Distribution fact |
|---|---|---|---|
| Regression | RMSE (`regression/runner.py:103`) | Dominated by one row; per-fold spread is 19.6→52.4 from that row alone | Skew 26.6, kurtosis 3257, one point = 20.4% of variance |
| Classification | ROC-AUC (`classification/runner.py:118`) | Prior-insensitive, so it does not reflect the cost of a missed cancellation; **no calibration metric anywhere** | 41.7% positive; `DepositType` alone reaches 0.69 AUC |
| Clustering | Composite of silhouette/CH/DB (`clustering/runner.py:113`) | Set-relative min-max; no noise penalty; silhouette excludes noise rows | Winner keeps 44.9% of rows and discards 55.1% |

Additional metric defects:
- **F1 is compared across different thresholds** (M4).
- **MAPE** is computed only where `y ≠ 0`; in the primary population every row
  has `ADR > 0`, so it is safe there, but it was also used on the ADR≥0 arm
  where it is undefined for 1,208 rows.
- **No calibration diagnostics** (Brier, log loss, ECE, reliability) despite the
  README claiming probability outputs.
- **No error slices**: a single global RMSE hides that the service-tier tail is
  where the model fails.

### 2.2 Standardized metrics for Phase 2 (binding)

**Regression**

| Role | Metric |
|---|---|
| Primary | **MAE** (ADR currency units) |
| Secondary | MedAE, RMSE, R², MAPE |
| Diagnostic | `rmse_core` / `mae_core` (ADR ≤ 500), `p95_abs_error`, `max_abs_error` |
| Diagnostic | Residual slices by `MarketSegment`, `DepositType`, `CustomerType`, lead-time quintile, ADR band |

**Classification**

| Role | Metric |
|---|---|
| Primary | **PR-AUC / average precision** |
| Secondary | ROC-AUC, F1 at OOF-tuned threshold, precision, recall, balanced accuracy |
| Secondary | Log loss, Brier |
| Diagnostic | ECE (10 bins) + reliability table, confusion matrix at the frozen threshold |

**Clustering**

| Role | Metric |
|---|---|
| Primary | **Silhouette** on the training split |
| Gate | `noise_share ≤ 0.20`, `min_cluster_share ≥ 0.05`, ARI stability ≥ 0.55 |
| Secondary | Davies-Bouldin, Calinski-Harabasz, holdout silhouette, coverage |

Selection in every task uses the **mean over CV folds**; the holdout is scored
once.

---

## 3. Feature selection audit

### 3.1 Multicollinearity — no action needed (negative finding)

- No numeric feature pair has `|r| > 0.6` (max observed absolute correlation is
  below the 0.6 screen).
- Variance inflation factors computed by regressing each numeric feature on the
  others: **none exceeds 2.0**, so no numeric feature is linearly redundant.
- Documented pairs that are conceptually related but empirically independent:
  `PreviousCancellations` / `PreviousBookingsNotCanceled`,
  `StaysInWeekNights` / `StaysInWeekendNights`.

**Conclusion:** dropping features for collinearity would remove signal without
reducing instability. No drop is applied.

### 3.2 Constant / near-zero variance

| Column | Dominant share | Action |
|---|---|---|
| `Babies` | 0.996 | keep, do not interpret |
| `PreviousBookingsNotCanceled` | 0.982 | keep |
| `IsRepeatedGuest` | 0.979 | keep |
| `RequiredCarParkingSpaces` | 0.976 | keep |
| *(exact constants)* | — | none exist |

### 3.3 Excessive missingness

| Column | Missing | Action |
|---|---|---|
| `Company` | 75,641 (95.34%) | **drop** — the remaining 4.66% is an agent-company identifier, not a booking attribute |
| `Agent` | 8,131 (10.25%) | keep; mode-impute + rare-level folding |
| `Country` | 24 (0.03%) | keep; rare-level folding |
| `Children` | 4 (0.01%) | keep; median impute |

### 3.4 High-cardinality noise

`Country` (166), `Agent` (224), `Company` (208). Mitigation: `min_frequency=50`
in `OneHotEncoder` (Phase 2), drop `Company`, and report permutation importance
instead of tree gain.

### 3.5 Unstable importance methods

The repository produces **no importance output at all** (L6). Tree `gain`
importance — the obvious thing to add — is biased toward high-cardinality
splits, which is precisely `Agent`/`Country` here. It is therefore not used.

### 3.6 Inside-CV feature-selection strategy (binding)

1. `SelectKBest` is a **pipeline step**, so its statistics are computed on each
   training fold only.
2. `k = 60` of ~164 encoded columns, fixed a priori (not tuned on holdout).
3. Scoring functions: `f_regression` (regression), `mutual_info_classif`
   (classification).
4. The selected model is benchmarked **against the same model with no
   selection** on identical folds, so selection has to earn its place.
5. Importance is **permutation importance of original columns on validation
   folds** (`n_repeats=3`), aggregated across folds.
6. `ADR`, `ReservationStatus`, `ReservationStatusDate`, `IsCanceled`,
   `BookingChanges`, `DaysInWaitingList`, `AssignedRoomType` and `Company` are
   removed *before* any selection — selection can never resurrect a leak.

---

## 4. Split-integrity checks performed

| Check | Result |
|---|---|
| Duplicate-group overlap between train and holdout (old split) | 0 groups (the existing control works) |
| Duplicate-group overlap between CV folds (old split) | 0 groups |
| Near-duplicate groups across train/holdout | **332 groups / 2,190 rows** (M1) |
| Holdout rows preceding the latest training arrival | **15,584 / 15,603 (99.9%)** (C1) |
| Test rows arriving after the chronological 80% cut | 20.6% — i.e. the shuffled holdout spans the whole period |
| Preprocessing fitted outside a fold | none found — all transformers are `Pipeline` steps |
| Tuning evaluated on the holdout | none found — objectives call `cross_validate_pipeline(X_train, y_train)` |
| Threshold tuned on the holdout | none found in single models; ensembles use OOF |
| Clustering uses labels | no — but it uses `ADR`, the regression target (M3) |
| Feature selection fitted outside a fold | not applicable — the stage cannot run (C3) |

---

## 5. Reproduction of the audit measurements

The measurements above were produced with the repository's own modules, e.g.:

```bash
# dataset shape, missingness, cardinality, target balance, ADR tail
python - <<'PY'
import sys; sys.path.insert(0, "src")
from hotel_booking.data.load import load_dataset
df = load_dataset("data/raw/H2.csv")
print(df.shape, df["IsCanceled"].mean(), df.isna().sum().loc[lambda s: s > 0])
print(df.duplicated().sum())
PY

# old split: temporal overlap + near-duplicate straddle + per-fold RMSE
python - <<'PY'
import sys; sys.path.insert(0, "src")
from hotel_booking.regression.runner import load_and_prepare_data, split_data, train_groups
from hotel_booking.preprocessing.leakage import duplicate_groups
X, y, feat = load_and_prepare_data("data/raw/H2.csv")
Xtr, Xte, ytr, yte = split_data(X, y, seed=42)
print(len(Xtr), len(Xte), float(yte.max()))
PY

# the feature-selection crash
python -c "import sys; sys.path.insert(0,'src'); \
from hotel_booking.preprocessing.leakage import select_k_best_features; \
select_k_best_features(None, None, 20, 'f_regression')"
```

---

## 6. What was verified clean

These were checked and are **not** problems; recording them prevents the next
audit from re-litigating them:

- All imputers, scalers, encoders, PCA and LDA are steps of a per-fold cloned
  `Pipeline` (`preprocessing/leakage.py:500–560`; `make_pipeline` in each
  runner). No global fit-then-split pattern exists.
- Optuna objectives evaluate `cross_validate_pipeline` on training rows only;
  `tuning/tuner.py` receives `X_train, y_train`, never the holdout.
- `ReservationStatus` and `ReservationStatusDate` are excluded from both
  supervised tasks (`leakage.py:59–88`), and `ReservationStatus` agrees exactly
  with `IsCanceled` (`Check-Out`→0 for 46,228 rows; `Canceled`/`No-Show`→1 for
  33,102).
- Resampling (`preprocessing/balancing.py`) is a pipeline step, so it runs on the
  training fold only.
- The leaderboard ranks on `*_cv_mean`; `docs/reports/*_leaderboard.md` state
  that the holdout "never ranks a run", and `reporting/leaderboard.py:200–210`
  implements exactly that.
- No numeric multicollinearity (no `|r| > 0.6`, no VIF > 2).

---

## 7. Remediation status

All items below are fixed in `src/` in this pass, and verified by
`python -m pytest tests/` (86 passed) plus the real-data checks quoted in the
table. Where a fix is an accepted trade-off it says so.

| ID | Status | Where |
|---|---|---|
| C1 | **Fixed** | `leakage.py::chronological_holdout_indices`, `::ForwardChainingSplit`; `group_holdout_indices(dates=…)`; both runners' `split_data` and `cross_validate_pipeline` auto-detect the arrival columns. Verified on H2: train 62,430 / holdout 15,692, train max **2017-04-26** < holdout min **2017-04-27**, 0 group straddles. |
| C2 | **Fixed** | `regression/runner.py::PRIMARY_METRIC = "mae"`; Optuna objective and `_top_tuned_models` rank on `mae_cv_mean`; `regression_metrics` adds `medae`, `mae_core`, `rmse_core`, `p95_abs_error`, `max_abs_error`; `leaderboard.py` ranks regression on `mae`. |
| C3 | **Fixed** | `select_k_best_features` validates only `k >= 1`; the width check applies only when `X` is supplied. |
| C4 | **Fixed** | The four fabricated files moved to `outputs/quarantine/` with a README recording why each is unreproducible; `docs/reports/final_recommendation.md` is now generated from `*_summary.csv` by `write_final_recommendation`, so it names the winners the code produces; corrected numbers in `reports/final_summary.md`. |
| C5 | **Fixed** | `composite_scores` returns `-inf` for `noise_share > 0.20` or `min_cluster_share < 0.05`; the Optuna objective fits on 80% and scores the held-out 20%; the ranker passes the coverage columns, not just geometry. Verified on the regenerated H2 run: HDBSCAN (58.0% noise), DBSCAN and `KMeans_k8` (2.4% smallest cluster) score `-inf` and rank last; tuned KMeans ranks first. |
| M1 | **Fixed** | `near_duplicate_groups` groups on the booking key (LeadTime, stay dates/lengths, party, country, segment, channel, room type, ADR): 51,242 exact groups → 49,561 near groups, and the holdout uses it. Residual: near-duplicates that differ in a field outside that key can still straddle. |
| M2 | **Fixed** by C1's split — folds are time-ordered, and `train_cv_gap`/`overfit_flag` (which measured fold composition) are removed. |
| M3 | **Fixed** — `ADR` added to `CLUSTERING_LEAKAGE_COLUMNS`. |
| M4 | **Fixed** — the baseline path now tunes its threshold from its own OOF probabilities, like the tuned and ensemble paths. |
| M5 | **Fixed** — all three pipelines re-run on H2 from commit `d0ed589` into a fresh store (`artifacts/regen_docs/metrics.db`). Every published table is generated from its summary CSVs: `*_leaderboard.md`, `*_summary.csv`, `*_report.md`, `ensemble_breakdown.csv`, `clustering_segments.md` and `final_recommendation.md`. Each states the primary metric, split policy, CV policy, grouping, row counts and date windows; the three non-published leftovers (`neural_experiment_report.md`, `leakage_audit_report.md`, `seed_optimization_benchmark.csv`) moved to `outputs/quarantine/legacy_docs/` with their reasons recorded above and in `outputs/quarantine/README.md`. Residual: the store is untracked, so the numbers are reproducible only by re-running the same command. |
| M6 | **Fixed** — `min_frequency=50` on both supervised preprocessors (encoded width 416 → **164**, 7 infrequent buckets) and `Company` excluded. |
| M7 | **Accepted** — columns retained; documented as not interpretable. |
| M8 | **Fixed** — in-sample metrics are logged as `in_sample_*`, written as `in_sample_*` columns, and the derived `train_cv_gap`/`overfit_flag` columns are gone. Verified in the regenerated store: every promoted run carries them, and the narrative reports print `in-sample <primary metric>` per stage. |
| M9 | **Fixed** — the holdout is scored once on its unmodified population; the de-duplicated re-score was deleted and the smoke test now asserts its absence. |
| M10 | **Addressed** — the with/without `DepositType` ablation is reported in `reports/final_summary.md` §4.5. |
| M11 | **Fixed** — every EDA table carries `population`/`population_rows` columns and the module docstring states it is a full-population diagnostic. |
| L1 | **Fixed** — docstring states `PYTHONHASHSEED` cannot affect the running interpreter; set via `setdefault` so child processes inherit it. |
| L2 | **Fixed** — the non-public `lgb.global_setting` call is removed; both boosting hooks are explicit no-ops that document per-estimator `random_state`. |
| L3 | **Fixed** — the promoted-row gap/overfit columns are removed. A related defect found while fixing it: `_top_tuned_models` sorted **ascending** on ROC-AUC/PR-AUC, so the ensemble was built from the three *worst* tuned models; now sorted descending. |
| L4 | **Fixed** — the composite docstring now states the operation the code performs (`+0.2·(1 − normalised DB)`). |
| L5 | **Fixed** — `docs/data_dictionary.md` and `TASK.md` updated to the current state. |
| L6 | **Fixed** — permutation importance on validation folds for regression and classification in `experiments/`. |

### Residual limitations (not defects, recorded so they are not re-opened)

- **The run store is not tracked.** The leaderboards trace to
  `artifacts/regen_docs/metrics.db`, which is local. Re-running
  `main.py run --task <task> --n-trials 8 --timeout 300` against that store (or a
  new one) reproduces them; the tables themselves are the committed record.
- **Tuning budget.** Each family got 8 Optuna trials with a 300 s cap, so a tuned
  model is not its best achievable fit. The trial count is logged per run and
  printed in the report, so no reader can mistake it for an exhaustive search.
- **Forward-chaining CV has no OOF prediction for the earliest block.** Threshold
  tuning, the NNLS blend and the metric functions all skip those rows explicitly
  rather than imputing them.
- **Chronological splitting needs an arrival date.** Frames without
  `ArrivalDateYear`/`Month`/`DayOfMonth` fall back to the grouped-random split;
  this keeps the synthetic test fixtures working and is asserted in the tests.
- **One holdout period per track.** Every holdout number remains a single-sample
  estimate with no confidence interval.
