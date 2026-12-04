# Clustering Report: Booking Segments

**Generated:** 2026-12-02 22:45 UTC (HEAD `9b4263a`, working tree with the pipeline refactor)  
**Task:** Booking-level segmentation (unsupervised)  
**Selection score:** composite = 0.4·silhouette + 0.4·Calinski-Harabasz − 0.2·Davies-Bouldin, each min-max normalised across runs (the same score ranks the leaderboard and promotes the model)  
**Data:** 79,330 rows; deterministic 8,000-row analysis sample (10.1%); 28 features  
**Deduplicated sensitivity run:** 2026-12-02 23:11 UTC (HEAD `1dff925`), 53,428 unique rows

---

## Overview

The clustering pipeline discovers booking-level segments without using any label.
`IsCanceled`, `ReservationStatus` and `ReservationStatusDate` are excluded
([leakage audit](../leakage_audit.md)), and tuning uses internal validity criteria
only — never cancellation or ADR.

Nine baseline configurations, two Optuna-tuned families and one consensus
partition were evaluated. **KMeans with k = 5 is rank 1 and therefore the
promoted partition**: composite 0.994, silhouette 0.911, Calinski-Harabasz
40,059, Davies-Bouldin 0.406, bootstrap ARI 0.988 ± 0.006.

The partition is dominated by one mainstream-booking cluster (96.6%) with four
small tail clusters. This dominance is mostly a property of the data, amplified
by exact duplicate rows: after deduplication the main cluster still holds 90.1%
at k = 5 — see [Cluster balance](#cluster-balance-is-mostly-inherent-amplified-by-duplicates).

A deduplicated sensitivity run (53,428 unique rows, same seed/sample/budget) is
included below. Removing duplicates lowers the dominant share but changes the
winner: HDBSCAN takes rank 1 there by labelling 19% of rows as noise, which the
current composite does not penalise — see
[Deduplicated sensitivity run](#deduplicated-sensitivity-run).

---

## Data and representation

| Item | Value |
| --- | --- |
| Rows loaded (`data/raw/H2.csv`) | 79,330 |
| Analysis sample (deterministic, `seed=42`) | 8,000 |
| Features used | 28 |
| PCA components / explained variance | 10 / 98.6% |
| Silhouette evaluation sample | up to 4,000 points |
| Bootstrap stability resamples | 5 |
| Consensus sample / bootstrap runs | 3,000 / 10 |
| Exact duplicate rows retained | 25,902 (see caveats) |

Preprocessing (median / most-frequent imputation, `RobustScaler`, one-hot
encoding with `handle_unknown="ignore"`) is fitted once on the unlabeled sample,
then compressed with PCA. High explained variance is expected because the
one-hot categorical block (`Country`, `Agent`, `Company`, …) dominates the
variance, not because bookings are intrinsically low-dimensional.

## Method

1. **Sample & embed** — draw 8,000 rows, coerce nullable dtypes, one-hot/scale,
   keep 10 PCA components. No labels are touched.
2. **Baseline** — KMeans (k = 3, 5, 8), GaussianMixture (k = 3, 5),
   Agglomerative Ward (k = 3, 5), HDBSCAN and DBSCAN, each scored with
   silhouette, Calinski-Harabasz, Davies-Bouldin and bootstrap ARI.
3. **Optimized** — Optuna (TPE, median pruner, 6 trials / 120 s per family)
   tunes KMeans `n_clusters` (2–12) and GaussianMixture `n_components` (2–10) +
   covariance type. The Optuna objective is **silhouette within the family**;
   the composite is applied once, across all baseline/tuned/consensus runs, so
   tuning and selection use the same evidence base.
4. **Consensus** — co-association matrix over 10 bootstrap KMeans runs on 3,000
   rows, average-linkage cut at k, then labels expanded to all sampled rows by
   nearest centroid; PAC and ARI-versus-tuned are reported.
5. **Rank & promote** — the leaderboard computes the composite, sorts by it, and
   the pipeline promotes **rank 1** from that table. There is no second
   selection rule anywhere in the pipeline.

Metric definitions: silhouette and Davies-Bouldin are computed on finite labels
(noise `-1` excluded); CH/DB on all labelled points. **ARI stability** refits on
5 bootstrap resamples and compares label agreement to the full-sample partition
via nearest-centroid matching. **PAC** is the share of pairs whose
co-association falls in the ambiguous 0.1–0.9 band (lower is better for a
decisive consensus).

## Results

Sorted by the selection score; rank 1 is promoted.

| Rank | Stage | Model | Composite ↑ | k | Silhouette ↑ | Calinski-Harabasz ↑ | Davies-Bouldin ↓ | ARI stability ↑ | Noise |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1** | baseline | **KMeans_k5** | **0.9939** | 5 | 0.9114 | 40,059 | 0.406 | 0.988 ± 0.006 | 0% |
| 2 | baseline | Agglomerative_ward_k5 | 0.9603 | 5 | 0.8950 | 38,003 | 0.452 | 0.965 ± 0.017 | 0% |
| 3 | baseline | KMeans_k8 | 0.9601 | 8 | 0.8768 | 38,314 | 0.408 | 0.295 ± 0.350 | 0% |
| 4 | optimized | KMeans (tuned to k=3) | 0.8694 | 3 | **0.9249** | 27,219 | 0.406 | 0.998 ± 0.003 | 0% |
| 4 | baseline | KMeans_k3 | 0.8694 | 3 | **0.9249** | 27,219 | 0.406 | 0.998 ± 0.003 | 0% |
| 6 | baseline | Agglomerative_ward_k3 | 0.8396 | 3 | 0.9180 | 24,842 | 0.428 | 0.934 ± 0.008 | 0% |
| 7 | baseline | GaussianMixture_k3 | 0.4918 | 3 | 0.8305 | 3,908 | 1.276 | 0.748 ± 0.003 | 0% |
| 8 | optimized | GaussianMixture (diag) | 0.4015 | 3 | 0.5903 | 4,100 | 1.123 | 0.808 ± 0.042 | 0% |
| 9 | baseline | HDBSCAN | 0.3656 | 3 | 0.4833 | 953 | 0.724 | −0.012 ± 0.076 | 89.0% |
| 10 | baseline | GaussianMixture_k5 | 0.1666 | 5 | 0.1350 | 4,478 | 1.404 | 0.239 ± 0.143 | 0% |
| 11 | ensemble | ConsensusKMeans | 0.0000 | 3 | 0.0465 | 718 | 2.188 | — | 0% |
| — | baseline | DBSCAN (eps=1.2) | — | — | — | — | — | — | skipped (1 cluster) |

Stage summary from the [leaderboard](clustering_leaderboard.md): baseline best
composite 0.9939 (KMeans_k5); tuned best 0.8694 (KMeans, k=3, −12.5% versus the
baseline winner); consensus 0.0000 (−100%).

### Why k=5 wins despite k=3 having the higher silhouette

The two rules are now one score, so there is no contradiction to explain — but
the ordering is worth stating. KMeans_k3 (and its tuned twin) has the highest
silhouette (0.9249), yet the composite ranks it 4th (0.8694) because
Calinski-Harabasz strongly prefers the 5-cluster split (40,059 vs 27,219) while
Davies-Bouldin is essentially tied (0.406 vs 0.406). KMeans_k5 also keeps high
bootstrap stability (ARI 0.988). The earlier pipeline promoted on a separate
composite calculation while the leaderboard sorted by silhouette components —
that mismatch is removed: the pipeline now reads the leaderboard's rank-1 row.

The tuned KMeans study selected k = 3, i.e. the same configuration as the
KMeans_k3 baseline, so tuning added no new partition. The promotion guard used
for the supervised tasks is not applied here; the composite comparison across
all runs serves that role.

## Promoted partition: KMeans_k5

| Cluster | Bookings | Share | Mean lead time | Mean ADR | Week nights | Weekend nights | Mean adults | Prior cancellations | Top segment / channel / deposit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 7,731 | 96.6% | 107.5 | 106.0 | 2.19 | 0.81 | 1.86 | 0.07 | Online TA / TA/TO / No Deposit |
| 2 | 182 | 2.3% | 169.2 | 91.7 | 2.04 | 0.46 | 1.60 | 0.50 | Offline TA/TO / TA/TO / Non Refund |
| 4 | 56 | 0.7% | 192.9 | 84.9 | 2.07 | 0.45 | 1.91 | 0.00 | Offline TA/TO / TA/TO / Non Refund |
| 1 | 24 | 0.3% | 295.6 | 81.0 | 2.83 | 0.58 | 1.83 | 0.00 | Offline TA/TO / TA/TO / No Deposit |
| 3 | 7 | 0.1% | 438.0 | 65.0 | 2.00 | 0.00 | 2.00 | 0.00 | Groups / TA/TO / No Deposit |

Reading the table conservatively:

- **Cluster 0 — mainstream bookings (96.6%).** Online travel-agent, no-deposit,
  ~3-night stays, ADR ≈ €106, short-to-medium lead time, almost no prior
  cancellations. This is the base population, not a distinct persona.
- **Clusters 2 and 4 — offline, non-refundable, long-lead bookings (3.0%).**
  Higher lead times (169–193 days), below-average ADR, non-refundable deposits
  and more prior cancellations in cluster 2 — plausibly contracted/agency
  business.
- **Cluster 1 — very long lead time (0.3%).** 296-day average lead time and
  small weekday-heavy stays.
- **Cluster 3 — groups (0.1%).** Seven bookings, 438-day lead, group segment.

These descriptions are feature summaries only. No cancellation or revenue
outcome is used to form or interpret the clusters.

### Cluster balance is mostly inherent, amplified by duplicates

Measured on the raw-file sample and on the deduplicated sample, same embedding
and seeds:

| k | Raw: largest share | Dedup: largest share | Dedup: full distribution |
| --- | --- | --- | --- |
| 3 | 96.9% | 94.1% | 94.1 / 4.0 / 1.9 |
| 5 | 96.6% | 90.1% | 90.1 / 4.9 / 2.5 / 1.9 / 0.6 |
| 8 | 96.4% | 89.0% | 89.0 / 3.9 / 2.1 / 2.0 / 1.4 / 0.6 / 0.5 / 0.4 |

Every k produces a dominant main cluster on both versions of the data;
switching the ranking metric to silhouette would promote k=3 and still yield a
96.9% (raw) / 94.1% (deduplicated) dominant cluster. Duplicate rows inflate the
raw share by 2.8–7.4 points depending on k, but removing them does not create
balanced segments: at k = 5 one cluster still holds 90.1%. The honest claim is
"one mainstream profile plus small behaviourally distinct tails", not "five
balanced customer segments".

## Deduplicated sensitivity run

32.65% of the rows are exact duplicates (25,902 of 79,330) and they densify the
mainstream cluster. The pipeline was re-run on `data/processed/H2_dedup.csv`
(53,428 unique rows) with the same seed, sample size (8,000; 15.0% of the pool),
trial budget and ranking rule, in an isolated MLflow store so the primary run
was untouched. The only change is duplicate removal.

| | Raw file | Deduplicated |
| --- | --- | --- |
| Rows available | 79,330 | 53,428 |
| Analysis sample | 8,000 (10.1%) | 8,000 (15.0%) |
| PCA explained variance | 98.6% | 99.8% |
| Promoted model | KMeans_k5 | HDBSCAN |
| Champion composite | 0.9939 | 0.8171 |
| Champion silhouette | 0.9114 | 0.5754 |
| Champion noise share | 0% | 19.0% |

Composite values are min-max normalised inside each run set, so 0.9939 and
0.8171 are not on one scale; compare ranks and component metrics instead.

### Ranking comparison

| Model | Raw rank (composite) | Dedup rank (composite) | Dedup silhouette | Dedup CH | Dedup DB | Dedup ARI | Dedup noise |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KMeans_k5 | 1 (0.9939) | 5 (0.6349) | 0.8477 | 10,774 | 0.432 | 0.984 | 0% |
| Agglomerative_ward_k5 | 2 (0.9603) | 6 (0.6244) | 0.8393 | 9,776 | 0.424 | 0.946 | 0% |
| KMeans_k8 | 3 (0.9601) | 2 (0.6762) | 0.8567 | 16,984 | 0.455 | 0.983 | 0% |
| KMeans_k3 (= tuned KMeans) | 4 (0.8694) | 3 (0.6438) | 0.8850 | 9,034 | 0.467 | 0.991 | 0% |
| Agglomerative_ward_k3 | 6 (0.8396) | 7 (0.6169) | 0.8657 | 7,697 | 0.582 | 0.911 | 0% |
| GaussianMixture_k3 | 7 (0.4918) | 9 (0.4486) | 0.7453 | 2,507 | 1.597 | 0.556 | 0% |
| GaussianMixture (tuned) | 8 (0.4015) | 10 (0.3464) | 0.6125 | 1,386 | 1.869 | 0.490 | 0% |
| HDBSCAN | 9 (0.3656) | **1 (0.8171)** | 0.5754 | 66,536 | 0.371 | 0.722 | 19.0% |
| GaussianMixture_k5 | 10 (0.1666) | 12 (0.0633) | 0.3084 | 405 | 3.389 | 0.255 | 0% |
| DBSCAN | skipped (1 cluster) | 8 (0.5489) | 0.5718 | 22,190 | 0.339 | 0.658 | 26.7% |
| ConsensusKMeans | 11 (0.0000) | 11 (0.1465) | 0.2000 | 1,393 | 1.246 | — | 0% |

Removing duplicates changes the winner: KMeans_k5 falls from 1st to 5th, while
KMeans_k8 rises to 2nd and HDBSCAN to 1st. The KMeans family's silhouette drops
(0.911 → 0.848 at k = 5) because duplicate rows were inflating separation.

### The HDBSCAN promotion is a metric artifact, not a better segmentation

HDBSCAN ranks 1st on deduplicated data because it labels 19.0% of the sample as
noise and is then scored only on the remaining 81%. Silhouette, CH and
Davies-Bouldin all ignore noise rows; CH in particular rewards dropping hard
points (66,536 versus 9,034–16,984 for full-coverage partitions). The composite
has no coverage or noise penalty, so a density method can raise its score by
discarding ambiguous bookings. DBSCAN shows the same effect (26.7% noise, CH
22,190, rank 8). The 6-cluster HDBSCAN partition is therefore not comparable
with the full-coverage partitions and is not adopted as a deduplicated winner.

Among 0%-noise partitions on deduplicated data the composite order is
KMeans_k8 (0.6762) > KMeans_k3 (0.6438) > KMeans_k5 (0.6349), all stable
(ARI ≥ 0.983). KMeans_k8 splits the mainstream cluster into smaller tails
(89.0% main, seven tails of 0.4–3.9%) rather than producing balanced segments.

### Deduplicated segment structure

For reference, the deduplicated full-coverage KMeans_k5 partition has a 90.1%
Online TA / no-deposit main cluster (ADR ≈ 112, lead time ≈ 76 days) and four
tails: Offline TA/TO no-deposit (4.9%, ADR ≈ 92), long-lead Offline TA/TO
(2.5%, lead ≈ 117 days), Corporate (1.9%, lead ≈ 38 days) and a small
weekday-heavy Offline TA/TO group (0.6%). The raw partition's non-refundable
tails (clusters 2 and 4) do not reappear; the deduplicated tails are all
no-deposit, so that tail structure does not survive duplicate removal.

The generated deduplicated segment table keeps the top 5 groups by size
(`segment_profiles(top_n=5)`), so HDBSCAN's two smallest clusters (166 and 154
bookings, 2.1% and 1.9%) are absent from that file; all figures above use the
complete label vector.

## Consensus check (negative result)

The consensus partition is reported because it ran, but it is **not usable**:

- composite **0.0000**, silhouette **0.0465**, Calinski-Harabasz 718,
  Davies-Bouldin 2.19;
- PAC **0.131**, i.e. the co-association matrix is mostly decisive, yet the
  average-linkage cut disagrees with the tuned KMeans (**ARI −0.002**, chance
  level);
- labels were expanded from 3,000 to 8,000 rows by nearest centroid, adding a
  second source of drift.

Conclusion: bootstrap co-association on the PCA/one-hot space is not a reliable
ensemble for this data. The tuned KMeans partition should be used; the consensus
method needs the co-association construction revisited before it is trusted.

## Caveats

- **One dominant cluster inflates silhouette.** 96.6% of the raw sample (90.1%
  deduplicated) falls in one cluster; silhouette ≈ 0.91 mostly measures
  separation of the small tail groups. See the balance table above.
- **Duplicates in the primary run.** The H2 file contains 25,902 exact duplicate
  rows (32.65%); the primary run keeps them, which densifies cluster 0. The
  [deduplicated sensitivity run](#deduplicated-sensitivity-run) removes them
  (53,428 unique rows) and is reported separately.
- **No noise penalty in the composite.** Silhouette/CH/DB are computed on
  labelled rows only, so partitions that discard points as noise (HDBSCAN,
  DBSCAN) are scored on an easier subset. This is why HDBSCAN wins the
  deduplicated run with 19% noise while every full-coverage partition scores
  lower; add a coverage term before trusting a density winner.
- **Top-5 profile truncation.** `segment_profiles` keeps the five largest
  groups, so the deduplicated HDBSCAN segment file omits two clusters (166 and
  154 bookings).
- **8,000-row subsample.** Quadratic methods (Ward, HDBSCAN, consensus) are not
  practical on the full data; results come from a deterministic 8,000-row sample
  (10.1% of the raw file, 15.0% of the deduplicated file) and are not expanded to
  the full dataset.
- **No ground truth.** Internal validity and bootstrap ARI are the only
  evidence; there is no business-outcome validation.
- **DBSCAN/HDBSCAN fail here.** DBSCAN yields one cluster; HDBSCAN marks 89% of
  rows as noise with ARI ≈ 0. The PCA space is dense, so density methods do not
  separate bookings.
- **Tuning budget.** 6 trials / 120 s per family (not the 20-trial default), so
  the KMeans/GMM search is indicative, not exhaustive.
- **Relative normalisation.** The composite is min-max normalised across the
  candidate runs (now 11 of them), so scores are comparable within a run set but
  not across different experiments.

## Reproduce

```bash
# Primary run (raw file, duplicates retained)
python main.py run --task clustering --n-trials 6 --timeout 120

# Deduplicated sensitivity run (isolated store and outputs)
python -c "from hotel_booking.data.load import load_dataset; load_dataset('data/raw/H2.csv').drop_duplicates().to_csv('data/processed/H2_dedup.csv', index=False)"
python main.py run --task clustering --data data/processed/H2_dedup.csv \
  --uri sqlite:///artifacts/dedup_metrics.db --artifact-root artifacts/dedup \
  --output-dir outputs/dedup --report-dir outputs/dedup/reports \
  --n-trials 6 --timeout 120
```

The default budget (`--n-trials 20 --timeout 900`) explores the same search
spaces more thoroughly; the pipeline, seed, sample and ranking rule are
unchanged.

## Artifacts

- `docs/reports/clustering_leaderboard.md` — runs ranked by the composite score
- `docs/reports/clustering_summary.csv` — promoted-run metadata, params, metrics and `composite`
- `docs/reports/clustering_segments.md` — promoted partition and segment profiles
- `outputs/clustering_all_runs.csv` — raw run table (includes `composite`)
- `outputs/clustering_composite_scores.csv` — composite ranking used for promotion
- `outputs/clustering_segment_profiles.csv` — segment table as CSV
- `data/processed/H2_dedup.csv` — deduplicated input, 53,428 unique rows (generated, ignored)
- `outputs/dedup/` — deduplicated run: leaderboard, summary, segments and composite scores (generated, ignored)
