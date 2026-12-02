# Clustering Report: Booking Segments

**Generated:** 2026-12-02 22:45 UTC (HEAD `9b4263a`, working tree with the pipeline refactor)  
**Task:** Booking-level segmentation (unsupervised)  
**Selection score:** composite = 0.4·silhouette + 0.4·Calinski-Harabasz − 0.2·Davies-Bouldin, each min-max normalised across runs (the same score ranks the leaderboard and promotes the model)  
**Data:** 79,330 rows; deterministic 8,000-row analysis sample (10.1%); 28 features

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
small tail clusters. This dominance is a property of the data, not of the ranking
rule — see [Cluster balance](#cluster-balance-is-inherent-to-the-data).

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

### Cluster balance is inherent to the data

Checked directly on the same sample and embedding:

| k | Largest cluster share | Remaining shares |
| --- | --- | --- |
| 3 | 96.9% | 2.7%, 0.4% |
| 5 | 96.6% | 2.3%, 0.7%, 0.3%, 0.1% |
| 8 | 96.4% | 1.7%, 0.9%, 0.4%, 0.2%, 0.2%, 0.1%, 0.1% |

Every k produces a ~96–97% main cluster; switching the ranking metric to
silhouette would promote k=3 and still yield a 96.9% dominant cluster. The
dominance therefore reflects the data (a large mainstream booking population
plus thin, distinctive tails), not a quirk of the composite score. The honest
claim is "one mainstream profile plus four small behaviourally distinct tails",
not "five balanced customer segments".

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

- **One dominant cluster inflates silhouette.** 96.6% of the sample falls in
  cluster 0; silhouette ≈ 0.91 mostly measures separation of the small tail
  groups. See the balance table above.
- **Duplicates retained.** The H2 file contains 25,902 exact duplicate rows
  ([MEMORY.md](../../MEMORY.md)); they densify cluster 0. Deduplicated
  re-clustering was not run, so cluster sizes reflect the raw file.
- **10% subsample.** Quadratic methods (Ward, HDBSCAN, consensus) are not
  practical on 79k rows; results come from a deterministic 8,000-row sample and
  are not expanded to the full dataset.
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
python main.py run --task clustering --n-trials 6 --timeout 120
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
