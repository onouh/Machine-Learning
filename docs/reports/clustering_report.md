# Clustering (Booking Segments) — Run Report

Generated from `docs/reports/clustering_summary.csv`, which the pipeline writes
from its MLflow runs. Every value below is read from that table.
Do not edit by hand: re-run the pipeline to refresh this page.

## Contract

| Item | Value |
|------|-------|
| Primary metric | `composite` (higher is better) |
| Ranking metric | cross-validated mean (`composite_cv_mean`); the holdout column is a generalisation check only and never ranks a run |
| Split policy | `booking_date_chronological_holdout` |
| Ranking score | composite = 0.4·silhouette + 0.4·CH + 0.2·(1 − normalised DB); noise_share > 0.20 or min_cluster_share < 0.05 is ineligible |
| Cross-validation | `bootstrap_ari_stability` |
| Duplicate grouping | `near_duplicate_booking_key` |
| Rows | 8000 (train 5989, holdout 2011) |
| Booking windows | train `2014-10-17..2016-12-11`, holdout `2016-12-12..2017-08-30` |
| Encoded width (H2) | `94` columns after rarity folding (`min_frequency=50`) |
| Runs ranked | 11 (8 baseline, 2 optimized, 1 ensemble) |
| Commit | `8fe3377` |

## Stage results

| Stage | Model | CV mean | CV std | Holdout | Δ vs best baseline |
|-------|-------|---------|--------|---------|---------------|---------------------|
| baseline | KMeans_k5 | 0.7217 | — | — | +0.0000 |
| optimized | GaussianMixture | 0.7717 | — | — | +0.0500 |
| ensemble | ConsensusKMeans | — | — | — | — |

## Ensemble membership

| Ensemble | Base models | Meta-learner | CV mean | Holdout | Δ vs best single |
|----------|-------------|--------------|---------|---------|-------------------|
| ConsensusKMeans | KMeans | average-linkage consensus | — | — | -inf |

## Reading these numbers

- The holdout is one chronological block. It is reported, never used to rank.
- The full metric set for every row is in `docs/reports/clustering_leaderboard.md`
  and `docs/reports/ensemble_breakdown.csv`.
