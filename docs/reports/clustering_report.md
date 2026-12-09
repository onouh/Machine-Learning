# Clustering (Booking Segments) — Run Report

Generated from `docs/reports/clustering_summary.csv`, which the pipeline writes
from its MLflow runs. Every value below is read from that table.
Do not edit by hand: re-run the pipeline to refresh this page.

## Contract

| Item | Value |
|------|-------|
| Primary metric | `composite` (higher is better) |
| Ranking metric | cross-validated mean (`composite_cv_mean`); the holdout column is a generalisation check only and never ranks a run |
| Split policy | `chronological_holdout` |
| Ranking score | composite = 0.4·silhouette + 0.4·CH + 0.2·(1 − normalised DB); noise_share > 0.20 or min_cluster_share < 0.05 is ineligible |
| Cross-validation | `bootstrap_ari_stability` |
| Duplicate grouping | `exact_duplicate_groups` |
| Rows | 8000 (train 5999, holdout 2001) |
| Arrival windows | train `2015-07-01..2017-03-28`, holdout `2017-03-29..2017-08-31` |
| Encoded width (H2) | `164` columns after rarity folding (`min_frequency=50`) |
| Runs ranked | 11 (8 baseline, 2 optimized, 1 ensemble) |
| Commit | `d0ed589` |

## Stage results

| Stage | Model | CV mean | CV std | Holdout | Δ vs best baseline |
|-------|-------|---------|--------|---------|---------------|---------------------|
| baseline | KMeans_k3 | 0.5036 | — | — | +0.0000 |
| optimized | KMeans | 0.6463 | — | — | +0.1427 |
| ensemble | ConsensusKMeans | 0.0000 | — | — | -0.5036 |

## Ensemble membership

| Ensemble | Base models | Meta-learner | CV mean | Holdout | Δ vs best single |
|----------|-------------|--------------|---------|---------|-------------------|
| ConsensusKMeans | KMeans | average-linkage consensus | 0.0000 | — | -0.6463 |

## Reading these numbers

- The holdout is one chronological block. It is reported, never used to rank.
- The full metric set for every row is in `docs/reports/clustering_leaderboard.md`
  and `docs/reports/ensemble_breakdown.csv`.
