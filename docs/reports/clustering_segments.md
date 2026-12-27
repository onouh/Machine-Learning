# Booking Segments — Clustering Summary

Promoted partition: **GaussianMixture** (2 clusters).

| Metric | Train | Holdout |
| --- | ---: | ---: |
| silhouette | 0.2151 | 0.2343 |
| calinski_harabasz | 1516.7379 | 547.4039 |
| davies_bouldin | 1.7968 | 1.8003 |
| ari_stability | 0.4038 | — |
| n_clusters | 2.0000 | 2.0000 |
| noise_share | 0.0000 | 0.0000 |

## Holdout cluster sizes

- Cluster `0`: 1,079 bookings
- Cluster `1`: 932 bookings

## Segment profiles

| cluster | bookings | share | mean_LeadTime | mean_StaysInWeekNights | mean_StaysInWeekendNights | mean_Adults | mean_PreviousCancellations | mean_TotalOfSpecialRequests | top_MarketSegment | top_DistributionChannel | top_CustomerType |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 3792 | 0.6332 | 136.5944 | 2.0625 | 0.7083 | 1.7753 | 0.1355 | 0.0000 | Groups | TA/TO | Transient |
| 1 | 2197 | 0.3668 | 104.2963 | 2.3136 | 0.8949 | 1.9518 | 0.0300 | 1.3796 | Online TA | TA/TO | Transient |
