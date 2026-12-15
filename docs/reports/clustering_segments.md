# Booking Segments — Clustering Summary

Promoted partition: **KMeans** (2 clusters).

| Metric | Value |
| --- | --- |
| silhouette | 0.1964 |
| calinski_harabasz | 1417.0616 |
| davies_bouldin | 1.9708 |
| ari_stability | 0.9792 |
| n_clusters | 2.0000 |
| noise_share | 0.0000 |

## Segment profiles

| cluster | bookings | share | mean_LeadTime | mean_StaysInWeekNights | mean_StaysInWeekendNights | mean_Adults | mean_PreviousCancellations | mean_TotalOfSpecialRequests | top_MarketSegment | top_DistributionChannel | top_DepositType |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 3127 | 0.5213 | 73.7467 | 2.3284 | 0.9517 | 1.9232 | 0.0201 | 0.9472 | Online TA | TA/TO | No Deposit |
| 0 | 2872 | 0.4787 | 135.5491 | 1.9422 | 0.5902 | 1.7110 | 0.1835 | 0.0216 | Offline TA/TO | TA/TO | No Deposit |
