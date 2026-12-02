# Booking Segments — Clustering Summary

Promoted partition: **KMeans_k5** (5 clusters).

| Metric | Value |
| --- | --- |
| silhouette | 0.9114 |
| calinski_harabasz | 40059.2484 |
| davies_bouldin | 0.4058 |
| ari_stability | 0.9884 |
| n_clusters | 5.0000 |
| noise_share | 0.0000 |

## Segment profiles

| cluster | bookings | share | mean_LeadTime | mean_ADR | mean_StaysInWeekNights | mean_StaysInWeekendNights | mean_Adults | mean_PreviousCancellations | mean_TotalOfSpecialRequests | top_MarketSegment | top_DistributionChannel | top_DepositType |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 7731 | 0.9664 | 107.4989 | 105.9965 | 2.1873 | 0.8119 | 1.8593 | 0.0661 | 0.5550 | Online TA | TA/TO | No Deposit |
| 2 | 182 | 0.0227 | 169.2033 | 91.6793 | 2.0440 | 0.4560 | 1.6044 | 0.5000 | 0.0659 | Offline TA/TO | TA/TO | Non Refund |
| 4 | 56 | 0.0070 | 192.8929 | 84.8696 | 2.0714 | 0.4464 | 1.9107 | 0.0000 | 0.1429 | Offline TA/TO | TA/TO | Non Refund |
| 1 | 24 | 0.0030 | 295.6250 | 80.9683 | 2.8333 | 0.5833 | 1.8333 | 0.0000 | 0.0000 | Offline TA/TO | TA/TO | No Deposit |
| 3 | 7 | 0.0009 | 438.0000 | 65.0000 | 2.0000 | 0.0000 | 2.0000 | 0.0000 | 0.0000 | Groups | TA/TO | No Deposit |
