# Clustering Feature-Dominance Audit

Promoted partition: **GaussianMixture**. All statistics are computed on the clustering **training** split; no supervised label is used.

A feature is flagged as dominant when it alone carries a large share of the total mutual information with the cluster label, or when its binary split reproduces the partition (ARI → 1).

| Feature | Mutual info | MI share | Binary ARI | Single-feature ARI | Encoded columns |
| --- | --- | --- | --- | --- | --- |
| TotalOfSpecialRequests | 0.6539 | 0.489 | nan | 1.000 | 1 |
| MarketSegment | 0.2109 | 0.158 | 0.252 | nan | 6 |
| Agent | 0.1359 | 0.102 | nan | -0.023 | 1 |
| Country | 0.1049 | 0.078 | 0.100 | nan | 14 |
| LeadTime | 0.0693 | 0.052 | nan | -0.012 | 1 |
| ReservedRoomType | 0.0357 | 0.027 | 0.073 | nan | 6 |
| Adults | 0.0310 | 0.023 | nan | -0.026 | 1 |
| CustomerType | 0.0153 | 0.011 | 0.005 | nan | 4 |
| PreviousCancellations | 0.0139 | 0.010 | nan | -0.038 | 1 |
| StaysInWeekendNights | 0.0128 | 0.010 | nan | 0.006 | 1 |
| Meal | 0.0125 | 0.009 | 0.043 | nan | 4 |
| StaysInWeekNights | 0.0110 | 0.008 | nan | 0.028 | 1 |
| Children | 0.0105 | 0.008 | nan | 0.038 | 1 |
| DistributionChannel | 0.0058 | 0.004 | -0.001 | nan | 4 |
| ArrivalDateDayOfMonth | 0.0039 | 0.003 | nan | -0.000 | 1 |
