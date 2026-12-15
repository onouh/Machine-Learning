# Clustering Feature-Dominance Audit

Promoted partition: **KMeans**. All statistics are computed on the clustering **training** split; no supervised label is used.

A feature is flagged as dominant when it alone carries a large share of the total mutual information with the cluster label, or when its binary split reproduces the partition (ARI → 1).

| Feature | Mutual info | MI share | Binary ARI | Single-feature ARI | Encoded columns |
| --- | --- | --- | --- | --- | --- |
| MarketSegment | 0.5266 | 0.219 | 0.545 | nan | 6 |
| Agent | 0.3898 | 0.162 | 0.347 | nan | 12 |
| TotalOfSpecialRequests | 0.2983 | 0.124 | nan | 0.441 | 1 |
| DepositType | 0.2847 | 0.119 | 0.145 | nan | 2 |
| Country | 0.2277 | 0.095 | 0.283 | nan | 14 |
| ReservedRoomType | 0.1145 | 0.048 | 0.053 | nan | 6 |
| CustomerType | 0.0939 | 0.039 | 0.083 | nan | 4 |
| LeadTime | 0.0851 | 0.035 | nan | 0.053 | 1 |
| ArrivalDateYear | 0.0775 | 0.032 | nan | 0.099 | 1 |
| Meal | 0.0596 | 0.025 | 0.019 | nan | 4 |
| PreviousCancellations | 0.0447 | 0.019 | nan | 0.034 | 1 |
| Adults | 0.0352 | 0.015 | nan | 0.028 | 1 |
| Children | 0.0335 | 0.014 | nan | 0.004 | 1 |
| ArrivalDateWeekNumber | 0.0335 | 0.014 | nan | 0.014 | 1 |
| StaysInWeekendNights | 0.0261 | 0.011 | nan | 0.036 | 1 |
