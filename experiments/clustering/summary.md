# Clustering track — booking segments

Strictly unsupervised: no target labels enter the feature matrix. `ADR`, `IsCanceled`,
`ReservationStatus`, `ReservationStatusDate`, `BookingChanges`, `DaysInWaitingList` and
`AssignedRoomType` are excluded. `ADR` and the cancellation rate appear only as
`post_hoc_*` columns in the profile table.

## Protocol actually used

- Sampled 6,000 of 79,330 rows by whole duplicate groups (seed 42).
- Train 4,798 (2015-07-01 → 2017-04-30), holdout 1,202 (2017-05-01 → 2017-08-31).
- Preprocessing fit on train only: median/mode imputation, quantile scaling, one-hot with
  rare levels (<1%) folded, then PCA to 10 components (64.4% of variance).
- Selection: eligible = k ≥ 2, noise ≤ 20%, smallest cluster ≥ 5%; then ARI stability ≥ 0.55 across 3 seeds + 3 bootstrap refits; silhouette ranks the survivors.

## Candidate benchmark

| Candidate | k | Silhouette | Davies-Bouldin | Calinski-Harabasz | Noise share | Min cluster share | ARI stability | Eligible | Selectable |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HDBSCAN_mcs100 | 8 | 0.3701 | 1.0007 | 919.7639 | 0.4375 | 0.0382 | nan | False | False |
| DBSCAN_eps0.5 | 25 | 0.2890 | 0.9712 | 486.3535 | 0.1382 | 0.0053 | nan | False | False |
| KMeans_k8 | 8 | 0.2471 | 1.4547 | 820.0693 | 0.0000 | 0.0242 | nan | False | False |
| HDBSCAN_mcs200 | 3 | 0.2327 | 1.0462 | 629.4465 | 0.5013 | 0.1304 | nan | False | False |
| KMeans_k6 | 6 | 0.2217 | 1.5830 | 850.8744 | 0.0000 | 0.0261 | nan | False | False |
| KMeans_k5 | 5 | 0.2207 | 1.7193 | 859.2140 | 0.0000 | 0.1571 | 0.8017 | True | True |
| GMM_k6_full | 6 | 0.2125 | 1.7327 | 709.6973 | 0.0000 | 0.0944 | 0.5096 | True | False |
| Agglomerative_ward_k6 | 6 | 0.2103 | 1.5644 | 750.5522 | 0.0000 | 0.0261 | nan | False | False |
| KMeans_k4 | 4 | 0.2058 | 1.7758 | 890.5244 | 0.0000 | 0.1267 | 0.6856 | True | True |
| GMM_k5_full | 5 | 0.1986 | 1.8104 | 744.8365 | 0.0000 | 0.1240 | 0.4588 | True | False |
| GMM_k6_diag | 6 | 0.1982 | 1.7478 | 685.2414 | 0.0000 | 0.0944 | 0.4227 | True | False |
| KMeans_k3 | 3 | 0.1972 | 1.8626 | 994.4886 | 0.0000 | 0.2343 | 0.9468 | True | True |
| DBSCAN_eps0.8 | 5 | 0.1904 | 1.4242 | 410.7491 | 0.0298 | 0.0054 | nan | False | False |
| Agglomerative_ward_k4 | 4 | 0.1903 | 1.6613 | 785.6666 | 0.0000 | 0.0261 | nan | False | False |
| Agglomerative_ward_k5 | 5 | 0.1872 | 1.6210 | 773.8973 | 0.0000 | 0.0261 | nan | False | False |
| Agglomerative_ward_k3 | 3 | 0.1739 | 1.9580 | 849.8338 | 0.0000 | 0.1580 | 0.7842 | True | True |
| GMM_k3_full | 3 | 0.1676 | 2.0577 | 812.0317 | 0.0000 | 0.2949 | 0.4797 | True | False |
| GMM_k4_full | 4 | 0.1656 | 2.5582 | 642.4987 | 0.0000 | 0.1465 | nan | True | False |
| GMM_k4_diag | 4 | 0.1162 | 2.4249 | 579.7672 | 0.0000 | 0.1592 | nan | True | False |
| GMM_k5_diag | 5 | 0.0270 | 2.2810 | 333.2560 | 0.0000 | 0.0802 | nan | True | False |
| GMM_k3_diag | 3 | 0.0030 | 3.1211 | 232.7362 | 0.0000 | 0.0927 | nan | True | False |
| DBSCAN_eps1.2 | 1 | nan | nan | nan | 0.0000 | 1.0000 | nan | False | False |
| DBSCAN_eps1.6 | 1 | nan | nan | nan | 0.0000 | 1.0000 | nan | False | False |
| HDBSCAN_mcs400 | 0 | nan | nan | nan | 1.0000 | nan | nan | False | False |

## Selected partition

**KMeans_k5** — train silhouette **0.2207**, DB **1.7193**, CH **859.2**, noise 0.0%, stability 0.802.

Holdout generalisation (rows assigned to the nearest training centroid): silhouette **0.2858**, DB 1.5400, noise 0.0%.

## Cluster profiles

`post_hoc_*` columns are outcomes that were **not** used to fit the partition; they are
reported to interpret the segments.

| cluster | bookings | share | mean_lead_time | mean_week_nights | mean_special_requests | mean_prev_cancellations | top_market_segment | top_deposit_type | post_hoc_mean_adr | post_hoc_cancel_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 1183 | 0.2466 | 122.0828 | 2.1868 | 0.0000 | 0.0423 | Groups | No Deposit | 98.6457 | 0.5951 |
| 2 | 1045 | 0.2178 | 95.7665 | 2.2354 | 0.0000 | 0.0057 | Online TA | No Deposit | 101.1087 | 0.5033 |
| 1 | 1006 | 0.2097 | 78.8797 | 2.3549 | 1.3757 | 0.0089 | Online TA | No Deposit | 107.4449 | 0.2087 |
| 0 | 810 | 0.1688 | 107.7654 | 1.7741 | 0.0370 | 0.2185 | Groups | No Deposit | 77.4911 | 0.4086 |
| 4 | 754 | 0.1571 | 60.7202 | 2.2891 | 1.3554 | 0.0318 | Online TA | No Deposit | 106.0281 | 0.1897 |

## Feature dominance

How far each raw feature's cluster-level behaviour moves across clusters (numeric: range of
cluster means; categorical: range of modal-level share). A partition driven by one flag
would concentrate at the top of this table.

| feature | type | spread |
| --- | --- | --- |
| LeadTime | numeric | 61.3627 |
| ArrivalDateWeekNumber | numeric | 16.4430 |
| ArrivalDateDayOfMonth | numeric | 2.0789 |
| StaysInWeekendNights | numeric | 1.5407 |
| TotalOfSpecialRequests | numeric | 1.3757 |
| ArrivalDateYear | numeric | 1.2561 |
| StaysInWeekNights | numeric | 0.5808 |
| MarketSegment | categorical | 0.4624 |
| Agent | categorical | 0.4309 |
| Country | categorical | 0.4258 |

## Caveats

- Clusters are booking profiles, not customer segments: H2 has no customer identifier.
- The analysis sample is 6,000 rows (7.6% of H2) by design; quadratic methods such as
  Agglomerative and HDBSCAN are not practical at 79k rows in this runtime.
- Silhouette is computed on the PCA embedding, so it measures separation in the retained
  subspace, not the full one-hot space.
- DBSCAN/HDBSCAN are reported but rarely eligible: at this density their noise share exceeds
  the 20% coverage bar, which is exactly the failure mode the audit flagged.

Reproduce: `python experiments/clustering/run_clustering.py`
