# Regression holdout diagnostics

Best model by CV MAE: `TrimmedMeanVotingRegressor` (selection never uses the holdout).
Holdout MAE 15.913 | RMSE 22.547 | R2 0.6699 | MedAE 11.538 | n=15692

| dimension | slice | n | MAE | bias (true - pred) |
|---|---|---:|---:|---:|
| adr_band | 125-200 | 7194 | 18.923 | 16.698 |
| adr_band | 200-500 | 871 | 41.085 | 40.776 |
| adr_band | 75-125 | 7303 | 9.363 | 0.291 |
| adr_band | <=75 | 323 | 27.960 | -27.898 |
| adr_band | >500 | 1 | 390.760 | 390.760 |
| ReservedRoomType | A | 11373 | 14.769 | 8.103 |
| ReservedRoomType | B | 105 | 15.363 | 6.369 |
| ReservedRoomType | C | 1 | 14.541 | -14.541 |
| ReservedRoomType | D | 3108 | 15.735 | 10.529 |
| ReservedRoomType | E | 533 | 23.518 | 15.274 |
| ReservedRoomType | F | 423 | 29.559 | 23.224 |
| ReservedRoomType | G | 149 | 41.432 | 37.851 |
| MarketSegment | Aviation | 70 | 13.079 | 2.672 |
| MarketSegment | Corporate | 377 | 14.170 | -0.928 |
| MarketSegment | Direct | 1406 | 22.395 | 13.385 |
| MarketSegment | Groups | 2025 | 16.790 | 6.923 |
| MarketSegment | Offline TA/TO | 2341 | 14.823 | 9.341 |
| MarketSegment | Online TA | 9473 | 15.124 | 9.986 |
| ArrivalDateMonth | April | 606 | 11.321 | 2.284 |
| ArrivalDateMonth | August | 3107 | 18.522 | 12.657 |
| ArrivalDateMonth | July | 3537 | 13.353 | 5.426 |
| ArrivalDateMonth | June | 3930 | 15.807 | 10.998 |
| ArrivalDateMonth | May | 4512 | 16.834 | 10.199 |

