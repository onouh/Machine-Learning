# Regression holdout diagnostics

Best model by CV MAE: `VotingRegressor` (selection never uses the holdout).
Holdout MAE 16.670 | RMSE 23.516 | R2 0.6409 | MedAE 11.630 | n=15692

| dimension | slice | n | MAE | bias (true - pred) |
|---|---|---:|---:|---:|
| adr_band | 125-200 | 7194 | 19.914 | 18.226 |
| adr_band | 200-500 | 871 | 46.440 | 46.355 |
| adr_band | 75-125 | 7303 | 9.231 | 0.439 |
| adr_band | <=75 | 323 | 31.159 | -31.144 |
| adr_band | >500 | 1 | 389.248 | 389.248 |
| ReservedRoomType | A | 11373 | 15.142 | 8.807 |
| ReservedRoomType | B | 105 | 14.613 | 4.353 |
| ReservedRoomType | C | 1 | 20.974 | -20.974 |
| ReservedRoomType | D | 3108 | 17.265 | 11.931 |
| ReservedRoomType | E | 533 | 24.098 | 15.932 |
| ReservedRoomType | F | 423 | 31.110 | 26.120 |
| ReservedRoomType | G | 149 | 54.706 | 52.415 |
| MarketSegment | Aviation | 70 | 14.584 | -1.181 |
| MarketSegment | Corporate | 377 | 15.828 | -4.514 |
| MarketSegment | Direct | 1406 | 22.570 | 12.168 |
| MarketSegment | Groups | 2025 | 17.290 | 9.655 |
| MarketSegment | Offline TA/TO | 2341 | 14.327 | 8.406 |
| MarketSegment | Online TA | 9473 | 16.289 | 11.662 |
| ArrivalDateMonth | April | 606 | 11.747 | 3.829 |
| ArrivalDateMonth | August | 3107 | 21.272 | 16.281 |
| ArrivalDateMonth | July | 3537 | 14.164 | 6.895 |
| ArrivalDateMonth | June | 3930 | 15.471 | 9.829 |
| ArrivalDateMonth | May | 4512 | 17.170 | 10.884 |
