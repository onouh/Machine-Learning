# Regression holdout diagnostics

Best model by CV MAE: `VotingRegressor` (selection never uses the holdout).
Holdout MAE 17.493 | RMSE 24.393 | R2 0.6136 | MedAE 12.842 | n=15692

| dimension | slice | n | MAE | bias (true - pred) |
|---|---|---:|---:|---:|
| adr_band | 125-200 | 7194 | 21.358 | 19.511 |
| adr_band | 200-500 | 871 | 45.757 | 45.629 |
| adr_band | 75-125 | 7303 | 9.591 | 1.769 |
| adr_band | <=75 | 323 | 32.682 | -32.660 |
| adr_band | >500 | 1 | 396.409 | 396.409 |
| ReservedRoomType | A | 11373 | 16.200 | 10.417 |
| ReservedRoomType | B | 105 | 14.937 | 2.060 |
| ReservedRoomType | C | 1 | 0.708 | -0.708 |
| ReservedRoomType | D | 3108 | 17.683 | 12.722 |
| ReservedRoomType | E | 533 | 23.725 | 13.264 |
| ReservedRoomType | F | 423 | 30.748 | 23.326 |
| ReservedRoomType | G | 149 | 54.200 | 51.709 |
| MarketSegment | Aviation | 70 | 14.662 | -1.652 |
| MarketSegment | Corporate | 377 | 16.919 | -5.880 |
| MarketSegment | Direct | 1406 | 22.577 | 12.090 |
| MarketSegment | Groups | 2025 | 19.122 | 12.863 |
| MarketSegment | Offline TA/TO | 2341 | 15.763 | 10.110 |
| MarketSegment | Online TA | 9473 | 16.861 | 12.508 |
| ArrivalDateMonth | April | 606 | 11.681 | 3.782 |
| ArrivalDateMonth | August | 3107 | 20.610 | 15.323 |
| ArrivalDateMonth | July | 3537 | 14.537 | 7.335 |
| ArrivalDateMonth | June | 3930 | 17.389 | 12.944 |
| ArrivalDateMonth | May | 4512 | 18.535 | 12.446 |
