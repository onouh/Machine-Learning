# Regression holdout diagnostics

Best model by CV MAE: `VotingRegressor` (selection never uses the holdout).
Holdout MAE 17.621 | RMSE 24.654 | R2 0.6745 | MedAE 12.957 | n=15707

| dimension | slice | n | MAE | bias (true - pred) |
|---|---|---:|---:|---:|
| adr_band | 125-200 | 6612 | 21.855 | 19.953 |
| adr_band | 200-500 | 961 | 45.421 | 45.123 |
| adr_band | 75-125 | 6963 | 10.153 | 0.398 |
| adr_band | <=75 | 1170 | 14.967 | -14.061 |
| adr_band | >500 | 1 | 409.586 | 409.586 |
| ReservedRoomType | A | 10921 | 15.409 | 7.806 |
| ReservedRoomType | B | 47 | 25.034 | 17.014 |
| ReservedRoomType | C | 1 | 8.480 | -8.480 |
| ReservedRoomType | D | 3423 | 18.232 | 11.443 |
| ReservedRoomType | E | 712 | 30.210 | 22.755 |
| ReservedRoomType | F | 421 | 37.345 | 32.450 |
| ReservedRoomType | G | 182 | 42.103 | 38.172 |
| MarketSegment | Aviation | 106 | 10.936 | 6.938 |
| MarketSegment | Complementary | 4 | 31.724 | 15.331 |
| MarketSegment | Corporate | 616 | 11.443 | 2.280 |
| MarketSegment | Direct | 1858 | 22.811 | 8.859 |
| MarketSegment | Groups | 1194 | 19.685 | 14.490 |
| MarketSegment | Offline TA/TO | 1940 | 14.278 | 7.588 |
| MarketSegment | Online TA | 9989 | 17.505 | 11.146 |
| ArrivalDateMonth | April | 2005 | 17.065 | 12.723 |
| ArrivalDateMonth | August | 2543 | 24.850 | 20.306 |
| ArrivalDateMonth | February | 1302 | 9.528 | 0.446 |
| ArrivalDateMonth | January | 361 | 8.113 | 0.667 |
| ArrivalDateMonth | July | 2271 | 17.103 | 7.698 |
| ArrivalDateMonth | June | 2574 | 17.650 | 12.465 |
| ArrivalDateMonth | March | 1924 | 12.125 | -3.635 |
| ArrivalDateMonth | May | 2727 | 20.693 | 15.211 |
| booking_month | 2017-01 | 3793 | 12.160 | 6.537 |
| booking_month | 2017-02 | 3709 | 14.258 | 5.635 |
| booking_month | 2017-03 | 2248 | 18.678 | 11.438 |
| booking_month | 2017-04 | 1907 | 24.962 | 19.786 |
| booking_month | 2017-05 | 1963 | 19.662 | 12.651 |
| booking_month | 2017-06 | 963 | 22.267 | 14.401 |
| booking_month | 2017-07 | 719 | 22.430 | 11.456 |
| booking_month | 2017-08 | 405 | 29.666 | 14.677 |
| lead_time_bucket | nan | 15707 | 17.621 | 10.315 |
