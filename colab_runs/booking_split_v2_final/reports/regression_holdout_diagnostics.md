# Regression holdout diagnostics

Best model by CV MAE: `LogLGBMRegressor` (selection never uses the holdout).
Holdout MAE 17.777 | RMSE 24.898 | R2 0.6680 | MedAE 12.862 | n=15707

| dimension | slice | n | MAE | bias (true - pred) |
|---|---|---:|---:|---:|
| adr_band | 125-200 | 6612 | 21.468 | 19.076 |
| adr_band | 200-500 | 961 | 47.337 | 46.911 |
| adr_band | 75-125 | 6963 | 10.723 | 1.055 |
| adr_band | <=75 | 1170 | 14.307 | -12.405 |
| adr_band | >500 | 1 | 383.475 | 383.475 |
| ReservedRoomType | A | 10921 | 15.407 | 7.891 |
| ReservedRoomType | B | 47 | 23.449 | 11.475 |
| ReservedRoomType | C | 1 | 8.785 | -8.785 |
| ReservedRoomType | D | 3423 | 18.840 | 11.979 |
| ReservedRoomType | E | 712 | 27.710 | 18.549 |
| ReservedRoomType | F | 421 | 41.536 | 37.899 |
| ReservedRoomType | G | 182 | 44.781 | 41.517 |
| MarketSegment | Aviation | 106 | 13.641 | 10.965 |
| MarketSegment | Complementary | 4 | 31.580 | 21.235 |
| MarketSegment | Corporate | 616 | 11.251 | 3.558 |
| MarketSegment | Direct | 1858 | 22.841 | 9.619 |
| MarketSegment | Groups | 1194 | 21.137 | 13.739 |
| MarketSegment | Offline TA/TO | 1940 | 14.174 | 7.082 |
| MarketSegment | Online TA | 9989 | 17.574 | 11.310 |
| ArrivalDateMonth | April | 2005 | 16.591 | 11.868 |
| ArrivalDateMonth | August | 2543 | 24.871 | 20.053 |
| ArrivalDateMonth | February | 1302 | 10.172 | 1.759 |
| ArrivalDateMonth | January | 361 | 8.787 | 1.915 |
| ArrivalDateMonth | July | 2271 | 16.712 | 7.325 |
| ArrivalDateMonth | June | 2574 | 18.500 | 14.200 |
| ArrivalDateMonth | March | 1924 | 13.030 | -3.391 |
| ArrivalDateMonth | May | 2727 | 20.410 | 14.667 |
| booking_month | 2017-01 | 3793 | 13.016 | 6.524 |
| booking_month | 2017-02 | 3709 | 14.230 | 5.593 |
| booking_month | 2017-03 | 2248 | 18.517 | 11.497 |
| booking_month | 2017-04 | 1907 | 24.130 | 19.476 |
| booking_month | 2017-05 | 1963 | 20.174 | 13.697 |
| booking_month | 2017-06 | 963 | 22.166 | 14.531 |
| booking_month | 2017-07 | 719 | 22.720 | 12.497 |
| booking_month | 2017-08 | 405 | 30.006 | 15.039 |
| lead_time_bucket | nan | 15707 | 17.777 | 10.469 |
