# Regression holdout diagnostics

Best model by CV MAE: `XGBRegressor` (selection never uses the holdout).
Holdout MAE 21.782 | RMSE 29.107 | R2 0.5463 | MedAE 17.277 | n=15707

| dimension | slice | n | MAE | bias (true - pred) |
|---|---|---:|---:|---:|
| adr_band | 125-200 | 6612 | 28.938 | 27.943 |
| adr_band | 200-500 | 961 | 55.896 | 55.808 |
| adr_band | 75-125 | 6963 | 10.970 | 4.051 |
| adr_band | <=75 | 1170 | 17.346 | -16.598 |
| adr_band | >500 | 1 | 398.846 | 398.846 |
| ReservedRoomType | A | 10921 | 19.075 | 13.017 |
| ReservedRoomType | B | 47 | 26.578 | 20.328 |
| ReservedRoomType | C | 1 | 17.789 | -17.789 |
| ReservedRoomType | D | 3423 | 22.883 | 16.896 |
| ReservedRoomType | E | 712 | 34.818 | 27.524 |
| ReservedRoomType | F | 421 | 47.284 | 42.954 |
| ReservedRoomType | G | 182 | 52.318 | 49.254 |
| MarketSegment | Aviation | 106 | 10.164 | 6.946 |
| MarketSegment | Complementary | 4 | 26.195 | -23.284 |
| MarketSegment | Corporate | 616 | 13.198 | 3.240 |
| MarketSegment | Direct | 1858 | 26.051 | 14.389 |
| MarketSegment | Groups | 1194 | 21.561 | 15.495 |
| MarketSegment | Offline TA/TO | 1940 | 15.342 | 10.820 |
| MarketSegment | Online TA | 9989 | 22.916 | 17.891 |
| ArrivalDateMonth | April | 2005 | 21.596 | 18.644 |
| ArrivalDateMonth | August | 2543 | 28.714 | 25.201 |
| ArrivalDateMonth | February | 1302 | 11.003 | -3.454 |
| ArrivalDateMonth | January | 361 | 9.659 | -2.732 |
| ArrivalDateMonth | July | 2271 | 21.837 | 17.762 |
| ArrivalDateMonth | June | 2574 | 23.980 | 21.146 |
| ArrivalDateMonth | March | 1924 | 12.509 | -3.778 |
| ArrivalDateMonth | May | 2727 | 26.629 | 23.504 |
