| key                  | value                                                                         | note                                                      |
|:---------------------|:------------------------------------------------------------------------------|:----------------------------------------------------------|
| n_train              | 48000                                                                         | rows of train_test.csv                                    |
| n_val                | 12000                                                                         | rows of validation.csv                                    |
| n_dec                | 31                                                                            | rows of december_chart_inputs.csv                         |
| train_first          | 2025-01-01                                                                    | first labelled date                                       |
| train_last           | 2025-10-31                                                                    | last labelled date                                        |
| val_first            | 2025-11-01                                                                    | first validation date                                     |
| val_last             | 2025-12-31                                                                    | last validation date                                      |
| val_nov_rows         | 5836                                                                          | validation rows dated November                            |
| val_dec_rows         | 6164                                                                          | validation rows dated December                            |
| dec_first            | 2025-12-01                                                                    | first December chart date                                 |
| dec_last             | 2025-12-31                                                                    | last December chart date                                  |
| n_outliers           | 340                                                                           | training rows with posted_rate / distance > 4             |
| outlier_share_pct    | 0.7083333333333333                                                            | percent of training rows                                  |
| n_cities_train       | 64                                                                            | cities appearing in training (pickup or delivery)         |
| n_new_cities         | 8                                                                             | validation cities absent from training                    |
| new_cities           | Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego | names                                                     |
| n_val_touching_new   | 1447                                                                          | validation rows with a new city at either end             |
| new_city_share_pct   | 12.058333333333334                                                            | percent of validation rows                                |
| n_lanes_train        | 4014                                                                          | distinct lanes in training                                |
| val_unseen_lane_pct  | 12.174999999999999                                                            | percent of validation rows on a lane absent from training |
| train_month_rows_min | 4337                                                                          | fewest training rows in a month                           |
| train_month_rows_max | 5036                                                                          | most training rows in a month                             |
| dec_lane_rows_train  | 32                                                                            | training rows on the December chart lane                  |
| R1_origin            | 2025-04-01                                                                    | origin R1                                                 |
| R1_test_end          | 2025-05-31                                                                    | last test day of R1                                       |
| R1_train_rows        | 14291                                                                         | training rows before R1                                   |
| R1_test_rows         | 9732                                                                          | test rows of R1                                           |
| R2_origin            | 2025-05-01                                                                    | origin R2                                                 |
| R2_test_end          | 2025-06-30                                                                    | last test day of R2                                       |
| R2_train_rows        | 19110                                                                         | training rows before R2                                   |
| R2_test_rows         | 9696                                                                          | test rows of R2                                           |
| R3_origin            | 2025-06-01                                                                    | origin R3                                                 |
| R3_test_end          | 2025-07-31                                                                    | last test day of R3                                       |
| R3_train_rows        | 24023                                                                         | training rows before R3                                   |
| R3_test_rows         | 9695                                                                          | test rows of R3                                           |
| R4_origin            | 2025-07-01                                                                    | origin R4                                                 |
| R4_test_end          | 2025-08-31                                                                    | last test day of R4                                       |
| R4_train_rows        | 28806                                                                         | training rows before R4                                   |
| R4_test_rows         | 9671                                                                          | test rows of R4                                           |
| R5_origin            | 2025-08-01                                                                    | origin R5                                                 |
| R5_test_end          | 2025-09-30                                                                    | last test day of R5                                       |
| R5_train_rows        | 33718                                                                         | training rows before R5                                   |
| R5_test_rows         | 9429                                                                          | test rows of R5                                           |
| R6_origin            | 2025-09-01                                                                    | origin R6                                                 |
| R6_test_end          | 2025-10-31                                                                    | last test day of R6                                       |
| R6_train_rows        | 38477                                                                         | training rows before R6                                   |
| R6_test_rows         | 9523                                                                          | test rows of R6                                           |