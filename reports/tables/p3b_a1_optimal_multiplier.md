| scope   | model     | labels               |   s_opt |   MAE_at_opt |   MAE_at_1 |   gain_vs_1 |
|:--------|:----------|:---------------------|--------:|-------------:|-----------:|------------:|
| common  | FINAL     | all rows             |   1.004 |      100.986 |    101.723 |       0.737 |
| common  | FINAL     | outlier rows removed |   1.004 |       58.756 |     59.424 |       0.667 |
| common  | B3        | all rows             |   1.006 |      116.389 |    117.554 |       1.165 |
| common  | B3        | outlier rows removed |   1.006 |       74.225 |     75.294 |       1.069 |
| common  | INCUMBENT | all rows             |   1.004 |      102.946 |    103.747 |       0.801 |
| common  | INCUMBENT | outlier rows removed |   1.004 |       60.732 |     61.462 |       0.731 |
| mix     | FINAL     | all rows             |   1.004 |      101.344 |    102.100 |       0.756 |
| mix     | FINAL     | outlier rows removed |   1.004 |       59.129 |     59.814 |       0.685 |
| mix     | B3        | all rows             |   1.006 |      116.484 |    117.651 |       1.167 |
| mix     | B3        | outlier rows removed |   1.006 |       74.334 |     75.405 |       1.071 |
| mix     | INCUMBENT | all rows             |   1.005 |      103.351 |    104.184 |       0.833 |
| mix     | INCUMBENT | outlier rows removed |   1.004 |       61.151 |     61.911 |       0.760 |