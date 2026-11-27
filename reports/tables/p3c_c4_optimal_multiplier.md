| scope   | model   | labels               |   s_opt |   MAE_at_opt |   MAE_at_1 |   gain_vs_1 |
|:--------|:--------|:---------------------|--------:|-------------:|-----------:|------------:|
| common  | V3      | all rows             |   1.002 |       96.235 |     96.486 |       0.250 |
| common  | V3      | outlier rows removed |   1.002 |       53.961 |     54.172 |       0.210 |
| common  | V2      | all rows             |   1.003 |       97.763 |     98.152 |       0.389 |
| common  | V2      | outlier rows removed |   1.003 |       55.504 |     55.845 |       0.341 |
| common  | FINAL   | all rows             |   1.004 |      100.986 |    101.723 |       0.737 |
| common  | FINAL   | outlier rows removed |   1.004 |       58.756 |     59.424 |       0.667 |
| common  | B3      | all rows             |   1.006 |      116.389 |    117.554 |       1.165 |
| common  | B3      | outlier rows removed |   1.006 |       74.225 |     75.294 |       1.069 |
| mix     | V3      | all rows             |   1.002 |       96.804 |     97.059 |       0.255 |
| mix     | V3      | outlier rows removed |   1.002 |       54.546 |     54.760 |       0.214 |
| mix     | V2      | all rows             |   1.004 |       98.359 |     98.769 |       0.409 |
| mix     | V2      | outlier rows removed |   1.003 |       56.114 |     56.475 |       0.361 |
| mix     | FINAL   | all rows             |   1.004 |      101.344 |    102.100 |       0.756 |
| mix     | FINAL   | outlier rows removed |   1.004 |       59.129 |     59.814 |       0.685 |
| mix     | B3      | all rows             |   1.006 |      116.484 |    117.651 |       1.167 |
| mix     | B3      | outlier rows removed |   1.006 |       74.334 |     75.405 |       1.071 |