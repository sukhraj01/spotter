| scope   | contrast                                                                                       |   estimate |      lo |      hi | excludes_zero   |   n_rows |   n_weeks |
|:--------|:-----------------------------------------------------------------------------------------------|-----------:|--------:|--------:|:----------------|---------:|----------:|
| common  | MAE final_forward                                                                              |    101.723 |  91.393 | 112.997 | True            |    28623 |        18 |
| common  | MAE b3_forward                                                                                 |    117.554 | 107.408 | 128.179 | True            |    28623 |        18 |
| common  | MAE final_random                                                                               |    100.574 |  90.641 | 111.187 | True            |    28623 |        18 |
| common  | MAE b3_random                                                                                  |    116.613 | 106.479 | 126.680 | True            |    28623 |        18 |
| common  | gap, candidate-final: random - forward                                                         |     -1.149 |  -2.568 |  -0.128 | True            |    28623 |        18 |
| common  | gap, B3: random - forward                                                                      |     -0.941 |  -2.057 |  -0.200 | True            |    28623 |        18 |
| common  | gain of candidate-final over B3 under forward evaluation (final - B3)                          |    -15.830 | -17.209 | -14.181 | True            |    28623 |        18 |
| common  | gain of candidate-final over B3 under random CV (final - B3)                                   |    -16.038 | -17.387 | -14.503 | True            |    28623 |        18 |
| common  | random CV vs forward gain (random gain - forward gain; positive = random shows a smaller gain) |     -0.208 |  -0.609 |   0.158 | False           |    28623 |        18 |
| pooled  | MAE final_forward                                                                              |    140.400 | 121.126 | 161.360 | True            |    57746 |        31 |
| pooled  | MAE b3_forward                                                                                 |    150.908 | 133.269 | 169.984 | True            |    57746 |        31 |
| pooled  | MAE final_random                                                                               |    116.825 | 103.333 | 132.224 | True            |    57746 |        31 |
| pooled  | MAE b3_random                                                                                  |    130.398 | 117.885 | 144.698 | True            |    57746 |        31 |
| pooled  | gap, candidate-final: random - forward                                                         |    -23.576 | -32.788 | -14.636 | True            |    57746 |        31 |
| pooled  | gap, B3: random - forward                                                                      |    -20.510 | -28.452 | -12.746 | True            |    57746 |        31 |
| pooled  | gain of candidate-final over B3 under forward evaluation (final - B3)                          |    -10.508 | -12.849 |  -8.031 | True            |    57746 |        31 |
| pooled  | gain of candidate-final over B3 under random CV (final - B3)                                   |    -13.574 | -15.328 | -11.900 | True            |    57746 |        31 |
| pooled  | random CV vs forward gain (random gain - forward gain; positive = random shows a smaller gain) |     -3.066 |  -4.510 |  -1.661 | True            |    57746 |        31 |