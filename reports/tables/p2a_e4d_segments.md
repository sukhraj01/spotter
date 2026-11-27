| model               | segment                                       | value            |         n |     MAE |   MedAPE |   MAE_excl |   MedAPE_excl |   outlier_share_sq_err |
|:--------------------|:----------------------------------------------|:-----------------|----------:|--------:|---------:|-----------:|--------------:|-----------------------:|
| incumbent (C0)      | distance_bucket                               | (-0.001, 150.0]  |  1044.000 |  23.304 |    4.279 |     16.476 |         4.238 |                  0.892 |
| incumbent (C0)      | distance_bucket                               | (1200.0, 2000.0] | 12842.000 | 204.709 |    3.146 |    130.991 |         3.109 |                  0.930 |
| incumbent (C0)      | distance_bucket                               | (150.0, 300.0]   |  3780.000 |  40.986 |    4.055 |     29.769 |         4.023 |                  0.899 |
| incumbent (C0)      | distance_bucket                               | (2000.0, 4000.0] |  9084.000 | 293.322 |    4.079 |    231.180 |         4.041 |                  0.850 |
| incumbent (C0)      | distance_bucket                               | (300.0, 500.0]   |  7604.000 |  52.559 |    2.918 |     37.978 |         2.897 |                  0.895 |
| incumbent (C0)      | distance_bucket                               | (500.0, 800.0]   | 11123.000 |  78.709 |    2.758 |     55.847 |         2.743 |                  0.884 |
| incumbent (C0)      | distance_bucket                               | (800.0, 1200.0]  | 12269.000 | 117.396 |    2.860 |     78.038 |         2.835 |                  0.924 |
| incumbent (C0)      | equipment                                     | Dry Van          | 32742.000 | 136.111 |    3.080 |     92.855 |         3.054 |                  0.911 |
| incumbent (C0)      | equipment                                     | Flatbed          | 10488.000 | 141.800 |    3.112 |    104.203 |         3.086 |                  0.868 |
| incumbent (C0)      | equipment                                     | Reefer           | 14516.000 | 154.616 |    3.302 |    113.401 |         3.277 |                  0.882 |
| incumbent (C0)      | weight_bin                                    | 10-20k           |  4301.000 | 149.753 |    3.615 |    107.347 |         3.563 |                  0.888 |
| incumbent (C0)      | weight_bin                                    | 20-30k           | 20027.000 | 137.966 |    2.996 |     96.378 |         2.965 |                  0.892 |
| incumbent (C0)      | weight_bin                                    | 30-40k           | 24210.000 | 144.561 |    3.300 |    103.098 |         3.278 |                  0.903 |
| incumbent (C0)      | weight_bin                                    | 40-47.5k         |  7206.000 | 140.150 |    2.843 |     93.526 |         2.821 |                  0.918 |
| incumbent (C0)      | weight_bin                                    | <=10k            |   237.000 | 157.174 |    5.297 |    157.174 |         5.297 |                  0.000 |
| incumbent (C0)      | weight_bin                                    | at cap 47.5k     |  1423.000 | 128.906 |    2.641 |     91.005 |         2.632 |                  0.812 |
| incumbent (C0)      | weight_bin                                    | missing          |   342.000 | 147.938 |    4.374 |    147.938 |         4.374 |                  0.000 |
| incumbent (C0)      | month                                         | 04-Apr           |  4819.000 | 128.315 |    3.201 |     97.288 |         3.185 |                  0.873 |
| incumbent (C0)      | month                                         | 05-May           |  9826.000 | 171.148 |    4.989 |    138.335 |         4.980 |                  0.837 |
| incumbent (C0)      | month                                         | 06-Jun           |  9566.000 | 230.985 |    6.538 |    177.715 |         6.509 |                  0.875 |
| incumbent (C0)      | month                                         | 07-Jul           |  9824.000 | 134.749 |    3.012 |     90.599 |         2.995 |                  0.910 |
| incumbent (C0)      | month                                         | 08-Aug           |  9518.000 |  92.549 |    1.621 |     53.577 |         1.604 |                  0.928 |
| incumbent (C0)      | month                                         | 09-Sep           |  9340.000 | 102.072 |    1.777 |     60.207 |         1.763 |                  0.933 |
| incumbent (C0)      | month                                         | 10-Oct           |  4853.000 | 107.251 |    1.711 |     59.510 |         1.700 |                  0.922 |
| incumbent (C0)      | seen_vs_new_city (holdout, mean over repeats) | seen             |   nan     | 103.979 |    1.815 |     61.504 |       nan     |                nan     |
| incumbent (C0)      | seen_vs_new_city (holdout, mean over repeats) | new              |   nan     | 105.675 |    1.946 |     64.880 |       nan     |                nan     |
| incumbent (C0)      | outlier share of squared error                | pooled           | 57746.000 | nan     |  nan     |    nan     |       nan     |                  0.897 |
| incumbent (C0)      | outlier share of squared error                | common           | 28623.000 | nan     |  nan     |    nan     |       nan     |                  0.926 |
| incumbent (C0)      | outlier share of squared error                | new-city rows    |   nan     | nan     |  nan     |    nan     |       nan     |                  0.917 |
| adopted (candidate) | distance_bucket                               | (-0.001, 150.0]  |  1044.000 |  18.929 |    2.775 |     12.123 |         2.748 |                  0.908 |
| adopted (candidate) | distance_bucket                               | (1200.0, 2000.0] | 12842.000 | 204.446 |    3.142 |    130.736 |         3.108 |                  0.930 |
| adopted (candidate) | distance_bucket                               | (150.0, 300.0]   |  3780.000 |  38.181 |    3.485 |     26.965 |         3.454 |                  0.906 |
| adopted (candidate) | distance_bucket                               | (2000.0, 4000.0] |  9084.000 | 282.127 |    3.808 |    219.972 |         3.782 |                  0.855 |
| adopted (candidate) | distance_bucket                               | (300.0, 500.0]   |  7604.000 |  52.681 |    2.898 |     38.102 |         2.877 |                  0.895 |
| adopted (candidate) | distance_bucket                               | (500.0, 800.0]   | 11123.000 |  80.431 |    2.863 |     57.553 |         2.846 |                  0.882 |
| adopted (candidate) | distance_bucket                               | (800.0, 1200.0]  | 12269.000 | 119.444 |    2.926 |     80.056 |         2.902 |                  0.923 |
| adopted (candidate) | equipment                                     | Dry Van          | 32742.000 | 134.657 |    3.027 |     91.394 |         3.002 |                  0.913 |
| adopted (candidate) | equipment                                     | Flatbed          | 10488.000 | 143.826 |    3.067 |    106.213 |         3.049 |                  0.865 |
| adopted (candidate) | equipment                                     | Reefer           | 14516.000 | 151.262 |    3.268 |    110.031 |         3.240 |                  0.887 |
| adopted (candidate) | weight_bin                                    | 10-20k           |  4301.000 | 148.176 |    3.573 |    105.734 |         3.514 |                  0.891 |
| adopted (candidate) | weight_bin                                    | 20-30k           | 20027.000 | 136.580 |    2.934 |     94.980 |         2.905 |                  0.893 |
| adopted (candidate) | weight_bin                                    | 30-40k           | 24210.000 | 143.459 |    3.266 |    101.991 |         3.238 |                  0.905 |
| adopted (candidate) | weight_bin                                    | 40-47.5k         |  7206.000 | 138.493 |    2.783 |     91.859 |         2.759 |                  0.920 |
| adopted (candidate) | weight_bin                                    | <=10k            |   237.000 | 156.507 |    5.309 |    156.507 |         5.309 |                  0.000 |
| adopted (candidate) | weight_bin                                    | at cap 47.5k     |  1423.000 | 128.211 |    2.589 |     90.319 |         2.571 |                  0.814 |
| adopted (candidate) | weight_bin                                    | missing          |   342.000 | 145.700 |    4.117 |    145.700 |         4.117 |                  0.000 |
| adopted (candidate) | month                                         | 04-Apr           |  4819.000 | 127.231 |    3.242 |     96.196 |         3.217 |                  0.876 |
| adopted (candidate) | month                                         | 05-May           |  9826.000 | 170.782 |    5.019 |    137.953 |         4.997 |                  0.840 |
| adopted (candidate) | month                                         | 06-Jun           |  9566.000 | 230.138 |    6.515 |    176.865 |         6.488 |                  0.878 |
| adopted (candidate) | month                                         | 07-Jul           |  9824.000 | 133.486 |    2.982 |     89.322 |         2.959 |                  0.912 |
| adopted (candidate) | month                                         | 08-Aug           |  9518.000 |  90.602 |    1.536 |     51.619 |         1.526 |                  0.928 |
| adopted (candidate) | month                                         | 09-Sep           |  9340.000 | 100.203 |    1.681 |     58.328 |         1.664 |                  0.933 |
| adopted (candidate) | month                                         | 10-Oct           |  4853.000 | 105.245 |    1.630 |     57.495 |         1.613 |                  0.923 |
| adopted (candidate) | seen_vs_new_city (holdout, mean over repeats) | seen             |   nan     | 102.139 |    1.737 |     59.653 |       nan     |                nan     |
| adopted (candidate) | seen_vs_new_city (holdout, mean over repeats) | new              |   nan     | 103.236 |    1.856 |     62.432 |       nan     |                nan     |
| adopted (candidate) | outlier share of squared error                | pooled           | 57746.000 | nan     |  nan     |    nan     |       nan     |                  0.899 |
| adopted (candidate) | outlier share of squared error                | common           | 28623.000 | nan     |  nan     |    nan     |       nan     |                  0.927 |
| adopted (candidate) | outlier share of squared error                | new-city rows    |   nan     | nan     |  nan     |    nan     |       nan     |                  0.919 |