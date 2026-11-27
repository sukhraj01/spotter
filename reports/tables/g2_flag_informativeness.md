| flag                 | sample        | controls            |   n_flagged |   coef_log_rpm |   pct_effect |    se |     p | informative   |
|:---------------------|:--------------|:--------------------|------------:|---------------:|-------------:|------:|------:|:--------------|
| weight_was_negative  | all rows      | eq x bucket         |         292 |          0.001 |        0.095 | 0.014 | 0.946 | False         |
| weight_was_negative  | all rows      | eq x bucket + month |         292 |          0.001 |        0.074 | 0.014 | 0.958 | False         |
| weight_was_negative  | excl outliers | eq x bucket         |         287 |         -0.010 |       -0.975 | 0.011 | 0.369 | False         |
| weight_was_negative  | excl outliers | eq x bucket + month |         287 |         -0.010 |       -0.993 | 0.011 | 0.357 | False         |
| weight_at_cap        | all rows      | eq x bucket         |        1204 |          0.039 |        3.965 | 0.005 | 0.000 | True          |
| weight_at_cap        | all rows      | eq x bucket + month |        1204 |          0.039 |        4.019 | 0.004 | 0.000 | True          |
| weight_at_cap        | excl outliers | eq x bucket         |        1193 |          0.036 |        3.710 | 0.003 | 0.000 | True          |
| weight_at_cap        | excl outliers | eq x bucket + month |        1193 |          0.037 |        3.774 | 0.003 | 0.000 | True          |
| weight_missing       | all rows      | eq x bucket         |         300 |         -0.011 |       -1.075 | 0.008 | 0.175 | False         |
| weight_missing       | all rows      | eq x bucket + month |         300 |         -0.009 |       -0.919 | 0.008 | 0.240 | False         |
| weight_missing       | excl outliers | eq x bucket         |         300 |         -0.002 |       -0.206 | 0.008 | 0.795 | False         |
| weight_missing       | excl outliers | eq x bucket + month |         300 |         -0.000 |       -0.039 | 0.008 | 0.960 | False         |
| market_index_missing | all rows      | eq x bucket         |         374 |         -0.010 |       -0.988 | 0.009 | 0.247 | False         |
| market_index_missing | all rows      | eq x bucket + month |         374 |         -0.011 |       -1.090 | 0.008 | 0.191 | False         |
| market_index_missing | excl outliers | eq x bucket         |         372 |         -0.007 |       -0.681 | 0.008 | 0.367 | False         |
| market_index_missing | excl outliers | eq x bucket + month |         372 |         -0.008 |       -0.764 | 0.007 | 0.302 | False         |