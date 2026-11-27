> **SUPERSEDED IN PART by `docs/phase3c_findings.md` (Phase 3C).** Item 7 of section 6 (the A5 discrepancy) is resolved there: the Huber gap is a near-tie in the nested-CV choice of delta at R2, not an optimiser bug, and it does not concern C3b. The combination question (Q1) was answered by a pre-registered study: the chosen candidate is candidate-v3 (see 3C). Section 6 items 1 (scale asymmetry) and 5 (day-of-week) are restated with tables there. Original text below is unchanged.

# Phase 3B findings (generated from reports/tables/p3b_*.csv; pre-registration: docs/p3b_preregistration.md)

**Verdict.** 6 of the m = 22 registered challengers cleared ALL adoption conditions (B2, B3, B4a, B4b, B4d, C3b); 1 inconclusive (C1c), 15 rejected, 0 infeasible. Largest primary-scope gain: C3b (Huber-style outlier weights), validation-mix MAE -3.33 [-3.93, -2.75] (Holm level 0.00227-adjusted CI), common -3.57, new-city -1.88. Tie-break among the cleared challengers is NOT specified in the pre-registration; candidate-v2 uses the largest validation-mix gain (see docs/p3b_open_questions.md, Q1). Row-level effect of candidate-v2 on the 12,000 validation predictions: 11997 rows change, mean |change| 0.70%, max 3.73% (159 USD).

## 1. Results table: every registered challenger vs FINAL (negative = challenger better)

Mix = validation-mix scope (primary), 95% CI from B = 1000; `bonf` = CI at level 1 - 0.05/22 from B = 20,000; p = two-sided bootstrap p (B = 20,000), Holm over m = 22. R4-R6 = per-origin MAE difference. Conditions: a rule on mix and common, b Holm and gain >= 0.5, c origin stability, d new-city, e December sanity.

| id   | desc                                 |   mix_MAE_diff |   mix_MAE_lo |   mix_MAE_hi |   mix_MAE_ci_bonf_lo |   mix_MAE_ci_bonf_hi |   common_MAE_diff |   pooled_MAE_diff |   new_MAE_diff |   R4_diff |   R5_diff |   R6_diff |   p_raw |   p_holm | cond_a   | cond_b   | cond_c   | cond_d   | cond_e   | verdict      |
|:-----|:-------------------------------------|---------------:|-------------:|-------------:|---------------------:|---------------------:|------------------:|------------------:|---------------:|----------:|----------:|----------:|--------:|---------:|:---------|:---------|:---------|:---------|:---------|:-------------|
| B1   | LightGBM, structure + OOF city/lane  |          3.378 |        2.199 |        4.290 |                1.597 |                4.808 |             3.284 |             1.461 |          4.362 |     3.260 |     4.189 |     2.411 |   0.000 |    0.002 | False    | False    | False    | False    | True     | rejected     |
| B1c  | CatBoost, same inputs                |          3.196 |        2.181 |        4.194 |                1.588 |                4.691 |             3.080 |             1.234 |          4.098 |     5.023 |     2.666 |     1.518 |   0.000 |    0.002 | False    | False    | False    | False    | False    | rejected     |
| B2   | residual LightGBM on FINAL           |         -2.606 |       -2.945 |       -2.300 |               -3.175 |               -2.176 |            -2.805 |            -2.580 |         -1.371 |    -2.483 |    -2.703 |    -3.232 |   0.000 |    0.002 | True     | True     | True     | True     | True     | adopted      |
| B3   | inner-fold blend FINAL + best GBM    |         -2.572 |       -2.916 |       -2.251 |               -3.158 |               -2.128 |            -2.805 |            -2.580 |         -1.092 |    -2.483 |    -2.703 |    -3.232 |   0.000 |    0.002 | True     | True     | True     | True     | True     | adopted      |
| B4a  | L1 base loss (T1)                    |         -0.711 |       -1.131 |       -0.322 |               -1.368 |               -0.113 |            -0.704 |            -0.483 |         -0.752 |    -0.612 |    -0.238 |    -1.260 |   0.001 |    0.007 | True     | True     | True     | True     | True     | adopted      |
| B4b  | Huber base loss (T2)                 |         -0.635 |       -1.002 |       -0.259 |               -1.223 |               -0.065 |            -0.619 |            -0.821 |         -0.729 |    -0.567 |    -0.299 |    -0.989 |   0.001 |    0.007 | True     | True     | True     | True     | True     | adopted      |
| B4c  | quantile base loss, tau inner        |          2.606 |       -4.335 |        7.984 |               -8.081 |               11.123 |             2.709 |           -10.143 |          1.807 |    -0.758 |    10.274 |    -1.260 |   0.430 |    0.735 | False    | False    | False    | True     | True     | rejected     |
| B4d  | GBM with Huber objective             |         -2.482 |       -3.301 |       -1.675 |               -3.840 |               -1.258 |            -2.672 |            -3.603 |         -1.246 |    -2.638 |    -2.179 |    -3.195 |   0.000 |    0.002 | True     | True     | True     | True     | True     | adopted      |
| B5   | empirical-Bayes city/lane            |          4.481 |        3.866 |        5.055 |                3.538 |                5.397 |             5.095 |             3.456 |         -0.075 |     5.609 |     5.470 |     4.201 |   0.000 |    0.002 | False    | False    | False    | True     | True     | rejected     |
| B6   | monotone GBM                         |          3.810 |        2.417 |        4.899 |                1.701 |                5.599 |             3.744 |             1.449 |          4.648 |     3.942 |     4.032 |     3.259 |   0.000 |    0.002 | False    | False    | False    | False    | True     | rejected     |
| C1a  | hinge distance tails                 |          0.071 |       -0.048 |        0.181 |               -0.123 |                0.237 |             0.034 |            -0.039 |          0.326 |     0.033 |     0.072 |    -0.004 |   0.245 |    0.735 | False    | False    | False    | False    | True     | rejected     |
| C1b  | distance x region                    |          1.227 |        0.753 |        1.719 |                0.483 |                1.972 |             1.262 |             0.198 |          0.812 |     1.302 |     1.487 |     1.000 |   0.000 |    0.002 | False    | False    | False    | False    | True     | rejected     |
| C1c  | weight hinge                         |         -0.257 |       -0.414 |       -0.096 |               -0.480 |                0.015 |            -0.257 |            -0.182 |         -0.243 |    -0.224 |    -0.277 |    -0.272 |   0.005 |    0.022 | True     | False    | True     | True     | True     | inconclusive |
| C2a  | recency-weighted city effects        |          0.043 |        0.012 |        0.080 |                0.001 |                0.100 |             0.046 |             0.041 |         -0.017 |     0.137 |     0.000 |     0.000 |   0.002 |    0.012 | False    | False    | False    | True     | True     | rejected     |
| C2b  | city x day-of-week                   |          0.100 |        0.052 |        0.156 |                0.028 |                0.186 |             0.114 |             0.056 |          0.004 |     0.258 |     0.081 |     0.000 |   0.000 |    0.002 | False    | False    | False    | True     | True     | rejected     |
| C3a  | recency sample weights (S2)          |          5.106 |       -4.516 |       12.827 |               -9.226 |               16.930 |             5.223 |            -7.155 |          4.178 |     3.706 |    14.756 |    -2.675 |   0.263 |    0.735 | False    | False    | False    | True     | True     | rejected     |
| C3b  | Huber-style outlier weights          |         -3.331 |       -3.927 |       -2.750 |               -4.286 |               -2.527 |            -3.572 |            -3.727 |         -1.881 |    -2.978 |    -3.164 |    -4.578 |   0.000 |    0.002 | True     | True     | True     | True     | True     | adopted      |
| C5   | quote_signal lagged city aggregate   |         14.901 |        7.324 |       24.202 |                4.407 |               31.049 |            15.997 |            24.193 |          8.473 |    40.631 |     6.828 |     0.058 |   0.000 |    0.002 | False    | False    | False    | False    | False    | rejected     |
| C6a  | level offset: EWMA                   |         22.849 |        6.236 |       38.712 |               -1.244 |               47.214 |            23.139 |            11.469 |         21.847 |    46.141 |    21.085 |     1.814 |   0.004 |    0.022 | False    | False    | False    | False    | False    | rejected     |
| C6b  | level offset: damped trend           |         44.978 |       28.146 |       62.254 |               20.439 |               70.919 |            45.367 |            22.487 |         45.300 |   104.482 |     3.751 |    26.537 |   0.000 |    0.002 | False    | False    | False    | False    | False    | rejected     |
| C6c  | level offset: median of last k weeks |         31.133 |       14.470 |       48.071 |                7.088 |               56.675 |            31.473 |            15.600 |         30.380 |    63.953 |    19.713 |    10.131 |   0.000 |    0.002 | False    | False    | False    | False    | False    | rejected     |
| C6d  | level multiplier by nested CV (UI12) |         49.367 |       28.286 |       65.814 |               17.726 |               74.996 |            49.694 |            13.779 |         45.584 |    43.422 |    75.840 |    30.175 |   0.000 |    0.002 | False    | False    | False    | False    | False    | rejected     |

Rows for C6 also need their own level-error rule (below). Unregistered transparency rows (cannot be adopted):

| name           | desc                                          |   common_MAE |   mix_MAE |   new_MAE |   pooled_MAE |
|:---------------|:----------------------------------------------|-------------:|----------:|----------:|-------------:|
| P3B_T_B1_80_20 | [transparency] 0.8 FINAL + 0.2 B1 (log space) |       100.82 |    101.25 |    102.76 |       139.74 |
| P3B_T_B1_50_50 | [transparency] 0.5/0.5 FINAL/B1               |       100.97 |    101.45 |    103.43 |       139.65 |
| P3B_T_B2_80_20 | [transparency] FINAL + 0.2 B2 correction      |       100.80 |    101.24 |    102.61 |       139.69 |
| P3B_T_B2_50_50 | [transparency] FINAL + 0.5 B2 correction      |        99.75 |    100.26 |    102.08 |       138.80 |

## 2. Part A

### A1 scale sweep and measured scenarios (common scope; mix scope in p3b_a1_*.csv)

| scope   | model     | labels               |   s_opt |   MAE_at_opt |   MAE_at_1 |   gain_vs_1 |
|:--------|:----------|:---------------------|--------:|-------------:|-----------:|------------:|
| common  | FINAL     | all rows             |  1.0045 |     100.9863 |   101.7234 |      0.7371 |
| common  | FINAL     | outlier rows removed |  1.0040 |      58.7564 |    59.4237 |      0.6674 |
| common  | B3        | all rows             |  1.0065 |     116.3890 |   117.5538 |      1.1648 |
| common  | B3        | outlier rows removed |  1.0060 |      74.2249 |    75.2941 |      1.0691 |
| common  | INCUMBENT | all rows             |  1.0045 |     102.9462 |   103.7474 |      0.8012 |
| common  | INCUMBENT | outlier rows removed |  1.0045 |      60.7316 |    61.4623 |      0.7307 |

|   level_error_pct |   FINAL_MAE |   B3_MAE |   edge_over_B3 |   FINAL_MedAPE |   B3_MedAPE |   FINAL_RMSE |   B3_RMSE |
|------------------:|------------:|---------:|---------------:|---------------:|------------:|-------------:|----------:|
|             -5.00 |      183.19 |   186.61 |           3.42 |           5.38 |        5.56 |       649.72 |    653.41 |
|             -4.00 |      160.89 |   166.71 |           5.82 |           4.38 |        4.61 |       642.31 |    646.02 |
|             -3.00 |      139.98 |   149.04 |           9.07 |           3.40 |        3.78 |       635.95 |    639.68 |
|             -2.00 |      121.92 |   134.41 |          12.49 |           2.51 |        3.15 |       630.67 |    634.42 |
|             -1.00 |      108.58 |   123.64 |          15.06 |           1.93 |        2.77 |       626.50 |    630.27 |
|              0.00 |      101.72 |   117.55 |          15.83 |           1.73 |        2.57 |       623.47 |    627.24 |
|              1.00 |      102.06 |   116.74 |          14.68 |           1.84 |        2.52 |       621.59 |    625.35 |
|              2.00 |      109.27 |   121.37 |          12.10 |           2.20 |        2.71 |       620.87 |    624.61 |
|              3.00 |      121.98 |   130.98 |           9.00 |           2.83 |        3.13 |       621.31 |    625.04 |
|              4.00 |      138.59 |   144.85 |           6.26 |           3.71 |        3.75 |       622.92 |    626.62 |
|              5.00 |      157.99 |   161.88 |           3.89 |           4.68 |        4.59 |       625.68 |    629.34 |

**Does the edge over B3 survive a common level error?** Yes. With the same multiplier applied to both models the FINAL-minus-B3 MAE edge is positive at every level error from -5% to +5% (minimum 3.42 at -5%, 15.83 at zero). The model's OWN MAE moves a lot (+38.3 at -3%, +20.3 at +3%), but B3 moves by a similar amount, so the gap persists; the earlier remark that the level-error cost exceeds the edge conflated the absolute cost with the relative edge.

Measured scenario table (replaces the interpolated one): p3b_a1_scenarios_measured.csv. Past-origin level errors, measured:

| model   | origin   |   level_error_pct |   MAE_measured |   MAE_if_level_error_removed |   cost_of_level_error |   edge_over_B3_measured |
|:--------|:---------|------------------:|---------------:|-----------------------------:|----------------------:|------------------------:|
| FINAL   | R1       |             -3.34 |         153.49 |                       101.43 |                 52.06 |                    6.86 |
| FINAL   | R2       |             -5.13 |         200.68 |                       110.19 |                 90.48 |                    3.21 |
| FINAL   | R3       |             -4.10 |         181.17 |                       119.44 |                 61.73 |                    5.76 |
| FINAL   | R4       |              0.05 |         106.60 |                       106.84 |                 -0.24 |                   15.53 |
| FINAL   | R5       |              1.07 |          95.63 |                        97.76 |                 -2.13 |                   15.67 |
| FINAL   | R6       |              0.11 |         102.80 |                       103.66 |                 -0.86 |                   16.30 |
| B3      | R1       |             -3.41 |         160.34 |                       114.28 |                 46.06 |                    0.00 |
| B3      | R2       |             -5.14 |         203.89 |                       124.15 |                 79.74 |                    0.00 |
| B3      | R3       |             -4.10 |         186.93 |                       132.25 |                 54.68 |                    0.00 |
| B3      | R4       |              0.01 |         122.13 |                       122.19 |                 -0.07 |                    0.00 |
| B3      | R5       |              1.10 |         111.31 |                       114.10 |                 -2.80 |                    0.00 |
| B3      | R6       |              0.12 |         119.09 |                       119.84 |                 -0.75 |                    0.00 |

### A2 level-error distribution (D27 multiplier policy, reported not changed)

| distribution                   | model   |   mean_error_pct |   rms_pct |   expected_MAE_at_policy_s1 |   s_opt |   expected_MAE_at_s_opt |   gain_from_s_opt | policy_optimal   |
|:-------------------------------|:--------|-----------------:|----------:|----------------------------:|--------:|------------------------:|------------------:|:-----------------|
| (i) empirical (six origins)    | FINAL   |           -1.890 |     3.039 |                     137.245 |   1.030 |                 120.055 |            17.190 | False            |
| (i) empirical (six origins)    | B3      |           -1.890 |     3.039 |                     147.421 |   1.030 |                 131.217 |            16.205 | False            |
| (ii) normal(0, historical RMS) | FINAL   |           -0.000 |     2.993 |                     128.485 |   1.010 |                 126.871 |             1.614 | False            |
| (ii) normal(0, historical RMS) | B3      |           -0.000 |     2.993 |                     139.299 |   1.010 |                 137.595 |             1.705 | False            |
| (iii-a) empirical +1pp         | FINAL   |           -0.890 |     2.541 |                     127.097 |   1.020 |                 120.078 |             7.019 | False            |
| (iii-a) empirical +1pp         | B3      |           -0.890 |     2.541 |                     138.058 |   1.020 |                 131.233 |             6.825 | False            |
| (iii-b) empirical -1pp         | FINAL   |           -2.890 |     3.744 |                     151.293 |   1.040 |                 120.028 |            31.265 | False            |
| (iii-b) empirical -1pp         | B3      |           -2.890 |     3.744 |                     160.141 |   1.040 |                 131.198 |            28.942 | False            |

### A3 unthresholded nearest-city fallback

| comparison                                    | scope   |       A |       B |   diff |     lo |     hi |
|:----------------------------------------------|:--------|--------:|--------:|-------:|-------:|-------:|
| Phase 2A cached: unthresholded N vs incumbent | common  | 103.747 | 103.747 |  0.000 |  0.000 |  0.000 |
| Phase 2A cached: unthresholded N vs incumbent | mix     | 104.031 | 104.184 | -0.153 | -0.204 | -0.108 |
| Phase 2A cached: unthresholded N vs incumbent | new     | 104.408 | 105.675 | -1.267 | -1.691 | -0.894 |
| Phase 2A cached: N (150 km) vs incumbent      | common  | 103.747 | 103.747 |  0.000 |  0.000 |  0.000 |
| Phase 2A cached: N (150 km) vs incumbent      | mix     | 104.168 | 104.184 | -0.015 | -0.043 |  0.020 |
| Phase 2A cached: N (150 km) vs incumbent      | new     | 105.547 | 105.675 | -0.128 | -0.353 |  0.169 |
| FINAL stack: unthresholded N vs FINAL         | common  | 101.723 | 101.723 |  0.000 |  0.000 |  0.000 |
| FINAL stack: unthresholded N vs FINAL         | mix     | 101.976 | 102.100 | -0.123 | -0.185 | -0.060 |
| FINAL stack: unthresholded N vs FINAL         | new     | 102.064 | 103.086 | -1.022 | -1.537 | -0.494 |

### A4 leave-one-origin-out ablation (MAE contribution = without - FINAL; positive = component helps)

| component_removed                    |   R1 |    R2 |   R3 |    R4 |    R5 |    R6 |   common |   pooled |
|:-------------------------------------|-----:|------:|-----:|------:|------:|------:|---------:|---------:|
| E4b distance terms                   | 0.63 |  0.69 | 0.99 |  2.08 |  1.92 |  1.94 |     1.98 |     1.37 |
| F2a bag (vs legacy single partition) | 0.01 | -0.02 | 0.08 |  0.30 |  0.20 |  0.01 |     0.17 |     0.10 |
| city+lane effects                    | 3.21 |  0.28 | 2.06 | 11.22 | 12.93 | 13.06 |    12.39 |     7.08 |
| day-of-week                          | 0.97 | -0.31 | 0.41 |  2.92 |  2.38 |  2.09 |     2.47 |     1.40 |
| lane effect                          | 0.03 |  0.02 | 0.06 |  0.13 |  0.14 |  0.30 |     0.19 |     0.11 |

| component_removed                    | view            |   contribution |    lo |    hi |
|:-------------------------------------|:----------------|---------------:|------:|------:|
| city+lane effects                    | R5+R6 (drop R4) |          12.99 | 11.38 | 14.62 |
| city+lane effects                    | R4+R6 (drop R5) |          12.13 | 10.50 | 13.55 |
| city+lane effects                    | R4+R5 (drop R6) |          12.06 | 10.12 | 13.77 |
| lane effect                          | R5+R6 (drop R4) |           0.22 |  0.04 |  0.36 |
| lane effect                          | R4+R6 (drop R5) |           0.21 |  0.12 |  0.29 |
| lane effect                          | R4+R5 (drop R6) |           0.14 | -0.05 |  0.31 |
| F2a bag (vs legacy single partition) | R5+R6 (drop R4) |           0.10 |  0.04 |  0.17 |
| F2a bag (vs legacy single partition) | R4+R6 (drop R5) |           0.16 |  0.07 |  0.26 |
| F2a bag (vs legacy single partition) | R4+R5 (drop R6) |           0.25 |  0.17 |  0.32 |
| E4b distance terms                   | R5+R6 (drop R4) |           1.93 |  1.74 |  2.13 |
| E4b distance terms                   | R4+R6 (drop R5) |           2.01 |  1.79 |  2.24 |
| E4b distance terms                   | R4+R5 (drop R6) |           2.00 |  1.74 |  2.22 |
| day-of-week                          | R5+R6 (drop R4) |           2.24 |  0.64 |  3.47 |
| day-of-week                          | R4+R6 (drop R5) |           2.51 |  0.97 |  3.60 |
| day-of-week                          | R4+R5 (drop R6) |           2.65 |  1.99 |  3.32 |

### A5 independent reproduction (E1a, E1b, E2c, E3, E7)

| table                                |   cells |   exact_within_tol |   max_abs_diff |     max_rel_diff |   discrepant_cells |
|:-------------------------------------|--------:|-------------------:|---------------:|-----------------:|-------------------:|
| E1a paired vs T0 (95% CI)            |     144 |                137 |       0.139707 |         0.833707 |                  7 |
| E1a scores                           |     130 |                 98 |       0.772839 |         0.003869 |                 32 |
| E1b level bias (pct, 2 dp)           |      72 |                 72 |       0.000000 |         0.000000 |                  0 |
| E1b scores                           |     312 |                312 |       0.000499 |         0.000248 |                  0 |
| E2c LOO pooled MAE by lambda         |      20 |                 20 |       0.000869 |         0.000085 |                  0 |
| E3 paired vs incumbent (95% CI)      |      72 |                 72 |       0.000499 | 496023909.060561 |                  0 |
| E3 scores                            |      78 |                 78 |       0.000498 |         0.000248 |                  0 |
| E7 decision (98.75% CI vs candidate) |      60 |                 60 |       0.000050 |         0.012288 |                  0 |

39 discrepant cells (tolerance: <= 0.0005 absolute or 1e-6 relative; CI endpoints 0.0051). Largest per table/model:

| table                     | model   |   cells |   max_abs_diff |
|:--------------------------|:--------|--------:|---------------:|
| E1a paired vs T0 (95% CI) | T2      |       7 |         0.1397 |
| E1a scores                | T1      |       5 |         0.0043 |
| E1a scores                | T2      |      21 |         0.7728 |
| E1a scores                | T4      |       6 |         0.0008 |

### A6 quarter-end sensitivity (no candidate change)

|   lam |   rows_affected |   share_of_all_validation_rows_pct |   mean_change_pct |   total_change_usd |
|------:|----------------:|-----------------------------------:|------------------:|-------------------:|
| 0.000 |           0.000 |                              0.000 |             0.000 |              0.000 |
| 0.250 |        2664.000 |                             22.200 |             0.535 |          34925.117 |
| 0.500 |        2664.000 |                             22.200 |             1.074 |          70068.311 |
| 0.750 |        2664.000 |                             22.200 |             1.616 |         105431.118 |
| 1.000 |        2664.000 |                             22.200 |             2.161 |         141015.084 |

|   lam |    MAE |   MAE_diff_vs_lam0 |     lo |    hi |
|------:|-------:|-------------------:|-------:|------:|
|  0.00 | 158.81 |               0.00 |   0.00 |  0.00 |
|  0.25 | 154.55 |              -4.26 |  -5.20 | -3.11 |
|  0.50 | 150.63 |              -8.19 | -10.28 | -5.64 |
|  0.75 | 147.17 |             -11.64 | -15.23 | -7.46 |
|  1.00 | 144.22 |             -14.59 | -19.86 | -8.58 |

| reading                                                   |     p |
|:----------------------------------------------------------|------:|
| observed (triple fixed in advance): rank 1 of 120         | 0.008 |
| selected among the 4 equal-3-month-spacing triples: 4/120 | 0.033 |
| selected among the 20 equally spaced triples: 20/120      | 0.166 |

Plain-language reading: among the 120 ways of choosing three of the ten labelled months, March/June/September has the largest December-style premium (p = 1/120). If the quarter-end triple had been picked after looking, from the four equally spaced (3-month) triples, the p-value is 4/120 (about 0.03); if from all twenty equally spaced triples, 20/120 (about 0.17), which no longer clears 0.05. The premium is therefore suggestive, not established; applying lambda = 0.5 to December Flatbed/Reefer rows is an extrapolation whose size is shown above (rows affected, dollars). December has no labels, so no December MAE exists.

## 3. Part C extras
### C4 downstream decisions under T1/T2

| decision                                       | treatment   |   mix_MAE_diff |   mix_MAE_lo |   mix_MAE_hi | mix_rule_ok   |   common_MAE_diff | common_rule_ok   |
|:-----------------------------------------------|:------------|---------------:|-------------:|-------------:|:--------------|------------------:|:-----------------|
| E4b distance terms (with vs without)           | T0          |         -2.031 |       -2.216 |       -1.834 | True          |            -1.981 | True             |
| E4b distance terms (with vs without)           | T1          |         -2.083 |       -2.268 |       -1.866 | True          |            -2.017 | True             |
| E4b distance terms (with vs without)           | T2          |         -2.030 |       -2.227 |       -1.806 | True          |            -1.963 | True             |
| E6 bagged partition vs legacy single partition | T0          |         -0.172 |       -0.248 |       -0.108 | True          |            -0.170 | True             |
| E6 bagged partition vs legacy single partition | T1          |         -0.208 |       -0.288 |       -0.134 | True          |            -0.217 | True             |
| E6 bagged partition vs legacy single partition | T2          |         -0.202 |       -0.277 |       -0.133 | True          |            -0.211 | True             |

Lambda = 0.5 quarter-end gain on Mar/Jun/Sep (leave-one-quarter-end-out) by base treatment:

| base       |   lam |    MAE |   MAE_diff_vs_lam0 |     lo |    hi |
|:-----------|------:|-------:|-------------------:|-------:|------:|
| T0 (FINAL) |  0.50 | 150.63 |              -8.19 | -10.28 | -5.64 |
| T1 (L1)    |  0.50 | 148.65 |              -8.10 | -10.26 | -5.52 |
| T2 (Huber) |  0.50 | 148.82 |              -8.08 | -10.26 | -5.47 |

### C6 level models (6-origin level-error RMS; persistence = candidate-final)

| model       |   mean_error_pct |   rms_pct |   rms_lo |   rms_hi | own_rule_pass   |
|:------------|-----------------:|----------:|---------:|---------:|:----------------|
| persistence |            -1.89 |      3.04 |     1.43 |     4.18 | False           |
| C6a         |            -0.73 |      3.88 |     2.80 |     4.69 | False           |
| C6b         |            -0.83 |      4.46 |     2.68 |     6.08 | False           |
| C6c         |            -0.73 |      4.08 |     2.86 |     5.11 | False           |
| C6d         |             1.20 |      4.36 |     3.14 |     5.29 | False           |

Shift at the 2025-11-01 origin (December chart and validation level):

| family   |   offset_pct |
|:---------|-------------:|
| C6a      |        0.583 |
| C6b      |        0.612 |
| C6c      |        0.451 |
| C6d      |        3.000 |

## 4. December sanity of every challenger (full fit on all training rows)

| id    |   dec_chart_mean |   dec_level_ratio_pct |   weekdays_checked |   weekday_sign_flips |   val_mean |   val_level_ratio_pct |   dec_min |   dec_max |
|:------|-----------------:|----------------------:|-------------------:|---------------------:|-----------:|----------------------:|----------:|----------:|
| FINAL |          825.345 |                 0.000 |                  6 |                    0 |   2350.442 |                 0.000 |   816.558 |   834.962 |
| B4a   |          825.631 |                 0.035 |                  6 |                    0 |   2353.687 |                 0.138 |   816.155 |   834.370 |
| B4b   |          825.530 |                 0.022 |                  6 |                    0 |   2353.535 |                 0.132 |   816.226 |   834.252 |
| B4c   |          830.681 |                 0.646 |                  6 |                    0 |   2366.361 |                 0.677 |   821.331 |   839.365 |
| B5    |          824.195 |                -0.139 |                  6 |                    0 |   2350.936 |                 0.021 |   815.420 |   833.798 |
| C1a   |          827.809 |                 0.298 |                  6 |                    0 |   2350.234 |                -0.009 |   818.973 |   837.490 |
| C1b   |          830.274 |                 0.597 |                  6 |                    0 |   2351.354 |                 0.039 |   821.443 |   839.976 |
| C1c   |          826.732 |                 0.168 |                  6 |                    0 |   2350.262 |                -0.008 |   817.917 |   836.374 |
| C2a   |          826.244 |                 0.109 |                  6 |                    0 |   2350.478 |                 0.002 |   817.448 |   835.871 |
| C2b   |          825.345 |                -0.000 |                  6 |                    0 |   2350.442 |                -0.000 |   816.558 |   834.962 |
| C3a   |          831.185 |                 0.708 |                  6 |                    0 |   2366.275 |                 0.674 |   822.276 |   841.930 |
| C3b   |          823.754 |                -0.193 |                  6 |                    0 |   2353.257 |                 0.120 |   814.862 |   832.495 |
| C5    |          832.844 |                 0.909 |                  6 |                    0 |   2361.479 |                 0.470 |   823.935 |   842.536 |
| B1    |          823.671 |                -0.203 |                  6 |                    0 |   2351.357 |                 0.039 |   816.063 |   829.167 |
| B1c   |          824.064 |                -0.155 |                  6 |                    1 |   2352.487 |                 0.087 |   808.861 |   831.268 |
| B4d   |          819.009 |                -0.768 |                  6 |                    0 |   2353.827 |                 0.144 |   809.689 |   827.344 |
| B6    |          819.114 |                -0.755 |                  6 |                    0 |   2352.108 |                 0.071 |   808.182 |   826.863 |
| B2    |          825.277 |                -0.008 |                  6 |                    0 |   2352.769 |                 0.099 |   815.715 |   835.087 |
| B3    |          825.277 |                -0.008 |                  6 |                    0 |   2352.769 |                 0.099 |   815.715 |   835.087 |
| C6a   |          830.159 |                 0.583 |                  6 |                    0 |   2364.151 |                 0.583 |   821.321 |   839.832 |
| C6b   |          830.397 |                 0.612 |                  6 |                    0 |   2364.829 |                 0.612 |   821.557 |   840.072 |
| C6c   |          829.066 |                 0.451 |                  6 |                    0 |   2361.038 |                 0.451 |   820.240 |   838.726 |
| C6d   |          850.105 |                 3.000 |                  6 |                    0 |   2420.955 |                 3.000 |   841.055 |   860.010 |

## 5. candidate-v2 (C3b stack) row-level changes vs candidate-final

| group                                | value        |      rows |   rows_changed |   mean_chg_pct |   mean_abs_chg_pct |   max_abs_chg_pct |   mean_chg_usd |   max_abs_chg_usd |
|:-------------------------------------|:-------------|----------:|---------------:|---------------:|-------------------:|------------------:|---------------:|------------------:|
| all                                  | all          | 12000.000 |      11997.000 |          0.056 |              0.700 |             3.726 |          2.825 |           158.850 |
| equipment                            | Dry Van      |  6780.000 |       6779.000 |         -0.010 |              0.694 |             3.726 |          0.663 |           147.720 |
| equipment                            | Flatbed      |  2169.000 |       2168.000 |          0.015 |              0.703 |             3.684 |          3.821 |           148.890 |
| equipment                            | Reefer       |  3051.000 |       3050.000 |          0.233 |              0.712 |             3.583 |          6.919 |           158.850 |
| new_city                             | False        | 10553.000 |      10550.000 |          0.063 |              0.734 |             3.726 |          3.138 |           158.850 |
| new_city                             | True         |  1447.000 |       1447.000 |          0.004 |              0.454 |             1.948 |          0.541 |            97.110 |
| month                                | 11           |  5836.000 |       5834.000 |          0.086 |              0.709 |             3.726 |          3.372 |           158.850 |
| month                                | 12           |  6164.000 |       6163.000 |          0.028 |              0.691 |             3.445 |          2.307 |           153.820 |
| pickup city (top 5 by mean |change|) | Providence   |   107.000 |        107.000 |          0.964 |              1.109 |             2.606 |         31.112 |           138.880 |
| pickup city (top 5 by mean |change|) | Dallas       |    70.000 |         70.000 |         -1.065 |              1.106 |             2.414 |        -20.358 |            64.340 |
| pickup city (top 5 by mean |change|) | St. Louis    |    72.000 |         72.000 |          0.952 |              1.043 |             2.810 |         15.930 |            81.490 |
| pickup city (top 5 by mean |change|) | Grand Rapids |   197.000 |        197.000 |          0.759 |              0.977 |             3.443 |         13.712 |           103.990 |
| pickup city (top 5 by mean |change|) | Kansas City  |   245.000 |        245.000 |          0.785 |              0.963 |             3.726 |         15.622 |           136.090 |

| file                                            | sha256                                                           |
|:------------------------------------------------|:-----------------------------------------------------------------|
| outputs/candidate/validation_predictions.csv    | b4ff89b03b70cfb38984af0c723733b0c749c77f3e727056974320121bac1458 |
| outputs/candidate/december_chart_inputs.csv     | d04ce1d985ebbd28669448c0385c39e673064aca162e23b27f05ec99a2af6be4 |
| outputs/candidate_v2/validation_predictions.csv | 0de0e56ecd5e8c8c76a4cfbb5f8b7a3f85f9a57edbb08df97b67677e389255dd |
| outputs/candidate_v2/december_chart_inputs.csv  | 7cf850203f61313cf476c20b64288ba50813a08c259b463e70fee7f078f7db35 |

## 6. Where Phase 3B contradicts or qualifies existing documents

1. **D27 / UI12 (scale asymmetry).** The decision register read the MAE curve as steeper on the + side (115.13 at -1%, 121.64 at +1% for an earlier model) and suggested a deliberate downward bias could be rational. Measured on FINAL: MAE 108.58 at -1%, 102.06 at +1%; the MAE-optimal multiplier is 1.0045 (ABOVE 1, gain 0.74). The sign of the asymmetry is reversed; no downward-bias argument holds for the final model. Under the empirical level-error distribution (mean -1.89%) the optimal multiplier is 1.030; that reflects the past under-prediction and is hindsight, not a policy change (open question Q2).
2. **Scenario table.** The interpolated table is replaced by measured values (p3b_a1_scenarios_measured.csv): the level-error cost of FINAL is larger than interpolated (+38.3 at -3% vs +15.3 before) and, contrary to the earlier text, the edge over B3 does not vanish at +-2/+-3%.
3. **E33 (no residual structure for a GBM).** Phase 2A found a residual GBM worse (+3.50 common). With out-of-fold effects and nested early stopping (B2) it is better: validation-mix MAE -2.61, common -2.80; a Huber-objective GBM (B4d) -2.48, while L2 GBMs (B1 +3.38, B1c +3.20, B6 +3.81) are worse. The 'log-linear beats GBM' conclusion holds only for L2 GBMs.
4. **D14 (T1/T2 rejected).** Inside the final stack L1 (B4a -0.71) and Huber (B4b -0.63) clear all registered conditions, including MedAPE. The Phase 2A rejection rested on the pooled MedAPE clause on the Phase 2A model; downstream decisions (E4b, bagging, quarter-end lambda) do not flip under T1/T2 (section 3).
5. **'Day-of-week helps at every rolling origin'.** Removing day-of-week changes R2 MAE by -0.31 [-1.13, +0.32] (component slightly hurts at R2, not significantly); it helps at 5 of 6 origins and clearly on R4-R6.
6. **A3 / D17.** The unthresholded nearest-city fallback inside FINAL gives mix MAE -0.12 [-0.18, -0.06] and new-city -1.02 [-1.54, -0.49]: the 'about 0.15 MAE' gain is real in the sense that the CI excludes zero, but it is below the 0.5 point-gain bar and outside the m = 22 family, so it is not adopted.
7. **A5.** The independent implementation reproduces E1b, E2c, E3 and E7 to rounding, and E1a for T0/T3 to rounding; discrepancies are the L1 treatments T1/T4 (at most 0.004, IRLS convergence) and the Huber treatment T2 (up to 0.77 MAE at one origin), most likely the nested-CV choice of the Huber delta under a different optimiser tolerance (original: scikit-learn HuberRegressor; independent: own L-BFGS-B on the same objective). Qualitative conclusions (sign, CI excludes zero) are unchanged.

## 7. What changed, and what still cannot be known

* **Changed:** a candidate-v2 branch candidate (C3b) exists; candidate-final, main and all tags are untouched. Nothing was merged or pushed.
* **Cannot be known:** the true Nov-Dec level (the band is the historical 2-month persistence error, RMS about 3%); December holiday effects (no data); the real behaviour on the 12% new-city validation rows (proxy holdout only); combinations of the cleared challengers (C3b+B2 etc.) were not registered and not tested; every number is a past-data estimate with selection among 22 registered candidates (Holm-adjusted, but the registration itself was designed after seeing Phase 2 results).
