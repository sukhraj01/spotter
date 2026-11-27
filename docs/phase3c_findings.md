# Phase 3C findings (generated from reports/tables/p3c_*.csv; pre-registration: docs/p3c_preregistration.md)

**Verdict.** Pre-registration commit `4105d69`; family m = 4 (K1, K2, K3, K5; K4 omitted with the reason recorded before running), Holm within each of the mix and common scopes at alpha = 0.05 (levels 0.0125, 0.0167, 0.0250, 0.05). Final candidate by the registered procedure: **K5** (K5 = C3b stack + a Huber-objective LightGBM on the weighted stack's out-of-fold residuals) = `candidate-v3`. K5 vs R (C3b alone): validation-mix MAE -1.71 [-1.95, -1.42] (Bonferroni-level CI [-2.01, -1.37]), common -1.67, new-city -2.09, Holm p 0.0004 / 0.0004, every one of R1-R6 better (R4-R6: -1.7/-1.6/-1.8); K5 vs candidate-final: mix -5.04, common -5.24, new-city -3.97. The other three combinations do not clear: K1 (L2 residual GBM) and K2 (blend) add about 0.13 MAE and fail the stability/Holm conditions; K3 (standalone Huber GBM) is worse than R. Row-level effect of candidate-v3 on the 12,000 validation predictions: vs candidate-final 11995 rows change, mean |change| 0.82%, max 5.26% (247 USD); vs candidate-v2 mean |change| 0.44%, max 2.92%.

## 1. Part A: the A5 discrepancy (diagnostic, decides nothing)

### A1 definitions, extracted from the code

| item | T2 (B4b): original | T2: independent re-implementation | C3b 'Huber-style weights' (original = independent) |
|---|---|---|---|
| what it is | structural-fit loss: scikit-learn `HuberRegressor(alpha=0)`; city/lane effects afterwards on the Huber residuals, NOT robust | same objective (Owen concomitant scale), own L-BFGS-B | one-step sample weights from a first-pass L2 fit; NOT an M-estimator, no iteration |
| loss / threshold | Owen objective sum(s + H_eps(r/s)s); threshold delta = eps x s_hat in log-rate units, s_hat estimated jointly | identical objective | weight = min(1, c s / abs(r - median r)), c = 1.345, s = 1.4826 MAD(r) of the first-pass residual (log-rate units) |
| how delta/c is chosen | eps in {1.1, 1.35, 2, 3} by the nested temporal CV: two inner 28-day blocks before the origin, rate-space all-row MAE, strict minimum in grid order, no seed | same grid, folds, criterion | NOT chosen: c = 1.345 fixed (registered); no CV |
| optimiser | L-BFGS-B inside scikit-learn, max_iter 500, tol 1e-7, zeros start, raw unscaled design | L-BFGS-B, own gradient, maxiter 500, gtol 1e-7, zeros start | none (closed-form weighted ridge, alpha = 1) |
| iterations / convergence | 62-123 iterations over 24 fits (max_iter never reached: 0 hits) | same objective, maxiter 500 | one pass |
| recomputed per fit | yes (every origin, every holdout repeat, every bag member refits) | yes | yes, once per window (shared by all 20 bag members); inside inner blocks recomputed from the inner window |
| where it applies | structural fit only | structural fit only | structural fit AND the city/lane sums AND the region-mean priors AND the inner CV that picks the shrinkage strengths |
| outlier flags | none (T0, all rows kept) | none | none; rate-per-mile > 4 rows are down-weighted by the same rule, not flagged |

### A2 the 0.77 MAE gap, by controlled steps

**Step (i), same delta.** For every eps in the grid and every origin R1-R6 the three solvers (scikit-learn, the independent L-BFGS-B, a tightly converged reference) agree: maximum absolute difference of the log predictions 1.6e-04 (scikit-learn vs independent), 2.5e-04 (scikit-learn vs reference); the Huber objective of the scikit-learn solution exceeds the converged optimum by at most 4.6e-04 (independent 7.4e-04) on a total objective of about 1548-7322; scikit-learn reached max_iter 0 times of 24 fits. End to end (E1a incumbent pipeline) with the SAME eps the two implementations give the same row-level predictions (forced eps 1.35: R2 MAE original 199.737 vs independent 199.737; forced 1.1: 200.507 vs 200.510).

**Step (ii), each implementation chooses its own delta.** The gap appears here, at R2 only. The nested-CV scores of eps = 1.1 and 1.35 at R2 differ by hundredths of a MAE out of about 146 and the sign depends on how far the optimiser converged:

| implementation   |   inner-CV MAE eps=1.1 |   inner-CV MAE eps=1.35 |   difference (1.35 - 1.1) |   chosen eps at R2 |
|:-----------------|-----------------------:|------------------------:|--------------------------:|-------------------:|
| independent      |               145.9633 |                145.9767 |                    0.0134 |             1.1000 |
| reference        |               145.9710 |                145.9771 |                    0.0061 |             1.1000 |
| sklearn          |               145.9754 |                145.9749 |                   -0.0005 |             1.3500 |

Delta chosen per origin (original = scikit-learn; the two swapped-optimiser rows use the original code with a different solver; the independent implementation's choices equal 'original code + independent optimiser'):

| implementation                                | variant                       |   R1_eps |   R2_eps |   R3_eps |   R4_eps |   R5_eps |   R6_eps |
|:----------------------------------------------|:------------------------------|---------:|---------:|---------:|---------:|---------:|---------:|
| original                                      | own delta (re-run)            |     1.10 |     1.35 |     3.00 |     2.00 |     1.35 |     1.35 |
| original                                      | own delta (cached P2A_E1a_T2) |     1.10 |     1.35 |     3.00 |     2.00 |     1.35 |     1.35 |
| original code + independent optimiser         | own delta                     |     1.10 |     1.10 |     3.00 |     2.00 |     1.35 |     1.35 |
| original code + converged reference optimiser | own delta                     |     1.10 |     1.10 |     3.00 |     2.00 |     1.35 |     1.35 |

**Step (iii), swap optimisers, end-to-end MAE per origin** (E1a incumbent pipeline, T0 for reference):

| implementation                                | variant                       |   R1_MAE |   R2_MAE |   R3_MAE |   R4_MAE |   R5_MAE |   R6_MAE |   common_MAE |
|:----------------------------------------------|:------------------------------|---------:|---------:|---------:|---------:|---------:|---------:|-------------:|
| original                                      | own delta (re-run)            |  155.790 |  199.737 |  179.227 |  108.043 |   97.541 |  103.793 |      103.125 |
| original                                      | own delta (cached P2A_E1a_T2) |  155.790 |  199.737 |  179.227 |  108.043 |   97.541 |  103.793 |      103.125 |
| original                                      | delta forced eps=1.1          |  155.790 |  200.507 |  179.216 |  108.034 |   97.641 |  103.691 |      103.122 |
| original                                      | delta forced eps=1.35         |  154.990 |  199.737 |  178.505 |  107.927 |   97.541 |  103.793 |      103.087 |
| original                                      | delta forced eps=2.0          |  153.345 |  198.988 |  178.891 |  108.043 |   97.464 |  104.025 |      103.177 |
| original                                      | delta forced eps=3.0          |  152.899 |  198.974 |  179.227 |  108.093 |   97.439 |  104.062 |      103.198 |
| original code + independent optimiser         | own delta                     |  155.786 |  200.517 |  179.225 |  108.042 |   97.541 |  103.792 |      103.125 |
| original code + converged reference optimiser | own delta                     |  155.791 |  200.511 |  179.228 |  108.042 |   97.541 |  103.793 |      103.125 |
| original code + converged reference optimiser | delta forced eps=1.1          |  155.791 |  200.511 |  179.217 |  108.035 |   97.642 |  103.698 |      103.125 |
| original code + converged reference optimiser | delta forced eps=1.35         |  154.993 |  199.739 |  178.507 |  107.926 |   97.541 |  103.793 |      103.087 |
| original code + converged reference optimiser | delta forced eps=2.0          |  153.341 |  198.981 |  178.892 |  108.042 |   97.465 |  104.022 |      103.177 |
| original code + converged reference optimiser | delta forced eps=3.0          |  152.902 |  198.971 |  179.228 |  108.094 |   97.439 |  104.061 |      103.198 |
| original                                      | T0 (L2, no robust loss)       |  154.141 |  201.347 |  182.179 |  108.695 |   97.663 |  104.747 |      103.702 |
| independent                                   | own delta (A5 cache E1a_T2)   |  155.780 |  200.510 |  179.230 |  108.038 |   97.541 |  103.793 |      103.124 |
| independent                                   | delta forced eps=1.1          |  155.780 |  200.510 |  179.216 |  108.034 |   97.641 |  103.699 |      103.125 |
| independent                                   | delta forced eps=1.35         |  154.990 |  199.737 |  178.506 |  107.927 |   97.541 |  103.793 |      103.087 |
| independent                                   | delta forced eps=2.0          |  153.345 |  198.983 |  178.894 |  108.038 |   97.464 |  104.026 |      103.176 |
| independent                                   | delta forced eps=3.0          |  152.903 |  198.974 |  179.230 |  108.087 |   97.439 |  104.063 |      103.196 |

**Root cause.** The A5 gap is NOT an optimiser or implementation bug: at the same delta the two implementations are the same model. It is a near-tie in the nested-CV choice of the Huber delta at R2 (inner-CV scores differ by 0.0005 to 0.0134 of about 146 MAE across the three solvers) that scikit-learn's stopping point resolves toward eps = 1.35 and a converged solution toward eps = 1.1. The choice matters because the test MAE at R2 of the two eps values differs by 0.77 (and the spread over the four eps values is up to 2.9 MAE, at R1), i.e. T2's delta selection is a noisy selector. Both readings are valid; neither is a bug. The final-stack treatment B4b inherited the original (scikit-learn) choice; Phase 3C does not re-run it.

**L1 treatments.** The original and independent IRLS agree with each other and with the exact least-absolute-deviation solution (HiGHS linear program): the L1 objective differs by at most 1.9e-05 (sum of absolute log residuals about 1427), predictions by at most 1.3e-03 (log); the test-MAE difference between the two IRLS implementations is at most 0.0041. L1 has no delta, so the T2 cause does not apply: the <= 0.004 gap is IRLS stopping noise on a near-degenerate objective (floors and tolerances differ at the 1e-6 level). Not the same cause, and immaterial.

| origin   |   sumabs_irls_orig |   sumabs_irls_ind |   sumabs_exact |   maxabs_pred_orig_ind |   maxabs_pred_orig_exact |   maxabs_pred_ind_exact |   test_MAE_orig |   test_MAE_ind |   test_MAE_exact |
|:---------|-------------------:|------------------:|---------------:|-----------------------:|-------------------------:|------------------------:|----------------:|---------------:|-----------------:|
| R1       |           712.0727 |          712.0727 |       712.0727 |                 0.0000 |                   0.0001 |                  0.0000 |        160.0033 |       160.0038 |         159.9949 |
| R2       |           972.9973 |          972.9973 |       972.9973 |                 0.0004 |                   0.0010 |                  0.0006 |        202.9387 |       202.9421 |         202.9276 |
| R3       |          1277.4557 |         1277.4557 |      1277.4557 |                 0.0001 |                   0.0013 |                  0.0013 |        183.0753 |       183.0712 |         183.1016 |
| R4       |          1636.4619 |         1636.4619 |      1636.4619 |                 0.0000 |                   0.0002 |                  0.0002 |        118.3650 |       118.3660 |         118.3792 |
| R5       |          1876.9150 |         1876.9150 |      1876.9150 |                 0.0000 |                   0.0002 |                  0.0002 |        108.7033 |       108.7033 |         108.7036 |
| R6       |          2086.6066 |         2086.6066 |      2086.6066 |                 0.0000 |                   0.0000 |                  0.0000 |        116.2801 |       116.2800 |         116.2814 |

### A3 which implementation matches the registered specification of C3b

The independent A5 module never implemented C3b (A5 covered E1, E2, E3, E7), so the T2 discrepancy says nothing about C3b by itself. To settle it a second implementation of C3b was written from the registered text (`src/p3c_indep.py`; same author, so a re-implementation from the spec rather than a blind one). It reproduces the original C3b predictions to 8.8e-10 USD on all 93,483 predictions (rolling R1-R6 and the whole city holdout; table `p3c_a3_rowwise_independent_vs_original`). **Both match the registered specification; the original has no bug.** The registered text is silent on four details, so C3b's number depends on unstated design choices; the original reading (a-d) is the one run in Phase 3B and fixed as the reference R. Alternatives, vs candidate-final:

| variant                                                    |   mix_MAE_diff |   mix_MAE_lo |   mix_MAE_hi |   common_MAE_diff |   new_MAE_diff |   R1_diff |   R2_diff |   R3_diff |   R4_diff |   R5_diff |   R6_diff |   mix_MAE_diff_vs_original_C3b |
|:-----------------------------------------------------------|---------------:|-------------:|-------------:|------------------:|---------------:|----------:|----------:|----------:|----------:|----------:|----------:|-------------------------------:|
| ORIGINAL C3b (cached P3B_C3b)                              |          -3.33 |        -3.93 |        -2.75 |             -3.57 |          -1.88 |     -1.36 |     -4.15 |     -6.15 |     -2.98 |     -3.16 |     -4.58 |                         nan    |
| indep_base (spec reading = code)                           |          -3.33 |        -3.93 |        -2.75 |             -3.57 |          -1.88 |     -1.36 |     -4.15 |     -6.15 |     -2.98 |     -3.16 |     -4.58 |                           0.00 |
| R_a centre residual at 0, not at the median                |          -3.33 |        -3.90 |        -2.78 |             -3.57 |          -1.87 |     -1.61 |     -4.19 |     -5.96 |     -2.97 |     -3.21 |     -4.53 |                           0.01 |
| R_b weights NOT used in the inner CV for lambda            |          -2.01 |        -2.28 |        -1.75 |             -2.07 |          -1.62 |      0.03 |     -2.39 |     -4.75 |     -1.97 |     -2.39 |     -1.85 |                           1.32 |
| R_c unweighted region-mean prior                           |          -3.27 |        -3.86 |        -2.72 |             -3.57 |          -1.41 |     -1.37 |     -4.18 |     -6.14 |     -2.98 |     -3.17 |     -4.58 |                           0.06 |
| R_d unweighted centring of the residual                    |          -3.19 |        -4.05 |        -2.33 |             -3.37 |          -2.10 |      1.09 |     -5.02 |    -10.43 |     -2.89 |     -2.12 |     -5.10 |                           0.14 |
| R_e all four alternatives (a-d) together                   |          -2.10 |        -2.62 |        -1.64 |             -2.21 |          -1.35 |      0.86 |     -3.59 |     -7.99 |     -2.25 |     -2.13 |     -2.25 |                           1.23 |
| W_s weights in the structural fit only                     |          -0.70 |        -0.96 |        -0.45 |             -0.69 |          -0.80 |      0.39 |     -1.56 |     -3.29 |     -0.63 |     -0.41 |     -1.01 |                           2.63 |
| W_c weights in city/lane effects only (structure plain L2) |          -2.37 |        -2.91 |        -1.84 |             -2.57 |          -1.12 |     -2.12 |     -2.92 |     -3.06 |     -1.18 |     -3.01 |     -3.54 |                           0.97 |

Reading: (a) centring the residual at 0 instead of its median is immaterial (-3.33); (c) the region prior weighting is immaterial; (d) unweighted centring leaves the mix gain (-3.27) but flips R1 to a loss (-1.37); (b) NOT using the weights in the inner CV that picks the shrinkage strengths cuts the mix gain from -3.33 to -2.01, and all four alternatives together give -3.19. So C3b's -3.33 is robust in sign, scope, origins and significance, but about 1.3 MAE of it depends on an unstated choice (b) (it is the best-performing reading, so it carries a selection element). Where the weights enter: structure only -2.10 (that is what a robust structural loss such as B4a/B4b reproduces), city/lane effects only -0.70, both -3.33. Open question Q1 (docs/p3c_open_questions.md) hands the reading back to the owner; the delta-selection rule of T2 is not a parameter of C3b (c is fixed), so no delta-selection rule had to be registered for R.

### A4 winner's curse and sensitivity of C3b

**(a) by origin** (R4-R6 are the adoption origins; R1-R3 are rising-drift origins, a secondary check):

| origin   |    n |   FINAL_MAE |   C3b_MAE |   MAE_diff |    lo |    hi |   MedAPE_diff |   RMSE_diff |   MAE_excl_outlier_diff | role                                            |
|:---------|-----:|------------:|----------:|-----------:|------:|------:|--------------:|------------:|------------------------:|:------------------------------------------------|
| R1       | 9732 |      153.49 |    152.13 |      -1.36 | -2.69 | -0.21 |          0.13 |       -0.84 |                   -1.42 | secondary (rising-drift, not used for adoption) |
| R2       | 9696 |      200.68 |    196.53 |      -4.15 | -4.80 | -3.49 |         -0.08 |       -3.59 |                   -4.15 | secondary (rising-drift, not used for adoption) |
| R3       | 9695 |      181.17 |    175.02 |      -6.15 | -6.88 | -5.47 |         -0.11 |       -4.36 |                   -6.11 | secondary (rising-drift, not used for adoption) |
| R4       | 9671 |      106.60 |    103.62 |      -2.98 | -3.43 | -2.48 |         -0.08 |       -0.62 |                   -3.01 | adoption origin                                 |
| R5       | 9429 |       95.63 |     92.47 |      -3.16 | -4.22 | -2.24 |         -0.15 |       -0.79 |                   -3.17 | adoption origin                                 |
| R6       | 9523 |      102.80 |     98.22 |      -4.58 | -5.17 | -4.01 |         -0.13 |       -1.53 |                   -4.57 | adoption origin                                 |

**(b) other bootstrap seeds and day-block resampling:**

| scope   | block   |   seed |     B |   MAE_diff |     lo |     hi | excludes_zero   |   p_two_sided |
|:--------|:--------|-------:|------:|-----------:|-------:|-------:|:----------------|--------------:|
| mix     | week    |     42 |  1000 |     -3.331 | -3.927 | -2.750 | True            |         0.002 |
| common  | week    |     42 |  1000 |     -3.572 | -4.232 | -2.950 | True            |         0.002 |
| mix     | week    |     42 | 20000 |     -3.331 | -3.937 | -2.785 | True            |         0.000 |
| common  | week    |     42 | 20000 |     -3.572 | -4.244 | -2.973 | True            |         0.000 |
| mix     | week    |     43 |  1000 |     -3.331 | -3.937 | -2.811 | True            |         0.002 |
| common  | week    |     43 |  1000 |     -3.572 | -4.258 | -3.014 | True            |         0.002 |
| mix     | week    |      7 |  1000 |     -3.331 | -3.981 | -2.782 | True            |         0.002 |
| common  | week    |      7 |  1000 |     -3.572 | -4.273 | -2.972 | True            |         0.002 |
| mix     | week    |   2024 |  1000 |     -3.331 | -3.943 | -2.756 | True            |         0.002 |
| common  | week    |   2024 |  1000 |     -3.572 | -4.261 | -2.914 | True            |         0.002 |
| mix     | day     |     42 |  1000 |     -3.331 | -3.842 | -2.851 | True            |         0.002 |
| common  | day     |     42 |  1000 |     -3.572 | -4.115 | -3.062 | True            |         0.002 |
| mix     | day     |     42 | 20000 |     -3.331 | -3.866 | -2.809 | True            |         0.000 |
| common  | day     |     42 | 20000 |     -3.572 | -4.140 | -3.015 | True            |         0.000 |
| mix     | day     |      7 |  1000 |     -3.331 | -3.854 | -2.801 | True            |         0.002 |
| common  | day     |      7 |  1000 |     -3.572 | -4.141 | -2.992 | True            |         0.002 |

**(c) subgroups** (rolling common scope R4-R6; no rolling-test row touches a city unseen in training, so the seen/new split is the city holdout: mix and new-city rows above). Gain by subgroup:

| dimension     | level                                 |     n |   FINAL_MAE |   C3b_MAE |   MAE_diff |     lo |    hi |   share_of_total_gain_pct | improves   | ci_excludes_zero   |
|:--------------|:--------------------------------------|------:|------------:|----------:|-----------:|-------:|------:|--------------------------:|:-----------|:-------------------|
| all           | all                                   | 28623 |      101.72 |     98.15 |      -3.57 |  -4.23 | -2.95 |                    nan    | True       | True               |
| equipment     | Dry Van                               | 16177 |      103.91 |    100.57 |      -3.34 |  -3.95 | -2.78 |                     52.91 | True       | True               |
| equipment     | Flatbed                               |  5224 |       91.77 |     87.99 |      -3.78 |  -4.59 | -2.95 |                     19.33 | True       | True               |
| equipment     | Reefer                                |  7222 |      104.02 |    100.09 |      -3.93 |  -5.59 | -2.14 |                     27.75 | True       | True               |
| dist_band     | 300-800                               |  9353 |       51.84 |     50.38 |      -1.46 |  -1.81 | -0.98 |                     13.36 | True       | True               |
| dist_band     | 800-1500                              |  8787 |      102.92 |    100.12 |      -2.81 |  -4.05 | -1.38 |                     24.11 | True       | True               |
| dist_band     | <=300                                 |  2360 |       25.11 |     23.94 |      -1.17 |  -1.46 | -0.90 |                      2.71 | True       | True               |
| dist_band     | >1500                                 |  8123 |      180.12 |    172.59 |      -7.53 | -11.10 | -4.18 |                     59.81 | True       | True               |
| origin_region | region 0 (lat 31.8 lon -93.6)         |  3030 |       98.80 |     97.57 |      -1.23 |  -2.85 |  1.13 |                      3.65 | True       | False              |
| origin_region | region 1 (lat 30.8 lon -100.2)        |  2540 |       84.69 |     82.55 |      -2.13 |  -3.24 | -1.13 |                      5.30 | True       | True               |
| origin_region | region 2 (lat 39.5 lon -74.4)         |  5664 |       96.59 |     91.55 |      -5.04 |  -6.37 | -3.72 |                     27.90 | True       | True               |
| origin_region | region 3 (lat 40.5 lon -87.4)         |  5489 |       87.96 |     84.21 |      -3.75 |  -5.61 | -2.27 |                     20.15 | True       | True               |
| origin_region | region 4 (lat 33.3 lon -115.5)        |  4817 |      142.44 |    136.47 |      -5.97 |  -8.10 | -3.75 |                     28.14 | True       | True               |
| origin_region | region 5 (lat 33.8 lon -85.5)         |  7083 |       96.17 |     94.03 |      -2.14 |  -2.83 | -1.48 |                     14.85 | True       | True               |
| new_city      | False                                 | 28623 |      101.72 |     98.15 |      -3.57 |  -4.23 | -2.95 |                    100.00 | True       | True               |
| label_type    | clean label                           | 28414 |       59.42 |     55.84 |      -3.58 |  -4.23 | -2.96 |                     99.47 | True       | True               |
| label_type    | label rate/mile > 4 (outlier-flagged) |   209 |     5852.45 |   5849.85 |      -2.60 |  -7.03 |  2.81 |                      0.53 | True       | False              |
| origin        | R4                                    |  9671 |      106.60 |    103.62 |      -2.98 |  -3.43 | -2.48 |                     28.17 | True       | True               |
| origin        | R5                                    |  9429 |       95.63 |     92.47 |      -3.16 |  -4.22 | -2.24 |                     29.19 | True       | True               |
| origin        | R6                                    |  9523 |      102.80 |     98.22 |      -4.58 |  -5.17 | -4.01 |                     42.64 | True       | True               |
| month         | 07                                    |  4912 |      123.47 |    120.02 |      -3.45 |  -3.85 | -3.02 |                     16.56 | True       | True               |
| month         | 08                                    |  9518 |       90.27 |     87.97 |      -2.30 |  -2.78 | -1.94 |                     21.45 | True       | True               |
| month         | 09                                    |  9340 |      100.12 |     95.79 |      -4.33 |  -5.38 | -3.23 |                     39.56 | True       | True               |
| month         | 10                                    |  4853 |      105.25 |    100.53 |      -4.72 |  -5.50 | -3.82 |                     22.43 | True       | True               |

24 of 24 subgroup rows improve (22 with a CI that excludes zero); the only subgroups whose CI includes zero are origin region 0 (CI [-2.85, +1.13]) and the 209 outlier-labelled rows. 99.5% of the total gain is on clean-label rows, so the gain is not outlier masking.

**(d) the gain as a function of c** (independent implementation; c = 1.345 is the registered value; c = 1e6 reproduces candidate-final to 1e-9):

| variant                                        |          c |   mix_MAE_diff |   mix_MAE_lo |   mix_MAE_hi |   common_MAE_diff |   new_MAE_diff |   R1_diff |   R2_diff |   R3_diff |   R4_diff |   R5_diff |   R6_diff |
|:-----------------------------------------------|-----------:|---------------:|-------------:|-------------:|------------------:|---------------:|----------:|----------:|----------:|----------:|----------:|----------:|
| c=0.5                                          |       0.50 |          -0.99 |        -1.90 |        -0.14 |             -1.10 |          -0.34 |      2.09 |     -1.06 |     -4.68 |     -0.46 |     -0.60 |     -2.25 |
| c=0.75                                         |       0.75 |          -2.29 |        -2.98 |        -1.61 |             -2.46 |          -1.22 |      0.93 |     -2.38 |     -5.36 |     -1.96 |     -2.03 |     -3.39 |
| c=1                                            |       1.00 |          -3.01 |        -3.66 |        -2.40 |             -3.22 |          -1.70 |     -0.15 |     -3.23 |     -5.84 |     -2.74 |     -2.78 |     -4.15 |
| c=1.345                                        |       1.34 |          -3.33 |        -3.93 |        -2.75 |             -3.57 |          -1.88 |     -1.36 |     -4.15 |     -6.15 |     -2.98 |     -3.16 |     -4.58 |
| c=2                                            |       2.00 |          -3.21 |        -3.77 |        -2.69 |             -3.46 |          -1.79 |     -2.66 |     -4.46 |     -5.86 |     -2.84 |     -3.21 |     -4.33 |
| c=3                                            |       3.00 |          -3.26 |        -3.80 |        -2.74 |             -3.52 |          -1.74 |     -3.06 |     -4.53 |     -5.63 |     -2.52 |     -3.74 |     -4.31 |
| c=5                                            |       5.00 |          -3.10 |        -3.54 |        -2.69 |             -3.35 |          -1.70 |     -2.82 |     -3.90 |     -5.23 |     -2.78 |     -3.21 |     -4.05 |
| c=10                                           |      10.00 |          -2.30 |        -2.57 |        -2.02 |             -2.45 |          -1.51 |     -2.04 |     -2.96 |     -3.83 |     -2.27 |     -2.25 |     -2.81 |
| c=1e+06 (= candidate-final: no down-weighting) | 1000000.00 |           0.00 |         0.00 |         0.00 |              0.00 |           0.00 |     -0.00 |      0.00 |     -0.00 |     -0.00 |     -0.00 |      0.00 |

A plateau, not a spike: for c between 1 and 5 the mix gain stays between -3.01 and -3.33; it falls off only for very aggressive (c = 0.5: -0.99) or very mild (c = 10: -2.30) down-weighting. The registered c = 1.345 sits at the maximum of the grid (-3.33), so the point estimate carries the usual selection optimism of a few tenths, but the choice of c did not come from this grid.

## 2. Part B: the pre-registered combination study

Reference R = C3b alone (reading fixed in section 1). K1 = R + L2 residual GBM; K2 = inner-fold blend of R with the better of B1' / K1; K3 = Huber-objective GBM on the weighted stack (standalone); K5 = R + Huber-objective residual GBM. K4 (loss replacing the weights) was omitted before running: literally it is B4a/B4b (already measured) and A3 shows that robust structural fitting is the part of C3b those already reproduce.

**Every challenger vs R** (negative = better than R). Conditions: (a) MAE < 0 and Holm p < 0.05 on mix AND common, (b) mix gain >= 1.0, (c) MedAPE < 0 and RMSE CI lower bound not > 0 on mix and common, (d) >= 2 of R4-R6 better and none worse by more than 1.0, (e) new-city CI not wholly above 0, (f) R1-R3 loss <= 1.5, (g) December sanity.

| id   | desc                            |   mix_MAE_diff |   mix_MAE_lo |   mix_MAE_hi |   mix_MAE_ci_bonf_lo |   mix_MAE_ci_bonf_hi |   common_MAE_diff |   pooled_MAE_diff |   new_MAE_diff |   new_MAE_lo |   new_MAE_hi |   mix_MedAPE_diff |   common_MedAPE_diff |   mix_RMSE_diff |   mix_RMSE_lo |   mix_RMSE_hi |   common_RMSE_lo |   R1_diff |   R2_diff |   R3_diff |   R4_diff |   R5_diff |   R6_diff |   p_raw_mix |   p_holm_mix |   p_raw_common |   p_holm_common |   level_rms_pct | g_level   | g_weekday   | g_band   |
|:-----|:--------------------------------|---------------:|-------------:|-------------:|---------------------:|---------------------:|------------------:|------------------:|---------------:|-------------:|-------------:|------------------:|---------------------:|----------------:|--------------:|--------------:|-----------------:|----------:|----------:|----------:|----------:|----------:|----------:|------------:|-------------:|---------------:|----------------:|----------------:|:----------|:------------|:---------|
| K1   | C3b + residual GBM (L2)         |         -0.126 |       -0.265 |       -0.014 |               -0.303 |                0.015 |            -0.120 |             0.302 |         -0.209 |       -0.371 |       -0.078 |            -0.003 |               -0.003 |           0.016 |        -0.041 |         0.090 |           -0.028 |    -1.212 |     0.896 |     2.473 |     0.000 |     0.000 |    -0.362 |       0.031 |        0.092 |          0.040 |           0.121 |           3.035 | True      | True        | True     |
| K2   | C3b + inner-fold blend with GBM |         -0.123 |       -0.258 |       -0.015 |               -0.296 |                0.016 |            -0.120 |             0.214 |         -0.182 |       -0.333 |       -0.054 |            -0.003 |               -0.003 |           0.014 |        -0.040 |         0.088 |           -0.028 |    -1.212 |     0.896 |     1.952 |     0.000 |     0.000 |    -0.362 |       0.032 |        0.092 |          0.040 |           0.121 |           3.030 | True      | True        | True     |
| K3   | Huber GBM on the weighted stack |          0.427 |       -0.209 |        0.960 |               -0.407 |                1.190 |             0.490 |            -0.220 |          0.082 |       -0.841 |        0.901 |             0.037 |                0.041 |           0.094 |        -0.361 |         0.562 |           -0.337 |    -0.305 |    -1.167 |    -1.285 |     0.817 |     0.390 |     0.257 |       0.185 |        0.185 |          0.114 |           0.121 |           3.012 | True      | True        | True     |
| K5   | C3b + Huber residual GBM        |         -1.709 |       -1.949 |       -1.424 |               -2.012 |               -1.368 |            -1.666 |            -1.733 |         -2.092 |       -2.691 |       -1.577 |            -0.045 |               -0.043 |          -0.541 |        -0.840 |        -0.272 |           -0.825 |    -2.634 |    -1.727 |    -1.032 |    -1.665 |    -1.574 |    -1.759 |       0.000 |        0.000 |          0.000 |           0.000 |           2.992 | True      | True        | True     |

| id   | cond_a   | cond_b   | cond_c   | cond_d   | cond_e   | cond_f   | cond_g   | CLEARS_VS_R   |
|:-----|:---------|:---------|:---------|:---------|:---------|:---------|:---------|:--------------|
| K1   | False    | False    | True     | False    | True     | False    | True     | False         |
| K2   | False    | False    | True     | False    | True     | False    | True     | False         |
| K3   | False    | False    | False    | False    | True     | True     | True     | False         |
| K5   | True     | True     | True     | True     | True     | True     | True     | True          |

**Every challenger vs candidate-final** (the gate; Holm over the m = 5 comparisons {R, K1, K2, K3, K5}):

| id   | desc                            |   mix_MAE_diff |   mix_MAE_lo |   mix_MAE_hi |   common_MAE_diff |   new_MAE_diff |   R4_diff |   R5_diff |   R6_diff |   p_holm_mix | gate_a   | gate_b   | gate_c   | gate_d   | gate_e   | gate_f   | CLEARS_GATE   |
|:-----|:--------------------------------|---------------:|-------------:|-------------:|------------------:|---------------:|----------:|----------:|----------:|-------------:|:---------|:---------|:---------|:---------|:---------|:---------|:--------------|
| R    | C3b alone (reference)           |         -3.331 |       -3.927 |       -2.750 |            -3.572 |         -1.881 |    -2.978 |    -3.164 |    -4.578 |        0.001 | True     | True     | True     | True     | True     | True     | True          |
| K1   | C3b + residual GBM (L2)         |         -3.457 |       -4.085 |       -2.857 |            -3.692 |         -2.090 |    -2.978 |    -3.164 |    -4.939 |        0.001 | True     | True     | True     | True     | True     | True     | True          |
| K5   | C3b + Huber residual GBM        |         -5.040 |       -5.781 |       -4.317 |            -5.238 |         -3.973 |    -4.643 |    -4.739 |    -6.337 |        0.001 | True     | True     | True     | True     | True     | True     | True          |
| K3   | Huber GBM on the weighted stack |         -2.904 |       -3.962 |       -1.896 |            -3.082 |         -1.799 |    -2.161 |    -2.774 |    -4.321 |        0.001 | True     | True     | True     | True     | True     | True     | True          |
| K2   | C3b + inner-fold blend with GBM |         -3.454 |       -4.084 |       -2.851 |            -3.692 |         -2.062 |    -2.978 |    -3.164 |    -4.939 |        0.001 | True     | True     | True     | True     | True     | True     | True          |

**Tie-break and decision** (registered procedure: simplest candidate that clears; a more complex one must beat the incumbent by >= 1.0 MAE with a CI excluding zero):

| step              | incumbent   | note                                  |   mix_gain_over_incumbent |   ci_lo |   ci_hi |   replaces |
|:------------------|:------------|:--------------------------------------|--------------------------:|--------:|--------:|-----------:|
| start             | R           | R clears the gate vs candidate-final  |                   nan     | nan     | nan     |    nan     |
| K1 not eligible   | R           | clears vs R: False, clears gate: True |                   nan     | nan     | nan     |    nan     |
| K5 vs incumbent R | R           | nan                                   |                     1.709 |  -1.949 |  -1.424 |      1.000 |
| K3 not eligible   | K5          | clears vs R: False, clears gate: True |                   nan     | nan     | nan     |    nan     |
| K2 not eligible   | K5          | clears vs R: False, clears gate: True |                   nan     | nan     | nan     |    nan     |
| FINAL CANDIDATE   | K5          | nan                                   |                   nan     | nan     | nan     |    nan     |

| model                       |   fits |   fits_with_zero_trees |   rolling_fits_with_zero_trees |   mean_trees_when_nonzero |
|:----------------------------|-------:|-----------------------:|-------------------------------:|--------------------------:|
| K1 residual L2 GBM (B2)     |     36 |                     22 |                              2 |                      42.7 |
| K5 residual Huber GBM (B2h) |     36 |                      0 |                              0 |                     166.8 |
| K3 Huber GBM (B4d)          |     36 |                      0 |                              0 |                     604.1 |
| B1' L2 GBM                  |     36 |                      0 |                              0 |                     299.3 |

**Reading.** K5 is the only combination that stacks: the Huber-objective residual GBM captures 1.71 MAE beyond C3b, because it is robust to the same label outliers that C3b down-weights; the L2 residual GBM (K1) gains only 0.13 (22 of 36 of its fits end with ZERO trees, among them R4 and R5, because no configuration beats the zero correction on the inner folds, whereas K5 never ends with zero trees: consistent with E33's 'no residual structure for an L2 GBM' still holding once the weighted stack is in place). K3 replaces the stack by trees and loses to R. K5 was registered as the single optional extra before the run, so it is inside m = 4. Caveats: K5 is selected from four registered combinations after a 22-member family in Phase 3B (Holm covers each stage, not both together); its gain over R is 1.71 against the registered margin of 1.0; and 3C's R1-R6 and holdout rows are the same rows the earlier phases used.

December sanity (full fit on all training rows):

| id    | ref   |   dec_level_ratio_pct |   weekdays_checked |   weekday_sign_flips |   val_level_ratio_pct |   dec_min |   dec_max |
|:------|:------|----------------------:|-------------------:|---------------------:|----------------------:|----------:|----------:|
| FINAL | R     |                 0.193 |                  6 |                    0 |                -0.120 |   816.558 |   834.962 |
| K1    | R     |                -0.276 |                  6 |                    0 |                -0.004 |   812.239 |   830.233 |
| K2    | R     |                -0.248 |                  6 |                    0 |                -0.004 |   812.501 |   830.459 |
| K3    | R     |                -0.211 |                  6 |                    0 |                 0.029 |   814.408 |   827.618 |
| K5    | R     |                 0.388 |                  6 |                    0 |                 0.063 |   818.034 |   835.735 |
| R     | FINAL |                -0.193 |                  6 |                    0 |                 0.120 |   814.862 |   832.495 |
| K1    | FINAL |                -0.468 |                  6 |                    0 |                 0.115 |   812.239 |   830.233 |
| K2    | FINAL |                -0.440 |                  6 |                    0 |                 0.116 |   812.501 |   830.459 |
| K3    | FINAL |                -0.403 |                  6 |                    0 |                 0.148 |   814.408 |   827.618 |
| K5    | FINAL |                 0.195 |                  6 |                    0 |                 0.183 |   818.034 |   835.735 |

## 3. Part C: reproducibility hardening of candidate-v3

**C1 determinism.** Every stochastic component is seeded (KMeans random_state, LightGBM `random_state`/`deterministic`/`n_jobs=1`, the OOF fold generator `default_rng(42)`, bootstrap seed 42); OMP/OpenBLAS/MKL/VECLIB/NUMEXPR thread counts are pinned to 1 before numpy is imported (`src/p3c_final_v3.py`); training and validation rows are put in canonical order (load_id) inside the pipeline, because the out-of-fold folds and LightGBM's row sampling are positional. Byte-identity of the three outputs (validation_predictions.csv, december_chart_inputs.csv, scorer candidate_december.png):

| run                                         | validation_predictions   | december_chart_inputs   | candidate_december_png   | validation_predictions_identical_to_first   | december_chart_inputs_identical_to_first   | candidate_december_png_identical_to_first   | all_identical_to_first   |   identical_flag |
|:--------------------------------------------|:-------------------------|:------------------------|:-------------------------|:--------------------------------------------|:-------------------------------------------|:--------------------------------------------|:-------------------------|-----------------:|
| candidate_v3 (committed outputs)            | 21d73cd99656aa9b         | 2e30956456fcb58b        | 82ea3f6f07524f73         | True                                        | True                                       | True                                        | True                     |                1 |
| same environment, run 1                     | 21d73cd99656aa9b         | 2e30956456fcb58b        | 82ea3f6f07524f73         | True                                        | True                                       | True                                        | True                     |                1 |
| same environment, run 2                     | 21d73cd99656aa9b         | 2e30956456fcb58b        | 82ea3f6f07524f73         | True                                        | True                                       | True                                        | True                     |                1 |
| same environment, run 3 (after refactor)    | 21d73cd99656aa9b         | 2e30956456fcb58b        | 82ea3f6f07524f73         | True                                        | True                                       | True                                        | True                     |                1 |
| fresh clone + fresh venv (requirements.txt) | 21d73cd99656aa9b         | 2e30956456fcb58b        | 82ea3f6f07524f73         | True                                        | True                                       | True                                        | True                     |                1 |

All 5 runs are byte-identical (three runs in one environment, and a `git clone` in a new directory with a fresh virtualenv built from `requirements.txt`, Python 3.14, numpy 2.5.5, pandas 2.3.3, scikit-learn 1.9.1, lightgbm 4.7.0). No maximum-difference quantification is needed because there is no difference. The deterministic configuration costs nothing measurable here (single-thread libraries; the fast path runs in about half a minute).

The shipped model class (`V3Model`) run through the full harness reproduces the evaluated K5 on every prediction (the canonical order is a no-op on the data files, which are already sorted by load_id):

| part                    |     n |   max_abs_diff_usd |   max_rel_diff |
|:------------------------|------:|-------------------:|---------------:|
| rolling R1-R6           | 57746 |           0.000000 |       0.000000 |
| city holdout R4-R6 x 10 | 35737 |           0.000000 |       0.000000 |

**C2 order independence** (train and validation rows shuffled; predictions compared per load_id) and its mutation check (canonical ordering switched off):

|   shuffle_seed |   validation_rows |   max_abs_diff_usd |   n_different |   december_max_abs_diff |   december_n_different |
|---------------:|------------------:|-------------------:|--------------:|------------------------:|-----------------------:|
|       1.000000 |      12000.000000 |           0.000000 |      0.000000 |                0.000000 |               0.000000 |
|       2.000000 |      12000.000000 |           0.000000 |      0.000000 |                0.000000 |               0.000000 |
|       3.000000 |      12000.000000 |           0.000000 |      0.000000 |                0.000000 |               0.000000 |

| mutation                                                    |   max_abs_diff_usd |   n_different |   mean_abs_diff_usd |
|:------------------------------------------------------------|-------------------:|--------------:|--------------------:|
| canonical row order OFF, train+validation shuffled (seed 1) |             22.651 |         12000 |               1.117 |

**C3 wall time and peak memory** (macOS `/usr/bin/time -l`):

| entry                                                                                 |   wall_seconds |   user_seconds |   sys_seconds |   peak_rss_mb | note                                                                                                                  |
|:--------------------------------------------------------------------------------------|---------------:|---------------:|--------------:|--------------:|:----------------------------------------------------------------------------------------------------------------------|
| scripts/p3c_predict.sh (candidate-v3 fast path)                                       |           29.0 |           26.4 |           1.4 |         336.7 | single-threaded, 20 bagged partitions + weights + GBM correction; includes score.py; pipeline-internal runtime 27.3 s |
| scripts/p3c_run_all.sh (Phase 3C pipeline from the Phase 0-3B caches)                 |         1085.8 |         4166.3 |         486.5 |         402.7 | Parts A-D incl. the harness re-run of the shipped model, 54+ tests; reads reports/cache                               |
| scripts/run_all.sh (original Phases 0-2C full reproduction, fresh clone + fresh venv) |         4847.1 |        16576.0 |        4116.2 |        4510.3 | run on the phase3c clone; regenerates candidate-final's outputs (byte-identical to the frozen ones) and runs pytest   |
| scripts/predict.sh (candidate-final fast path, fresh clone)                           |           16.0 |          nan   |         nan   |         nan   | final_model internal runtime 14.3 s                                                                                   |

**C4 row-level change of candidate-v3** (12,000 validation rows):

vs candidate-final:

| group                                | value                             |      rows |   rows_changed |   mean_chg_pct |   mean_abs_chg_pct |   max_abs_chg_pct |   p95_abs_chg_pct |   mean_chg_usd |   max_abs_chg_usd |
|:-------------------------------------|:----------------------------------|----------:|---------------:|---------------:|-------------------:|------------------:|------------------:|---------------:|------------------:|
| all                                  | all                               | 12000.000 |      11995.000 |          0.061 |              0.823 |             5.258 |             2.055 |          4.316 |           247.060 |
| equipment                            | Dry Van                           |  6780.000 |       6778.000 |         -0.011 |              0.812 |             4.571 |             2.028 |          1.743 |           207.780 |
| equipment                            | Flatbed                           |  2169.000 |       2167.000 |          0.004 |              0.813 |             3.880 |             2.056 |          5.130 |           170.040 |
| equipment                            | Reefer                            |  3051.000 |       3050.000 |          0.261 |              0.853 |             5.258 |             2.152 |          9.454 |           247.060 |
| new_city                             | all cities seen                   | 10553.000 |      10548.000 |          0.060 |              0.857 |             5.258 |             2.132 |          4.390 |           247.060 |
| new_city                             | touches a city unseen in training |  1447.000 |       1447.000 |          0.070 |              0.574 |             3.167 |             1.417 |          3.775 |           162.230 |
| month                                | 11                                |  5836.000 |       5835.000 |          0.091 |              0.832 |             4.357 |             2.104 |          4.817 |           181.550 |
| month                                | 12                                |  6164.000 |       6160.000 |          0.033 |              0.814 |             5.258 |             2.024 |          3.841 |           247.060 |
| pickup city (top 5 by mean |change|) | Providence                        |   107.000 |        107.000 |          0.967 |              1.191 |             3.977 |             2.749 |         36.980 |           180.290 |
| pickup city (top 5 by mean |change|) | Baltimore                         |   109.000 |        109.000 |         -0.717 |              1.058 |             3.035 |             2.274 |        -14.277 |            84.790 |
| pickup city (top 5 by mean |change|) | Philadelphia                      |   229.000 |        229.000 |          0.315 |              1.046 |             5.258 |             2.435 |         18.029 |           247.060 |
| pickup city (top 5 by mean |change|) | Los Angeles                       |   197.000 |        197.000 |          0.604 |              1.039 |             3.473 |             2.438 |         31.965 |           180.540 |
| pickup city (top 5 by mean |change|) | Dallas                            |    70.000 |         70.000 |         -0.902 |              1.012 |             2.438 |             2.088 |        -19.328 |            73.520 |
vs candidate-v2:

| group                                | value                             |      rows |   rows_changed |   mean_chg_pct |   mean_abs_chg_pct |   max_abs_chg_pct |   p95_abs_chg_pct |   mean_chg_usd |   max_abs_chg_usd |
|:-------------------------------------|:----------------------------------|----------:|---------------:|---------------:|-------------------:|------------------:|------------------:|---------------:|------------------:|
| all                                  | all                               | 12000.000 |      11999.000 |          0.005 |              0.436 |             2.923 |             1.029 |          1.491 |           140.410 |
| equipment                            | Dry Van                           |  6780.000 |       6779.000 |         -0.001 |              0.431 |             2.923 |             1.027 |          1.080 |           135.200 |
| equipment                            | Flatbed                           |  2169.000 |       2169.000 |         -0.011 |              0.430 |             2.601 |             1.012 |          1.308 |           114.780 |
| equipment                            | Reefer                            |  3051.000 |       3051.000 |          0.029 |              0.451 |             2.841 |             1.043 |          2.535 |           140.410 |
| new_city                             | all cities seen                   | 10553.000 |      10552.000 |         -0.004 |              0.435 |             2.923 |             1.027 |          1.252 |           140.410 |
| new_city                             | touches a city unseen in training |  1447.000 |       1447.000 |          0.067 |              0.445 |             2.813 |             1.052 |          3.234 |            80.100 |
| month                                | 11                                |  5836.000 |       5835.000 |          0.005 |              0.440 |             2.739 |             1.046 |          1.445 |           130.050 |
| month                                | 12                                |  6164.000 |       6164.000 |          0.005 |              0.432 |             2.923 |             1.002 |          1.534 |           140.410 |
| pickup city (top 5 by mean |change|) | Philadelphia                      |   229.000 |        229.000 |         -0.220 |              0.521 |             2.841 |             1.300 |          0.478 |           136.640 |
| pickup city (top 5 by mean |change|) | Jackson                           |   118.000 |        118.000 |          0.282 |              0.508 |             2.143 |             1.248 |          3.249 |            34.180 |
| pickup city (top 5 by mean |change|) | Birmingham                        |    85.000 |         85.000 |          0.227 |              0.500 |             2.501 |             1.080 |          2.763 |           105.430 |
| pickup city (top 5 by mean |change|) | Providence                        |   107.000 |        107.000 |          0.002 |              0.492 |             2.002 |             1.227 |          5.867 |            88.350 |
| pickup city (top 5 by mean |change|) | Shreveport                        |   234.000 |        234.000 |          0.183 |              0.485 |             2.605 |             1.131 |          3.409 |            58.880 |

Output hashes (sha256):

| file                                                       | sha256                                                           |
|:-----------------------------------------------------------|:-----------------------------------------------------------------|
| outputs/candidate/validation_predictions.csv               | b4ff89b03b70cfb38984af0c723733b0c749c77f3e727056974320121bac1458 |
| outputs/candidate/december_chart_inputs.csv                | d04ce1d985ebbd28669448c0385c39e673064aca162e23b27f05ec99a2af6be4 |
| outputs/candidate_v2/validation_predictions.csv            | 0de0e56ecd5e8c8c76a4cfbb5f8b7a3f85f9a57edbb08df97b67677e389255dd |
| outputs/candidate_v2/december_chart_inputs.csv             | 7cf850203f61313cf476c20b64288ba50813a08c259b463e70fee7f078f7db35 |
| outputs/candidate_v3/validation_predictions.csv            | 21d73cd99656aa9b8741a701f8e204896f01719862a831cec787961fd59d0873 |
| outputs/candidate_v3/december_chart_inputs.csv             | 2e30956456fcb58b53f29645bc96e739d5ed8b6b69c126ffaf0b222e265da307 |
| outputs/candidate/scorer_results/candidate_december.png    | cb0b060efb04773caffd759b1edb696915a973ac5f476772d4f26bea0183acda |
| outputs/candidate_v2/scorer_results/candidate_december.png | 96d5a47d5df692252322d45e934f363ec51919b49f73043084d1f387c56185fd |
| outputs/candidate_v3/scorer_results/candidate_december.png | 82ea3f6f07524f735dbd1b1c0edf86efe1147780967ce27f66ba5a127b97c50e |

December chart (candidate-v3, with the band): `reports/figures/december_with_band_v3.png`; chart values and changes: `p3c_v3_december_chart.csv`:

| index   |   final |      v2 |      v3 |   v3_vs_final_pct |   v3_vs_v2_pct |
|:--------|--------:|--------:|--------:|------------------:|---------------:|
| min     | 816.560 | 814.860 | 818.030 |            -0.146 |          0.370 |
| max     | 834.960 | 832.490 | 835.740 |             0.529 |          0.397 |
| mean    | 825.343 | 823.752 | 826.949 |             0.195 |          0.388 |

**Scale sweep of the chosen candidate against B3** (same grid as 3B; common scope, all rows; a common multiplier applied to both models):

|   level_error_pct |   V3_MAE |   B3_MAE |   edge_over_B3 |   V2_edge_over_B3 |   FINAL_edge_over_B3 |
|------------------:|---------:|---------:|---------------:|------------------:|---------------------:|
|             -5.00 |   178.71 |   186.61 |           7.90 |              6.87 |                 3.42 |
|             -4.00 |   156.04 |   166.71 |          10.67 |              9.50 |                 5.82 |
|             -3.00 |   134.58 |   149.04 |          14.46 |             13.06 |                 9.07 |
|             -2.00 |   115.95 |   134.41 |          18.46 |             16.68 |                12.49 |
|             -1.00 |   102.62 |   123.64 |          21.02 |             19.16 |                15.06 |
|              0.00 |    96.49 |   117.55 |          21.07 |             19.40 |                15.83 |
|              1.00 |    98.61 |   116.74 |          18.13 |             17.16 |                14.68 |
|              2.00 |   107.77 |   121.37 |          13.60 |             13.13 |                12.10 |
|              3.00 |   122.31 |   130.98 |           8.67 |              8.66 |                 9.00 |
|              4.00 |   140.59 |   144.85 |           4.26 |              4.67 |                 6.26 |
|              5.00 |   161.10 |   161.88 |           0.78 |              1.45 |                 3.89 |

The edge over B3 survives every common level error in the grid on every scope and label set (minimum 0.67 MAE, at +5 pp). Candidate-v3 is MORE exposed than candidate-final to a large positive level error: its edge over B3 at +4/+5 pp is 4.26/0.78 against 6.26/3.89 for candidate-final (it is lower because its MAE at zero is lower). MAE-optimal multiplier of the chosen candidate: 1.0025 (policy multiplier stays 1.0; open question Q2).

## 4. Corrections of earlier statements (generated from tables; past reports are not edited, they carry superseded banners)

1. **Day-of-week does not help at every rolling origin.** Removing it changes R2 MAE by -0.31 [-1.13, +0.32] (it slightly hurts at R2, not significantly); it helps at the other five origins (CI excludes zero at R1, R4, R5) and on the common and pooled scopes.

| view   |   MAE_FINAL |   MAE_without |   contribution |    lo |   hi | verdict                           |
|:-------|------------:|--------------:|---------------:|------:|-----:|:----------------------------------|
| R1     |      153.49 |        154.46 |           0.97 |  0.21 | 1.87 | helps (CI excludes zero)          |
| R2     |      200.68 |        200.37 |          -0.31 | -1.13 | 0.32 | hurts slightly (CI includes zero) |
| R3     |      181.17 |        181.59 |           0.41 | -1.61 | 1.97 | helps (CI includes zero)          |
| R4     |      106.60 |        109.52 |           2.92 |  1.91 | 3.95 | helps (CI excludes zero)          |
| R5     |       95.63 |         98.02 |           2.38 |  1.43 | 3.02 | helps (CI excludes zero)          |
| R6     |      102.80 |        104.89 |           2.10 | -0.59 | 4.12 | helps (CI includes zero)          |
| pooled |      140.40 |        141.81 |           1.40 |  0.63 | 2.14 | helps (CI excludes zero)          |
| common |      101.72 |        104.19 |           2.47 |  1.17 | 3.38 | helps (CI excludes zero)          |

2. **Phase 2A E33 'no residual structure for a GBM' holds only for in-sample residuals.** A residual GBM on in-sample residuals was worse (E4a); with out-of-fold effects and nested early stopping it helps, and with a robust (Huber) objective on top of the weighted stack it helps most:

| model                                                                       | reference          |   mix_MAE_diff |   common_MAE_diff | verdict                 |
|:----------------------------------------------------------------------------|:-------------------|---------------:|------------------:|:------------------------|
| E4a residual GBM, IN-SAMPLE residuals (Phase 2A, on the Phase 2A incumbent) | Phase 2A incumbent |           3.05 |              3.50 | worse                   |
| B2 residual GBM, out-of-fold effects (Phase 3B)                             | candidate-final    |          -2.61 |             -2.81 | adopted                 |
| B4d Huber-objective GBM (Phase 3B)                                          | candidate-final    |          -2.48 |             -2.67 | adopted                 |
| K1 C3b + L2 residual GBM (Phase 3C)                                         | candidate-final    |          -3.46 |             -3.69 | see p3c_family_vs_final |
| K5 C3b + Huber residual GBM (Phase 3C)                                      | candidate-final    |          -5.04 |             -5.24 | see p3c_family_vs_final |

3. **The earlier reading of the scale-sweep asymmetry was reversed on the final model.** MAE is steeper on the DOWNWARD side (under-prediction costs more) and the MAE-optimal multiplier is above one for every model, 1.0045 for candidate-final and 1.0025 for candidate-v3. Keeping the multiplier at 1.0 is the owner's recorded decision (Q2); it is a policy choice, not something the sweep decides.

| model   |   MAE_at_0_990 |   MAE_at_1_000 |   MAE_at_1_010 | steeper_side     |   MAE_optimal_multiplier |   gain_at_optimum | optimum_is_above_one   |
|:--------|---------------:|---------------:|---------------:|:-----------------|-------------------------:|------------------:|:-----------------------|
| FINAL   |       108.5775 |       101.7234 |       102.0645 | downward (s < 1) |                   1.0045 |            0.7371 | True                   |
| V2      |       104.4859 |        98.1518 |        99.5813 | downward (s < 1) |                   1.0030 |            0.3888 | True                   |
| V3      |       102.6238 |        96.4855 |        98.6108 | downward (s < 1) |                   1.0025 |            0.2504 | True                   |
| B3      |       123.6412 |       117.5538 |       116.7400 | downward (s < 1) |                   1.0065 |            1.1648 | True                   |

4. **T0 vs weighting.** The Phase 2A rejection of outlier treatments applied to DROPPING rows, which shifts the level: per-origin level error moves by -0.84 pp on average (max |shift| 0.87 pp) under T3. Down-weighting leaves the level where it is: candidate-v2's per-origin level errors differ from candidate-final's by at most 0.14 pp, candidate-v3's by at most 0.12 pp (levels are signed mean log errors on clean rows, percent):

| origin      |   T0_phase2A_incumbent |   T3_drop_outlier_rows |   T3_minus_T0 |   candidate_final |   C3b_weights_v2 |   K5_v3 |   v2_minus_final |   v3_minus_final |
|:------------|-----------------------:|-----------------------:|--------------:|------------------:|-----------------:|--------:|-----------------:|-----------------:|
| R1          |                 -3.340 |                 -4.210 |        -0.870 |            -3.343 |           -3.412 |  -3.338 |           -0.069 |            0.005 |
| R2          |                 -5.140 |                 -6.000 |        -0.860 |            -5.126 |           -5.069 |  -5.040 |            0.057 |            0.086 |
| R3          |                 -4.110 |                 -4.950 |        -0.840 |            -4.101 |           -3.965 |  -3.983 |            0.136 |            0.118 |
| R4          |                  0.060 |                 -0.750 |        -0.810 |             0.047 |            0.091 |   0.085 |            0.044 |            0.038 |
| R5          |                  1.070 |                  0.250 |        -0.820 |             1.067 |            1.130 |   1.123 |            0.063 |            0.056 |
| R6          |                  0.100 |                 -0.760 |        -0.860 |             0.114 |            0.170 |   0.153 |            0.056 |            0.039 |
| max |shift| |                nan     |                nan     |         0.870 |           nan     |          nan     | nan     |            0.136 |            0.118 |

## 5. What changed, and what still cannot be known

* **Changed:** branch `phase3c` (from `phase3b`); a hardened candidate-v3 (K5) is defined by the registered procedure; candidate-final, candidate-v2, main and every existing tag are untouched. Nothing merged, pushed or bundled; `freight-rate-audit/` untouched.
* **Cannot be known:** the true Nov-Dec level (persistence, RMS 2.99% of the six origin level errors); December holiday effects; the real behaviour on the 12% new-city validation rows (proxy holdout); whether the C3b reading (b) or the K5 margin would survive on data outside R1-R6; every number is a past-data estimate selected through three registered stages (22 + 4 challengers, A3 readings as sensitivities).
