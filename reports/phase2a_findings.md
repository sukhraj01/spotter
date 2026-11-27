> **QUALIFIED by Phase 3B/3C (`docs/phase3c_findings.md`, section 4).** E33 ('no residual structure for a GBM') holds only for in-sample residuals; with out-of-fold effects a residual GBM helps (B2, K5). 'Day-of-week helps at every rolling origin' is wrong at R2 (slightly hurts, not significant). The T1/T2 rejection (D14) concerned dropping rows' level effect; down-weighting leaves the level unchanged. Original text below is unchanged.

> **Corrected in the release branch (Phase 3E).** Statements that were wrong, stale or imprecise are corrected in place and marked `[corrected 3E]`; the before/after text of every edit is in `docs/p3e_corrections_log.md`. Everything else in this file is unchanged. Script names: `scripts/predict.sh` now produces candidate-v3; the candidate-final scripts that older reports call `predict.sh` and `run_all.sh` are `scripts/predict_candidate_final.sh` and `scripts/run_all_through_2c.sh` (`scripts/run_all.sh` now runs every phase).

# Phase 2A findings (historical [corrected 3E]: these results were CANDIDATE when written; the blind-rebuild checks have since passed with notes and this model was frozen as candidate-final, which candidate-v3 supersedes; see README.md and docs/model_spec.md)

Numbers come from `scripts/p2a_*.py` (logs `reports/logs/p2a_*.log`, tables `reports/tables/p2a_*`, figures `reports/figures/p2a_*` and `december_with_band.png`; reproduce with `sh scripts/run_all.sh`). **Paired** = paired week-block bootstrap, 1000 resamples, seed 42, 95% percentile CI of (challenger − reference) on identical rows; negative = challenger better. Scopes as in Phase 1: *pooled* = R1–R6, *common* = R4–R6, *mix* = validation-mix (0.8794 seen + 0.1206 new-city), *new* = new-city rows. **INCUMBENT (C0)** = Phase 1 best: day-of-week dummies + shared shrunk city effect (region-mean fallback, k=6) + shrunk lane effect, expanding window, outliers left in, L2, log-linear (reproduced bit-for-bit through the Phase 2A code: `P2A_C0` equals `P4X_sym_lane`). Primary metric = all-row MAE. Level bias = 100 × mean(log pred − log y) on clean rows, **negative = under-prediction**.

## Verdict table
| Experiment | Verdict | Key number (all-row MAE; paired CI vs incumbent) |
|---|---|---|
| E1a T0..T4 under S0 (Phase 1 ran it under S2 by mistake, A28) | **Phase 1 conclusion holds: T0 kept.** T3 is much worse | common T0 103.75, T1 103.14, T2 103.17, T3 110.16, T4 105.86. T3 vs T0 common +6.42 [+4.78, +8.33], pooled +9.49 [+7.80, +11.14], new +4.46 [+1.79, +7.95]. T1/T2 are −0.6 [−0.9, −0.3] better on common/mix but pooled MedAPE +0.008/+0.005, so the A22 rule is not met on pooled: marginal, inconclusive |
| E1b C0/C1/C2/C3 non-inferiority rule | **KEEP C0; no challenger qualifies** | table below. C1 fails all four conditions, C2 and C3 fail all four. Wrote `p2a_adopted.json` |
| E1c level uncertainty (C0, 6 rolling origins) | reported | mean −1.89%, sd 2.61, min −5.14, max +1.07, n = 6; R1–R3 −3.3/−5.1/−4.1, R4–R6 +0.06/+1.07/+0.10. `src/level.py::level_band`; `reports/figures/december_with_band.png` |
| E2 quarter-end premium | **ADOPT λ = 0.5** (uniform, December rows only, Flatbed/Reefer only) | permutation: {Mar, Jun, Sep} rank 1 of 120, p = 0.0083 [corrected 3E] post-hoc triple, unadjusted (selection-adjusted readings 0.0332 and 0.166). All six equipment × quarter-end excesses positive. LOO pooled MAE λ=0.5 −8.03 [−10.19, −5.45]. Ramp present in all three for Flatbed, **not** for Reefer (only on average) |
| E3 J (joint ridge) | **REJECT** | mix +0.01 [−0.20, +0.23], common +0.05 [−0.18, +0.29], new −0.42 [−0.55, −0.27]; better at 2 of 3 holdout origins, but the mix CI does not exclude zero |
| E3 N (nearest-known-city fallback, 150 km from the holdouts) | **REJECT; city area closed** | mix −0.015 [−0.043, +0.020], new −0.13 [−0.35, +0.17]; 2 of 3 origins |
| E4a residual LightGBM | **REJECT** | common +3.50 [+2.36, +4.65], pooled +4.16 [+3.35, +5.00]; worse at 6 of 6 origins; better only on new-city rows (−0.60 [−0.72, −0.46]) |
| E4b (log d)² + equipment × log d | **ADOPT** | pooled −1.30 [−1.57, −1.03], common −1.85 [−2.06, −1.65], mix −1.91 [−2.12, −1.71], new −2.44 [−2.71, −2.19]; better at 6 of 6 origins |
| E4c outlier classifier (LightGBM) | outliers **remain unpredictable** | AUC 0.513 / 0.502 / 0.502 / 0.526 / 0.477 / 0.493 per origin (mean 0.502); all six 95% CIs contain 0.5 |
| E4d segment analysis | informational | outliers are 90–93% of squared error; error is dominated by the month (level), not by segment |

## E1a: outlier treatment under the expanding window
Incumbent components, S0, all five treatments (`p2a_e1a_*`). Phase 1's dow-only S0 runs give the same picture (T3 worst, T1/T2 marginally best: T0 115.27, T1 114.49, T2 114.53, T3 119.44, T4 114.62 common MAE).
| model | common_MAE | common_MedAPE | common_RMSE | pooled_MAE | pooled_MedAPE | mix_MAE | new_MAE | R1_MAE | R2_MAE | R3_MAE | R4_MAE | R5_MAE | R6_MAE |
| :-------- | -------------: | ----------------: | --------------: | -------------: | ----------------: | ----------: | ----------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: |
| T0 | 103.747 | 1.819 | 623.997 | 141.796 | 3.138 | 104.184 | 105.675 | 154.141 | 201.347 | 182.180 | 108.695 | 97.663 | 104.747 |
| T1 | 103.142 | 1.814 | 623.647 | 141.178 | 3.146 | 103.588 | 105.084 | 155.749 | 200.782 | 179.237 | 107.975 | 97.549 | 103.773 |
| T2 | 103.169 | 1.811 | 623.726 | 141.021 | 3.142 | 103.607 | 105.046 | 155.790 | 199.737 | 179.227 | 108.042 | 97.541 | 103.793 |
| T3 | 110.165 | 1.873 | 627.023 | 151.289 | 3.482 | 110.435 | 110.138 | 167.635 | 213.647 | 193.930 | 117.795 | 101.274 | 111.219 |
| T4 | 105.864 | 1.820 | 624.400 | 140.770 | 3.065 | 105.985 | 104.593 | 153.066 | 195.862 | 176.385 | 114.552 | 100.183 | 102.664 |

Paired vs T0 (all rows; `p2a_e1a_rule_check.csv`; Phase 1 rule A22 = MAE and MedAPE improve at the point level and the RMSE CI is not above zero):
| treatment   | scope   |   MAE_diff |   MAE_lo |   MAE_hi |   MedAPE_diff |   RMSE_diff |   RMSE_lo |   RMSE_hi | A22_rule_met   |
|:------------|:--------|-----------:|---------:|---------:|--------------:|------------:|----------:|----------:|:---------------|
| T1          | pooled  |     -0.618 |   -1.043 |   -0.192 |         0.008 |      -0.403 |    -0.659 |    -0.156 | False          |
| T1          | common  |     -0.605 |   -0.941 |   -0.311 |        -0.005 |      -0.350 |    -0.465 |    -0.243 | True           |
| T1          | mix     |     -0.596 |   -0.937 |   -0.299 |        -0.006 |      -0.347 |    -0.463 |    -0.241 | True           |
| T2          | pooled  |     -0.775 |   -1.217 |   -0.348 |         0.005 |      -0.444 |    -0.712 |    -0.188 | False          |
| T2          | common  |     -0.578 |   -0.924 |   -0.279 |        -0.008 |      -0.271 |    -0.402 |    -0.153 | True           |
| T2          | mix     |     -0.577 |   -0.928 |   -0.287 |        -0.009 |      -0.272 |    -0.402 |    -0.153 | True           |
| T3          | pooled  |      9.493 |    7.804 |   11.144 |         0.344 |       3.905 |     2.888 |     5.069 | False          |
| T3          | common  |      6.418 |    4.778 |    8.332 |         0.054 |       3.027 |     2.300 |     4.105 | False          |
| T3          | mix     |      6.251 |    4.494 |    8.344 |         0.068 |       2.951 |     2.258 |     3.984 | False          |
| T4          | pooled  |     -1.026 |   -2.818 |    0.898 |        -0.073 |      -0.601 |    -1.747 |     0.496 | True           |
| T4          | common  |      2.116 |   -0.410 |    4.608 |         0.001 |       0.403 |    -0.425 |     1.384 | False          |
| T4          | mix     |      1.801 |   -0.457 |    4.045 |         0.001 |       0.319 |    -0.402 |     1.197 | False          |

Level bias per origin (%), `p2a_e1a_level_bias_pct`: T3 under-predicts more than T0 at every origin (R4 −0.75 vs +0.06, R6 −0.76 vs +0.10), which is the accidental offset described in Phase 1. Under S0 the T0-vs-T3 gap is now clear on every scope (T3 is worse by +4.5 to +9.5 MAE with CIs excluding zero), whereas under S2 Phase 1 saw T3 slightly ahead. **Phase 1's conclusion (T0, leave outliers in) holds.** T1 (L1) and T2 (Huber) beat T0 by about 0.6 MAE (0.6%) with CIs that exclude zero on common/mix/new/pooled, but their pooled MedAPE point estimate is worse by 0.005–0.008, so the pre-registered rule is not met; this is a marginal gain, not pursued.

## E1b: outliers × level adaptation (h = 8 weeks pre-specified)
Per-origin all-row MAE (`p2a_e1b_per_origin_MAE`):
| model   |      R1 |      R2 |      R3 |      R4 |      R5 |      R6 |
|:--------|--------:|--------:|--------:|--------:|--------:|--------:|
| C0      | 154.140 | 201.350 | 182.180 | 108.690 |  97.660 | 104.750 |
| C1      | 167.630 | 213.650 | 193.930 | 117.800 | 101.270 | 111.220 |
| C2      | 153.260 | 195.180 | 169.400 | 117.280 | 110.800 | 102.200 |
| C2_h12  | 157.970 | 200.980 | 176.670 | 115.060 | 106.440 | 103.020 |
| C2_h16  | 160.350 | 204.040 | 180.700 | 114.720 | 104.330 | 104.010 |
| C2_h4   | 140.110 | 181.120 | 154.090 | 129.260 | 118.360 | 104.110 |
| C2_h8   | 153.260 | 195.180 | 169.400 | 117.280 | 110.800 | 102.200 |
| C3      | 139.880 | 180.550 | 155.930 | 112.270 | 112.320 | 101.600 |
| C3_h12  | 144.520 | 186.960 | 163.480 | 108.360 | 106.470 | 101.550 |
| C3_h16  | 146.880 | 190.350 | 167.700 | 107.230 | 103.540 | 101.660 |
| C3_h4   | 127.300 | 165.060 | 140.510 | 129.630 | 122.230 | 101.650 |
| C3_h8   | 139.880 | 180.550 | 155.930 | 112.270 | 112.320 | 101.600 |

Per-origin signed level bias in % (`p2a_e1b_level_bias_pct`; negative = under-prediction):
| model   |     R1 |     R2 |     R3 |     R4 |    R5 |     R6 |
|:--------|-------:|-------:|-------:|-------:|------:|-------:|
| C0      | -3.340 | -5.140 | -4.110 |  0.060 | 1.070 |  0.100 |
| C1      | -4.210 | -6.000 | -4.950 | -0.750 | 0.250 | -0.760 |
| C2      | -3.510 | -5.170 | -3.720 |  1.190 | 1.950 |  0.230 |
| C2_h12  | -3.740 | -5.430 | -4.100 |  0.590 | 1.510 |  0.090 |
| C2_h16  | -3.860 | -5.570 | -4.300 |  0.270 | 1.240 | -0.040 |
| C2_h4   | -2.840 | -4.530 | -2.850 |  2.560 | 2.540 | -0.060 |
| C2_h8   | -3.510 | -5.170 | -3.720 |  1.190 | 1.950 |  0.230 |
| C3      | -2.600 | -4.190 | -2.750 |  2.190 | 2.880 |  1.120 |
| C3_h12  | -2.840 | -4.480 | -3.160 |  1.530 | 2.410 |  0.980 |
| C3_h16  | -2.970 | -4.640 | -3.390 |  1.180 | 2.120 |  0.840 |
| C3_h4   | -1.880 | -3.470 | -1.810 |  3.700 | 3.530 |  0.850 |
| C3_h8   | -2.600 | -4.190 | -2.750 |  2.190 | 2.880 |  1.120 |

Per-origin RMSE (`p2a_e1b_per_origin_RMSE`) and MAE excluding outliers (`p2a_e1b_per_origin_MAE_excl`) are in the tables folder. Paired MAE difference vs C0:

| candidate | pooled | common | mix | new |
|---|---|---|---|---|
| C1 (T3) | +9.49 [+7.80, +11.14] | +6.42 [+4.78, +8.33] | +6.25 [+4.49, +8.34] | +4.46 [+1.79, +7.95] |
| C2 (T3 + level, h=8) | −0.16 [−4.93, +4.75] | +6.38 [−1.29, +13.17] | +5.61 [−1.71, +11.99] | −0.70 [−5.50, +2.86] |
| C3 (T0 + level, h=8) | −7.83 [−14.86, −0.51] | +4.99 [−4.92, +12.96] | +4.81 [−5.03, +12.72] | +3.41 [−6.10, +10.58] |

Per-origin MAE difference vs C0 (point; CI in `p2a_e1b_per_origin_mae_diff.csv`): C1 +13.5/+12.3/+11.8/+9.1/+3.6/+6.5 (R1..R6, all CIs exclude zero); C2 −0.9/−6.2/−12.8/+8.6/+13.1/−2.5; C3 −14.3/−20.8/−26.3/+3.6/+14.7/−3.2.

**Decision rule check** (`p2a_e1b_decision_rule.csv`):
| condition | C1 | C2 | C3 |
|---|---|---|---|
| 1. pooled AND common point estimates better than C0 | no (+9.49, +6.42) | no (−0.16, +6.38) | no (−7.83, +4.99) |
| 2. CI upper bound ≤ +1.0 on pooled AND common | no (11.14, 8.33) | no (4.75, 13.17) | no (−0.51, 12.96) |
| 3. no origin worse than C0 by more than 3.0 MAE | no (worst R1 +13.5) | no (worst R5 +13.1) | no (worst R5 +14.7) |
| 4. R4 and R5 \|bias\| not larger than C0's by more than 0.3 pp | no (R4 +0.69) | no (R4 +1.14, R5 +0.88) | no (R4 +2.13, R5 +1.81) |
| ADOPT | no | no | no |

**Verdict: KEEP C0** (T0, expanding, no level adaptation), written to `reports/tables/p2a_adopted.json`.

Half-life stability (`p2a_e1b_scores`, `p2a_e1b_halflife_grid.png`), common MAE: C3 h=4/8/12/16 = 117.9 / 108.7 / 105.5 / 104.2; C2 = 117.3 / 110.1 / 108.2 / 107.7; C0 = 103.75. Longer half-lives converge to C0 from above: level adaptation never beats the plain expanding level on R4–R6. It helps only at R1–R3 (rates rising fast, C0 under-predicts by 3–5%), and overshoots at R4/R5 (+2 to +3.5%), so the pooled gain of C3 (−7.83) is an early-origin effect that does not transfer to the Jul–Sep regime.

## E1c: level uncertainty
Realised difference between the frozen end-of-training level (C0, the adopted method) and the realised mean level of the next two months, clean rows, signed %:
| origin | R1 | R2 | R3 | R4 | R5 | R6 |
|---|---|---|---|---|---|---|
| bias % | −3.34 | −5.14 | −4.11 | +0.06 | +1.07 | +0.10 |

n = 6, mean **−1.89**, sd **2.61**, min **−5.14**, max **+1.07** (`p2a_e1c_level_error_stats.csv`, `p2a_level_uncertainty.json`). The two-month test window is the same horizon as Nov–Dec. n = 6 is very small and not stationary: the three early origins sit at −3 to −5% and the three late ones within ±1%, so mean/sd are loose summaries. `src/level.py::level_band(pred, stats, k)` returns `pred·exp(−(mean ± k·sd))` (k = 2 default); `reports/figures/december_with_band.png` draws ±1 and ±2 sd (about −3.3% to +7.4% at k = 2) around the December line as a separate image [corrected 3E] SUPERSEDED: this skewed band was replaced in Phase 2C by the symmetric band ±1/±2 × RMS of the six rolling-origin level errors (RMS 3.04%; reports/tables/p2c_level_band.json, assumption A56); `score.py`'s chart is unchanged.

## E2: quarter-end premium
Monthly premiums (log points vs Dry Van, controlling log-distance and weight_abs, non-outlier rows, bootstrap SE; `p2a_e2_monthly_premiums.csv`): Flatbed 0.064–0.074 in the seven other months and 0.104 / 0.101 / 0.098 in Mar / Jun / Sep; Reefer 0.111–0.118 vs 0.125 / 0.132 / 0.128.

**(a) Permutation test** (`p2a_e2a_permutation.csv`): S{Mar, Jun, Sep} = 0.0228; second best triple (Mar, Jun, Aug) 0.0144; median over 120 triples 0.0007. Rank 1 of 120, **p = 0.0083** (the minimum attainable). Restricted to equal 3-month spacing: rank 1 of 4 (p = 0.25, uninformative with 4 triples); over all 20 equally spaced triples: rank 1, p = 0.05.

**(b) Consistency.** Excess = quarter-end premium minus mean premium of the 7 non-quarter-end months (`p2a_e2b_consistency.csv`):
| equipment | Mar | Jun | Sep |
|---|---|---|---|
| Flatbed | +0.035 (z 9.3) | +0.032 (z 8.7) | +0.029 (z 5.8) |
| Reefer | +0.010 (z 2.3) | +0.017 (z 4.2) | +0.013 (z 3.4) |
All six positive. In-month profile (`p2a_e2b_in_month_profile.csv`, `p2a_e2b_ramp.csv`; premium in days 22–31 minus days 1–7): Flatbed +0.038 (z 3.7) / +0.042 (z 4.1) / +0.056 (z 4.5) for Mar / Jun / Sep, monotone in all three; non-quarter-end months +0.003. **The Flatbed ramp is present in all three quarter-ends. The Reefer ramp is weak (+0.009 z 1.0, +0.028 z 2.2, +0.013 z 1.4) and is present only on average.** No ramp is used in any case.

**(c) Leave-one-quarter-end-out** (incumbent trained strictly before month q, scored on month q; premium from the other two quarter-ends minus the 7 other months; `p2a_e2c_loo_paired.csv`). MAE difference vs λ = 0 (all rows):
| λ | pooled (Mar+Jun+Sep) | Mar | Jun | Sep |
|---|---|---|---|---|
| 0.25 | −4.20 [−5.15, −3.05] | −5.16 | −5.02 | −2.34 [−4.82, −0.23] |
| 0.50 | **−8.03 [−10.19, −5.45]** | −10.14 | −10.03 | −3.71 [−9.20, +0.85] |
| 0.75 | −11.39 [−15.07, −7.14] | −14.81 | −14.95 | −4.06 [−12.88, +3.09] |
| 1.00 | −14.20 [−19.51, −8.18] | −19.01 | −19.67 | −3.42 [−15.58, +6.18] |
Held-out premiums (Flatbed/Reefer) were 0.030/0.015 (Mar), 0.032/0.012 (Jun), 0.034/0.014 (Sep) against observed excesses of 0.035/0.010, 0.032/0.017, 0.029/0.013. Caveats: the CIs for single months are very narrow because the effect is a near-deterministic multiplicative shift measured on four to five weeks; the September result (the only month with a base model trained on several months) is the more realistic one and its CI includes zero for λ ≥ 0.5. The loss is also steeper in λ for Mar/Jun because the base model there is trained on only 2 or 5 months and under-predicts more.

**(d) Decision**: p ≤ 0.05 ✔ [corrected 3E] (applied to the unadjusted post-hoc p = 1/120; selection-adjusted readings 0.0332 and 0.166); same sign for Flatbed and Reefer and in all three quarter-ends ✔ (all six positive); LOO λ = 0.5 improves pooled MAE with a CI excluding zero ✔. **ADOPT**: λ = the LOO minimiser among {0.25, 0.5} = 0.5 (hard cap 0.5), uniform across the month, no ramp, December rows only, Flatbed (+0.0319 log points) and Reefer (+0.0137) only. Never applied to November, Dry Van or the December chart (Dry Van). Enforced by `src/qe.py::apply_quarter_end` and tested. The December quarter-end overlaps Christmas week, so this cannot be validated for December itself. Verdict file: `reports/tables/p2a_qe_adopted.json`.

## E3: city-feature challengers
`p2a_e3_*`. **J**: joint ridge on city + lane membership. **N**: incumbent + nearest-known-city fallback.
| challenger | pooled | common | mix | new | holdout origins better (mix) |
|---|---|---|---|---|---|
| J | −0.12 [−0.27, +0.04] | +0.05 [−0.18, +0.29] | +0.01 [−0.20, +0.23] | −0.42 [−0.55, −0.27] | 2 of 3 (R4 +0.34, R5 −0.11, R6 −0.19) |
| N (150 km) | 0.00 | 0.00 | −0.015 [−0.043, +0.020] | −0.13 [−0.35, +0.17] | 2 of 3 (R4 +0.02, R5 −0.05, R6 −0.02) |
**N threshold** (`p2a_e3_threshold_by_distance_bin.csv`, from the 30 holdout fits only): nearest-city beats region in the 0–50 km (−1.88 MAE), 50–100 (−0.28) and 100–150 (−0.03) bins, loses in 150–200 (+0.22), then wins again in 200–250 (−7.2) and 250–350, loses beyond 450. The rule "largest distance of an unbroken run" gives 150 km. Neither J nor N has a mix CI that excludes zero in their favour, so **the incumbent city features are kept and the area is closed**. J ties the incumbent (the two-stage statistics already extract what the joint fit does). Caveat (A42): the threshold was chosen on the same holdout repeats used to test N, so N's test is optimistic; it failed anyway.

## E4: residual diagnostics
**(a) Residual LightGBM** (`p2a_e4a_*`; 3–32 trees chosen by nested time CV: 32/27/28/6/12/26 at R1..R6): worse than the log-linear incumbent at all six origins (+7.6/+3.4/+3.4/+0.3/+2.9/+7.4), pooled +4.16 [+3.35, +5.00], common +3.50 [+2.36, +4.65]; only the new-city rows improve (−0.60 [−0.72, −0.46]). **REJECT** (improves one scope only). Permutation importance of the residual model (MAE increase when shuffled; R4–R6): log-distance 0.34, lane effect 0.19, weight_abs 0.06, everything else ≤ 0.01. Largest pairwise interaction (Friedman H²): log-distance × weight_abs 0.091; all others ≤ 0.004. Whatever the GBM finds is a distance/weight shape effect, small enough that it does not generalise through time.

**(b) Distance terms** (`p2a_e4b_*`): + (log d)² + equipment × log d, **adopted** by the same rule (pooled and common CIs exclude zero, 6 of 6 origins, new-city rows too): pooled −1.30 [−1.57, −1.03], common −1.85 [−2.06, −1.65], mix −1.91 [−2.12, −1.71], new −2.44 [−2.71, −2.19]; MedAPE common −0.08 [−0.10, −0.06] (pooled MedAPE −0.05 [−0.09, +0.00]); RMSE common −0.54 [−0.73, −0.35]. Per-origin −0.65/−0.69/−0.93/−1.79/−1.83/−1.94. Caution (E4d): the gain comes from ≤150 mi (MAE 23.3 → 18.9) and >2000 mi (293.3 → 282.1); Flatbed (141.8 → 143.8) and 500–1200 mi (+1.7 to +2.0) get slightly worse.

**(c) Outlier predictability** (`p2a_e4c_*`): LightGBM classifier for rate-per-mile > 4, forward chaining, AUC per origin R1..R6 = 0.513 [0.431, 0.601], 0.502 [0.443, 0.541], 0.502 [0.436, 0.567], 0.526 [0.457, 0.584], 0.477 [0.395, 0.539], 0.493 [0.419, 0.559] (55–75 positives per test window). **Outliers remain unpredictable (AUC ≈ 0.5) under a nonlinear learner with all features**, matching Phase 0's logistic result (0.46–0.48). Largest permutation importance: quote_signal +0.004 AUC (noise level).

**(d) Segments** (`p2a_e4d_segments.csv`, figures `p2a_e4d_*.png`; pooled rolling-origin rows). Incumbent → adopted MAE: ≤150 mi 23.3 → 18.9; 150–300 41.0 → 38.2; 300–500 52.6 → 52.7; 500–800 78.7 → 80.4; 800–1200 117.4 → 119.4; 1200–2000 204.7 → 204.5; >2000 293.3 → 282.1. Dry Van 136.1 → 134.7, Flatbed 141.8 → 143.8, Reefer 154.6 → 151.3. Weight bins move by 0.3–2.3 each (all slightly better). By test month: Apr 128.3, May 171.2, Jun 231.0, Jul 134.8, Aug 92.6, Sep 102.1, Oct 107.3 (incumbent): May/Jun are early-origin months with a large under-prediction, Aug–Oct are the regime that Nov–Dec most resembles. Seen vs new-city (holdout) MAE: incumbent 104.0 vs 105.7, adopted 102.1 vs 103.2. **Share of squared error from outliers: 0.90 pooled, 0.93 common, 0.92 on new-city rows** (adopted: 0.899/0.927/0.919): 0.7% of rows carry about 90% of squared error, so RMSE and R² are almost entirely an outlier-luck statistic; MAE excluding outliers is 59.6 (adopted) vs 61.5.

## E5: adopted (candidate) configuration
| component | decision | evidence |
|---|---|---|
| features | day-of-week dummies + log-distance + equipment + weight_abs + weight flags; **+ (log d)² + equipment × log d** (E4b); no market_index | `p1_adopted.json`; `p2a_e4ab_decision.csv` |
| outliers | T0: leave in, L2 | `p2a_e1a_rule_check.csv`, `p2a_e1b_decision_rule.csv` |
| window / level | S0 expanding; no level adaptation | `p2a_e1b_decision_rule.csv` |
| city | shared shrunk city effect (region-mean fallback k=6) + shrunk lane effect, λ by nested time CV | `p2a_e3_decision.csv` |
| family | log-linear; no residual GBM | `p2a_e4ab_decision.csv` |
| quarter-end | λ = 0.5, December rows, Flatbed/Reefer only | `p2a_qe_adopted.json` |
| December chart | calendar-only (day-of-week) | `p1_adopted.json` |
Written to `reports/tables/adopted_config.json`, built by `src/final_model.py` (one fit on all 48,000 labelled rows, origin 2025-11-01).

**Adopted candidate vs the Phase 1 incumbent and Phase 0 B3** (all-row MAE; paired CI; `p2a_headline_paired.csv`):
| scope | B3 | incumbent | adopted | adopted − incumbent | adopted − B3 | incumbent − B3 |
|---|--:|--:|--:|---|---|---|
| pooled R1–R6 | 150.91 | 141.80 | 140.50 | −1.30 [−1.57, −1.03] | −10.41 [−12.70, −7.96] | −9.11 [−11.18, −6.96] |
| common R4–R6 | 117.55 | 103.75 | 101.89 | −1.85 [−2.06, −1.65] | −15.66 [−17.05, −14.00] | −13.81 [−15.12, −12.27] |
| validation-mix | 117.65 | 104.18 | 102.27 | −1.91 [−2.12, −1.71] | −15.38 [−16.77, −13.72] | −13.47 [−14.77, −11.95] |
| new-city rows | 116.59 | 105.67 | 103.24 | −2.44 [−2.71, −2.19] | −13.36 [−14.63, −11.93] | −10.92 [−12.17, −9.57] |
MedAPE (common): B3 2.57, incumbent 1.82, adopted 1.74. RMSE (common): 627.2 / 624.0 / 623.5 (RMSE is ~90% outlier error, so differences are small). The quarter-end term does not enter these scores: it applies to December only and is supported by the leave-one-out test above.

Candidate outputs: `outputs/candidate/validation_predictions.csv`, `outputs/candidate/december_chart_inputs.csv`, `outputs/candidate/scorer_results/` (score.py passes: 12,000 predictions and 31 December rows validated), figure `reports/figures/december_with_band.png`.

**December levels are persistence-based.** The December predictions use only day-of-week effects and the level of the training data (the weekly sawtooth, about $817–$835 for the Dry Van reference shipment). Holiday and year-end effects cannot be learned from January–October, and market_index is not used. The level band (E1c) is the honest uncertainty: −3.3% to +7.4% at ±2 sd. [corrected 3E] SUPERSEDED: the band actually drawn is the symmetric Phase 2C band, ±2 × RMS = ±6.08% (RMS 3.04%), described as a historical 2-month persistence error, not a forecast interval.

## Surprises, inconclusive items, open questions
1. **Level adaptation hurts where the Nov–Dec forecast lives.** It wins massively at R1–R3 (−14 to −26 MAE) and loses at R4/R5 (+4 to +15), because the weighted recent residual over-predicts once rates stop rising. Pre-registered rule: not adopted. What would happen if rates in Nov–Dec rise or fall is exactly the −5% to +1% level range in E1c; the expanding mean is the least risky choice, not a guarantee.
2. T1/T2 (L1/Huber) beat T0 by about 0.6 MAE with CIs excluding zero on common/mix/new/pooled but fail the pooled MedAPE clause by 0.005–0.008 points. A decision for you whether such a sub-1% gain deserves the extra complexity (not pursued).
3. The nearest-city fallback without a threshold gains −1.5 MAE on all held-out rows (mostly at 200–300 km), but the rule as written picks 150 km, where there is nothing to gain. The rule is conservative by construction; re-specifying it is your call and would be a new search.
4. E4b (distance terms) is adopted by the rule but makes Flatbed (+2.0) and 500–1200 mile lanes (+1.7 to +2.0) slightly worse in the segment view, while helping short and very long lanes. Net pooled gain −1.3 to −1.9 MAE with 6/6 origins better.
5. The quarter-end evidence is post-hoc and suggestive, not strong [corrected 3E]: the triple (Mar, Jun, Sep) was ranked after the fact, p = 1/120 = 0.0083 unadjusted; selection-adjusted readings 0.0332 (selected among the 4 equally spaced triples) and 0.166 (among 20); six of six excesses positive. The term is applied conservatively (lambda = 0.5, December Flatbed/Reefer only). December overlaps Christmas week and a single held-out month (Sep) does not by itself exclude zero at λ = 0.5. λ = 0.5 touches only December Flatbed/Reefer validation rows (2,664 of 12,000 = 22.2%; they are raised by about 1.6% (Flatbed) and 0.7% (Reefer)); it cannot be validated for December. The validation set has no labels, so its effect will only be visible in the final score.
6. Residual GBM rejection does not prove there is no structure; it shows a shallow, regularised GBM on in-sample residuals does not transfer through time. [corrected 3E] With out-of-fold effects a residual GBM does help (B2 vs candidate-final: mix -2.61). Phase 1 already showed LightGBM on the raw features loses to the log-linear model.
7. Outliers are ~90% of squared error. RMSE/R² comparisons between candidates mostly measure which outliers fall in a window; the MAE/MedAPE metrics are the stable ones.
8. All Phase 2A results are CANDIDATE: the blind-rebuild check of Phase 1 is separate and may change the incumbent. [corrected 3E] historical: the blind-rebuild checks have since passed with notes (assumptions A59-A62) and the model was frozen as candidate-final.
