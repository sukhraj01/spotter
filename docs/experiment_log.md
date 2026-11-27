> **Corrected in the release branch (Phase 3E).** Statements that were wrong, stale or imprecise are corrected in place and marked `[corrected 3E]`; the before/after text of every edit is in `docs/p3e_corrections_log.md`. Everything else in this file is unchanged. Script names: `scripts/predict.sh` now produces candidate-v3; the candidate-final scripts that older reports call `predict.sh` and `run_all.sh` are `scripts/predict_candidate_final.sh` and `scripts/run_all_through_2c.sh` (`scripts/run_all.sh` now runs every phase).

# Experiment log (Phase 0)

| id | hypothesis | change | result | decision |
|----|-----------|--------|--------|----------|
| E01 | Random K-fold overstates performance vs time folds | B0-B3 on folds A/B/C vs random 5-fold (seed 42) | Time-vs-random MAE gap: B0 -4.5%, B1 +8.4%, B2 +8.0%, B3 +13.2% (reports/tables/g1_time_vs_random_gap.md) | Keep time folds; gap is modest, so this data has little temporal leakage; the larger risk is unseen cities (E11) |
| E02 | Time-fold scores are stable enough to use | Spread of baseline MAE over A/B/C | B and C agree (B3 MAE 122.1 / 119.1, B1 138.1 / 138.3, identical rank order); A is worse (B3 203.9) because train is only Jan-Apr | Use B and C as primary; treat A as small-train stress test |
| E03 | Lane median beats equip x distance-bucket median | B2 vs B1 | B2 worse on every fold (fold C MAE 194.1 vs 138.3) and on random folds | Lane median alone is noisy (median 10 rows/lane); no lane features without shrinkage |
| E04 | Ridge on logs beats bucket medians | B3 vs B1 | Fold C MAE 119.1 vs 138.3; MedAPE 2.51 vs 3.27 | B3 = best baseline; used for tracer |
| E05 | weight_abs is the right treatment of negative weights | B3: no weight / raw signed / weight_abs / weight_abs+flags | Mean MAE over A,B,C: 159.2 / 149.8 / 148.4 / 148.2 | Keep weight_abs; flags add ~0.1% (negligible) |
| E06 | Weight-missing, negative, market_index-missing flags carry signal | OLS log(rpm) ~ eq x bucket cell + flag (HC3) | p = 0.17-0.96, effects ~-1% to +0.1% (all non-significant) | Flags are not informative; keep for audit only |
| E07 | Cap flag carries signal beyond weight | Same OLS with/without weight_abs | Raw +3.7%; conditional on weight_abs -1.7% (p<0.001) | Marginal; keep flag, revisit in Phase 1 |
| E08 | rpm>4 rows are a constant-factor contamination | ratio posted/B1 for 340 flagged rows | ratio 2.12-5.42, median 3.37, not constant (CV 0.23); non-flagged rows all <=1.28, so rpm>4 separates perfectly | Characterised only. No treatment decided |
| E09 | Outlier status is predictable | Logit and HGB, 5-fold CV AUC; forward-in-time AUC | 0.478 / 0.470 / 0.464 (below chance) | Outliers behave like random label noise |
| E10 | market_index and quote_signal are informative | Variance decomposition, correlations vs B1 residual | MI 97.8% between-date variance, daily-mean corr with residual 0.67; QS corr 0.035 (R2 0.1%) | MI = real date-level signal; QS = mostly noise |
| E11 | Validation resembles train | Adversarial AUC (no date); lane/city audit | AUC 0.87 (0.75 w/o MI, 0.57 w/o MI+QS, 0.51 for distance/equipment/weight only); 8 cities absent from train = 12.06% of rows | Biggest shift is new cities; time folds do not test this |
| E12 | Tracer bullet | B3 -> validation + December -> score.py | scorer passes; December chart is a flat 842.47 (B3 does not use date) [corrected 3E] superseded: the tracer was refreshed in Phase 1, December line now 816.56 to 834.90 | Replace in later phases |


## Phase 1 decisions (hand-written; all numbers in reports/tables, CIs are paired week-block bootstrap)
| id | hypothesis | change | result | decision |
|----|-----------|--------|--------|----------|
| E13 | Ruler reproduces Phase 0 | B3 through harness | A/B/C MAE 203.89 / 122.13 / 119.10, identical to Phase 0 | Harness trusted |
| E14 | Ratio rule == rpm>4 | label/B1 > 1.6, B1 on training window | 0 disagreements at every origin and on all 48,000 rows | Rule is a drop-in |
| E15 | slow component helps | M1 slow vs M0 (T3) | common +33.5 MAE [+12.0, +52.7] WORSE; helps R1-R3, hurts R5/R6 (+40, +72); coef 0.23-0.40 stable but extrapolates badly | DROP |
| E16 | fast component helps | M2 vs M0 | pooled -0.26 [-1.11, +0.61], common -1.32 [-2.08, -0.40]; worse at R2/R3 (+1.5, +2.9); coef 0.10-0.125 | INCONCLUSIVE |
| E17 | weekly cycle is a calendar effect | M4 day-of-week dummies vs M0 | pooled -1.18 [-1.74, -0.61], common -1.91 [-2.64, -0.91], MedAPE -0.10, RMSE -0.81; 5/6 origins better; beats fast (M2-M4 +0.92 pooled [0.21, 1.72]) and dow+fast (+2.14) | KEEP dow only |
| E18 | naive log MI hurts | M6 | R6 MAE 186.2 vs 124.9 (reproduces the fold-C harm); common +40.1 [+19.9, +57.9] | DROP |
| E19 | centered features differ | M2c/M3c vs trailing | fast_c better than fast (common -0.86 [-1.63, -0.32]); slow_c worse than slow | Secondary only; trailing kept for the rules |
| E20 | December approach | P1b on Jul/Aug/Sep, 14 loads/day proxy | daily MAE market 15.53, calendar 15.35, flat 15.91; no pair significant (calendar-flat -0.56 [-1.33, +0.21]); sawtooth real (ANOVA p=1e-7, amplitude ~$18) | Calendar-only for December |
| E21 | Recency helps | P2 strategies on M4 | S2_hl3m common -4.87 [-9.39, -1.44] under T3, better at 6/6 origins; S3 level-only and k<=2 worse | Candidate, but see E23 |
| E22 | Outlier treatment | P3 T0-T4, log-linear + LightGBM | log-linear common MAE T0 115.52, T1 116.53, T2 116.43, T3 114.57, T4 116.34; T3-T0 -0.95 [-3.73, +2.53], RMSE worse; LightGBM best 115.67 (T2) | T0 (simplest; T3 fails the RMSE clause) |
| E23 | P2 conclusion robust to treatment | S2_hl3m vs S0 under T0-T4 | flips: common +0.25 [-5.13, +4.37] under T0 (pooled -6.05 [-9.68, -2.13]); gain exists only under T3 | S0 (tie -> simpler) |
| E24 | City effects exist and generalise | P4 under S0/T0 | region k6 -7.7 [-8.5, -7.1]; geometry -8.9 [-9.7, -8.2]; shrunk o+d -9.8 [-10.8, -9.0]; symmetric city -10.7 [-11.6, -9.8]; sym+lane best (mix 104.2) | KEEP shared shrunk city effect + shrunk lane effect |
| E25 | Quarter-end premium | P6 side test | flatbed +3.0, reefer +1.3 log-pts in Mar/Jun/Sep; non-QE months within noise (p 0.77, 0.84); held-out Sep MAE -11.2 [-18.0, -5.6] | Report only, not used |

## Phase 2A decisions (hand-written; CANDIDATE until the blind-rebuild check [corrected 3E] blind-rebuild checks since passed; paired week-block bootstrap vs the incumbent unless stated)
| id | hypothesis | change | result | decision |
|----|-----------|--------|--------|----------|
| E26 | Phase 1 treatment ranking (T0 best) holds under S0 (A28) | T0-T4 on the incumbent's components, S0 | common MAE T0 103.75, T1 103.14, T2 103.17, T3 110.16, T4 105.86. T3 vs T0 +6.42 [+4.78, +8.33] (pooled +9.49 [+7.80, +11.14]); T1/T2 -0.6 [-0.9, -0.3] (common) but pooled MedAPE +0.008/+0.005 so the A22 rule fails on pooled | T0 kept. Phase 1 conclusion holds and is stronger under S0. T1/T2 are a marginal (-0.6%) inconclusive alternative |
| E27 | Level adaptation + outlier treatment: challengers beat C0 (non-inferiority) | C1 = T3, C2 = T3 + level (h=8w), C3 = T0 + level (h=8w), S0 | common vs C0: C1 +6.42 [+4.78, +8.33]; C2 +6.38 [-1.29, +13.17]; C3 +4.99 [-4.92, +12.96]. Pooled: C1 +9.49, C2 -0.16 [-4.93, +4.75], C3 -7.83 [-14.86, -0.51]. Worst origin vs C0: C1 +13.5 (R1), C2 +13.1 (R5), C3 +14.7 (R5). Level bias R4/R5: C0 +0.06/+1.07, C3 +2.19/+2.88, C2 +1.19/+1.95 | No challenger meets any of the four conditions. **Keep C0** (`p2a_adopted.json`) |
| E28 | Level adaptation is stable in h | h in {4, 8, 12, 16} for C2, C3 | Common MAE C3: 117.9 / 108.7 / 105.5 / 104.2 (C0 103.75); C2: 117.3 / 110.1 / 108.2 / 107.7. Monotone: the longer the half-life the closer to C0 | Level adaptation never beats the expanding level on the common origins; it only helps the early, rising-rate origins R1-R3 |
| E29 | Level uncertainty of the adopted method | Signed clean-row bias per origin (C0) | n=6: mean -1.89%, sd 2.61, min -5.14 (R2), max +1.07 (R5); R1-R3 -3.3/-5.1/-4.1, R4-R6 +0.06/+1.07/+0.10 | `src/level.py::level_band`; figure `december_with_band.png` |
| E30 | Quarter-end premium is real and usable | Permutation test over 120 triples; consistency; leave-one-quarter-end-out | {Mar, Jun, Sep} rank 1 of 120, S = 0.0228 vs second 0.0144, p = 0.0083 [corrected 3E] post-hoc triple, unadjusted; selection-adjusted readings 0.0332 and 0.166 (equal 3-month spacing: 1 of 4, p = 0.25, informational). All six equipment x quarter-end excesses positive (Flatbed +0.035/+0.032/+0.029, Reefer +0.010/+0.017/+0.013, z 2.3-9.3). Ramp 22-31 minus 1-7: Flatbed +0.038/+0.042/+0.056 (z 3.7-4.5, all three); Reefer +0.009/+0.028/+0.013 (z 1.0/2.2/1.4: weak, not in all three). LOO pooled MAE at lambda 0.25/0.5/0.75/1: -4.20 / -8.03 [-10.19, -5.45] / -11.39 / -14.20; Sep alone at lambda 0.5: -3.71 [-9.20, +0.85] | All conditions met: **ADOPT lambda = 0.5, uniform, December rows only, Flatbed/Reefer only** (`p2a_qe_adopted.json`). Cannot be validated for December itself |
| E31 | Joint ridge (J) beats the two-stage shrunk city/lane statistics | Joint ridge on city + lane membership, nested-CV penalties | mix +0.01 [-0.20, +0.23]; common +0.05 [-0.18, +0.29]; new -0.42 [-0.55, -0.27]; better at 2 of 3 holdout origins on mix | Mix CI does not exclude zero: **reject J, keep incumbent** |
| E32 | Nearest-known-city fallback (N) beats the region fallback | Threshold from holdouts: 150 km (bins 0-50, 50-100, 100-150 better; 150-200 worse) | mix -0.015 [-0.043, +0.020]; new -0.13 [-0.35, +0.17]; better at 2 of 3 origins | **Reject N, close the city area.** Note: unthresholded nearest fallback gains -1.5 MAE on all held-out rows, concentrated at 200-300 km (A42) |
| E33 | Residual structure left for a shallow GBM | ResidualGBM on incumbent residuals (3-32 trees by nested CV) | common +3.50 [+2.36, +4.65] worse; pooled +4.16; worse at 6 of 6 origins; new rows -0.60 [-0.72, -0.46] (better). Importance: log-distance, lane, weight; top interaction log-distance x weight (H2 0.09) | **Reject** (hurts; helps only new-city rows) [corrected 3E] QUALIFIED: holds only for in-sample residuals; with out-of-fold effects and nested early stopping a residual GBM helps (B2 vs candidate-final: mix -2.61; K5 vs C3b alone: mix -1.71) |
| E34 | Distance is non-linear / equipment-specific | + (log d)^2 + equipment x log d | pooled -1.30 [-1.57, -1.03]; common -1.85 [-2.06, -1.65]; mix -1.91 [-2.12, -1.71]; new -2.44 [-2.71, -2.19]; better at 6 of 6 origins; MedAPE common -0.08 [-0.10, -0.06] | **ADOPT** (E4b). Gains at <=150 mi (MAE 23.3 -> 18.9) and >2000 mi (293 -> 282); Flatbed +2.0, 500-1200 mi +1.7-2.0 worse |
| E35 | Outliers predictable by a nonlinear model | LightGBM classifier, forward chaining R1-R6 | AUC 0.513 / 0.502 / 0.502 / 0.526 / 0.477 / 0.493 (mean 0.502); every CI contains 0.5; top permutation importance quote_signal +0.004 | Outliers remain unpredictable, now under a stronger test |
| E36 | Where is the error | Segments of incumbent and adopted candidate | Outliers = 90-93% of squared error (pooled 0.899, common 0.927, new-city 0.919). Error is dominated by month/level: Jun MAE 230, May 171 (early origins, rising rates) vs Aug 91, Sep 100 | Informational |
| E37 | Candidate final model | `src/final_model.py`, `scripts/predict.sh`, `scripts/run_all.sh` [corrected 3E] (candidate-final's scripts, now `scripts/predict_candidate_final.sh` and `scripts/run_all_through_2c.sh`) | adopted = incumbent + distance terms; vs incumbent common -1.85, mix -1.91, new -2.44; vs B3 common -15.66 [-17.05, -14.00], mix -15.38 [-16.77, -13.72], new -13.36 [-14.63, -11.93] | CANDIDATE; pending the blind-rebuild check [corrected 3E] blind-rebuild check passed with notes (assumptions A59-A62); frozen as candidate-final, superseded by candidate-v3 |

## Phase 2C decisions (hand-written; numbers in reports/tables/p2c_*, details in reports/phase2c_findings.md; paired week-block bootstrap)
| id | hypothesis | change | result | decision |
|----|-----------|--------|--------|----------|
| E38 | The arbitrary city ordering fed to KMeans moves the region partition and the predictions (blind-rebuild note D5) | 50 random orderings + sorted + appearance order; n_init 1/10/50; full candidate refit per ordering | Mean ARI between orderings 0.75 / 0.88 / 0.95 (n_init 1 / 10 / 50); appearance vs sorted 0.88 at n_init=10 (the blind rebuild's number); a validation prediction moves by $1.01 on average between two orderings at n_init=10 (about 1% of the MAE), 2% of rows move by more than 0.5%; at n_init=10 Jackson and San Diego (two of the rebuild's three) are stable across orderings, Laredo splits 56/44; every new city is unstable at n_init=1 | Real but small; fix it |
| E39 | A deterministic or bagged partition is non-inferior and removes the dependence | F1 sorted n_init=50; F2a 20 bagged partitions k=6; F2b 10+10 at k=6/8 | F1 mix -0.007 [-0.012, -0.002], pooled/common 0.00; F2a mix -0.17 [-0.25, -0.11] vs candidate, cross-partition spread -65%; F2b mix -0.15 [-0.21, -0.11], spread -63%; pooled MAE 140.400 vs 140.414 | ADOPT F2a (lower pooled MAE of the two that qualify under the rule; the difference is noise) |
| E40 | Natural cubic spline of log-distance fixes the E4b harm on 500-1200 mi | S1a (equipment intercept), S1b (+ equipment x log d), 98.75% CIs | worse than the candidate: common +1.32 / +1.43; 500-1200 mi segment worse than the incumbent without terms | REJECT both |
| E41 | Region x equipment dummies | S2 | common +3.80 (98.75% CI excludes zero against), 1 of 6 origins better | REJECT |
| E42 | Day-of-week x equipment dummies | S3 | common +0.27 [+0.15, +0.38], 2 of 6 origins | REJECT |
| E43 | Weight x equipment terms | S4 | common +0.003 [-0.017, +0.023]; null | REJECT |
| E44 | Combination of adopted families | none adopted | not run | Candidate unchanged |
| E45 | Symmetric December band, blind-rebuild notes documented, freeze | +-1/2 x RMS(6 origin errors) = 3.04%; README/assumptions D2-D4; rebuilt outputs; run_all end to end; tag candidate-final | see reports/phase2c_findings.md | Frozen |

## Phase 1 machine-generated results (every experiment run through the harness; paired CIs are in reports/tables/p*_paired*.csv)
<!-- P1-AUTO-START -->
| experiment | description | common MAE | common MedAPE | mix MAE | new-city MAE | pooled MAE (feasible origins) |
|---|---|--:|--:|--:|--:|--:|
| B3_ref | Phase 0 B3 through the harness | 117.55 | 2.566 | 117.65 | 116.59 | 150.91 |
| P1_M0_none | M0: logd+equip+weight+flags, ratio-rule train | 121.35 | 2.711 | 121.45 | 120.94 | 159.71 |
| P1_M1_slow | M1: + slow (trailing 28d) | 154.86 | 3.973 | 154.95 | 152.92 | 140.84 |
| P1_M1c_slow_centered | M1c: + slow centered | 170.02 | 4.715 | 170.13 | 168.89 | 150.56 |
| P1_M2_fast | M2: + fast (log MI - trailing 7d) | 120.03 | 2.635 | 120.13 | 119.73 | 159.45 |
| P1_M2c_fast_centered | M2c: + fast centered | 119.16 | 2.612 | 119.26 | 118.73 | 158.19 |
| P1_M3_slow_fast | M3: + slow + fast | 154.43 | 3.971 | 154.52 | 152.42 | 140.14 |
| P1_M3c_slow_fast_centered | M3c: + slow_c + fast_c | 168.81 | 4.686 | 168.92 | 167.71 | 149.36 |
| P1_M4_dow | M4: + day-of-week dummies | 119.44 | 2.614 | 119.54 | 119.02 | 158.53 |
| P1_M5_dow_fast | M5: + dow + fast | 119.70 | 2.625 | 119.81 | 119.41 | 160.67 |
| P1_M6_logmi | M6: + raw log MI_d (naive) | 161.48 | 4.337 | 161.58 | 160.52 | 146.51 |
| P2_M0_S0 | M0 + S0 | 121.35 | 2.711 | 121.45 | 120.94 | 159.71 |
| P2_M0_S1_k1m | M0 + S1_k1m | 135.77 | 3.233 | 135.81 | 134.00 | 140.94 |
| P2_M0_S1_k2m | M0 + S1_k2m | 128.24 | 2.959 | 128.32 | 125.57 | 143.92 |
| P2_M0_S1_k3m | M0 + S1_k3m | 121.66 | 2.716 | 121.75 | 118.99 | 149.63 |
| P2_M0_S1_k4m | M0 + S1_k4m | 118.27 | 2.593 | 118.36 | 116.03 | 150.89 |
| P2_M0_S1_k6m | M0 + S1_k6m | 117.91 | 2.573 | 118.02 | 117.21 | 117.91 |
| P2_M0_S2_hl1m | M0 + S2_hl1m | 121.82 | 2.706 | 121.90 | 119.61 | 143.01 |
| P2_M0_S2_hl2m | M0 + S2_hl2m | 117.04 | 2.544 | 117.13 | 115.35 | 147.86 |
| P2_M0_S2_hl3m | M0 + S2_hl3m | 116.62 | 2.533 | 116.71 | 115.31 | 150.66 |
| P2_M0_S2_hl4m | M0 + S2_hl4m | 116.97 | 2.549 | 117.06 | 115.85 | 152.44 |
| P2_M0_S2_hl6m | M0 + S2_hl6m | 117.83 | 2.585 | 117.93 | 116.93 | 154.53 |
| P2_M0_S3_ewhl2w | M0 + S3_ewhl2w | 130.33 | 3.036 | 130.37 | 128.23 | 138.73 |
| P2_M0_S3_ewhl4w | M0 + S3_ewhl4w | 122.32 | 2.726 | 122.39 | 119.98 | 142.42 |
| P2_M0_S3_ewhl8w | M0 + S3_ewhl8w | 117.18 | 2.551 | 117.27 | 115.36 | 147.36 |
| P2_M0_S3_last12w | M0 + S3_last12w | 122.52 | 2.751 | 122.61 | 119.73 | 148.21 |
| P2_M0_S3_last2w | M0 + S3_last2w | 139.66 | 3.347 | 139.65 | 138.10 | 136.78 |
| P2_M0_S3_last4w | M0 + S3_last4w | 135.82 | 3.262 | 135.83 | 133.91 | 140.47 |
| P2_M0_S3_last8w | M0 + S3_last8w | 129.81 | 3.032 | 129.88 | 127.02 | 143.41 |
| P2_M4_S0 | M4 + S0 | 119.44 | 2.614 | 119.54 | 119.02 | 158.53 |
| P2_M4_S1_k1m | M4 + S1_k1m | 135.06 | 3.196 | 135.10 | 133.33 | 140.01 |
| P2_M4_S1_k2m | M4 + S1_k2m | 127.24 | 2.922 | 127.30 | 124.38 | 142.87 |
| P2_M4_S1_k3m | M4 + S1_k3m | 120.04 | 2.667 | 120.12 | 117.17 | 148.42 |
| P2_M4_S1_k4m | M4 + S1_k4m | 116.30 | 2.529 | 116.39 | 113.90 | 149.54 |
| P2_M4_S1_k6m | M4 + S1_k6m | 115.78 | 2.499 | 115.89 | 115.02 | 115.78 |
| P2_M4_S2_hl1m | M4 + S2_hl1m | 120.20 | 2.646 | 120.27 | 117.84 | 141.84 |
| P2_M4_S2_hl2m | M4 + S2_hl2m | 115.05 | 2.489 | 115.14 | 113.26 | 146.57 |
| P2_M4_S2_hl3m | M4 + S2_hl3m | 114.57 | 2.451 | 114.66 | 113.17 | 149.37 |
| P2_M4_S2_hl4m | M4 + S2_hl4m | 114.91 | 2.468 | 115.01 | 113.76 | 151.16 |
| P2_M4_S2_hl6m | M4 + S2_hl6m | 115.78 | 2.492 | 115.88 | 114.87 | 153.26 |
| P2_M4_S3_ewhl2w | M4 + S3_ewhl2w | 128.98 | 2.989 | 129.01 | 126.84 | 137.52 |
| P2_M4_S3_ewhl4w | M4 + S3_ewhl4w | 120.53 | 2.677 | 120.59 | 118.09 | 141.10 |
| P2_M4_S3_ewhl8w | M4 + S3_ewhl8w | 115.12 | 2.488 | 115.21 | 113.20 | 145.99 |
| P2_M4_S3_last12w | M4 + S3_last12w | 120.77 | 2.706 | 120.85 | 117.83 | 146.95 |
| P2_M4_S3_last2w | M4 + S3_last2w | 138.42 | 3.322 | 138.40 | 136.84 | 135.51 |
| P2_M4_S3_last4w | M4 + S3_last4w | 134.55 | 3.226 | 134.56 | 132.60 | 139.30 |
| P2_M4_S3_last8w | M4 + S3_last8w | 128.33 | 2.984 | 128.39 | 125.44 | 142.21 |
| P3_lgbm_T0 | lgbm T0 window=S2_hl3m | 122.04 | 2.712 | 122.36 | 121.51 | 147.11 |
| P3_lgbm_T1 | lgbm T1 window=S2_hl3m | 117.96 | 2.572 | 118.17 | 116.23 | 141.87 |
| P3_lgbm_T2 | lgbm T2 window=S2_hl3m | 115.67 | 2.502 | 115.88 | 114.28 | 140.66 |
| P3_lgbm_T3 | lgbm T3 window=S2_hl3m | 117.10 | 2.539 | 117.37 | 116.92 | 150.08 |
| P3_lgbm_T4 | lgbm T4 window=S2_hl3m | 117.65 | 2.564 | 117.87 | 116.20 | 142.03 |
| P3_loglin_T0 | loglin T0 window=S2_hl3m | 115.52 | 2.497 | 115.61 | 113.42 | 143.40 |
| P3_loglin_T1 | loglin T1 window=S2_hl3m | 116.53 | 2.538 | 116.62 | 114.12 | 141.94 |
| P3_loglin_T2 | loglin T2 window=S2_hl3m | 116.43 | 2.538 | 116.51 | 114.04 | 142.47 |
| P3_loglin_T3 | loglin T3 window=S2_hl3m | 114.57 | 2.451 | 114.66 | 113.17 | 149.37 |
| P3_loglin_T4 | loglin T4 window=S2_hl3m | 116.34 | 2.529 | 116.43 | 113.96 | 142.08 |
| P3rob_P1_M0_T0 | P3rob_P1_M0_T0 | 117.32 | 2.548 | 117.42 | 116.40 | 150.74 |
| P3rob_P1_M0_T1 | P3rob_P1_M0_T1 | 116.79 | 2.538 | 116.89 | 115.72 | 149.90 |
| P3rob_P1_M0_T2 | P3rob_P1_M0_T2 | 116.67 | 2.539 | 116.77 | 115.56 | 149.77 |
| P3rob_P1_M0_T3 | P3rob_P1_M0_T3 | 121.35 | 2.711 | 121.45 | 120.94 | 159.71 |
| P3rob_P1_M0_T4 | P3rob_P1_M0_T4 | 116.91 | 2.547 | 117.00 | 115.84 | 150.26 |
| P3rob_P1_M1_T0 | P3rob_P1_M1_T0 | 145.87 | 3.618 | 145.95 | 143.90 | 136.45 |
| P3rob_P1_M1_T1 | P3rob_P1_M1_T1 | 144.67 | 3.588 | 144.75 | 142.64 | 136.93 |
| P3rob_P1_M1_T2 | P3rob_P1_M1_T2 | 144.81 | 3.595 | 144.89 | 142.79 | 137.23 |
| P3rob_P1_M1_T3 | P3rob_P1_M1_T3 | 154.86 | 3.973 | 154.95 | 152.92 | 140.84 |
| P3rob_P1_M1_T4 | P3rob_P1_M1_T4 | 144.94 | 3.600 | 145.01 | 142.89 | 137.06 |
| P3rob_P1_M2_T0 | P3rob_P1_M2_T0 | 115.37 | 2.464 | 115.47 | 114.53 | 150.10 |
| P3rob_P1_M2_T1 | P3rob_P1_M2_T1 | 114.77 | 2.447 | 114.88 | 113.82 | 149.28 |
| P3rob_P1_M2_T2 | P3rob_P1_M2_T2 | 114.80 | 2.450 | 114.90 | 113.81 | 149.28 |
| P3rob_P1_M2_T3 | P3rob_P1_M2_T3 | 120.03 | 2.635 | 120.13 | 119.73 | 159.45 |
| P3rob_P1_M2_T4 | P3rob_P1_M2_T4 | 114.92 | 2.455 | 115.02 | 113.99 | 149.68 |
| P3rob_P1_M4_T0 | P3rob_P1_M4_T0 | 115.27 | 2.471 | 115.37 | 114.32 | 149.45 |
| P3rob_P1_M4_T1 | P3rob_P1_M4_T1 | 114.49 | 2.452 | 114.59 | 113.41 | 148.53 |
| P3rob_P1_M4_T2 | P3rob_P1_M4_T2 | 114.53 | 2.456 | 114.62 | 113.40 | 148.35 |
| P3rob_P1_M4_T3 | P3rob_P1_M4_T3 | 119.44 | 2.614 | 119.54 | 119.02 | 158.53 |
| P3rob_P1_M4_T4 | P3rob_P1_M4_T4 | 114.62 | 2.456 | 114.72 | 113.55 | 148.89 |
| P3rob_P1_M5_T0 | P3rob_P1_M5_T0 | 115.45 | 2.471 | 115.57 | 114.65 | 151.66 |
| P3rob_P1_M5_T1 | P3rob_P1_M5_T1 | 114.78 | 2.451 | 114.89 | 113.88 | 151.25 |
| P3rob_P1_M5_T2 | P3rob_P1_M5_T2 | 114.62 | 2.447 | 114.72 | 113.61 | 150.63 |
| P3rob_P1_M5_T3 | P3rob_P1_M5_T3 | 119.70 | 2.625 | 119.81 | 119.41 | 160.67 |
| P3rob_P1_M5_T4 | P3rob_P1_M5_T4 | 114.99 | 2.461 | 115.09 | 114.07 | 151.63 |
| P3rob_P2_S0_T0 | P3rob_P2_S0_T0 | 115.27 | 2.471 | 115.37 | 114.32 | 149.45 |
| P3rob_P2_S0_T1 | P3rob_P2_S0_T1 | 114.49 | 2.452 | 114.59 | 113.41 | 148.53 |
| P3rob_P2_S0_T2 | P3rob_P2_S0_T2 | 114.53 | 2.456 | 114.62 | 113.40 | 148.35 |
| P3rob_P2_S0_T3 | P3rob_P2_S0_T3 | 119.44 | 2.614 | 119.54 | 119.02 | 158.53 |
| P3rob_P2_S0_T4 | P3rob_P2_S0_T4 | 114.62 | 2.456 | 114.72 | 113.55 | 148.89 |
| P3rob_P2_S2_hl3m_T0 | P3rob_P2_S2_hl3m_T0 | 115.52 | 2.497 | 115.61 | 113.42 | 143.40 |
| P3rob_P2_S2_hl3m_T1 | P3rob_P2_S2_hl3m_T1 | 116.53 | 2.538 | 116.62 | 114.12 | 141.94 |
| P3rob_P2_S2_hl3m_T2 | P3rob_P2_S2_hl3m_T2 | 116.43 | 2.538 | 116.51 | 114.04 | 142.47 |
| P3rob_P2_S2_hl3m_T3 | P3rob_P2_S2_hl3m_T3 | 114.57 | 2.451 | 114.66 | 113.17 | 149.37 |
| P3rob_P2_S2_hl3m_T4 | P3rob_P2_S2_hl3m_T4 | 116.34 | 2.529 | 116.43 | 113.96 | 142.08 |
| P4X_geo_sym | geometry + symmetric shrunk city | 105.01 | 1.826 | 105.30 | 105.66 | 143.68 |
| P4X_geo_sym_lane | geometry + symmetric shrunk city + lane | 104.26 | 1.809 | 104.65 | 105.66 | 143.19 |
| P4X_sym_lane | symmetric shrunk city + lane (k=6) | 103.75 | 1.819 | 104.18 | 105.67 | 141.80 |
| P4_a_none | no city features | 115.27 | 2.471 | 115.37 | 114.32 | 149.45 |
| P4_b_region4 | region one-hots k=4 | 109.56 | 2.074 | 109.68 | 109.35 | 145.28 |
| P4_b_region6 | region one-hots k=6 | 107.48 | 1.951 | 107.64 | 107.41 | 144.01 |
| P4_b_region8 | region one-hots k=8 | 107.41 | 1.961 | 107.53 | 106.98 | 143.82 |
| P4_c_geo | coordinate geometry | 106.41 | 1.957 | 106.52 | 105.54 | 142.85 |
| P4_d_od_k4 | (d) shrunk o+d, region fallback k=4 | 105.00 | 1.858 | 105.43 | 107.04 | 142.41 |
| P4_d_od_k8 | (d) shrunk o+d, region fallback k=8 | 105.23 | 1.872 | 105.51 | 106.09 | 142.56 |
| P4_e_od_lane | (e) shrunk o+d + shrunk lane (k=6) | 104.56 | 1.834 | 104.95 | 106.24 | 142.26 |
| P4_x_dest | shrunk destination effects only | 112.86 | 2.241 | 113.04 | 112.22 | 147.75 |
| P4_x_lane | shrunk lane effects only | 111.68 | 2.211 | 112.22 | 114.32 | 147.23 |
| P4_x_origin | shrunk origin effects only | 112.06 | 2.217 | 112.27 | 111.67 | 146.67 |
| P4_x_origin_dest_k6 | shrunk origin+destination (k=6) | 105.25 | 1.860 | 105.55 | 106.24 | 142.65 |
| P4_x_symmetric | one shared city effect for both ends | 104.34 | 1.837 | 104.70 | 105.67 | 142.16 |
<!-- P1-AUTO-END -->


## Phase 2A machine-generated results (candidate; paired CIs in reports/tables/p2a_*paired*.csv)
<!-- P2A-AUTO-START -->
| experiment | description | common MAE | common MedAPE | mix MAE | new-city MAE | pooled MAE |
|---|---|--:|--:|--:|--:|--:|
| P2A_C0 | C0 = incumbent: dow + shared shrunk city + lane, S0, T0 | 103.75 | 1.819 | 104.18 | 105.67 | 141.80 |
| P2A_C1 | C1 = T3 (ratio-rule drop), expanding | 110.16 | 1.873 | 110.43 | 110.14 | 151.29 |
| P2A_C2_h12 | C2 = T3 + level adaptation h=12w | 108.21 | 1.916 | 108.06 | 104.53 | 143.67 |
| P2A_C2_h16 | C2 = T3 + level adaptation h=16w | 107.73 | 1.874 | 107.68 | 104.92 | 145.02 |
| P2A_C2_h4 | C2 = T3 + level adaptation h=4w | 117.30 | 2.382 | 116.66 | 109.87 | 138.04 |
| P2A_C2_h8 | C2 = T3 + level adaptation h=8w | 110.13 | 2.038 | 109.80 | 104.98 | 141.63 |
| P2A_C3_h12 | C3 = T0 + level adaptation h=12w | 105.47 | 2.004 | 105.79 | 106.31 | 135.47 |
| P2A_C3_h16 | C3 = T0 + level adaptation h=16w | 104.16 | 1.927 | 104.51 | 105.30 | 136.50 |
| P2A_C3_h4 | C3 = T0 + level adaptation h=4w | 117.88 | 2.546 | 118.02 | 117.63 | 131.19 |
| P2A_C3_h8 | C3 = T0 + level adaptation h=8w | 108.74 | 2.166 | 108.99 | 109.08 | 133.97 |
| P2A_E1a_T1 | E1a incumbent components, treatment T1, S0 | 103.14 | 1.814 | 103.59 | 105.08 | 141.18 |
| P2A_E1a_T2 | E1a incumbent components, treatment T2, S0 | 103.17 | 1.811 | 103.61 | 105.05 | 141.02 |
| P2A_E1a_T3 | E1a incumbent components, treatment T3, S0 | 110.16 | 1.873 | 110.43 | 110.14 | 151.29 |
| P2A_E1a_T4 | E1a incumbent components, treatment T4, S0 | 105.86 | 1.820 | 105.98 | 104.59 | 140.77 |
| P2A_E3_J | E3 challenger J: joint ridge city+lane membership, nested-CV penalties, region fallback | 103.80 | 1.818 | 104.20 | 105.26 | 141.67 |
| P2A_E3_N | E3 challenger N: nearest-known-city fallback within 150 km else region mean | 103.75 | 1.819 | 104.17 | 105.55 | 141.80 |
| P2A_E3_Ninf | E3 N with no threshold (always nearest known city) - used ONLY to choose the threshold | 103.75 | 1.819 | 104.03 | 104.41 | 141.80 |
| P2A_E4a_resgbm | E4a shallow LightGBM on incumbent residuals | 107.25 | 1.892 | 107.23 | 105.08 | 145.96 |
| P2A_E4b_disterms | E4b incumbent + (log d)^2 + equipment x log d | 101.89 | 1.740 | 102.27 | 103.24 | 140.50 |
| P2C_F1 | E6 P2C_F1: {'choice': 'canonical'} | 101.89 | 1.740 | 102.26 | 103.17 | 140.50 |
| P2C_F2a | E6 P2C_F2a: {'choice': 'bagged', 'ks': [6], 'n_per_k': 20, 'n_init': 10} | 101.72 | 1.727 | 102.10 | 103.09 | 140.40 |
| P2C_F2b | E6 P2C_F2b: {'choice': 'bagged', 'ks': [6, 8], 'n_per_k': 10, 'n_init': 10} | 101.77 | 1.733 | 102.12 | 102.86 | 140.41 |
| P2C_INC | incumbent WITHOUT distance terms, E6-adopted partition (reference for the S1 segment check) | 103.70 | 1.815 | 104.13 | 105.55 | 141.77 |
| P2C_S1a | E7 S1a: {'dist_terms': False, 'spline': 'S1a'} | 103.05 | 1.749 | 103.43 | 104.41 | 141.02 |
| P2C_S1b | E7 S1b: {'dist_terms': False, 'spline': 'S1b'} | 103.15 | 1.753 | 103.54 | 104.48 | 141.07 |
| P2C_S2 | E7 S2: {'reg_equip': True} | 105.52 | 1.863 | 105.92 | 106.79 | 142.63 |
| P2C_S3 | E7 S3: {'dow_equip': True} | 101.99 | 1.742 | 102.37 | 103.37 | 140.53 |
| P2C_S4 | E7 S4: {'w_equip': True} | 101.73 | 1.729 | 102.10 | 103.10 | 140.38 |
<!-- P2A-AUTO-END -->


## Phase 2C machine-generated results (paired CIs in reports/tables/p2c_*)
<!-- P2C-AUTO-START -->
| experiment | description | common MAE | common MedAPE | mix MAE | new-city MAE | pooled MAE |
|---|---|--:|--:|--:|--:|--:|
| P2C_F1 | E6 P2C_F1: {'choice': 'canonical'} | 101.89 | 1.740 | 102.26 | 103.17 | 140.50 |
| P2C_F2a | E6 P2C_F2a: {'choice': 'bagged', 'ks': [6], 'n_per_k': 20, 'n_init': 10} | 101.72 | 1.727 | 102.10 | 103.09 | 140.40 |
| P2C_F2b | E6 P2C_F2b: {'choice': 'bagged', 'ks': [6, 8], 'n_per_k': 10, 'n_init': 10} | 101.77 | 1.733 | 102.12 | 102.86 | 140.41 |
| P2C_INC | incumbent WITHOUT distance terms, E6-adopted partition (reference for the S1 segment check) | 103.70 | 1.815 | 104.13 | 105.55 | 141.77 |
| P2C_S1a | E7 S1a: {'dist_terms': False, 'spline': 'S1a'} | 103.05 | 1.749 | 103.43 | 104.41 | 141.02 |
| P2C_S1b | E7 S1b: {'dist_terms': False, 'spline': 'S1b'} | 103.15 | 1.753 | 103.54 | 104.48 | 141.07 |
| P2C_S2 | E7 S2: {'reg_equip': True} | 105.52 | 1.863 | 105.92 | 106.79 | 142.63 |
| P2C_S3 | E7 S3: {'dow_equip': True} | 101.99 | 1.742 | 102.37 | 103.37 | 140.53 |
| P2C_S4 | E7 S4: {'w_equip': True} | 101.73 | 1.729 | 102.10 | 103.10 | 140.38 |
<!-- P2C-AUTO-END -->


## Phase 3B (machine-generated from reports/tables/p3b_*; pre-registration docs/p3b_preregistration.md)
<!-- P3B-AUTO-START -->
| # | what | design | result | decision |
|---|---|---|---|---|
| E46 | Cached FINAL reproduces | re-fit at R6 and R4 rep 0 with both builders | max relative difference 0.0e+00 over 4 fits | Reference trusted |
| E47 | A1 scale sweep (measured) | cached predictions x 0.950..1.050; FINAL, B3, incumbent | MAE-optimal s: FINAL 1.0045 (gain 0.74), B3 1.0065; tables p3b_a1_* | Verification; no change |
| E48 | A2 level-error distribution | empirical / normal / shifted +-1pp | (i) empirical (six origins): E[MAE] 137.2, s* 1.030; (ii) normal(0, historical RMS): E[MAE] 128.5, s* 1.010; (iii-a) empirical +1pp: E[MAE] 127.1, s* 1.020; (iii-b) empirical -1pp: E[MAE] 151.3, s* 1.040 | Policy not changed (owner decision, see open questions) |
| E49 | A3 unthresholded nearest city | inside FINAL | mix MAE -0.12 [-0.18, -0.06] | Informational (not in m) |
| E50 | A4 leave-one-origin-out ablation | remove each adopted component from FINAL | common-scope contribution: E4b distance terms +1.98; F2a bag (vs legacy single partition) +0.17; city+lane effects +12.39; day-of-week +2.47; lane effect +0.19 | All components help on R4-R6; see p3b_a4_* |
| E51 | A5 independent reproduction | separate code path, E1-E3, E7 | 888 cells compared, 39 discrepant (E1a paired vs T0 (95% CI): 7, E1a scores: 32) | See findings |
| E52 | A6 quarter-end sensitivity | lambda grid, validation rows, LOO MAE, adjusted p | observed (triple fixed in advance): rank 1 of 120: p=0.008; selected among the 4 equal-3-month-spacing triples: 4/120: p=0.033; selected among the 20 equally spaced triples: 20/120: p=0.166 | No candidate change |
| E53 | B1 LightGBM, structure + OOF city/lane | family challenger vs FINAL, paired week-block bootstrap | mix MAE +3.38 [+2.20, +4.29]; common +3.28; new +4.36; origins R4/R5/R6 +3.3/+4.2/+2.4; p 0.0001, Holm 0.0022 | rejected (a=False, b=False, c=False, d=False, e=True) |
| E54 | B1c CatBoost, same inputs | family challenger vs FINAL, paired week-block bootstrap | mix MAE +3.20 [+2.18, +4.19]; common +3.08; new +4.10; origins R4/R5/R6 +5.0/+2.7/+1.5; p 0.0001, Holm 0.0022 | rejected (a=False, b=False, c=False, d=False, e=False) |
| E55 | B2 residual LightGBM on FINAL | family challenger vs FINAL, paired week-block bootstrap | mix MAE -2.61 [-2.94, -2.30]; common -2.80; new -1.37; origins R4/R5/R6 -2.5/-2.7/-3.2; p 0.0001, Holm 0.0022 | adopted (a=True, b=True, c=True, d=True, e=True) |
| E56 | B3 inner-fold blend FINAL + best GBM | family challenger vs FINAL, paired week-block bootstrap | mix MAE -2.57 [-2.92, -2.25]; common -2.80; new -1.09; origins R4/R5/R6 -2.5/-2.7/-3.2; p 0.0001, Holm 0.0022 | adopted (a=True, b=True, c=True, d=True, e=True) |
| E57 | B4a L1 base loss (T1) | family challenger vs FINAL, paired week-block bootstrap | mix MAE -0.71 [-1.13, -0.32]; common -0.70; new -0.75; origins R4/R5/R6 -0.6/-0.2/-1.3; p 0.0009, Holm 0.0072 | adopted (a=True, b=True, c=True, d=True, e=True) |
| E58 | B4b Huber base loss (T2) | family challenger vs FINAL, paired week-block bootstrap | mix MAE -0.63 [-1.00, -0.26]; common -0.62; new -0.73; origins R4/R5/R6 -0.6/-0.3/-1.0; p 0.0010, Holm 0.0072 | adopted (a=True, b=True, c=True, d=True, e=True) |
| E59 | B4c quantile base loss, tau inner | family challenger vs FINAL, paired week-block bootstrap | mix MAE +2.61 [-4.34, +7.98]; common +2.71; new +1.81; origins R4/R5/R6 -0.8/+10.3/-1.3; p 0.4297, Holm 0.7347 | rejected (a=False, b=False, c=False, d=True, e=True) |
| E60 | B4d GBM with Huber objective | family challenger vs FINAL, paired week-block bootstrap | mix MAE -2.48 [-3.30, -1.68]; common -2.67; new -1.25; origins R4/R5/R6 -2.6/-2.2/-3.2; p 0.0001, Holm 0.0022 | adopted (a=True, b=True, c=True, d=True, e=True) |
| E61 | B5 empirical-Bayes city/lane | family challenger vs FINAL, paired week-block bootstrap | mix MAE +4.48 [+3.87, +5.06]; common +5.09; new -0.07; origins R4/R5/R6 +5.6/+5.5/+4.2; p 0.0001, Holm 0.0022 | rejected (a=False, b=False, c=False, d=True, e=True) |
| E62 | B6 monotone GBM | family challenger vs FINAL, paired week-block bootstrap | mix MAE +3.81 [+2.42, +4.90]; common +3.74; new +4.65; origins R4/R5/R6 +3.9/+4.0/+3.3; p 0.0001, Holm 0.0022 | rejected (a=False, b=False, c=False, d=False, e=True) |
| E63 | C1a hinge distance tails | family challenger vs FINAL, paired week-block bootstrap | mix MAE +0.07 [-0.05, +0.18]; common +0.03; new +0.33; origins R4/R5/R6 +0.0/+0.1/-0.0; p 0.2449, Holm 0.7347 | rejected (a=False, b=False, c=False, d=False, e=True) |
| E64 | C1b distance x region | family challenger vs FINAL, paired week-block bootstrap | mix MAE +1.23 [+0.75, +1.72]; common +1.26; new +0.81; origins R4/R5/R6 +1.3/+1.5/+1.0; p 0.0001, Holm 0.0022 | rejected (a=False, b=False, c=False, d=False, e=True) |
| E65 | C1c weight hinge | family challenger vs FINAL, paired week-block bootstrap | mix MAE -0.26 [-0.41, -0.10]; common -0.26; new -0.24; origins R4/R5/R6 -0.2/-0.3/-0.3; p 0.0051, Holm 0.0225 | inconclusive (a=True, b=False, c=True, d=True, e=True) |
| E66 | C2a recency-weighted city effects | family challenger vs FINAL, paired week-block bootstrap | mix MAE +0.04 [+0.01, +0.08]; common +0.05; new -0.02; origins R4/R5/R6 +0.1/+0.0/+0.0; p 0.0020, Holm 0.0120 | rejected (a=False, b=False, c=False, d=True, e=True) |
| E67 | C2b city x day-of-week | family challenger vs FINAL, paired week-block bootstrap | mix MAE +0.10 [+0.05, +0.16]; common +0.11; new +0.00; origins R4/R5/R6 +0.3/+0.1/+0.0; p 0.0001, Holm 0.0022 | rejected (a=False, b=False, c=False, d=True, e=True) |
| E68 | C3a recency sample weights (S2) | family challenger vs FINAL, paired week-block bootstrap | mix MAE +5.11 [-4.52, +12.83]; common +5.22; new +4.18; origins R4/R5/R6 +3.7/+14.8/-2.7; p 0.2627, Holm 0.7347 | rejected (a=False, b=False, c=False, d=True, e=True) |
| E69 | C3b Huber-style outlier weights | family challenger vs FINAL, paired week-block bootstrap | mix MAE -3.33 [-3.93, -2.75]; common -3.57; new -1.88; origins R4/R5/R6 -3.0/-3.2/-4.6; p 0.0001, Holm 0.0022 | adopted (a=True, b=True, c=True, d=True, e=True) |
| E70 | C5 quote_signal lagged city aggregate | family challenger vs FINAL, paired week-block bootstrap | mix MAE +14.90 [+7.32, +24.20]; common +16.00; new +8.47; origins R4/R5/R6 +40.6/+6.8/+0.1; p 0.0001, Holm 0.0022 | rejected (a=False, b=False, c=False, d=False, e=False) |
| E71 | C6a level offset: EWMA | family challenger vs FINAL, paired week-block bootstrap | mix MAE +22.85 [+6.24, +38.71]; common +23.14; new +21.85; origins R4/R5/R6 +46.1/+21.1/+1.8; p 0.0045, Holm 0.0225 | rejected (a=False, b=False, c=False, d=False, e=False) |
| E72 | C6b level offset: damped trend | family challenger vs FINAL, paired week-block bootstrap | mix MAE +44.98 [+28.15, +62.25]; common +45.37; new +45.30; origins R4/R5/R6 +104.5/+3.8/+26.5; p 0.0001, Holm 0.0022 | rejected (a=False, b=False, c=False, d=False, e=False) |
| E73 | C6c level offset: median of last k weeks | family challenger vs FINAL, paired week-block bootstrap | mix MAE +31.13 [+14.47, +48.07]; common +31.47; new +30.38; origins R4/R5/R6 +64.0/+19.7/+10.1; p 0.0001, Holm 0.0022 | rejected (a=False, b=False, c=False, d=False, e=False) |
| E74 | C6d level multiplier by nested CV (UI12) | family challenger vs FINAL, paired week-block bootstrap | mix MAE +49.37 [+28.29, +65.81]; common +49.69; new +45.58; origins R4/R5/R6 +43.4/+75.8/+30.2; p 0.0001, Holm 0.0022 | rejected (a=False, b=False, c=False, d=False, e=False) |
<!-- P3B-AUTO-END -->


## Phase 3C (machine-generated from reports/tables/p3c_*; pre-registration docs/p3c_preregistration.md)
<!-- P3C-AUTO-START -->
| # | what | design | result | decision |
|---|---|---|---|---|
| E75 | A2 step (i): T2 at the SAME eps | scikit-learn HuberRegressor vs independent L-BFGS-B vs converged reference, every eps in the grid, R1-R6, structural fit | max |pred diff| sklearn-vs-independent 1.6e-04, vs reference 2.5e-04 (log); objective gap to the reference at most 7.4e-04; sklearn hit max_iter 0 times | Optimisers agree: the optimiser is not the root cause |
| E76 | A2 step (ii): nested-CV choice of eps | each implementation chooses eps by the two inner 28-day blocks | R2 inner-CV MAE(1.35) - MAE(1.1): independent +0.0134; reference +0.0061; sklearn -0.0005; chosen eps R2: sklearn 1.35, independent 1.1, reference 1.1 | ROOT CAUSE: near-tie at R2 flipped by optimiser convergence noise |
| E77 | A2 step (iii): swap optimisers, end to end at R2 | E1a incumbent pipeline, own delta / forced delta | R2 MAE: original 199.737, original+independent optimiser 200.517, independent 200.510; forced eps 1.35: original 199.737 vs independent 199.737; forced 1.1: 200.507 vs 200.510 | Same delta -> same predictions; the 0.77 gap is the delta choice (both valid) |
| E78 | A2 L1 treatments | IRLS (original) vs IRLS (independent) vs exact LAD (HiGHS), structural fit R1-R6 | max |pred diff| original-vs-independent 3.6e-04; sum|r| equal to 1.9e-05; max test-MAE difference orig-vs-ind 0.0041 | L1 gap (<= 0.004) is IRLS stopping noise; NOT the T2 cause (L1 has no delta) |
| E79 | A3 independent C3b vs original C3b | second implementation from the registered spec (src/p3c_indep.py), all R1-R6 + holdout predictions | max |diff| 8.8e-10 USD over 93483 predictions | Both match the registered specification; no bug |
| E80 | A3 reading: R_a centre residual at 0, not at the median | unstated design choice quantified vs candidate-final | mix MAE -3.33 [-3.90, -2.78]; common -3.57; R1..R6 -1.6/-4.2/-6.0/-3.0/-3.2/-4.5 | sensitivity (not in the family) |
| E81 | A3 reading: R_b weights NOT used in the inner CV for lambda | unstated design choice quantified vs candidate-final | mix MAE -2.01 [-2.28, -1.75]; common -2.07; R1..R6 +0.0/-2.4/-4.7/-2.0/-2.4/-1.9 | sensitivity (not in the family) |
| E82 | A3 reading: R_c unweighted region-mean prior | unstated design choice quantified vs candidate-final | mix MAE -3.27 [-3.86, -2.72]; common -3.57; R1..R6 -1.4/-4.2/-6.1/-3.0/-3.2/-4.6 | sensitivity (not in the family) |
| E83 | A3 reading: R_d unweighted centring of the residual | unstated design choice quantified vs candidate-final | mix MAE -3.19 [-4.05, -2.33]; common -3.37; R1..R6 +1.1/-5.0/-10.4/-2.9/-2.1/-5.1 | sensitivity (not in the family) |
| E84 | A3 reading: R_e all four alternatives (a-d) together | unstated design choice quantified vs candidate-final | mix MAE -2.10 [-2.62, -1.64]; common -2.21; R1..R6 +0.9/-3.6/-8.0/-2.2/-2.1/-2.2 | sensitivity (not in the family) |
| E85 | A3 reading: W_s weights in the structural fit only | unstated design choice quantified vs candidate-final | mix MAE -0.70 [-0.96, -0.45]; common -0.69; R1..R6 +0.4/-1.6/-3.3/-0.6/-0.4/-1.0 | sensitivity (not in the family) |
| E86 | A3 reading: W_c weights in city/lane effects only (structure plain L2) | unstated design choice quantified vs candidate-final | mix MAE -2.37 [-2.91, -1.84]; common -2.57; R1..R6 -2.1/-2.9/-3.1/-1.2/-3.0/-3.5 | sensitivity (not in the family) |
| E87 | A4(d) c grid for C3b | c in 0.5, 0.75, 1, 1.345, 2, 3, 5, 10 (independent implementation) | mix MAE vs candidate-final: c=0.5 -0.99; c=0.75 -2.29; c=1 -3.01; c=1.345 -3.33; c=2 -3.21; c=3 -3.26; c=5 -3.10; c=10 -2.30 | plateau for c in [1, 5]; not a spike |
| E88 | A4(a) C3b gain by origin | paired week-block CI per origin | R1 -1.36 [-2.69, -0.21]; R2 -4.15 [-4.80, -3.49]; R3 -6.15 [-6.88, -5.47]; R4 -2.98 [-3.43, -2.48]; R5 -3.16 [-4.22, -2.24]; R6 -4.58 [-5.17, -4.01] | gain at all six origins; R1-R3 secondary |
| E89 | A4(b) seeds and block type | week-block seeds 42/43/7/2024 and day-block 42/7 | mix CI range: [-3.98, -2.75]; all exclude zero: True | robust |
| E90 | A4(c) subgroups (rolling common scope) | equipment, distance band, origin region, label type, month | 24 of 24 subgroup rows improve; CI excludes zero in 22; share of gain on clean-label rows 99.5% | gain is broad; not an outlier-row artefact |
| E91 | K1 C3b + residual GBM (L2) | family challenger vs R = C3b, paired week-block bootstrap (m = 4, Holm per scope) | mix MAE -0.13 [-0.26, -0.01]; common -0.12; new -0.21; R1..R6 -1.2/+0.9/+2.5/+0.0/+0.0/-0.4; Holm mix 0.0924, common 0.1209 | does not clear vs R (a=False, b=False, c=True, d=False, e=True, f=False, g=True) |
| E92 | K2 C3b + inner-fold blend with GBM | family challenger vs R = C3b, paired week-block bootstrap (m = 4, Holm per scope) | mix MAE -0.12 [-0.26, -0.01]; common -0.12; new -0.18; R1..R6 -1.2/+0.9/+2.0/+0.0/+0.0/-0.4; Holm mix 0.0924, common 0.1209 | does not clear vs R (a=False, b=False, c=True, d=False, e=True, f=False, g=True) |
| E93 | K3 Huber GBM on the weighted stack | family challenger vs R = C3b, paired week-block bootstrap (m = 4, Holm per scope) | mix MAE +0.43 [-0.21, +0.96]; common +0.49; new +0.08; R1..R6 -0.3/-1.2/-1.3/+0.8/+0.4/+0.3; Holm mix 0.1854, common 0.1209 | does not clear vs R (a=False, b=False, c=False, d=False, e=True, f=True, g=True) |
| E94 | K5 C3b + Huber residual GBM | family challenger vs R = C3b, paired week-block bootstrap (m = 4, Holm per scope) | mix MAE -1.71 [-1.95, -1.42]; common -1.67; new -2.09; R1..R6 -2.6/-1.7/-1.0/-1.7/-1.6/-1.8; Holm mix 0.0004, common 0.0004 | CLEARS vs R (a=True, b=True, c=True, d=True, e=True, f=True, g=True) |
| E95 | Gate vs candidate-final: R | m = 5 Holm on the mix MAE difference | mix -3.33; common -3.57; new -1.88; Holm 0.0005 | clears the gate |
| E96 | Gate vs candidate-final: K1 | m = 5 Holm on the mix MAE difference | mix -3.46; common -3.69; new -2.09; Holm 0.0005 | clears the gate |
| E97 | Gate vs candidate-final: K5 | m = 5 Holm on the mix MAE difference | mix -5.04; common -5.24; new -3.97; Holm 0.0005 | clears the gate |
| E98 | Gate vs candidate-final: K3 | m = 5 Holm on the mix MAE difference | mix -2.90; common -3.08; new -1.80; Holm 0.0005 | clears the gate |
| E99 | Gate vs candidate-final: K2 | m = 5 Holm on the mix MAE difference | mix -3.45; common -3.69; new -2.06; Holm 0.0005 | clears the gate |
| E100 | Tie-break procedure | docs/p3c_preregistration.md section 4 | start: R -> K1 not eligible: R -> K5 vs incumbent R: R -> K3 not eligible: K5 -> K2 not eligible: K5 -> FINAL CANDIDATE: K5 | FINAL CANDIDATE: K5 |
| E101 | C1' shipped model == evaluated model | V3Model through the full harness vs P3C_K5 | rolling R1-R6: max |diff| 0.000; city holdout R4-R6 x 10: max |diff| 0.000 | identical |
| E102 | C1 reproducibility | same environment x3, fresh clone + fresh venv | 5 runs, all identical to the first (CSV, December CSV, scorer PNG): True | byte-identical |
| E103 | C2 order independence | 3 shuffles of train and validation | max |diff| 0.0e+00, rows different 0; mutation check (canonical order off): 12000 rows differ, max 22.65 USD | identical per load_id; the test has power |
| E104 | C4 scale sweep of the chosen candidate vs B3 | s = 0.950..1.050; common level errors -5..+5 pp | MAE-optimal multiplier 1.0025 (gain 0.25); edge over B3 min 0.78 at 5 pp, 21.07 at 0 | edge survives every common level error in the grid |
<!-- P3C-AUTO-END -->

## Phase 3E (machine-generated from reports/tables/p3e_*.csv)

| # | what | design | result | decision |
|---|---|---|---|---|
<!-- P3E-AUTO-START -->
| E105 | A2 K5 reading: shipped | harness re-run (R1-R6 + holdout) of the C3b stack and of K5 under one reading | C3b common 98.152 mix 98.769; K5 common 96.485 mix 97.059; K5 - C3b mix -1.709 [-1.949, -1.424], common -1.666 | gain >= 1.0 margin: yes |
| E106 | A2 K5 reading: cv_unweighted | harness re-run (R1-R6 + holdout) of the C3b stack and of K5 under one reading | C3b common 99.655 mix 100.091; K5 common 96.606 mix 97.182; K5 - C3b mix -2.909 [-3.453, -2.382], common -3.049 | gain >= 1.0 margin: yes |
| E107 | A2 K5 reading: centre_mean | harness re-run (R1-R6 + holdout) of the C3b stack and of K5 under one reading | C3b common 98.157 mix 98.774; K5 common 96.432 mix 97.008; K5 - C3b mix -1.766 [-2.006, -1.497], common -1.726 | gain >= 1.0 margin: yes |
| E108 | A2 K5 reading: prior_unweighted | harness re-run (R1-R6 + holdout) of the C3b stack and of K5 under one reading | C3b common 98.152 mix 98.825; K5 common 96.470 mix 97.098; K5 - C3b mix -1.727 [-1.973, -1.442], common -1.682 | gain >= 1.0 margin: yes |
| E109 | A2 K5 reading: rcentre_unweighted | harness re-run (R1-R6 + holdout) of the C3b stack and of K5 under one reading | C3b common 98.353 mix 98.906; K5 common 97.956 mix 98.484; K5 - C3b mix -0.422 [-0.681, -0.180], common -0.397 | gain >= 1.0 margin: NO (information only; no candidate change) |
| E110 | A2 K5 reading: centre_zero | harness re-run (R1-R6 + holdout) of the C3b stack and of K5 under one reading | C3b common 98.157 mix 98.774; K5 common 96.432 mix 97.008; K5 - C3b mix -1.766 [-2.006, -1.497], common -1.726 | gain >= 1.0 margin: yes |
| E111 | A1 spec check | every free parameter read from the code and looked up in docs/model_spec.md | 58 parameters, 58 stated, 0 missing. | spec states every parameter with its value (textual check, not a re-implementation) |
| E112 | Shipped fit: selected values | read from the fitted candidate-v3 model | K5 trees 243; lambdas (city, lane) 2, 10; down-weighted share 0.178 | documented in docs/model_spec.md section 3.5 |
| E113 | C4 fresh clone: venv creation + pip install -r requirements.txt | fresh clone of the release branch, fresh virtualenv from requirements.txt | wall 18 s; fresh clone of release branch at f145d43, fresh virtualenv |  |
| E114 | C4 fresh clone: scripts/setup_data.sh (original hyphenated files -> data/) | fresh clone of the release branch, fresh virtualenv from requirements.txt | wall 0 s; sha256 of the four copies equal docs/data_checksums.sha256 |  |
| E115 | C4 fresh clone: scripts/predict.sh (candidate-v3, first run in the fresh clone) | fresh clone of the release branch, fresh virtualenv from requirements.txt | wall 63 s; outputs identical to recorded sha256: True; PNG identical: True; predict.sh runtime: 64 s | byte-identical shipped outputs |
| E116 | C4 fresh clone: scripts/verify_outputs.sh (candidate-v3) | fresh clone of the release branch, fresh virtualenv from requirements.txt | wall 1 s; schema, ID set, no NaN/non-positive, score.py, sha256: PASS |  |
| E117 | C4 fresh clone: scripts/predict_candidate_final.sh (candidate-final) | fresh clone of the release branch, fresh virtualenv from requirements.txt | wall 15 s; outputs identical to recorded sha256: True | byte-identical shipped outputs |
| E118 | C4 fresh clone: scripts/verify_outputs.sh outputs/candidate | fresh clone of the release branch, fresh virtualenv from requirements.txt | wall 1 s; sha256: PASS |  |
| E119 | C4 fresh clone: pytest -q tests (whole suite, before run_all.sh) | fresh clone of the release branch, fresh virtualenv from requirements.txt | wall 166 s; 67 passed, 1 skipped, 534 warnings in 165.98s (0:02:45) |  |
| E120 | C4 fresh clone: scripts/predict.sh (second run, warm) | fresh clone of the release branch, fresh virtualenv from requirements.txt | wall 27 s; outputs identical to recorded sha256: True | byte-identical shipped outputs |
| E121 | C4 fresh clone: scripts/run_all.sh (all phases, from the raw data) | fresh clone of the release branch, fresh virtualenv from requirements.txt | wall 12171 s; shipped outputs identical to recorded sha256 after the run: True; candidate-final outputs identical: True; run_all.sh finished OK in 12171 s | byte-identical shipped outputs |
| E122 | C4 fresh clone: pytest -q tests (inside run_all.sh, caches present) | fresh clone of the release branch, fresh virtualenv from requirements.txt | wall 157 s; 68 passed, 534 warnings in 156.57s |  |
<!-- P3E-AUTO-END -->
