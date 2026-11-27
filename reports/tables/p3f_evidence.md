| id | finding | scope | estimate | CI | verdict | proof | source |
|---|---|---|--:|---|---|---|---|
| E01 | market_index: slow | common (R4-R6), pooled (R1-R6) | 33.514 | [12.000, 52.713] | DROP (clearly worse on the late origins, CI excludes 0; the early-origin gain does not persist) | full | p1_vs_M0_paired |
| E02 | market_index: fast | common, pooled | -0.255 | [-1.112, 0.606] | INCONCLUSIVE (pooled CI includes 0), not used; day-of-week beats it | full | p1_vs_M0_paired |
| E03 | market_index: raw | common | 40.130 | [19.883, 57.919] | DROP (much worse, CI excludes 0) | full | p1_vs_M0_paired |
| E04 | day-of-week kept | common, pooled, per origin R1-R6 | -1.908 | [-2.638, -0.907] | KEEP | full | p1_vs_M0_paired |
| E05 | quote_signal | all 48,000 training rows | nan | [nan, nan] | NOT USED (mostly noise) | partial | reports/phase0_findings.md (G4) and reports/logs/g4_features.log |
| E06a | label outliers: how much they matter | pooled R1-R6 (common in the key) | 0.899 | [nan, nan] | OUTLIERS DOMINATE SQUARED ERROR | full | computed from reports/cache/P2C_BASE.pkl and master() |
| E06b | label outliers: unpredictable | R1-R6 | 0.502 | [0.395, 0.601] | UNPREDICTABLE (every per-origin CI covers 0.5) | full | p2a_e4c_auc_per_origin |
| E06c | label outliers: drop, keep or weight | common (R4-R6) | -3.572 | [-4.232, -2.950] | WEIGHT (C3b) beats KEEP; DROP is worse | full | p3c_family_vs_final (C3b vs candidate-final); p2a_e1a_rule_check (drop T3 vs keep) |
| E07 | city effects and shrinkage | common, pooled | 12.392 | [10.789, 13.728] | KEEP (removing costs the most of any component) | full | p3b_a4_ablation_long |
| E08 | new-city holdout | new-city rows R4-R6 | -13.508 | [-14.783, -12.071] | HOLDS (-13.5 on new-city rows; validation mix -15.6) | full | p2c_headline_paired |
| E09 | lane effects | common, pooled | 0.191 | [0.031, 0.303] | KEEP (small) | full | p3b_a4_ablation_long |
| E10 | day-of-week in the final stack | common | 2.467 | [1.174, 3.378] | KEEP; not significant at every origin (see E04) | full | p3b_a4_ablation_long |
| E11 | distance terms | common | 1.981 | [1.777, 2.173] | KEEP | full | p3b_a4_ablation_long |
| E11b | bag of 20 region partitions | common | 0.170 | [0.099, 0.252] | ADOPTED as an order fix | full | p3b_a4_ablation_long |
| E12 | windows and level adaptation | common | 0.247 | [-5.129, 4.372] | TIE with outliers kept; helps only if rows are dropped -> simpler expanding window kept | full | p3_robust_P2 |
| E13 | time-based validation | pooled R1-R6 (primary), common R4-R6 | -23.576 | [-32.788, -14.636] | TIME-BASED VALIDATION NEEDED (random CV is optimistic by 17% over R1-R6, by 1.1% on R4-R6) | full | p3f_b1_random_vs_forward |
| E14 | metric policy and bootstrap | all comparisons | 3.027 | [2.300, 4.105] | RULE BINDS (T3 rejected) | partial | p2a_e1a_rule_check |
| E15 | baseline ladder | time folds A-C (baselines), R1-R6 (final) | 140.400 | [nan, nan] | B3 IS THE BEST BASELINE (B2 is worse than B1); FINAL BEATS B3 | partial | baselines_kind_means; p2c_headline_scores |
| E16 | GBM alone vs residual GBM | common (R4-R6) | -1.666 | [-1.906, -1.390] | K5 ADOPTED; GBM ALONE REJECTED | full | p3c_family_vs_R; p3_lgbm_vs_loglin |
| E17 | Huber weight constant c | validation mix R4-R6 | -3.331 | [-3.927, -2.750] | PLATEAU (c = 1.345 is not a knife edge) | full | p3c_a4d_c_grid |
| E18 | quarter-end term | Mar, Jun, Sep held out (pooled) | -8.032 | [-10.189, -5.448] | SUGGESTIVE, POST-HOC: p = 0.0083 unadjusted (rank 1 of 120); adjusted 0.033 (4 triples) / 0.166 (20 triples) | partial | p2a_e2c_loo_paired; p3b_a6_selection_adjusted_p |
| E19 | December persistence and band | R1-R6 level errors | 2.992 | [nan, nan] | PERSISTENCE KEPT; band = RMS of past errors | partial | p3c_v3_level_band.json; p3c_c4_past_origin_level_errors |
| E20 | level risk and the measured scale sweep | common (R4-R6), shifts -5% to +5% | 0.783 | [nan, nan] | CANDIDATE-V3 BEATS B3 AT EVERY SHIFT TESTED; its MAE rises by 19 per 1% of level error below zero | partial | p3c_c4_edge_over_b3; p3c_c4_scale_sweep; p3c_c4_optimal_multiplier |
| E21 | K5 reading sensitivity | validation mix R4-R6 | -1.709 | [-1.949, -1.424] | SHIPPED READING CLEARS THE MARGIN; ALTERNATIVE (-0.42) DOES NOT | full | p3e_a2_k5_readings |
| E22 | blind rebuild and reproducibility | validation 12,000 rows + December 31 rows | 0.000 | [nan, nan] | candidate-final EXACT; C3b EXACT; K5 DIVERGENT (max 24.13, mean 1.29); 5 of 5 injected bugs detected | partial | p3e_audit3_status.json; p3c_c1_reproducibility; p3e_c4_fresh_clone |
| E23 | where the model does badly | common (R4-R6); city holdout R4-R6 x 10 repeats | -17.481 | [-18.808, -16.063] | BEATS B3 IN ALL 15 SLICES (every interval excludes 0); largest dollar errors on long hauls | full | p3k_where_bad |
