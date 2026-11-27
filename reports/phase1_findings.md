> **Corrected in the release branch (Phase 3E).** Statements that were wrong, stale or imprecise are corrected in place and marked `[corrected 3E]`; the before/after text of every edit is in `docs/p3e_corrections_log.md`. Everything else in this file is unchanged. Script names: `scripts/predict.sh` now produces candidate-v3; the candidate-final scripts that older reports call `predict.sh` and `run_all.sh` are `scripts/predict_candidate_final.sh` and `scripts/run_all_through_2c.sh` (`scripts/run_all.sh` now runs every phase).

# Phase 1 findings

Everything here comes from `scripts/p*.py` (logs `reports/logs/`, tables `reports/tables/`, figures `reports/figures/`; reproduce with `sh scripts/run_all.sh`). **Paired** = paired week-block bootstrap, 1000 resamples, seed 42, 95% percentile CI of (candidate − reference) on identical rows; negative = candidate better for error metrics. Scopes: *pooled* = every feasible rolling origin R1–R6; *common* = Jul/Aug/Sep origins (R4–R6, the only set comparable across strategies); *mix* = 0.8794 × seen-row + 0.1206 × new-city-row score from the city holdout (10 repeats × R4–R6); *new* = new-city rows only. Reference model is Phase 0 **B3** unless stated.

## Verdict table
| Experiment | Verdict | Key number (all-row MAE unless stated; paired CI) |
|---|---|---|
| P1 slow (trailing 28 d) | **DROP** | common +33.5 [+12.0, +52.7] (worse); helps R1–R3, hurts R5/R6 by +40/+72; coefficient stable (0.23–0.40) but extrapolates wrongly |
| P1 fast (log MI − trailing 7 d) | **INCONCLUSIVE** | pooled −0.26 [−1.11, +0.61]; common −1.32 [−2.08, −0.40]; worse at R2/R3 (+1.5, +2.9); coef 0.10–0.125 |
| P1 day-of-week dummies | **KEEP** [corrected 3E] (helps at 5 of 6 origins; it slightly hurts at R2, not significantly: Phase 3B ablation, docs/phase3c_findings.md section 4) | pooled −1.18 [−1.74, −0.61]; common −1.91 [−2.64, −0.91]; MedAPE −0.10; RMSE −0.81 [−1.30, −0.22]; 5 of 6 origins better. Beats fast (+0.92 [0.21, 1.72] pooled) and dow+fast (+2.14) |
| P1 raw log MI (naive) | **DROP** (reproduces the old harm) | R6 MAE 186.2 vs 124.9; common +40.1 [+19.9, +57.9] |
| P1 centered vs trailing | differs, secondary only | fast_c better than fast (common −0.86 [−1.63, −0.32]); slow_c worse than slow (+15.2 [7.8, 21.3]) |
| P1b December approach | **calendar-only (day-of-week)** | daily MAE vs realized proxy: market-state 15.53, calendar 15.35, flat 15.91; no pair significant (calendar vs flat −0.56 [−1.33, +0.21]). Weekly sawtooth is **real** (ANOVA p=1e-7, Thu +$8.4 vs Sun −$10.0, ~$18 peak-to-trough on $840; row-level Wed/Thu +1.8–1.9% vs Mon, joint p=0.008) |
| P2 window / recency | **S0 expanding** (inconclusive) | S2 half-life 3 months, common: −4.87 [−9.39, −1.44] under T3 (better at 6/6 origins) but **+0.25 [−5.13, +4.37] under T0**; pooled under T0 −6.05 [−9.68, −2.13]. Conclusion depends on the outlier treatment → tie → simpler |
| P3 outlier treatment | **T0 (keep, L2)** | log-linear common MAE T0 115.52, T1 116.53, T2 116.43, T3 114.57, T4 116.34. T3 vs T0 −0.95 [−3.73, +2.53]; MedAPE −0.04 ns; all-row RMSE worse (+1.24, CI excludes 0) → fails the rule. LightGBM (fixed config) best 115.67 (T2); LightGBM T0 vs log-linear T0 +6.75 [+5.61, +7.58] |
| P3 robustness re-run | P1 conclusions **hold** under T0–T4; P2 conclusion **flips** | P1: slow worse by +27.9 to +33.5 and dow −1.9 to −2.3 on common under every treatment; fast pooled ns under all. P2: see above |
| P3 scale sweep (T0, common) | median-vs-mean matters little | s=0.99: MAE 115.13 vs 115.52, RMSE 625.9 vs 624.3; s=0.97: 130.8; s=1.03: 148.0 → ±1% is free, ±2% costs ~+17 |
| P4 (a) none | reference | common 115.3, mix 115.4, new 114.3 |
| P4 (b) region one-hots | **KEEP** (k=6/8) | mix k6 −7.74 [−8.50, −7.06]; new −6.92 [−7.66, −6.23]; k4 −5.70 |
| P4 (c) coordinate geometry | **KEEP** (best single feature group on new rows) | mix −8.85 [−9.68, −8.19]; new −8.78 [−9.88, −7.91]; RMSE −1.85 |
| P4 (d) shrunk origin + destination | **KEEP** | mix −9.82 [−10.79, −8.98]; new −8.08 [−8.92, −7.34] (new rows have one known end) |
| P4 shared (symmetric) city effect | **KEEP, preferred over (d)** | mix −10.68 [−11.61, −9.77]; origin+dest vs shared +0.92 [0.64, 1.18] worse |
| P4 (e) shrunk lane on top | **KEEP (small)** | extra −0.59 [−0.75, −0.38] common; nothing on new rows (unseen lane) |
| P4 existence (cross-validated, vs none, mix) | effects are real | origin-only −3.10 [−3.81, −2.54]; destination-only −2.33 [−2.92, −1.80]; both −9.82; lane-only −3.16 [−3.70, −2.61] (super-additive) |
| P4 headhaul/backhaul | **no asymmetry** | origin vs destination effect correlation 0.926 over 64 cities (reliability 0.83/0.89, disattenuated ≈1.0) |
| P4 coordinate proximity | **carries price information** | corr(held-out city level, nearest known city level) 0.887 [0.837, 0.925], n=120 pairs, median 159 km; random known city −0.095 [−0.261, +0.061] |
| P4 geometry on top of shrunk city | **DROP** | +0.67 [0.30, 1.10] worse (common) |
| Quarter-end side test (report only) | effect is real, **not used** | flatbed +3.0 and reefer +1.3 log-points in Mar/Jun/Sep vs 6.9/11.5 otherwise; non-QE months within noise (heterogeneity p 0.77 / 0.84); held-out Sep MAE −11.2 [−18.0, −5.6] |

Chosen figures are in `reports/figures/` (`p1_coef_stability`, `p1b_daily_reference_shipment`, `p2_per_origin_mae`, `p3_scale_sweep`, `p4_proximity`, `p6_quarter_end_premiums`).

## Adopted decisions (with evidence)
1. **market_index**: use **no** market_index component. Slow dropped (harmful, sign-unstable across origins); fast inconclusive and dominated by calendar dummies. Adopt **day-of-week dummies** (M4). Per-load market_index is not used at all.
2. **Window**: **expanding (S0)**. Recency weighting (half-life 3 months) is the best candidate but its gain exists only when outliers are dropped (see surprise 1).
3. **Outliers**: **T0, leave in, L2 loss** [corrected 3E] (this rejects DROPPING rows, which moves the level; it does not reject down-weighting: C3b leaves the per-origin level errors within 0.12 pp, while dropping rows moves them by up to 0.87 pp; p3c_d1_t0_vs_weighting.csv). T3 (drop via ratio rule) does not pass the RMSE clause and the MAE/MedAPE gain is within noise.
4. **City features**: one **shared shrunk city effect (region-mean fallback, k=6, lambda by nested time CV) plus a shrunk lane effect**. The combination `sym_lane` is a post-hoc combination of groups tested individually (exploratory); it beats the individual groups.
5. **December**: calendar-only (day-of-week) predictions; the tracer December line ranges $816.6–$834.9 with the weekly sawtooth.
6. Family: **log-linear**; LightGBM with the fixed config was not better (T0: +6.75 [5.61, 7.58] worse). GBM tuning was not started.

## Best configuration vs Phase 0 B3 (paired)
Best = M4 (dow) + shared shrunk city + lane, window S0, T0 (`reports/tables/p1_headline_*.csv`).
| scope | B3 MAE | best MAE | diff [95% CI] | MedAPE B3 → best | RMSE diff [CI] |
|---|--:|--:|---|---|---|
| pooled R1–R6 | 150.91 | 141.80 | −9.11 [−11.18, −6.96] | 3.67 → 3.14 | −2.18 [−3.46, −0.97] |
| common R4–R6 | 117.55 | 103.75 | −13.81 [−15.12, −12.27] | 2.57 → 1.82 | −3.24 [−5.14, −1.46] |
| validation-mix | 117.65 | 104.18 | −13.47 [−14.77, −11.95] | 2.57 → 1.83 | −3.11 [−4.96, −1.39] |
| new-city rows | 116.59 | 105.67 | −10.92 [−12.17, −9.57] | 2.59 → 1.95 | −3.12 [−4.44, −1.95] |
| seen rows | 117.80 | 103.98 | −13.82 [−15.14, −12.25] | 2.57 → 1.82 | −3.10 [−5.09, −1.27] |
Excluding outlier rows the picture is the same (mix MAE 75.41 → 61.91, −13.49 [−14.75, −12.01]). New-city MAE across the 10 repeats: B3 100.3–132.0 (sd 9.9), best 88.5–119.3 (sd 9.8). The dow step alone (M4, T0, S0) gives −2.28 [−3.04, −1.18] on mix; the city step adds −11.19 [−12.18, −10.25].

## Surprises, inconclusive items, caveats
1. **Dropping outliers made things worse, even on clean rows.** Non-outlier-row MAE at R6: 72.7 (T0) vs 78.6 (T3). Mechanism (`p3_level_bias_pct`): the 340 outliers lift the fitted level by about 0.9%, which offsets a systematic under-prediction when rates drift upward in the test windows (T3 bias −0.7/−0.8% at R4/R6, T0 ≈ 0). So T0's edge is partly an accidental level offset, and the same drift explains why recency weighting helps only under T3. **If rates do not keep drifting up in Nov–Dec, T0 may lose that edge** (see open questions).
2. Slow market state is not just useless but harmful at the last three origins; the naive log-MI harm on fold C reproduces (+61 MAE).
3. City effects are by far the biggest lever (−10 MAE), and they transfer to new-city rows because those rows still have one known end. Origin and destination effects are nearly the same number per city, so one shared effect works better than two.
4. Two tactical bugs found in my own P4 code and fixed (A29): lambda selection was dominated by outlier rows, and uncentred residuals leaked level drift into the city effects. Before/after tables are kept. `reports/tables/p4_alt_S2hl3m_T0/` predates the fix.
5. Quarter-end premium is real and large (flatbed +3 pts, reefer +1.3 pts) and ramps up through the month (flatbed 7.7% in days 1–7 to 12.1% in days 22+ in quarter-end months; flat otherwise). A held-out check cuts September MAE by 11. Not used anywhere, per the brief.
6. The 8 real new validation cities (`p4_new_validation_cities`): coordinates are fuzzed: Allentown is 0.015° (1.4 km) from New York, so its nearest known city is New York; the others sit 120–145 km from their nearest known city (Charlotte→Savannah, Chicago→Dayton, Jackson→New Orleans, Knoxville→Cincinnati, Norfolk→Richmond, San Diego→Bakersfield) and Laredo 370 km from Corpus Christi. Coordinate geometry (c) will therefore map some of them to a neighbouring city that is not their true economic neighbour; this is the same fuzz the holdout experiment faced, but only a fresh check on real labels could tell.
7. P4 used a nearest-centroid region assignment from fuzzed coordinates; proximity correlation is 0.89 in holdouts at a median distance of 159 km. The new cities are at similar distances except Laredo.
8. This is historical recency adaptation, not online learning: no label exists after 2025-10-31, so level re-estimation is frozen over the test horizon.
9. L1 uses an IRLS solver (A25); Huber delta, region count and lambda are chosen only by nested time CV inside training windows.
10. P3's treatment ranking was run under the S2_hl3m window that P2 had adopted at the time; it was not repeated under S0 (A28).
