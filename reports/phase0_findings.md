> **Corrected in the release branch (Phase 3E).** Statements that were wrong, stale or imprecise are corrected in place and marked `[corrected 3E]`; the before/after text of every edit is in `docs/p3e_corrections_log.md`. Everything else in this file is unchanged. Script names: `scripts/predict.sh` now produces candidate-v3; the candidate-final scripts that older reports call `predict.sh` and `run_all.sh` are `scripts/predict_candidate_final.sh` and `scripts/run_all_through_2c.sh` (`scripts/run_all.sh` now runs every phase).

# Phase 0 findings

All numbers come from `scripts/g*.py` (logs in `reports/logs/`, tables in `reports/tables/`, figures in `reports/figures/`). Reproduce with `sh scripts/run_all.sh`.

## Verdict summary
| Gate | Verdict | Key evidence |
|---|---|---|
| G1 Split sanity | **PASS (with caveat)** | Time vs random MAE gap +8% to +13% (B1-B3). Folds B and C agree (B3 MAE 122.1 / 119.1, same rank order); fold A worse (203.9, only 4 months of train). Caveat: folds hold 0.2-1.8% unseen lanes, validation holds 12.2% |
| G2 Cleaning audit | **PASS** | Negative / missing flags not informative (p 0.17-0.96). weight_abs beats signed (MAE 148.4 vs 149.8) and no-weight (159.2). Cap flag: +3.7% raw but -1.7% once weight is controlled. Validation has about 2x the negative/missing rates |
| G3 Outlier characterisation | **PASS (characterised)** | 340 rows (0.71%); ratio to B1 is 2.12-5.42, median 3.37, continuous not a constant factor. Perfect separation: no unflagged row has ratio >1.28. AUC 0.46-0.48 means unpredictable. 0.7-0.8% in every fold. In fold C they are 0.77% of rows but 92% of squared error |
| G4 Feature meaning | **PASS** | market_index: 97.8% of its variance is between dates, daily-mean corr with residual 0.67, elasticity ~0.13. quote_signal: corr with residual 0.035 (R2 0.1%), mostly noise |
| G5 Train vs validation shift | **PASS (shift found)** | Adversarial AUC 0.872 (date excluded); 0.750 without market_index; 0.568 without market_index and quote_signal; 0.510 on distance/equipment/weight. 8 new cities = 12.06% of validation rows. Validation MI day-to-day variance matches train (sd 0.062 vs 0.064, Levene p=0.82) |
| G6 December feasibility | **PASS** | Lexington->Fort Wayne: 32 train rows (21 Dry Van). Daily MI series buildable for all 31 days: SE 0.0018 vs day-to-day sd 0.063 (SNR ~36) |

## Baselines x folds (mean per fold kind; per-fold detail in `reports/tables/baselines_all_folds.md`)
| kind | base | MAE | RMSE | MAPE | MedAPE | R2 | RMSLE | MAE excl | RMSE excl | MAPE excl | MedAPE excl | R2 excl | RMSLE excl |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| time (A,B,C) | B0 | 249.3 | 676.9 | 11.56 | 8.04 | 0.802 | 0.197 | 207.7 | 324.6 | 11.14 | 7.98 | 0.944 | 0.165 |
| time | B1 | 159.0 | 644.8 | 6.88 | 4.19 | 0.820 | 0.163 | 116.1 | 213.7 | 6.42 | 4.16 | 0.976 | 0.123 |
| time | B2 | 209.2 | 671.7 | 8.70 | 5.65 | 0.805 | 0.175 | 166.7 | 285.1 | 8.25 | 5.60 | 0.957 | 0.137 |
| time | B3 | 148.4 | 643.7 | 6.27 | 3.74 | 0.821 | 0.161 | 105.2 | 204.3 | 5.80 | 3.72 | 0.978 | 0.119 |
| random 5-fold | B0 | 261.1 | 658.8 | 11.64 | 8.19 | 0.803 | 0.194 | 223.7 | 358.1 | 11.22 | 8.13 | 0.930 | 0.162 |
| random | B1 | 146.7 | 602.9 | 6.68 | 3.71 | 0.835 | 0.161 | 107.9 | 209.4 | 6.22 | 3.68 | 0.976 | 0.122 |
| random | B2 | 193.8 | 626.2 | 8.46 | 5.48 | 0.822 | 0.170 | 155.3 | 265.5 | 8.02 | 5.43 | 0.962 | 0.134 |
| random | B3 | 131.1 | 599.0 | 5.98 | 3.16 | 0.837 | 0.159 | 92.2 | 193.0 | 5.53 | 3.13 | 0.980 | 0.119 |

Fold C (final holdout) B3: MAE 119.1, RMSE 636.1, MAPE 5.40, MedAPE 2.51, R2 0.826, RMSLE 0.162; excluding outliers MAE 74.3, RMSE 178.0, R2 0.983.

## G1 Split sanity
- `g1_time_vs_random_gap.md`, `g1_time_fold_stability.md`, `g1_rank_by_fold_MAE.md`, figure `g1_time_vs_random.png`.
- Gap (time minus random MAE): B0 -4.5%, B1 +8.4%, B2 +8.0%, B3 +13.2%. B0 has no learned structure, so its gap is just noise.
- Rank order B3 < B1 < B2 < B0 holds on B and C; on A, B1 edges B3 (200.7 vs 203.9). MAE CV across folds is 32% for B3, almost all from fold A.
- Unseen-lane share in test (`g1_unseen_lane_and_outlier_share.md`): A 1.83%, B 0.54%, C 0.22%, random 0.27-0.44%, **validation vs all train 12.18%** (expected ~12.2%).
- Outlier share: 0.7-0.8% in every fold.

## G2 Cleaning audit
Counts (train / validation): negative weight 292 / 145; at cap 1,204 / 301; weight missing 300 / 165; market_index missing 374 / 249 (`g2_flag_counts.md`).
- Informativeness (`g2_flag_informativeness.md`; log rpm ~ equipment x bucket cell + flag, HC3): negative -1.0% (p=0.37), weight missing -0.2% (p=0.80), MI missing -0.7% (p=0.37) excluding outliers. None informative.
- Negative weights look like sign flips: median |w| 31,822 vs 31,494; slope of log rpm on weight 0.0316 per 10k lb for abs and for positive-only.
- Cap: 1,191 rows at +47,500, 13 at -47,500, none above, 175 in [47,000, 47,500). Cap flag effect +3.7% raw, **-1.7%** after controlling for weight (`g2_cap_flag_conditional_on_weight.md`). The cap rows are just heavy loads; the flag is a small correction.
- B3 ablation (`g2_b3_cleaning_ablation_mean.md`), mean MAE over A,B,C: no weight 159.2, raw signed 149.8, weight_abs 148.4, weight_abs + flags 148.2. Weight matters; abs is better than signed; flags give ~0.1%.
- Validation shift: negative 1.21% vs 0.61%, weight missing 1.38% vs 0.63%, MI missing 2.08% vs 0.78% (p<0.001 each); cap identical at 2.508% (`g2_flag_rate_train_vs_val.md`).

## G3 Outliers
- 340 rows, rpm 4.06-14.1. Max unflagged rpm is 3.57, so there is a gap.
- ratio = posted / B1 (`g3_ratio_quantiles.md`, `g3_outlier_ratio_hist.png`): quantiles 5%/25%/50%/75%/95% = 2.35/2.90/3.37/4.19/4.96; non-outliers 0.91/0.96/1.00/1.04/1.09. Not a constant (CV 0.23); not uniform (KS p~1e-7); soft modes near 3.2 and 4.4. Same distribution across equipment.
- Separation: of 340 rows with ratio >1.6, all 340 are flagged; no unflagged row exceeds 1.28.
- No structure (`g3_outlier_rate_by_feature.md`, `g3_univariate_auc.md`): chi-square vs expected, lane p=0.43, date p=0.49, month p=0.74, equipment p=0.80, pickup city p=0.57, delivery city p=0.04 (one of six tests). Logit CV AUC 0.478, HGB 0.470, forward-in-time 0.464. quote_signal is equal for outliers and others (Mann-Whitney p=0.72).
- Share per fold: A 0.66%, B 0.71%, C 0.77% of test rows (`g3_outlier_share_per_fold.md`).
- Fold C B3: outliers are 38% of absolute error and 92% of squared error.

## G4 Feature meaning
- market_index (`g4_monthly_mi_vs_rate.md`, `g4_market_index_daily.png`): within-date sd 0.025 (2.2% of variance), between-date 97.8%. Daily series is smooth (lag-1 autocorr 0.93) with a slow seasonal arc (0.93 Jan, 1.30 May, 0.89 Sep) **and a weekly cycle** (Mon 1.00, Thu 1.18, Sun 0.99 in train; Mon 0.85, Thu 1.03 in validation). Monthly corr with median rpm 0.67, with B1 residual 0.68; daily corr with mean residual 0.67; within-date corr 0.02. Elasticity of rpm to MI ~0.13-0.14. Row-level R2 of B1 residual on MI 3.3%.
- Missingness: not clustered by date (chi2 p=0.38), max 5 per day, no day fully missing, unrelated to weight missing.
- quote_signal (`g4_qs_by_equipment.md`, `g4_quote_signal.png`): mean ~2.05-2.08 for all equipment; sd 0.233 Dry Van, 0.315 Flatbed, 0.377 Reefer. Corr with B1 residual 0.035 overall, 0.029 within lane; with MI -0.067; with log distance -0.064; with raw log rpm +0.082; between-lane mean corr with lane mean log rpm 0.27. 19.7% of its variance is between-date (monthly means 1.91-2.30, R2 by month 0.18). Residual R2 0.12% alone.
- **Verdict on quote_signal: mostly noise with a very weak signal.** It is not a noisy copy of the target (corr with log rate -0.05, with outlier rpm 0.03).

## G5 Shift
- Distribution of distance, weight, equipment mix: no shift (KS p 0.35-0.70; equipment chi2 p=0.74).
- Adversarial validation (`g5_adversarial_auc.md`): 0.872 all features. Top by permutation: market_index, quote_signal, distance. Without MI 0.750 (quote_signal, distance, reefer, delivery lat). Without MI and QS 0.568 (coordinates). Distance/equipment/weight only 0.510. MI separates because it is a proxy for date, which is expected. quote_signal sd is 0.220 in validation (equal across equipment) vs 0.291 in train (Reefer 0.377, Flatbed 0.333 in Sep-Oct); this is a real distribution change.
- **New cities**: Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego never appear in train. 12.06% of validation rows touch one; 12.17% have an unseen lane; every row with a new city is on an unseen lane; 0.12% of rows are unseen lanes between known cities. Spread evenly over Nov (12.4%) and Dec (11.9%).
- Validation market_index (`g5_validation_daily_mi.md`, `g5_market_index_train_val.png`): daily mean 0.822-1.045 (train range 0.676-1.468; no row out of range), within-day sd 0.0248 (train 0.0249), 193 rows/day, day-to-day sd 0.062 vs 0.064 (Levene p=0.82). Weekly cycle present. Nov mean 0.919, Dec 0.935 (Oct 0.958). Plausible.

## G6 December
- 32 rows Lexington->Fort Wayne in train, 21 Dry Van, 8 Reefer, 3 Flatbed; distance 346-385 (median 362); first 2025-01-05, last 2025-10-30; 12 rows in validation. Dry Van rpm medians by month 2.16-2.44 on 1-4 rows each, too thin to use alone (`g6_lane_by_month.md`).
- A date-to-market_index series is buildable for all 31 days: 159-221 rows/day, SE of daily mean 0.0018, series range 0.831-1.045 and sd 0.063. Day-of-week means from November predict December daily MI with corr 0.989 (RMSE 0.016). Max |mean - median| 0.003.
- How much rate follows MI: Dry Van 300-450 mi, daily mean rpm vs daily MI corr 0.54; rpm varies only 2% by day of week (2.29-2.34) while MI varies ±17%.
- Tracer December line is flat at $842.47 because B3 ignores date, so the chart is uninformative until MI enters the model. [corrected 3E] SUPERSEDED: the tracer was refreshed in Phase 1 (day-of-week model); the current tracer December line is 816.56 to 834.90 with a weekly sawtooth.

## Tracer
Best baseline by fold-C MAE = B3 (119.1). `outputs/validation_predictions.csv` has 12,000 rows in template order, all positive (194.4 to 6,655.6 at Phase 0) [corrected 3E] SUPERSEDED: the tracer files were refreshed in Phase 1; the current tracer range is 192.15 to 6,676.69. `python score.py ...` passes; `outputs/scorer_results/candidate_december.png` kept.
