# candidate-v3: complete model specification

This is the full recipe of the shipped model (git tag `candidate-v3`, reproduced by `sh scripts/predict.sh`). It was written from the code (`src/final_model.py`, `src/p3b_models.py`, `src/p3c_models.py`, `src/p3c_final_v3.py`) and is meant to be sufficient to re-implement the model without reading Phase 3B/3C. Phase 3B/3C documents are evidence for *why*; nothing here defers to them for *what*.
Every free parameter is listed with its value in `docs/model_spec_parameters.md`, which is generated and machine-checked against this text and against the code by `scripts/p3e_spec_check.py` (run by `tests/test_p3e.py`).

Notation: `y = log(posted_rate)`; `rpm = posted_rate / distance`; a row is *clean* if `rpm <= 4` (340 of the 48,000 training rows are not). Frames are pandas data frames; "window" = the training rows of one fit.

## 0. Protocol, ordering, determinism

* **Origin.** The shipped fit trains on all 48,000 rows of `train_test.csv` with origin 2025-11-01 (the first day after the last labelled day). In the rolling-origin evaluation the origin is the first day of the test window and the window is every row before it (expanding window, no recency weighting).
* **Canonical row order.** Inside the pipeline the training rows and the prediction rows are sorted by `load_id` (stable sort) before anything is fitted; predictions are mapped back to the template order by `load_id`. All fitted quantities, including the quarter-end monthly OLS (section 6), are computed on the sorted rows. This matters because the out-of-fold folds and LightGBM row sampling are positional.
* **Threads.** `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS` are set to `1` before numpy is imported (first lines of `src/p3c_final_v3.py`).
* **Seeds.** `SEED = 42` everywhere unless a section says otherwise. No unseeded randomness exists in the pipeline.
* **Cleaning** (`src/clean.py`, no fitted statistics): `weight_abs = |weight|`; `weight_was_negative = weight < 0`; `weight_at_cap = |weight| == 47500`; `weight_missing = weight is NaN`. Nothing is dropped. `market_index` and `quote_signal` are never used as model inputs.
* **Labels never reach a feature builder or a prediction.** Test frames are passed without `posted_rate` (`label_free`).

## 1. Base structure (the candidate-final structure, unchanged)

A ridge regression of `y` on 16 columns (`src/features.py`, `Featurizer` with `dow=True, dist_terms=True, flags=True`), scikit-learn `Ridge(alpha=1.0)` with an unpenalised intercept, fitted on the window (weighted in v3, section 2):

| columns | definition |
|---|---|
| `logd` | `log(distance)` (not centred) |
| `eq_Flatbed`, `eq_Reefer` | equipment dummies (Dry Van is the baseline: the first of the sorted equipment names is dropped) |
| `logd2` | `(log d - m)^2`, `m` = window mean of `log d` |
| `eqx_Flatbed`, `eqx_Reefer` | dummy x `(log d - m)` |
| `w` (the weight *feature*, not the sample weight of section 2) | `weight_abs` with NaN replaced by the window median, then standardised with the window mean and the pandas standard deviation (ddof = 1) |
| `weight_was_negative`, `weight_at_cap`, `weight_missing` | the three flags |
| `dow1` ... `dow6` | day-of-week dummies of the load date (Monday = 0 is the baseline) |

The structural prediction `base_i` is the ridge prediction in log space.

**Shrunk city and lane effects** (`CityShrinkW`, a weighted version of `CityShrink`), fitted on the residual `r = y - base`:

1. *Region partition.* The window's cities (pickup and delivery names stacked, one row per city, with the coordinates of the first appearance) are sorted by name, then permuted with `DataFrame.sample(frac=1.0, random_state=s)`, then `KMeans(n_clusters=6, n_init=10, random_state=s)` is fitted on (lat, lon). Region of a row end = `KMeans.predict` of that end's coordinates.
2. *Centring.* `r <- r - weighted_mean(r)` with the row weights of section 2 (plain mean when no weights are given).
3. *City effects, symmetric.* One effect per city, used at both ends. Backfitting, 3 passes: stack the two ends (`r - e_dest_row` for the origin end, `r - e_orig_row` for the destination end, each with the row's weight); region prior `mu_g = sum(w v) / sum(w)` over all stacked ends in region `g` (a region with no ends gets the overall weighted mean of the stack); `e_c = (sum_{ends of c} w v + lambda_city * mu_{g(c)}) / (sum_{ends of c} w + lambda_city)`, `g(c)` = region of the city's first appearance. A city unseen in the window gets `mu_g` of its own region (region from its coordinates).
4. *Lane effect* (origin->destination name pair), after the city step: `e_l = sum(w * res) / (sum(w) + lambda_lane)`, `res = r - e_orig - e_dest`. An unseen lane gets 0.
5. *Shrinkage strengths.* One inner split: `cut = origin - 61 days` (if the window starts after `cut - 30 days`, the cut is the midpoint between the window's first date and the origin). The effects are fitted on rows before `cut` and scored on the rows from `cut` on, **keeping only rows with `rpm <= 4`**, by the **unweighted** rate-space MAE of `exp(base + effects)`. `lambda_city` = argmin over the grid `(2, 5, 10, 20, 50, 100, 300, 1000)` with the lane effect switched off (`lambda_lane = 1e9`); then `lambda_lane` = argmin over the same grid with `lambda_city` fixed. First minimum wins on ties. The structure `base` is the full-window fit (also for the inner-train rows). The inner effects use the full-window weights restricted to the inner-training rows.
6. Final effects are refitted on the whole window with the chosen strengths.

**Bag (the production stack).** 20 complete models, member `s = 0..19` built exactly as above with its own partition (`order_seed = s`, `KMeans random_state = s`) and its own `lambda_city`, `lambda_lane`. Prediction `= log(mean_s exp(pred_s))` (averaged in rate space).

**SINGLE partition** (used by K5 only): bag member 0, i.e. cities sorted, `sample(frac=1.0, random_state=0)`, `KMeans(6, n_init=10, random_state=0)`. It has its own nested-CV `lambda_city`, `lambda_lane` (section 3), not the bag's.

## 2. C3b: Huber-style outlier down-weights

Computed **once per window** (not iterated) from training labels only, shared by the 20 bag members:

1. First pass: the same ridge, **unweighted** and **without** city or lane effects, fitted on the window; residual `r_i = y_i - base_i^(0)` (in-sample).
2. `s = 1.4826 * median(|r - median(r)|)`.
3. `w_i = min(1, 1.345 * s / max(|r_i - median(r)|, 1e-12))`. The constant 1.345 is fixed, not tuned.

The weights enter exactly five places: the ridge (`sample_weight = w`, penalty `alpha = 1` unchanged), the city and lane sums (formulas of section 1), the region-mean priors, the residual centring (weighted mean), and the inner CV of section 1 step 5 (training part only; the CV score itself is unweighted). Standardisation of `w`, the median imputation of `weight_abs`, and the distance centre `m` are **unweighted** (they are feature scalings). Nothing about the weights depends on the rows being predicted. Inside any inner block of the K5 search (section 3) the weights are recomputed from that block's training rows only. Share of the shipped window's rows with `w < 0.999`: see `reports/tables/p3e_final_fit_info.csv`.

## 3. K5: Huber-objective LightGBM on out-of-fold residuals of the single-partition weighted stack

Variant id `B2h` (`src/p3c_models.py`, `GBMSuiteW`; trained with `w = None`, i.e. **the GBM itself is unweighted**; the weights act only through its inputs and its target). The correction is `g(x)` in log space; `x` is a 13-column vector per row.

### 3.1 The prepared structure (`PreparedW`) on a window `W` (n rows, canonical order)

1. `w = C3b weights of W` (section 2), `cs = CityShrinkW` on the SINGLE partition fitted on `W` with weights `w` (so `base`, the region partition, `lambda_city`, `lambda_lane` are the weighted single-partition ones).
2. `base = cs.base.predict_log(W)`, `r = y - base`.
3. **Out-of-fold folds.** `rng = np.random.default_rng(42)`; `fold = rng.integers(0, 5, n)` (n integers in {0..4} drawn with replacement, i.e. NOT a permutation and NOT scikit-learn `KFold`; the rows are in `load_id` order, so row position `i` gets fold `fold[i]`; fold sizes are only approximately equal). The generator is re-created with seed 42 for every window (the shipped window and each inner block).
4. For each fold `j`: city and lane effects are re-fitted by `cs._fit_effects` on the rows with `fold != j` using `r` of those rows, their weights, and the **fixed** `lambda_city`, `lambda_lane` and partition of step 1 (centring and region priors are recomputed inside the fold; the structure `base` is NOT refitted per fold). The effects are applied to the rows with `fold == j` to give `oof_city_o`, `oof_city_d`, `oof_lane`. A row's own label therefore never enters its own out-of-fold inputs (`tests/test_p3e.py`).
5. `struct_oof = base + oof_city_o + oof_city_d + oof_lane`.
6. **GBM inputs** (13 columns, in this order, all numeric, no categorical handling): `base`; `log(distance)`; equipment code (Dry Van 0, Flatbed 1, Reefer 2); `weight_abs` with NaN replaced by the median of `weight_abs` over `W`; `weight_was_negative`; `weight_at_cap`; `weight_missing`; day of week (Monday 0 ... Sunday 6); origin region id and destination region id (labels of the SINGLE partition's KMeans); `oof_city_o`; `oof_city_d`; `oof_lane`. The region ids are the raw KMeans labels, so the exact KMeans fit of section 1 (scikit-learn 1.9.1, `random_state = 0`) matters.
7. **GBM target** = `y - struct_oof` (the raw out-of-fold residual, not centred).

At prediction time the inputs of a new row use the full-window `base`, the full-window (not out-of-fold) effects of `cs`, the median of step 6 and the SINGLE partition's region ids; the structural log-prediction `struct` of the single stack is `base + effects` but is **not** used in the final prediction (the 20-member bag is).

### 3.2 LightGBM learner (`_lgb`)

`lightgbm.LGBMRegressor(objective="huber", alpha=<Huber alpha of the configuration>, n_estimators=<trees>, learning_rate, num_leaves, max_depth, min_child_samples, colsample_bytree=feature_fraction, subsample=bagging_fraction, subsample_freq=1, reg_lambda=lambda_l2, random_state=42, n_jobs=1, verbose=-1, deterministic=True, force_row_wise=True)`; every other parameter at the LightGBM 4.7.0 default (`boost_from_average=True`, so the first tree starts from the mean of the target; `min_split_gain`, `reg_alpha`, `max_bin`, etc. default). `alpha` is the Huber delta in log-residual units.

### 3.3 Configuration search (`draw_configs`, `_tune`)

* **Search space** (value lists; one value is drawn per parameter): `num_leaves` (7, 15, 31); `max_depth` (3, 4, 6, -1); `min_child_samples` (20, 50, 100, 200); `learning_rate` (0.03, 0.06); `feature_fraction` (0.6, 0.8, 1.0); `bagging_fraction` (0.7, 0.9); `lambda_l2` (0.0, 1.0, 10.0, 100.0); Huber `alpha` (0.05, 0.1, 0.2).
* **Number of draws:** 12 configurations, drawn with replacement across configurations (duplicates are possible and harmless).
* **Draw order and seed.** One stream `rng = np.random.default_rng([42, origin.month, 6])` (for the shipped fit the origin is 2025-11-01, so `[42, 11, 6]`; 6 is the variant id of K5). For each of the 12 configurations in turn, the parameters are drawn in the order `num_leaves, max_depth, min_child_samples, learning_rate, feature_fraction, bagging_fraction, lambda_l2, alpha`, each as `values[int(rng.integers(len(values)))]`. The 12 configurations are evaluated in drawing order.
* **Inner blocks.** Two time blocks inside the window `W` with origin `o`: block `b` (b = 1, 2) validates on `[o - 28b days, o - 28(b-1) days)` and trains on rows dated before `o - 28b days`; a block is used only if it has more than 500 training and more than 100 validation rows. For each block a **fresh** `PreparedW` (section 3.1) is built on the block's training rows, with the block's own weights, own partition fit, own lambdas and own folds (seed 42, size of the block's training set) and with its "origin" set to the first date of the block's validation rows (this date drives its inner-split cut).
* **Per configuration and block:** fit the learner with `n_estimators = 800` on the block's `X_tr` / target; **early stopping** (`lightgbm.early_stopping(stopping_rounds=50)`, patience 50, maximum 800 trees) on the validation rows of the block with `rpm <= 4`, evaluated on the block's residual target `y - struct_va`, where `struct_va` is the block's single-partition stack prediction (base + the effects fitted on the whole block-training set) for those rows. **Metrics:** the learner is given `eval_metric="l2"`, and LightGBM also evaluates the objective's own metric (`huber`); the callback uses the default `first_metric_only=False`, so training stops as soon as ANY monitored metric (`l2` first, then `huber`) has not improved for 50 rounds, and the retained iteration count is that of the metric that triggered the stop (`best_iteration_`; if no metric triggers a stop within 800 rounds, the best iteration of the first metric `l2` is used; if `best_iteration_` is empty, all 800 trees). Then the block's prediction is made with `num_iteration = best_iteration_`.
* **Score of a configuration** = mean over the blocks of the rate-space MAE `mean |exp(struct_va + g_hat) - exp(y_va)|` over the block's validation rows with `rpm <= 4`. **Trees** of a configuration = `int(round(mean over blocks of best_iteration_))` (round half to even).
* **Selection:** the configuration with the smallest score (first of the list on ties).
* **Zero-tree rule.** Comparator = mean over blocks of the same MAE with no correction (`g = 0`, i.e. `exp(struct_va)`). If the best configuration's score is not strictly below the comparator, K5 outputs no correction at all (`g = 0` for every row; `n_trees = 0`). In the shipped fit a correction is made (tree count: section 3.5); none of the 36 evaluation fits ended with zero trees (`reports/tables/p3c_b_fit_info_summary.csv`).
* **Refit.** `n = max(trees, 1)`; the learner of 3.2 with the winning configuration (including its Huber alpha) and `n_estimators = n`, fitted on the whole window's `X_tr` and target (no validation set, no early stopping, no weights).

### 3.4 Composition

`log(pred_i) = log( mean_{s=0..19} exp(base_s,i + effects_s,i) ) + g(x_i)` (bag in rate space, correction added in log space); then the quarter-end term (section 6). Output rounded to cents.

### 3.5 Values selected by the shipped fit

From `reports/tables/p3e_final_fit_info.csv` (generated by `scripts/p3e_final_fit_info.py` from the fitted model): selected configuration, trees, comparator score, lambdas, share of down-weighted rows, quarter-end premiums. These are outcomes of the procedure above, not extra parameters.

## 4. Unstated design choices (readings) and their sensitivity

The registered C3b text did not fix four choices; the code makes one reading of each (the "shipped reading" above): (a) the weights enter the inner CV; (b) the weight rule centres at the median of the first-pass residuals (not the mean or zero); (c) the region-mean prior is the weighted mean; (d) the residual is centred by the weighted mean. Their effect on C3b and on K5 is tabulated, from re-runs with the existing harness, in `reports/tables/p3e_a2_k5_readings.md` and discussed in `docs/p3e_findings.md`; the blind rebuild's own table (round 3) is cross-referenced there.

## 5. The sentences the round-3 blind rebuild recommended (AUDIT3_AMBIGUITIES.md section D), stated as the code does them

* **G1 (draw order).** For each of the 12 configurations, the parameters are drawn in the order num_leaves, max_depth, min_child_samples, learning_rate, feature_fraction, bagging_fraction, lambda_l2, huber alpha, each as `rng.integers(len(values))` on one `default_rng([42, origin_month, 6])` stream (section 3.3). *Matches the rebuild's suggested sentence.*
* **G2 (folds).** Fold id of training row `i` (rows in `load_id` order) = `default_rng(42).integers(0, 5, n)[i]`. *The rebuild's suggested sentence (`rng.permutation(n)[i] % 5`) is NOT what the code does; the code draws independent integers.* (section 3.1 step 3)
* **G3 (early stopping).** Early stopping watches `l2` (passed as `eval_metric`) and the objective's own `huber` metric on the inner-validation rows with `rpm <= 4`, stops when either has not improved for 50 rounds. *The rebuild's suggested sentence (Huber metric only) is incomplete.* (section 3.3)
* **G4 (init score, zero trees).** `boost_from_average` is left at its default (True); a zero-tree outcome means no correction at all. (3.2, 3.3)
* **G5 (trees at refit).** `n_trees = int(round(mean of the blocks' best_iteration_))`, minimum 1. (3.3)
* **G6 (SINGLE partition).** SINGLE = bag member 0: cities sorted, `sample(frac=1, random_state=0)`, `KMeans(6, n_init=10, random_state=0)`. (section 1)
* **G7 (K5 reading sensitivity).** See section 4 and `docs/p3e_findings.md`.
* **G9 (canonical order).** All fitted quantities, including the monthly premium OLS, are computed on rows sorted by `load_id`. (section 0)

## 6. Quarter-end term and December

* **Premium.** On the non-outlier training rows (`rpm <= 4`, all 48,000 rows sorted by `load_id`, unweighted), for each month `m` of Jan-Oct an OLS (`numpy.linalg.lstsq`) of `y` on `[1, log d, w, is_Flatbed, is_Reefer]` (`w` = standardised `weight_abs`, NaN -> median, standardised by that month-independent full-data mean and ddof-1 standard deviation of the non-outlier rows) gives the Flatbed and Reefer premiums `p_m`. Uniform quarter-end premium per equipment = `mean(p_Mar, p_Jun, p_Sep) - mean(p_m over the 7 other months)` (log points).
* **Application.** Predictions for rows dated in **December**, equipment Flatbed or Reefer, are multiplied by `exp(0.5 * premium)` after the K5 correction; `lambda = 0.5`. Never November, never Dry Van, never the December chart (Dry Van), no ramp. The evidence is post-hoc and suggestive (section 4 of `docs/p3e_findings.md`): the permutation rank of the selected triple is 1/120 (p = 0.0083, not selection-adjusted; selection-adjusted readings 0.033 and 0.166), hence the conservative half-strength.
* **December level.** Persistence: the December predictions use the training level (origin 2025-11-01) and the day-of-week effects; holiday effects cannot be learned from January-October data. The 31 chart rows (Dry Van, Lexington -> Fort Wayne, 360 mi, 32,000 lb) take their coordinates from the training rows of those cities and have no `market_index` or `quote_signal`.

## 7. What is NOT in the model

No market_index or quote_signal feature (harmful in Phase 1), no recency weights, no level multiplier (the policy multiplier is 1.0; the MAE-optimal multiplier on the final model is above one, see `docs/p3e_findings.md`), no row dropping (outliers are kept and down-weighted).
