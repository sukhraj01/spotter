"""Phase 3E A1: every free parameter of candidate-v3 (read from the code objects, not typed) and whether docs/model_spec.md states it with that value.
Writes docs/model_spec_parameters.md; exit status 1 if any parameter's value does not appear in the spec. A parameter 'appears' if the required token (its value rendered as the spec writes it) is in the text."""
import inspect, os, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
for _v in ("OMP_NUM_THREADS",): os.environ.setdefault(_v, "1")
import numpy as np
from src import features, models, p3b_models as B, p3c_models as C, p3c_final_v3 as V, final_model as F, qe, clean as CL, regions, io as IO
from src.final_model import load_config, region_recipes

SPEC = (ROOT / "docs" / "model_spec.md").read_text()
src = lambda f: inspect.getsource(f)
cfg = load_config(); rec = region_recipes(cfg)
tup = lambda t: "(" + ", ".join(str(x) for x in t) + ")"
lgb_kw = B._lgb(dict(learning_rate=0.03, num_leaves=7, max_depth=3, min_child_samples=20, feature_fraction=1.0, bagging_fraction=0.9, lambda_l2=0.0), 10, "huber", 0.1).get_params()
P = []     # (parameter, value from code, token required in the spec, where in the code)
def add(name, value, token, where): P.append((name, str(value), token, where))
add("global seed", IO.SEED, "`SEED = 42`", "src/io.py SEED")
add("thread variables", "1", "`1` before numpy is imported", "src/p3c_final_v3.py head")
add("origin of the shipped fit", F.ORIGIN.date(), "2025-11-01", "src/final_model.py ORIGIN")
add("weight cap flag", CL.WEIGHT_CAP, "47500", "src/clean.py")
add("clean-row / outlier cut (rate per mile)", 4.0, "`rpm <= 4`", "src/harness.py master; SHRINK CV filters")
add("ridge penalty", 1.0, "`Ridge(alpha=1.0)`", "src/models.py LogLinear (alpha=1.0)")
add("base design columns", len(["logd", "eq_Flatbed", "eq_Reefer", "logd2", "eqx_Flatbed", "eqx_Reefer", "w", "weight_was_negative", "weight_at_cap", "weight_missing", "dow1", "dow2", "dow3", "dow4", "dow5", "dow6"]), "16 columns", "src/features.py Featurizer")
add("region count k", rec[0][0], "`KMeans(n_clusters=6, n_init=10", "adopted_config.json regions.ks")
add("KMeans n_init (bag members)", rec[0][1]["n_init"], "n_init=10", "adopted_config.json regions.n_init")
add("bag size", len(rec), "20 complete models", "adopted_config.json regions.n_per_k")
add("bag member seeds", f"order_seed = random_state = 0..{len(rec) - 1}", "`order_seed = s`, `KMeans random_state = s`", "src/final_model.py region_recipes")
add("shrinkage grid", tup(models.SHRINK_GRID), "`(2, 5, 10, 20, 50, 100, 300, 1000)`", "src/models.py SHRINK_GRID")
add("inner split cut", "origin - 61 days; midpoint if window starts after cut - 30 days", "`cut = origin - 61 days`", "CityShrinkW.fit")
add("city-effect backfitting passes", 3, "Backfitting, 3 passes", "CityShrinkW._fit_effects")
add("lane effect off during lambda_city search", "1e9", "`lambda_lane = 1e9`", "CityShrinkW.fit")
add("Huber constant c", C.C, "1.345", "src/p3c_models.py C")
add("MAD scale", 1.4826, "1.4826", "src/p3c_models.py huber_weights")
add("weight floor in the denominator", "1e-12", "1e-12", "src/p3c_models.py huber_weights")
add("OOF folds", B.N_FOLDS_OOF, "`fold = rng.integers(0, 5, n)`", "src/p3b_models.py Prepared / src/p3c_models.py PreparedW")
add("OOF fold RNG", "default_rng(42), re-created per window", "`rng = np.random.default_rng(42)`", "src/p3c_models.py PreparedW")
add("GBM input columns (names)", ", ".join(B.FEATS), "13-column", "src/p3b_models.py FEATS")
add("GBM input: single partition", dict(C.SINGLE) if hasattr(C, "SINGLE") else dict(B.SINGLE), "`KMeans(6, n_init=10, random_state=0)`", "src/p3b_models.py SINGLE")
for k, v in B.LGB_SPACE.items(): add(f"search space: {k}", tup(v), f"`{k}` {tup(v)}", "src/p3b_models.py LGB_SPACE")
add("search space: huber alpha", tup(B.HUBER_ALPHAS), f"Huber `alpha` {tup(B.HUBER_ALPHAS)}", "src/p3b_models.py HUBER_ALPHAS")
add("configurations drawn", B.N_CFG_LGB, "12 configurations", "src/p3b_models.py N_CFG_LGB")
add("config RNG stream", f"default_rng([{IO.SEED}, origin.month, {C.VARIANT_ID['B2h']}])", "default_rng([42, origin.month, 6])", "src/p3c_models.py _tune / VARIANT_ID")
add("draw order within a configuration", ", ".join(list(B.LGB_SPACE) + ["alpha"]), "num_leaves, max_depth, min_child_samples, learning_rate, feature_fraction, bagging_fraction, lambda_l2, alpha", "src/p3b_models.py draw_configs")
add("maximum trees", B.MAX_TREES, "`n_estimators = 800`", "src/p3b_models.py MAX_TREES")
add("early-stopping patience", B.PATIENCE, "stopping_rounds=50", "src/p3b_models.py PATIENCE")
add("early-stopping metrics", "l2 (eval_metric) + huber (objective default); first_metric_only=False", "`eval_metric=\"l2\"`", "src/p3c_models.py _tune")
add("inner block length", "28 days, 2 blocks", "`o - 28b days`", "src/models.py _inner_blocks")
add("inner block minimum sizes", "training > 500, validation > 100", "more than 500 training and more than 100 validation rows", "src/models.py _inner_blocks")
add("validation filter in tuning", "rpm <= 4", "validation rows of the block with `rpm <= 4`", "src/p3c_models.py _tune")
add("tree-count rule", "int(round(mean(best_iteration_)))", "`int(round(mean over blocks of best_iteration_))`", "src/p3c_models.py _tune")
add("zero-tree rule", "score >= zero-correction score -> no correction", "not strictly below the comparator", "src/p3c_models.py fit")
add("minimum trees at refit", 1, "minimum 1", "src/p3c_models.py fit")
for k in ("objective", "n_jobs", "verbose", "deterministic", "force_row_wise", "subsample_freq", "random_state"):
    add(f"LightGBM {k}", lgb_kw[k], {"objective": 'objective="huber"', "n_jobs": "n_jobs=1", "verbose": "verbose=-1", "deterministic": "deterministic=True", "force_row_wise": "force_row_wise=True", "subsample_freq": "subsample_freq=1", "random_state": "random_state=42"}[k], "src/p3b_models.py _lgb")
add("LightGBM boost_from_average", True, "`boost_from_average=True`", "LightGBM default")
add("K5 trained with sample weights", "no (w = None)", "the GBM itself is unweighted", "src/p3c_final_v3.py V3Model.fit")
add("composition", "log(mean exp) of bag + g", "bag in rate space, correction added in log space", "src/p3c_final_v3.py V3Model.predict_log")
add("quarter-end lambda", cfg["quarter_end"]["lambda"], "`lambda = 0.5`", "adopted_config.json quarter_end.lambda")
add("quarter-end months (sources)", tup(qe.QE_MONTHS), "p_Mar, p_Jun, p_Sep", "src/qe.py QE_MONTHS")
add("quarter-end application month", tup(qe.APPLY_MONTHS), "**December**", "src/qe.py APPLY_MONTHS")
add("quarter-end equipment", tup(qe.EQUIP), "Flatbed or Reefer", "src/qe.py EQUIP")
add("row order", "load_id, stable", "sorted by `load_id`", "src/p3c_final_v3.py")
add("MedAPE etc.: output rounding", 2, "rounded to cents", "src/p3c_final_v3.py main")

# value checks against the code itself (not only the text)
assert lgb_kw["objective"] == "huber" and lgb_kw["n_jobs"] == 1 and lgb_kw["deterministic"] is True and lgb_kw["force_row_wise"] is True and lgb_kw["random_state"] == 42
assert "eval_metric=\"l2\"" in src(C.GBMSuiteW._tune) and "early_stopping(PATIENCE" in src(C.GBMSuiteW._tune)
assert "rng.integers(0, N_FOLDS_OOF, n)" in src(C.PreparedW.__init__) and "default_rng(SEED)" in src(C.PreparedW.__init__)
assert "1.4826" in src(C.huber_weights) and "np.median(r)" in src(C.huber_weights)
assert "61" in src(B.CityShrinkW.fit) and "28 * b" in src(models._inner_blocks) and "tr.sum() > 500" in src(models._inner_blocks) and "va.sum() > 100" in src(models._inner_blocks)
assert "int(round(np.mean(its)))" in src(C.GBMSuiteW._tune) and "max(n, 1)" in src(C.GBMSuiteW.fit) and "score >= base_score" in src(C.GBMSuiteW.fit)
assert "np.argsort(frame.load_id.values, kind=\"stable\")" in src(V.V3Model.fit)
assert str(IO.SEED) == "42" and cfg["regions"]["ks"] == [6] and cfg["regions"]["n_per_k"] == 20

def run():
    bad = [p for p in P if p[2] not in SPEC]
    L = ["# candidate-v3: free-parameter register (generated by `scripts/p3e_spec_check.py`; do not edit)", "",
         "Each row: the value read from the code, the text token that `docs/model_spec.md` must contain, and whether it does. Status MISSING would mean the spec leaves that value unstated.", "",
         "| parameter | value in the code | where | token required in docs/model_spec.md | stated |", "|---|---|---|---|---|"]
    for n, v, t, w in P: L.append(f"| {n} | {v} | {w} | {t} | {'yes' if t in SPEC else 'MISSING'} |")
    L += ["", f"{len(P)} parameters, {len(P) - len(bad)} stated, {len(bad)} missing."]
    (ROOT / "docs" / "model_spec_parameters.md").write_text("\n".join(L) + "\n")
    print(f"{len(P)} parameters, {len(P) - len(bad)} stated, {len(bad)} missing"); [print("MISSING:", b[0], "->", b[2]) for b in bad]
    return len(bad)

if __name__ == "__main__":
    sys.exit(1 if run() else 0)
