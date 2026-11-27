"""Phase 3E A2: K5 (and C3b) under each unstated-design-choice reading, with the existing harness (rolling origins R1-R6 + city holdout, same protocol as p3c_b_run.py).
For every reading: the C3b bagged stack under the reading (harness run) and the K5 result = that stack's log-prediction + the Huber-GBM correction fitted on the
reading's weighted single-partition stack (harness run, composed exactly as scripts/p3c_b_run.py compose_one). No model is changed and nothing is adopted; the shipped reading is
re-run first and checked against the cached P3B_C3b / P3C_K5 results.
Usage: python scripts/p3e_a2_k5_readings.py [tag ...]      (no tags = all). Outputs: reports/tables/p3e_a2_k5_readings.csv/.md (when all tags are cached), cache P3E_*."""
import pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _p3bcommon import *
from _common import save
from src.harness import CACHE, Result, Spec, load_result
from src.p3b_models import build_stack_spec, HuberWeighted
from src.p3c_models import GBMSuiteW
from src.p3e_readings import Reading, GBMSuiteWR, StackR
from src.p3b_common import scope_table
from src.windows import Expanding, keep_all

READINGS = {
    "shipped": Reading(),
    "cv_unweighted": Reading(cv_w=False),
    "centre_mean": Reading(centre="mean"),
    "prior_unweighted": Reading(prior_w=False),
    "rcentre_unweighted": Reading(rcentre_w=False),
    "centre_zero": Reading(centre="zero"),
}
TEXT = {"shipped": "shipped reading (weights in inner CV; median centring; weighted region prior; weighted residual centring)",
        "cv_unweighted": "weights NOT used in the inner CV that selects the shrinkage strengths",
        "centre_mean": "weight rule centred at the mean of the first-pass residuals (not the median)",
        "prior_unweighted": "region-mean prior = unweighted mean",
        "rcentre_unweighted": "residual centred by the unweighted mean before the effects are formed",
        "centre_zero": "weight rule centred at zero (|r|); the Phase 3C A3 reading R_a"}


def stack_spec(rd):
    st = build_stack_spec("v3", RECIPES, FINAL_FK, city="W", wrapper=lambda f, make_bag, make_single: HuberWeighted(f, make_bag))
    return Spec("c3b_r", lambda f: StackR(f, st.model_factory, rd), st.feature_fn, Expanding(), keep_all)


def gbm_spec(rd): return Spec("gbmw_r", lambda f: GBMSuiteWR(f, rd, which=("B2h",)), lambda c: Featurizer3(ctx=c, **FINAL_FK), Expanding(), keep_all)


def compose_k5(raw, F, name):
    fr = F.rolling.set_index(["origin", "rid"]).pred; fh = F.hold.set_index(["origin", "rep", "rid"]).pred; roll, hold = [], []
    for (k, rep), (rid, P) in raw["raw"].items():
        idx = pd.MultiIndex.from_arrays([[k] * len(rid), rid]) if rep is None else pd.MultiIndex.from_arrays([[k] * len(rid), [rep] * len(rid), rid])
        Fl = np.log((fr if rep is None else fh).reindex(idx).values)
        d = dict(origin=k, rid=rid, pred=np.exp(Fl + P["B2h"]))
        (roll if rep is None else hold).append(pd.DataFrame(d if rep is None else {**d, "rep": rep}))
    r = Result(name, pd.concat(roll, ignore_index=True), pd.concat(hold, ignore_index=True), pd.DataFrame(), {"fits": raw["fits"]}, name); r.save(); return r


def run_one(tag):
    rd = READINGS[tag]
    if not (CACHE / f"P3E_C3b_{tag}.pkl").exists() and not (CACHE / f"P3E_C3b_{tag}").exists():
        try: load_result(f"P3E_C3b_{tag}")
        except Exception: run(stack_spec(rd), f"P3E_C3b_{tag}", desc=TEXT[tag])
    F = load_result(f"P3E_C3b_{tag}")
    rawf = CACHE / f"P3E_GBM_{tag}__raw.pkl"
    if not rawf.exists(): run(gbm_spec(rd), f"P3E_GBM_{tag}", multi=True, desc=TEXT[tag])
    raw = pickle.load(open(rawf, "rb")); return F, compose_k5(raw, F, f"P3E_K5_{tag}")


def table(tags):
    final = load_result("P2C_BASE"); rows = []
    for tag in tags:
        C3, K5 = load_result(f"P3E_C3b_{tag}"), load_result(f"P3E_K5_{tag}")
        sc, sk, sg = scope_table(C3, final, ("mix", "common")), scope_table(K5, final, ("mix", "common")), scope_table(K5, C3, ("mix", "common"))
        trees = [v["B2h"]["n_trees"] for v in K5.meta["fits"].values() if "B2h" in v]
        rows.append(dict(reading=tag, description=TEXT[tag], C3b_common_MAE=sc["common_MAE"], C3b_mix_MAE=sc["mix_MAE"], K5_common_MAE=sk["common_MAE"], K5_mix_MAE=sk["mix_MAE"],
                         K5_minus_C3b_common=sg["common_MAE_diff"], K5_minus_C3b_mix=sg["mix_MAE_diff"], mix_ci_lo=sg["mix_MAE_lo"], mix_ci_hi=sg["mix_MAE_hi"],
                         K5_gain_mix=-sg["mix_MAE_diff"], K5_gain_common=-sg["common_MAE_diff"], mean_K5_trees=float(np.mean(trees))))
    t = pd.DataFrame(rows); t["clears_1.0_margin_mix"] = t.K5_gain_mix >= 1.0; t["clears_1.0_margin_common"] = t.K5_gain_common >= 1.0
    return t


def centre_check():
    """mean and median of the first-pass (unweighted ridge) residuals at each rolling origin: with an unpenalised intercept the mean is zero to rounding, so centring at the mean = centring at zero != centring at the median."""
    import copy
    from src.features import build_ctx, label_free, LABEL
    from src.split import ORIGINS, rolling_split, fold_test_range
    from src.models import LogLinear
    M = master(); rows = []
    for k, o in ORIGINS.items():
        tr, te = rolling_split(M, o); ctx = build_ctx([label_free(M[M.date <= fold_test_range(o)[1]])]); y = np.log(tr[LABEL].values); fr = label_free(tr)
        r = y - LogLinear(copy.copy(Featurizer3(ctx=ctx, **FINAL_FK)), loss="l2").fit(fr, y, None, o).predict_log(fr)
        rows.append(dict(origin=k, mean_residual=r.mean(), median_residual=float(np.median(r))))
    d = pd.DataFrame(rows); d.to_csv(TAB / "p3e_a2_firstpass_residual_centre.csv", index=False); print(d.to_string())


if __name__ == "__main__":
    tags = sys.argv[1:] or list(READINGS)
    for tg in tags: run_one(tg); print("done", tg, flush=True)
    if set(READINGS) <= {p.name.split("P3E_K5_")[1].split(".")[0] for p in CACHE.glob("P3E_K5_*") if p.name.startswith("P3E_K5_")} or not sys.argv[1:]:
        t = table(list(READINGS))
        sh = t.set_index("reading").loc["shipped"]; c3 = load_result("P3B_C3b"); k5 = load_result("P3C_K5")
        for nm, cached, new in (("C3b", c3, load_result("P3E_C3b_shipped")), ("K5", k5, load_result("P3E_K5_shipped"))):
            a = cached.rolling.set_index(["origin", "rid"]).pred; b = new.rolling.set_index(["origin", "rid"]).pred.reindex(a.index)
            ah = cached.hold.set_index(["origin", "rep", "rid"]).pred; bh = new.hold.set_index(["origin", "rep", "rid"]).pred.reindex(ah.index)
            print(f"CHECK shipped-reading {nm} vs cached: max abs diff rolling ${float((a - b).abs().max()):.6f}, holdout ${float((ah - bh).abs().max()):.6f}")
        save(t.round(3), "p3e_a2_k5_readings")
        centre_check()
