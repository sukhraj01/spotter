"""Phase 3C A3 (+ A4d delta grid): (1) the second implementation of C3b (src/p3c_indep.py, from the spec) vs the original C3b (cached P3B_C3b), prediction by prediction;
(2) every unstated design choice of C3b as an explicit reading, quantified vs candidate-final on all scopes and origins; (3) where the weights enter (structure / effects / both);
(4) the gain as a function of the Huber constant c (plateau or spike?). Diagnostic only: nothing is adopted here.
Outputs: reports/tables/p3c_a3_*.csv (+ cached harness Results under reports/cache/P3C_*)."""
import os, sys, pickle
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(_v, "1")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from _common import save
from src import p3b_indep as I, p3c_indep as J
from src.harness import Result, load_result, master
from src.p3b_common import scope_table, origin_diffs

D, CITIES = I.load(ROOT / "data" / "train_test.csv"); NC = len(CITIES)
KEYS = list(I.ORIG)
READINGS = {
    "indep_base (spec reading = code)": {},
    "R_a centre residual at 0, not at the median": dict(centre="zero"),
    "R_b weights NOT used in the inner CV for lambda": dict(cv_w=False),
    "R_c unweighted region-mean prior": dict(prior_w=False),
    "R_d unweighted centring of the residual": dict(rcentre_w=False),
    "R_e all four alternatives (a-d) together": dict(centre="zero", cv_w=False, prior_w=False, rcentre_w=False),
    "W_s weights in the structural fit only": dict(w_city=False),
    "W_c weights in city/lane effects only (structure plain L2)": dict(w_struct=False),
}
CGRID = [0.5, 0.75, 1.0, 1.345, 2.0, 3.0, 5.0, 10.0, 1e6]


def task(name, rd, key, rep):
    o = I.ORIG[key]; _, end = I.test_range(o); tr = D[D.date < o]; te = D[(D.date >= o) & (D.date <= end)]
    if rep is None: return name, key, rep, te.rid.values, J.fit_predict_c3b(tr, te, o, NC, rd)
    new = I.city_plan(D, key)[rep]; mtr = ~(tr.pickup.isin(new) | tr.delivery.isin(new)).values; mte = (te.pickup.isin(new) | te.delivery.isin(new)).values
    return name, key, rep, te.rid.values[mte], J.fit_predict_c3b(tr[mtr], te[mte], o, NC, rd)


def to_result(name, out):
    roll = pd.concat([pd.DataFrame({"origin": k, "rid": rid, "pred": p}) for n, k, r, rid, p in out if r is None], ignore_index=True)
    hold = pd.concat([pd.DataFrame({"origin": k, "rep": r, "rid": rid, "pred": p}) for n, k, r, rid, p in out if r is not None], ignore_index=True)
    return Result(name, roll, hold, pd.DataFrame(), {}, name)


def run_variants(variants):
    tasks = []
    for name, rd in variants.items():
        tasks += [(name, rd, k, None) for k in KEYS] + [(name, rd, k, r) for k in I.COMMON for r in range(10)]
    out = Parallel(n_jobs=7)(delayed(task)(*t) for t in tasks)
    return {name: to_result(name, [x for x in out if x[0] == name]) for name in variants}


def summary_row(label, res, ref):
    row = dict(variant=label, **scope_table(res, ref)); row.update(origin_diffs(res, ref)); return row


if __name__ == "__main__":
    final = load_result("P2C_BASE"); c3b = load_result("P3B_C3b")
    f = ROOT / "reports" / "cache" / "p3c_a3_results.pkl"
    if f.exists(): R = pickle.load(open(f, "rb"))
    else:
        variants = {**{k: v for k, v in READINGS.items()}, **{f"c={c:g}": dict(c=c) for c in CGRID if c != 1.345}}
        R = run_variants(variants); pickle.dump(R, open(f, "wb"))
    base = R["indep_base (spec reading = code)"]
    # ---- (1) row-by-row comparison independent vs original
    rows = []
    for k in KEYS:
        a = base.rolling[base.rolling.origin == k].set_index("rid").pred; b = c3b.rolling[c3b.rolling.origin == k].set_index("rid").pred.reindex(a.index)
        rows.append(dict(scope=f"rolling {k}", n=len(a), max_abs_diff_usd=float((a - b).abs().max()), max_rel_diff=float((a / b - 1).abs().max())))
    ah = base.hold.set_index(["origin", "rep", "rid"]).pred; bh = c3b.hold.set_index(["origin", "rep", "rid"]).pred.reindex(ah.index)
    rows.append(dict(scope="city holdout (R4-R6 x 10)", n=len(ah), max_abs_diff_usd=float((ah - bh).abs().max()), max_rel_diff=float((ah / bh - 1).abs().max())))
    save(pd.DataFrame(rows), "p3c_a3_rowwise_independent_vs_original")
    # ---- (2)/(3) readings and where the weights enter, each vs candidate-final; the original C3b row for reference
    tab = [summary_row("ORIGINAL C3b (cached P3B_C3b)", c3b, final)] + [summary_row(n, R[n], final) for n in READINGS]
    t = pd.DataFrame(tab)
    t["mix_MAE_diff_vs_original_C3b"] = [np.nan] + [scope_table(R[n], c3b, scopes=("mix",))["mix_MAE_diff"] for n in READINGS]
    keep = ["variant", "mix_MAE_diff", "mix_MAE_lo", "mix_MAE_hi", "common_MAE_diff", "pooled_MAE_diff", "new_MAE_diff", "mix_MedAPE_diff", "mix_RMSE_diff"] + [f"R{i}_diff" for i in range(1, 7)] + ["mix_MAE_diff_vs_original_C3b"]
    save(t[keep].round(3), "p3c_a3_readings_vs_final")
    # ---- (4) c grid
    g = [summary_row(f"c={c:g}" + (" (= candidate-final: no down-weighting)" if c == 1e6 else ""), (c3b if c == 1.345 else R[f"c={c:g}"]), final) for c in CGRID]
    gt = pd.DataFrame(g); gt.insert(1, "c", CGRID)
    save(gt[["variant", "c", "mix_MAE_diff", "mix_MAE_lo", "mix_MAE_hi", "common_MAE_diff", "pooled_MAE_diff", "new_MAE_diff", "mix_MedAPE_diff", "mix_RMSE_diff"] + [f"R{i}_diff" for i in range(1, 7)]].round(3), "p3c_a4d_c_grid")
    # sanity: c = 1e6 must equal candidate-final to rounding
    r6 = R["c=1e+06"]; a = r6.rolling.set_index(["origin", "rid"]).pred; b = final.rolling.set_index(["origin", "rid"]).pred.reindex(a.index)
    print("c=1e6 vs candidate-final max abs diff", float((a - b).abs().max()))
