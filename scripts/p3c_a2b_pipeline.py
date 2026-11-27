"""Phase 3C A2 steps (i)-(iii) end to end (diagnostic, decides nothing). The E1a incumbent pipeline (LogLinear(dow) + shrunk city/lane, legacy region partition, T0, expanding window,
origins R1-R6, rolling rows only) is run
  O  : original code, own delta choice (cached P2A_E1a_T2 is the Phase 2A result; re-run here to prove the re-run reproduces it),
  O@e: original code with delta forced to e in HUBER_GRID (step i, same delta),
  O+I: original code with the INDEPENDENT optimiser swapped in (step iii), own delta choice,
  O+R: original code with the converged-reference optimiser swapped in, own delta choice,
  I, I@e: independent implementation (src.p3b_indep) own choice / forced delta, from the A5 cache and re-runs.
Also L1: original IRLS (src.models.irls_lad) vs independent IRLS vs the exact LAD solution (HiGHS) at the structural level and end to end.
Writes reports/tables/p3c_a2_step3_pipeline_mae.csv, p3c_a2_step3_chosen_delta.csv, p3c_a2_l1_structural.csv, p3c_a2_rowwise_T2.csv."""
import sys, pickle, time, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from _p2common import *
from src import models as MD
from src import p3b_indep as I
from src import p3c_huber_diag as H
from src.models import HUBER_GRID, irls_lad, _Lin
from sklearn.linear_model import QuantileRegressor

M = master(); ORIG_FIT = MD._fit_lin; ORIG_LL_FIT = MD.LogLinear.fit
CHOSEN = {}


def mae_by_origin(res):
    out = {}
    for k in ORIGINS:
        g = scope_groups(k, {"m": res})[0]; out[k] = g.point("m")["MAE"]
    return out


def run_orig(tag, huber_fn=None, eps=None, loss="huber"):
    """original pipeline, rolling only. huber_fn: replacement for the huber branch of _fit_lin (optimiser swap)."""
    def patched(l, X, y, w, alpha=1.0, eps=1.35):
        if l == "huber" and huber_fn is not None:
            assert w is None; return _Lin(*huber_fn(X, y, eps))
        return ORIG_FIT(l, X, y, w, alpha=alpha, eps=eps)
    MD._fit_lin = patched
    models = []
    def mk(f):
        m = CityShrink(LogLinear(f, loss=loss, eps=eps), use_lane=True, region_k=6, symmetric=True); models.append(m); return m
    # capture the chosen eps per origin through the harness' own meta (model.chosen_eps)
    r = run_experiment(mk, lambda c: Featurizer(ctx=c, dow=True), Expanding(), keep_all, f"P3C_A2_{tag}", holdout=False, save=False, verbose=False)
    MD._fit_lin = ORIG_FIT
    r.meta = {k: m.base.chosen_eps for k, m in zip(ORIGINS, models)}
    return r


def ind_fn(X, y, e): b0, b = I.huber(X, y, e); return b0, b
def ref_fn(X, y, e): s = H.fit_reference(X, y, e); return s["b0"], s["b"]


rows = []; chosen_rows = []
def add(impl, variant, res=None, mae=None, chosen=None):
    mae = mae or mae_by_origin(res)
    rows.append(dict(implementation=impl, variant=variant, **{f"{k}_MAE": v for k, v in mae.items()}, common_MAE=float(np.mean([mae[k] for k in ("R4", "R5", "R6")]))))
    if chosen is not None: chosen_rows.append(dict(implementation=impl, variant=variant, **{f"{k}_eps": chosen.get(k) for k in ORIGINS}))

# ---- original, own delta (re-run) and cached Phase 2A result
cached = load_result("P2A_E1a_T2"); t0 = run_orig("own"); add("original", "own delta (re-run)", t0, chosen=t0.meta); add("original", "own delta (cached P2A_E1a_T2)", cached, chosen=t0.meta)
assert np.allclose(np.sort(t0.rolling.pred.values), np.sort(cached.rolling.pred.values)), "re-run does not reproduce cached T2"
for e in HUBER_GRID:
    r = run_orig(f"e{e}", eps=e); add("original", f"delta forced eps={e}", r, chosen={k: e for k in ORIGINS})
r = run_orig("ind", huber_fn=ind_fn); add("original code + independent optimiser", "own delta", r, chosen=r.meta)
r = run_orig("ref", huber_fn=ref_fn); add("original code + converged reference optimiser", "own delta", r, chosen=r.meta)
for e in HUBER_GRID:
    r = run_orig(f"ref_e{e}", huber_fn=ref_fn, eps=e); add("original code + converged reference optimiser", f"delta forced eps={e}", r, chosen={k: e for k in ORIGINS})
# L2 reference T0 (no robustness) for the context of the gaps
add("original", "T0 (L2, no robust loss)", load_result("P2A_C0"))

# ---- independent implementation: own choice (A5 cache) and forced delta
A5 = pickle.load(open(ROOT / "reports" / "cache" / "p3b_a5_results.pkl", "rb"))
D, CITIES = I.load(ROOT / "data" / "train_test.csv"); NC = len(CITIES)
def ind_mae(roll):
    out = {}
    for k in ORIGINS:
        rid, p = roll[k]; y = D.posted_rate.values[rid]; out[k] = float(np.abs(p - y).mean())
    return out
add("independent", "own delta (A5 cache E1a_T2)", mae=ind_mae(A5["E1a_T2"]["roll"]))
indp = {}
orig_h = I.HGRID
for e in HUBER_GRID:
    I.HGRID = (e,)
    res = I.run(dict(loss="huber", filt="none", feats=dict(dow=True), city="shrink"), D, NC, origins=list(ORIGINS), holdout=False)
    add("independent", f"delta forced eps={e}", mae=ind_mae(res["roll"]), chosen={k: e for k in ORIGINS}); indp[e] = res["roll"]
I.HGRID = orig_h
tab = pd.DataFrame(rows); save(tab.round(4), "p3c_a2_step3_pipeline_mae"); save(pd.DataFrame(chosen_rows), "p3c_a2_step3_chosen_delta")

# ---- row-wise comparison at R2 (original own vs independent own, and original@1.35 vs independent@1.1 etc.)
def rw(a_rid, a_p, b_rid, b_p):
    a = pd.Series(a_p, index=a_rid); b = pd.Series(b_p, index=b_rid); i = a.index.intersection(b.index); d = (a[i] - b[i]).abs(); return len(i), float(d.max()), float(d.mean()), float((a[i] / b[i] - 1).abs().max() * 100)
rr = []
for k in ORIGINS:
    o_k = cached.rolling[cached.rolling.origin == k]; i_rid, i_p = A5["E1a_T2"]["roll"][k]
    n, mx, mn, mxp = rw(o_k.rid.values, o_k.pred.values, i_rid, i_p)
    rr.append(dict(origin=k, comparison="original own vs independent own", n=n, max_abs_diff_usd=mx, mean_abs_diff_usd=mn, max_pct_diff=mxp))
    o2 = t0.rolling[t0.rolling.origin == k]
    for e in HUBER_GRID:
        n, mx, mn, mxp = rw(o_k.rid.values, o_k.pred.values, *indp[e][k]); rr.append(dict(origin=k, comparison=f"original own vs independent forced eps={e}", n=n, max_abs_diff_usd=mx, mean_abs_diff_usd=mn, max_pct_diff=mxp))
save(pd.DataFrame(rr).round(4), "p3c_a2_rowwise_T2")

# ---- L1: structural-level comparison against the exact LAD solution
l1 = []
for key, o in ORIGINS.items():
    tr_all, te = rolling_split(M, o); _, end = fold_test_range(o); ctx = build_ctx([label_free(M[M.date <= end])])
    f = Featurizer(ctx=ctx, dow=True).fit(label_free(tr_all)); X = f.transform(label_free(tr_all)).values; Xte = f.transform(label_free(te)).values
    y = np.log(tr_all[LABEL].values); yte = np.log(te[LABEL].values)
    dtr = D[D.date < o]; dz = I.Design(dow=True).fit(dtr); Xi = dz.X(dtr); Xite = dz.X(D[(D.date >= o) & (D.date <= end)])
    b0, b = irls_lad(X, y); i0, ib = I.lad(Xi, y)
    t = time.time(); q = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(X, y); tq = time.time() - t
    p_o = b0 + Xte @ b; p_i = i0 + Xite @ ib; p_q = q.intercept_ + Xte @ q.coef_
    l1.append(dict(origin=key, lp_seconds=tq, sumabs_irls_orig=float(np.abs(y - b0 - X @ b).sum()), sumabs_irls_ind=float(np.abs(y - i0 - Xi @ ib).sum()), sumabs_exact=float(np.abs(y - q.intercept_ - X @ q.coef_).sum()),
                   maxabs_pred_orig_ind=float(np.abs(p_o - p_i).max()), maxabs_pred_orig_exact=float(np.abs(p_o - p_q).max()), maxabs_pred_ind_exact=float(np.abs(p_i - p_q).max()),
                   test_MAE_orig=H.mae_rate(yte, p_o), test_MAE_ind=H.mae_rate(yte, p_i), test_MAE_exact=H.mae_rate(yte, p_q)))
    print(key, "L1 done", flush=True)
save(pd.DataFrame(l1).round(6), "p3c_a2_l1_structural")
