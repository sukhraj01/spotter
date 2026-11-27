"""P3: outlier treatment (+ scale sweep + robustness of P1/P2 conclusions). usage: p3_outliers.py <adopted window code>"""
import sys
from _p1common import *
win = sys.argv[1] if len(sys.argv) > 1 else "S0"
FK = dict(dow=True)
R = {}
for fam in ("loglin", "lgbm"):
    for t in TREATMENTS:
        R[(fam, t)] = run_cfg(f"P3_{fam}_{t}", FK, win, t, family=fam, desc=f"{fam} {t} window={win}")
rows = []
for fam in ("loglin", "lgbm"):
    st = score_table({t: R[(fam, t)] for t in TREATMENTS}); st.insert(0, "family", fam); rows.append(st)
save(pd.concat(rows), "p3_scores")
# paired comparisons vs T3 (provisional default) and vs T0 (no treatment); all rows and excl-outlier rows
out = []
for fam in ("loglin", "lgbm"):
    res = {t: R[(fam, t)] for t in TREATMENTS}
    for ref in ("T3", "T0"):
        d = flat_compare(res, ref, scopes=("pooled", "common", "mix", "new"))
        d = d[d.metric.isin(["MAE", "MedAPE", "RMSE"])]; d.insert(0, "family", fam); out.append(d)
fc = pd.concat(out); save(fc.round(3), "p3_paired")
# family comparison at the same treatment
fam_cmp = pd.concat([compare(R[("lgbm", t)], R[("loglin", t)], sc, metrics=("MAE", "MedAPE", "RMSE")).assign(treatment=t, scope=sc) for t in TREATMENTS for sc in ("common", "mix")])
save(fam_cmp.round(3), "p3_lgbm_vs_loglin")
# scale-factor sweep (final predictions x s)
sw = []
for (fam, t), r in R.items():
    for s in np.round(np.arange(0.96, 1.0601, 0.01), 2):
        sc = summarize(scaled(r, s))
        sw.append(dict(family=fam, treatment=t, s=s, **{f"{k}_{m}": sc[f"{k}_{m}"] for k in ("common", "mix") for m in ("MAE", "RMSE", "MedAPE", "MAE_excl")}))
SW = pd.DataFrame(sw); save(SW.round(3), "p3_scale_sweep")
# robustness: P1 conclusions (slow / fast / dow) and P2 conclusion (adopted window) under T0, T1, T2 (and T3, T4)
rob1 = []; rob2 = []
for t in TREATMENTS:
    P1 = {"M0": run_cfg(f"P3rob_P1_M0_{t}", {}, "S0", t), "M1_slow": run_cfg(f"P3rob_P1_M1_{t}", dict(market=("slow",)), "S0", t),
          "M2_fast": run_cfg(f"P3rob_P1_M2_{t}", dict(market=("fast",)), "S0", t), "M4_dow": run_cfg(f"P3rob_P1_M4_{t}", dict(dow=True), "S0", t),
          "M5_dow_fast": run_cfg(f"P3rob_P1_M5_{t}", dict(dow=True, market=("fast",)), "S0", t)}
    d = flat_compare(P1, "M0", scopes=("pooled", "common", "mix")); d = d[(d.metric.isin(["MAE", "MedAPE"])) & (d.subset == "all")]; d.insert(0, "treatment", t); rob1.append(d)
    if win != "S0":
        P2 = {"S0": run_cfg(f"P3rob_P2_S0_{t}", FK, "S0", t), win: run_cfg(f"P3rob_P2_{win}_{t}", FK, win, t)}
        d = flat_compare(P2, "S0", scopes=("pooled", "common", "mix", "new")); d = d[(d.metric.isin(["MAE", "MedAPE"])) & (d.subset == "all")]; d.insert(0, "treatment", t); rob2.append(d)
save(pd.concat(rob1).round(3), "p3_robust_P1")
if rob2: save(pd.concat(rob2).round(3), "p3_robust_P2")
