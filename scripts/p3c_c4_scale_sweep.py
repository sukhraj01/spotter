"""C4: scale sweep of the chosen candidate (candidate-v3 = K5) against B3 on the Phase 3B grid (s = 0.950..1.050 step 0.005): MAE-optimal multiplier, and the edge over B3 at each common
level error -5..+5 pp (all rows and outlier rows removed; common and mix scopes). From cached predictions only. Also candidate-v2 (C3b) and candidate-final for context."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _p3bcommon import *
from src.metrics import point_metrics
from src.level import level_bias_pct
MODELS = {"V3": "P3C_K5", "V2": "P3B_C3b", "FINAL": "P2C_BASE", "B3": "B3_ref"}
R = {k: load_result(v) for k, v in MODELS.items()}; SCOPES = ["common", "mix"]; G = {sc: scope_groups(sc, R) for sc in SCOPES}
def metr(sc, model, s, sub):
    tot = {}
    for g in G[sc]:
        m = np.ones(len(g.y), bool) if sub == "all" else ~g.out
        v = point_metrics(g.y[m], g.preds[model][m] * s)
        for k in ("MAE", "MedAPE", "RMSE"): tot[k] = tot.get(k, 0) + g.coef * v[k]
    return tot
S_GRID = np.round(np.arange(0.95, 1.0501, 0.005), 4)
SW = pd.DataFrame([dict(scope=sc, model=m, labels="all rows" if sub == "all" else "outlier rows removed", s=s, **metr(sc, m, s, sub)) for sc in SCOPES for m in MODELS for sub in ("all", "excl") for s in S_GRID])
save(SW.round(4), "p3c_c4_scale_sweep")
FINE = np.round(np.arange(0.94, 1.0601, 0.0005), 4); opt = []
for sc in SCOPES:
    for m in MODELS:
        for sub in ("all", "excl"):
            v = np.array([metr(sc, m, s, sub)["MAE"] for s in FINE]); j = int(v.argmin())
            opt.append(dict(scope=sc, model=m, labels="all rows" if sub == "all" else "outlier rows removed", s_opt=FINE[j], MAE_at_opt=v[j], MAE_at_1=metr(sc, m, 1.0, sub)["MAE"], gain_vs_1=metr(sc, m, 1.0, sub)["MAE"] - v[j]))
save(pd.DataFrame(opt).round(4), "p3c_c4_optimal_multiplier")
edge = []
for sc in SCOPES:
    for sub in ("all", "excl"):
        for e in range(-5, 6):
            s = 1 + e / 100; f, b, v2, fin = (metr(sc, m, s, sub) for m in ("V3", "B3", "V2", "FINAL"))
            edge.append(dict(scope=sc, labels="all rows" if sub == "all" else "outlier rows removed", level_error_pct=e, V3_MAE=f["MAE"], B3_MAE=b["MAE"], edge_over_B3=b["MAE"] - f["MAE"], V2_edge_over_B3=b["MAE"] - v2["MAE"], FINAL_edge_over_B3=b["MAE"] - fin["MAE"],
                             V3_MedAPE=f["MedAPE"], B3_MedAPE=b["MedAPE"], V3_RMSE=f["RMSE"], B3_RMSE=b["RMSE"], V3_better_than_B3_MAE=bool(f["MAE"] < b["MAE"])))
E = pd.DataFrame(edge); save(E.round(6), "p3c_c4_edge_over_b3")
M = master(); po = []
for mdl in ("V3", "V2", "FINAL", "B3"):
    r = R[mdl]
    for k in ORIGINS:
        x = r.rolling[r.rolling.origin == k]; m = M.loc[x.rid.values]; y, p, out = m.posted_rate.values, x.pred.values, m.out.values
        b = level_bias_pct(y, p, out); po.append(dict(model=mdl, origin=k, level_error_pct=b, MAE_measured=np.abs(p - y).mean(), MAE_if_level_error_removed=np.abs(p * float(np.exp(-b / 100)) - y).mean()))
PO = pd.DataFrame(po); save(PO.round(6), "p3c_c4_past_origin_level_errors")
print("V3 beats B3 (MAE) at every common level error -5..+5, all scopes/labels:", bool(E.V3_better_than_B3_MAE.all()), "; minimum edge", float(E.edge_over_B3.min()))
