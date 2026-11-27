"""A1 scale sweep + measured scenario table; A2 level-error distribution. From CACHED predictions only (FINAL = P2C_BASE, B3 = B3_ref, incumbent = P2A_C0)."""
from _p3bcommon import *
from src.metrics import point_metrics
from src.level import level_bias_pct, level_error_rms
MODELS = {"FINAL": "P2C_BASE", "B3": "B3_ref", "INCUMBENT": "P2A_C0"}
R = {k: load_result(v) for k, v in MODELS.items()}
SCOPES = ["common", "mix"]
G = {sc: scope_groups(sc, R) for sc in SCOPES}

def metr(sc, model, s, sub):
    """coef-combined point metrics of model*s on scope sc, subset 'all' (outliers in labels) or 'excl' (outlier rows removed)."""
    tot = {}
    for g in G[sc]:
        m = np.ones(len(g.y), bool) if sub == "all" else ~g.out
        v = point_metrics(g.y[m], g.preds[model][m] * s)
        for k in ("MAE", "MedAPE", "RMSE"): tot[k] = tot.get(k, 0) + g.coef * v[k]
    return tot

S_GRID = np.round(np.arange(0.95, 1.0501, 0.005), 4)
rows = []
for sc in SCOPES:
    for mdl in MODELS:
        for sub in ("all", "excl"):
            for s in S_GRID:
                rows.append(dict(scope=sc, model=mdl, labels="all rows" if sub == "all" else "outlier rows removed", s=s, **metr(sc, mdl, s, sub)))
SW = pd.DataFrame(rows); save(SW.round(4), "p3b_a1_scale_sweep")
# MAE-optimal multiplier (fine grid 0.0005) and the measured edge over B3 at each common level error
FINE = np.round(np.arange(0.94, 1.0601, 0.0005), 4); opt = []
for sc in SCOPES:
    for mdl in MODELS:
        for sub in ("all", "excl"):
            v = np.array([metr(sc, mdl, s, sub)["MAE"] for s in FINE]); j = int(v.argmin())
            opt.append(dict(scope=sc, model=mdl, labels="all rows" if sub == "all" else "outlier rows removed", s_opt=FINE[j], MAE_at_opt=v[j], MAE_at_1=metr(sc, mdl, 1.0, sub)["MAE"], gain_vs_1=metr(sc, mdl, 1.0, sub)["MAE"] - v[j]))
OPT = pd.DataFrame(opt); save(OPT.round(4), "p3b_a1_optimal_multiplier")
edge = []
for sc in SCOPES:
    for sub in ("all", "excl"):
        for e in range(-5, 6):
            s = 1 + e / 100
            f, b, i = (metr(sc, m, s, sub) for m in ("FINAL", "B3", "INCUMBENT"))
            edge.append(dict(scope=sc, labels="all rows" if sub == "all" else "outlier rows removed", level_error_pct=e, FINAL_MAE=f["MAE"], B3_MAE=b["MAE"], edge_over_B3=b["MAE"] - f["MAE"], FINAL_MedAPE=f["MedAPE"], B3_MedAPE=b["MedAPE"], FINAL_RMSE=f["RMSE"], B3_RMSE=b["RMSE"]))
EDGE = pd.DataFrame(edge); save(EDGE.round(3), "p3b_a1_edge_over_b3")
# the scenario table in that layout, from measured values (common scope = that scope; mix scope alongside)
scen = []
for sc in SCOPES:
    for met in ("MAE", "MedAPE", "RMSE"):
        for sub, lab in (("all", "all rows (labels include outliers)"), ("excl", "outlier rows removed (labels clean)")):
            if met != "MAE" and sub == "excl": continue
            ref = {m: metr(sc, m, 1.0, sub)[met] for m in ("FINAL", "B3")}
            for e in range(-3, 4):
                s = 1 + e / 100; f, b = metr(sc, "FINAL", s, sub)[met], metr(sc, "B3", s, sub)[met]
                scen.append(dict(scope=sc, metric=met, labels=lab, level_error_pct=e, value=f, delta_vs_zero=f - ref["FINAL"], B3_value=b, edge_of_model_over_B3=b - f, edge_at_zero=ref["B3"] - ref["FINAL"], how="measured"))
SC = pd.DataFrame(scen); save(SC.round(3), "p3b_a1_scenarios_measured")
# past-origin level errors from R1-R6 (measured, no interpolation): FINAL and B3 at their own signed level bias, and with the bias scaled away
M = master(); po = []
for mdl in ("FINAL", "B3", "INCUMBENT"):
    r = R[mdl]
    for k in ORIGINS:
        x = r.rolling[r.rolling.origin == k]; m = M.loc[x.rid.values]; y, p, out = m.posted_rate.values, x.pred.values, m.out.values
        b = level_bias_pct(y, p, out); s0 = float(np.exp(-b / 100))
        po.append(dict(model=mdl, origin=k, level_error_pct=b, MAE_measured=np.abs(p - y).mean(), MAE_if_level_error_removed=np.abs(p * s0 - y).mean(),
                       MedAPE_measured=100 * np.median(np.abs(p - y) / y), MedAPE_if_removed=100 * np.median(np.abs(p * s0 - y) / y)))
PO = pd.DataFrame(po); PO["cost_of_level_error"] = PO.MAE_measured - PO.MAE_if_level_error_removed
pv = PO.pivot(index="origin", columns="model", values="MAE_measured"); PO = PO.merge(pv[["B3"]].rename(columns={"B3": "B3_MAE"}).reset_index(), on="origin"); PO["edge_over_B3_measured"] = PO.B3_MAE - PO.MAE_measured
save(PO.round(3), "p3b_a1_past_origin_level_errors")

# ------------------------------------------------------------------------------------------------ A2
fin = PO[PO.model == "FINAL"].set_index("origin"); E6 = fin.level_error_pct.values                  # six signed level errors (percent, bias = log pred - log y)
rms = level_error_rms(E6)
cm = G["common"]; b_common = float(np.mean([fin.loc[k, "level_error_pct"] for k in ("R4", "R5", "R6")]))   # the common-scope predictions already carry this bias
def exp_mae(model, errs, s=1.0, w=None):
    """expected common-scope MAE (all rows) when the realised level error is e (percent): predictions scaled to carry level error e, times policy multiplier s."""
    errs = np.asarray(errs, float); w = np.ones(len(errs)) / len(errs) if w is None else w
    return float(sum(wi * metr("common", model, s * np.exp((e - b_common) / 100), "all")["MAE"] for e, wi in zip(errs, w)))
from scipy.stats import norm
zq = norm.ppf((np.arange(41) + 0.5) / 41) * rms                                                        # 41 equally likely quantiles of N(0, rms^2)
DISTS = {"(i) empirical (six origins)": E6, "(ii) normal(0, historical RMS)": zq, "(iii-a) empirical +1pp": E6 + 1, "(iii-b) empirical -1pp": E6 - 1}
SG = np.round(np.arange(0.96, 1.0401, 0.005), 4); out = []
for nm, errs in DISTS.items():
    for mdl in ("FINAL", "B3"):
        v = np.array([exp_mae(mdl, errs, s) for s in SG]); j = int(v.argmin())
        out.append(dict(distribution=nm, model=mdl, mean_error_pct=float(np.mean(errs)), rms_pct=float(np.sqrt(np.mean(np.square(errs)))), expected_MAE_at_policy_s1=exp_mae(mdl, errs, 1.0), s_opt=SG[j], expected_MAE_at_s_opt=v[j], gain_from_s_opt=exp_mae(mdl, errs, 1.0) - v[j], policy_optimal=bool(abs(SG[j] - 1.0) < 1e-9)))
A2 = pd.DataFrame(out); save(A2.round(4), "p3b_a2_level_error_distribution")
save(pd.DataFrame(dict(origin=list(ORIGINS), level_error_pct=E6)).round(3).assign(rms_pct=rms, common_scope_bias_pct=b_common), "p3b_a2_inputs")
