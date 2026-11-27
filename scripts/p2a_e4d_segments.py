"""E4d: segment error analysis of the incumbent and the adopted configuration (rolling-origin rows, pooled over R1-R6;
test windows overlap by design (A18), so a row can appear in two origins)."""
import json
from _p2common import *
from src.metrics import distance_bucket, point_metrics
M = master()
cfg = json.load(open(TAB / "adopted_config.json"))
MODELS = {"incumbent (C0)": load_result("P2A_C0"), "adopted (candidate)": load_result(cfg["rolling_result_name"])}
WB = [-1, 10000, 20000, 30000, 40000, 47499, 1e9]; WL = ["<=10k", "10-20k", "20-30k", "30-40k", "40-47.5k", "at cap 47.5k"]
rows = []
for lab, r in MODELS.items():
    x = r.rolling.merge(M[["rid", "equipment", "distance", "weight_abs", "posted_rate", "out", "date"]], on="rid")
    x["distance_bucket"] = distance_bucket(x.distance)
    x["weight_bin"] = pd.cut(x.weight_abs, WB, labels=WL).astype(object).fillna("missing")
    x["month"] = x.date.dt.strftime("%m-%b")
    for seg in ("distance_bucket", "equipment", "weight_bin", "month"):
        for k, g in x.groupby(seg):
            pm = point_metrics(g.posted_rate, g.pred); pe = point_metrics(g.posted_rate[~g.out], g.pred[~g.out])
            rows.append(dict(model=lab, segment=seg, value=k, n=len(g), MAE=pm["MAE"], MedAPE=pm["MedAPE"], MAE_excl=pe["MAE"], MedAPE_excl=pe["MedAPE"], outlier_share_sq_err=float(((g.pred - g.posted_rate)[g.out] ** 2).sum() / ((g.pred - g.posted_rate) ** 2).sum())))
    s = summarize(r)
    for sc in ("seen", "new"):
        rows.append(dict(model=lab, segment="seen_vs_new_city (holdout, mean over repeats)", value=sc, n=np.nan, MAE=s[f"{sc}_MAE"], MedAPE=s[f"{sc}_MedAPE"], MAE_excl=s[f"{sc}_MAE_excl"], MedAPE_excl=np.nan, outlier_share_sq_err=np.nan))
    for sc in ("pooled", "common"):
        g = scope_groups(sc, {"m": r})[0]; e2 = (g.preds["m"] - g.y) ** 2
        rows.append(dict(model=lab, segment="outlier share of squared error", value=sc, n=len(g.y), MAE=np.nan, MedAPE=np.nan, MAE_excl=np.nan, MedAPE_excl=np.nan, outlier_share_sq_err=float(e2[g.out].sum() / e2.sum())))
    gn = scope_groups("new", {"m": r}); sh = np.mean([((g.preds["m"] - g.y) ** 2)[g.out].sum() / ((g.preds["m"] - g.y) ** 2).sum() for g in gn])
    rows.append(dict(model=lab, segment="outlier share of squared error", value="new-city rows", n=np.nan, MAE=np.nan, MedAPE=np.nan, MAE_excl=np.nan, MedAPE_excl=np.nan, outlier_share_sq_err=float(sh)))
S = pd.DataFrame(rows); save(S.round(3), "p2a_e4d_segments")
for seg in ("distance_bucket", "equipment", "weight_bin", "month"):
    t = S[S.segment == seg].pivot(index="value", columns="model", values="MAE")
    fig, ax = plt.subplots(figsize=(7, 3.2)); t.plot.bar(ax=ax); ax.set_ylabel("MAE"); ax.set_title(f"E4d: MAE by {seg}"); plt.tight_layout(); plt.savefig(FIG / f"p2a_e4d_{seg}.png", dpi=110); plt.close()
