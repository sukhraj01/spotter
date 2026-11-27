"""Phase 3C A4 (diagnostic, decides nothing): winner's-curse and sensitivity checks of C3b (cached P3B_C3b) against candidate-final (cached P2C_BASE).
 (a) gain by origin R1-R6 individually (paired week-block CI); R1-R3 are rising-drift origins, outside the adoption scope.
 (b) gain under other bootstrap seeds and under DAY-block instead of WEEK-block resampling (mix, common, pooled, new).
 (c) gain by equipment, distance band, origin region, seen vs naturally-new city rows (rolling common scope R4-R6), and on outlier-labelled vs clean rows.
 (d) the delta (c) grid is in p3c_a3_c3b.py (table p3c_a4d_c_grid).
Writes reports/tables/p3c_a4_*.csv."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, pandas as pd
from _common import save
from src.harness import compare, load_result, master, scope_groups
from src.regions import LEGACY, fit_regions
from src.split import COMMON_ORIGINS, ORIGINS, cities_of
from src.stats import Group, draw_counts, paired_diff

M = master(); final = load_result("P2C_BASE"); c3b = load_result("P3B_C3b")

# ---- (a) per origin
rows = []
for k in ORIGINS:
    d = compare(c3b, final, k, subsets=("all", "excl"), metrics=("MAE", "MedAPE", "RMSE")).set_index(["subset", "metric"])
    g = scope_groups(k, {"A": c3b, "B": final})[0]
    rows.append(dict(origin=k, n=len(g.y), FINAL_MAE=d.loc[("all", "MAE"), "B"], C3b_MAE=d.loc[("all", "MAE"), "A"], MAE_diff=d.loc[("all", "MAE"), "diff"], lo=d.loc[("all", "MAE"), "lo"], hi=d.loc[("all", "MAE"), "hi"],
                     MedAPE_diff=d.loc[("all", "MedAPE"), "diff"], RMSE_diff=d.loc[("all", "RMSE"), "diff"], MAE_excl_outlier_diff=d.loc[("excl", "MAE"), "diff"],
                     role="adoption origin" if k in COMMON_ORIGINS else "secondary (rising-drift, not used for adoption)"))
save(pd.DataFrame(rows).round(3), "p3c_a4a_per_origin")


# ---- (b) seeds and block type
def boot_diff(scope, block="week", seed=42, B=1000, level=95.0):
    """paired MAE(C3b) - MAE(FINAL) on identical rows, resampling weeks or days. -> (point, lo, hi, p_two_sided)"""
    saved = M["week"].copy()
    try:
        if block == "day": M["week"] = (M.date - pd.Timestamp("2025-01-01")).dt.days.values
        gs = scope_groups(scope, {"A": c3b, "B": final})
    finally:
        M["week"] = saved
    nw = 400
    for g in gs: g.nw = nw
    weeks = np.concatenate([g.week for g in gs]); Cm = draw_counts(weeks, B, seed, nw=nw)
    def boot(m):
        tot = 0; pt = 0
        for g in gs:
            S = g._agg(m, "all"); n = Cm @ S["n"]; n = np.where(n == 0, np.nan, n); tot = tot + g.coef * (Cm @ S["abs"]) / n; pt = pt + g.coef * g.point(m, "all")["MAE"]
        return pt, tot
    pa, ba = boot("A"); pb, bb = boot("B"); d = (ba - bb); d = d[np.isfinite(d)]
    lo, hi = np.percentile(d, [(100 - level) / 2, 100 - (100 - level) / 2]); p = min(1.0, 2 * min((np.sum(d >= 0) + 1) / (len(d) + 1), (np.sum(d <= 0) + 1) / (len(d) + 1)))
    return pa - pb, float(lo), float(hi), float(p)

rows = []
for block, seed, B in (("week", 42, 1000), ("week", 42, 20000), ("week", 43, 1000), ("week", 7, 1000), ("week", 2024, 1000), ("day", 42, 1000), ("day", 42, 20000), ("day", 7, 1000)):
    for sc in ("mix", "common", "pooled", "new"):
        pt, lo, hi, p = boot_diff(sc, block, seed, B)
        rows.append(dict(scope=sc, block=block, seed=seed, B=B, MAE_diff=pt, lo=lo, hi=hi, excludes_zero=bool(hi < 0 or lo > 0), p_two_sided=p))
save(pd.DataFrame(rows).round(4), "p3c_a4b_seed_block")

# ---- (c) subgroups on the rolling common scope
a = c3b.rolling[c3b.rolling.origin.isin(COMMON_ORIGINS)].set_index(["origin", "rid"]).pred
b = final.rolling[final.rolling.origin.isin(COMMON_ORIGINS)].set_index(["origin", "rid"]).pred.reindex(a.index)
rid = a.index.get_level_values("rid").values; org = a.index.get_level_values("origin").values; X = M.loc[rid].copy(); X["origin"] = org; X = X.reset_index(drop=True)   # the same row is tested by two overlapping origins: rid is not unique here
seen = {k: set(cities_of(M[M.date < ORIGINS[k]])) for k in COMMON_ORIGINS}
X["new_city"] = [not (p in seen[k] and d in seen[k]) for p, d, k in zip(X.pickup, X.delivery, X.origin)]
X["dist_band"] = pd.cut(X.distance, [0, 300, 800, 1500, 1e9], labels=["<=300", "300-800", "800-1500", ">1500"]).astype(str)
km = fit_regions(M, 6, **LEGACY); X["origin_region"] = km.predict(np.c_[X.pickup_lat.values, X.pickup_lon.values])
cent = {r: f"lat {km.cluster_centers_[r][0]:.1f} lon {km.cluster_centers_[r][1]:.1f}" for r in range(6)}; X["origin_region"] = [f"region {r} ({cent[r]})" for r in X.origin_region]
X["label_type"] = np.where(X.out, "label rate/mile > 4 (outlier-flagged)", "clean label")
X["month"] = X.date.dt.strftime("%m")
pa, pb = a.values, b.values
def sub(mask):
    g = Group(X.posted_rate.values[mask], X.week.values[mask], X.out.values[mask], {"A": pa[mask], "B": pb[mask]}, 1.0)
    d = paired_diff([g], "A", "B", subsets=("all",), metrics=("MAE",)).iloc[0]
    return dict(n=int(mask.sum()), FINAL_MAE=d.B, C3b_MAE=d.A, MAE_diff=d["diff"], lo=d.lo, hi=d.hi, share_of_total_gain_pct=np.nan)
rows = [dict(dimension="all", level="all", **sub(np.ones(len(X), bool)))]
tot = (np.abs(pa - X.posted_rate.values) - np.abs(pb - X.posted_rate.values)).sum()
for dim in ("equipment", "dist_band", "origin_region", "new_city", "label_type", "origin", "month"):
    for lv, idx in X.groupby(dim).groups.items():
        m = np.zeros(len(X), bool); m[np.asarray(idx)] = True
        r = sub(m); r["share_of_total_gain_pct"] = 100 * (np.abs(pa[m] - X.posted_rate.values[m]) - np.abs(pb[m] - X.posted_rate.values[m])).sum() / tot
        rows.append(dict(dimension=dim, level=str(lv), **r))
sg = pd.DataFrame(rows); sg["improves"] = sg.MAE_diff < 0; sg["ci_excludes_zero"] = (sg.hi < 0) | (sg.lo > 0)
save(sg.round(3), "p3c_a4c_subgroups")
