"""Phase 3K (F1, F2): standard metrics and "where the model does badly" for the shipped candidate-v3 against B3, from CACHED rolling-origin / city-holdout predictions only
(no model is fitted; reports/cache/P3C_V3_shipped.pkl and B3_ref.pkl, the same results as p3f_headline.py). Same metric functions (src/metrics.py point_metrics via src/stats.Group)
and the same paired week-block bootstrap (src/stats.paired_diff, 1000 draws, seed 42, 95% percentile CI) as every other comparison. Written at 6 decimals.
  F1  p3k_standard_metrics.csv : scope x metric (MAE, RMSE, R2, MedAPE, MAE excluding rate-per-mile > 4 rows) for B3 and candidate-v3, difference and CI.
      R2 = 1 - sum((y-p)^2) / sum((y-mean(y))^2) on dollars over the same rows; for the 88/12 mix it is the 0.8794/0.1206 weighted average of the seen-city and new-city groups
      (the harness's definition for every mix metric). MAE excl. = MAE on rows with rate per mile <= 4.
  F2  p3k_where_bad.csv        : forward MAE (common R4-R6) by equipment, distance band (the bands of panel D1), seen vs new-city rows (city holdout, mean over repeats) and calendar month of the test rows."""
from _p1common import *
from src.harness import load_result, scope_groups, _pred_map, master
from src.stats import Group, paired_diff

R = {"candidate-v3": load_result("P3C_V3_shipped"), "B3": load_result("B3_ref")}
A, B = "candidate-v3", "B3"
# ---------------------------------------------------------------- F1
rows = []
for scope in ("mix", "common", "pooled"):
    d = compare(R[A], R[B], scope, subsets=("all", "excl"), metrics=("MAE", "RMSE", "R2", "MedAPE"))
    for _, r in d.iterrows():
        metric = r.metric + ("_excl" if r["subset"] == "excl" else "")
        if metric in ("RMSE_excl", "R2_excl", "MedAPE_excl"): continue
        rows.append(dict(scope=scope, metric=metric, B3=r.B, v3=r.A, diff=r["diff"], lo=r.lo, hi=r.hi))
S = pd.DataFrame(rows); save(S.round(6), "p3k_standard_metrics")
# share of the squared error / absolute error that comes from the label outliers (rate per mile > 4), common scope, both models (supports "RMSE and R2 are dominated by the outlier rows")
g = scope_groups("common", R)[0]; o = g.out; sh = []
for n, nm in ((A, "candidate-v3"), (B, "B3")):
    e = g.preds[n] - g.y; sh.append(dict(model=nm, scope="common", share_of_rows=o.mean(), share_of_abs_error=np.abs(e)[o].sum() / np.abs(e).sum(), share_of_squared_error=(e[o] ** 2).sum() / (e ** 2).sum()))
save(pd.DataFrame(sh).round(6), "p3k_outlier_share")
# ---------------------------------------------------------------- F2
M = master()
keys = COMMON_ORIGINS
ser = {n: _pred_map(r.rolling[r.rolling.origin.isin(keys)], ["origin", "rid"]) for n, r in R.items()}
idx = ser[A].index.intersection(ser[B].index); rid = idx.get_level_values("rid").values
D = M.loc[rid, ["equipment", "distance", "date", "posted_rate", "week", "out"]].reset_index(drop=True)
P = {n: ser[n].reindex(idx).values for n in R}
BANDS = [("up to 300", 0, 300), ("300-500", 300, 500), ("500-800", 500, 800), ("800-1,200", 800, 1200), ("1,200-2,000", 1200, 2000), ("over 2,000", 2000, 1e9)]
# bands as in panel D1 (scripts/p3i_data_findings.py): check the edges there
def band(dist):
    for lab, lo, hi in BANDS:
        if lo < dist <= hi or (lo == 0 and dist <= hi): return lab
D["band"] = D.distance.map(band); D["month"] = D.date.dt.month
out = []
def add(kind, level, mask):
    mask = np.asarray(mask)
    g = Group(D.posted_rate.values[mask], D.week.values[mask], D.out.values[mask], {n: P[n][mask] for n in R}, 1.0)
    d = paired_diff([g], A, B, subsets=("all",), metrics=("MAE", "MedAPE"))
    m = d.set_index("metric")
    out.append(dict(kind=kind, level=level, n=int(mask.sum()), mean_rate=float(g.y.mean()), B3_MAE=m.loc["MAE", "B"], v3_MAE=m.loc["MAE", "A"], diff=m.loc["MAE", "diff"], lo=m.loc["MAE", "lo"], hi=m.loc["MAE", "hi"],
                    B3_MedAPE=m.loc["MedAPE", "B"], v3_MedAPE=m.loc["MedAPE", "A"], v3_MAE_pct_mean_rate=100 * m.loc["MAE", "A"] / g.y.mean(), B3_MAE_pct_mean_rate=100 * m.loc["MAE", "B"] / g.y.mean()))
for eq in ("Dry Van", "Flatbed", "Reefer"): add("equipment", eq, D.equipment == eq)
for lab, _, _ in BANDS: add("distance band (miles)", lab, D.band == lab)
for mo, nm in ((7, "July"), (8, "August"), (9, "September"), (10, "October")): add("month of the test row", nm, D.month == mo)
# seen vs new-city rows: the city holdout (R4-R6 x 10 repeats), the groups of the harness; n = rows per repeat (mean)
for scope, lab in (("seen", "seen-city rows"), ("new", "new-city rows")):
    gs = scope_groups(scope, R); nrep = len(gs)
    # harness groups are per repeat for 'new' and per repeat for 'seen' (coef 1/nrep): the point and the bootstrap come from paired_diff over all of them
    d = paired_diff(gs, A, B, subsets=("all",), metrics=("MAE", "MedAPE")); m = d.set_index("metric")
    y = np.concatenate([g.y for g in gs])
    out.append(dict(kind="city holdout (R4-R6, 10 repeats)", level=lab, n=int(round(sum(len(g.y) for g in gs) / nrep)), mean_rate=float(y.mean()), B3_MAE=m.loc["MAE", "B"], v3_MAE=m.loc["MAE", "A"], diff=m.loc["MAE", "diff"], lo=m.loc["MAE", "lo"], hi=m.loc["MAE", "hi"],
                    B3_MedAPE=m.loc["MedAPE", "B"], v3_MedAPE=m.loc["MedAPE", "A"], v3_MAE_pct_mean_rate=100 * m.loc["MAE", "A"] / y.mean(), B3_MAE_pct_mean_rate=100 * m.loc["MAE", "B"] / y.mean()))
W = pd.DataFrame(out); save(W.round(6), "p3k_where_bad")
# consistency checks against the existing headline table
H = pd.read_csv(TAB / "p3f_headline_scores.csv").set_index("model")
chk = S[(S.metric == "MAE")].set_index("scope"); assert abs(chk.loc["common", "v3"] - H.loc[A, "common_MAE"]) < 1e-5 and abs(chk.loc["mix", "B3"] - H.loc[B, "mix_MAE"]) < 1e-5
assert abs(W[W.kind == "equipment"].eval("n * v3_MAE").sum() / W[W.kind == "equipment"].n.sum() - H.loc[A, "common_MAE"]) < 1e-4, "equipment slices must reassemble the common MAE"
print("checks passed: standard-metric MAEs equal p3f_headline_scores; equipment slices reassemble the common-scope MAE")
