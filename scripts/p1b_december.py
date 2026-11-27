"""P1b: December approach check on the reference shipment, using origins Jul/Aug/Sep (test windows of 2 months each)."""
import sys
from _p1common import *
from src.stats import draw_counts, week_code
from scipy import stats
best_name = sys.argv[1] if len(sys.argv) > 1 else "fast"          # best market-state model: 'fast', 'slow_fast', ...
MKT = {"fast": dict(market=("fast",)), "slow_fast": dict(market=("slow", "fast")), "slow": dict(market=("slow",)),
       "dow_fast": dict(dow=True, market=("fast",))}[best_name]
M = master(); ref = dict(pickup="Lexington", delivery="Fort Wayne", distance=360.0, equipment="Dry Van", weight_abs=32000.0)
co = M[M.pickup == "Lexington"].iloc[0]; cd = M[M.delivery == "Fort Wayne"].iloc[0]
approaches = {"a_market_state": dict(MKT), "b_calendar_only": dict(dow=True), "c_flat": dict(), "d_dow_plus_fast": dict(dow=True, market=("fast",))}
rows, daily = [], []
for key in COMMON_ORIGINS:
    o = ORIGINS[key]; tr_all, te = rolling_split(M, o); _, end = fold_test_range(o)
    ctx = build_ctx([label_free(M[M.date <= end])])
    days = pd.date_range(o, end)
    syn = pd.DataFrame({**{k: [v] * len(days) for k, v in ref.items()}, "date": days})
    syn["pickup_lat"], syn["pickup_lon"], syn["delivery_lat"], syn["delivery_lon"] = co.pickup_lat, co.pickup_lon, cd.delivery_lat, cd.delivery_lon
    for f in ("weight_was_negative", "weight_at_cap", "weight_missing"): syn[f] = 0
    # realized proxy: daily median rpm of non-outlier Dry Van loads, 250-500 mi, times 360
    t = te[(te.equipment == "Dry Van") & te.distance.between(250, 500) & ~te.out]
    proxy = (t.assign(rpm=t.posted_rate / t.distance).groupby("date").rpm.median() * 360).reindex(days)
    n_load = t.groupby("date").size().reindex(days)
    d = pd.DataFrame({"origin": key, "date": days, "proxy": proxy.values, "n_loads": n_load.values})
    for a, fk in approaches.items():
        spec = Spec(a, lambda f: LogLinear(f), lambda c, fk=fk: Featurizer(ctx=c, **fk), Expanding(), ratio_rule)
        p, _ = fit_predict(spec, tr_all, syn, o, ctx); d[a] = p
    daily.append(d)
    for a in approaches:
        e = d[a] - d.proxy
        rows.append(dict(origin=key, approach=a, daily_MAE=np.abs(e).mean(), bias=e.mean(), corr=np.corrcoef(d[a], d.proxy)[0, 1] if d[a].std() > 0 else np.nan,
                         MAE_after_removing_level=np.abs(e - e.mean()).mean()))
D = pd.concat(daily, ignore_index=True)
for a in approaches:                                           # pooled over the three origins
    e = D[a] - D.proxy
    rows.append(dict(origin="pooled", approach=a, daily_MAE=np.abs(e).mean(), bias=e.mean(), corr=np.corrcoef(D[a], D.proxy)[0, 1] if D[a].std() > 0 else np.nan,
                     MAE_after_removing_level=np.abs(e - e.mean()).mean()))
T = pd.DataFrame(rows); save(T.round(3), "p1b_daily_accuracy")
D.assign(date=D.date.dt.strftime("%Y-%m-%d")).to_csv(TAB / "p1b_daily_predictions.csv", index=False)
print("proxy: mean loads/day %.1f (min %d); proxy daily sd %.1f; proxy mean %.1f" % (D.n_loads.mean(), D.n_loads.min(), D.proxy.std(), D.proxy.mean()))
# paired day-block bootstrap of daily MAE difference a vs b (pooled), blocks = ISO weeks
wk = week_code(D.date.values); C = draw_counts(wk)
def bmae(a):
    e = np.abs(D[a] - D.proxy).values; return (C @ np.bincount(wk, weights=e, minlength=64)) / (C @ np.bincount(wk, minlength=64))
bt = []
for a, b in (("a_market_state", "c_flat"), ("a_market_state", "b_calendar_only"), ("b_calendar_only", "c_flat")):
    dd = bmae(a) - bmae(b); bt.append(dict(A=a, B=b, diff_dailyMAE=np.abs(D[a] - D.proxy).mean() - np.abs(D[b] - D.proxy).mean(), lo=np.percentile(dd, 2.5), hi=np.percentile(dd, 97.5)))
save(pd.DataFrame(bt).round(3), "p1b_paired_daily_mae")
# is the weekly sawtooth real? full-year proxy, detrended by the centered 7-day mean
tr = M[(M.equipment == "Dry Van") & M.distance.between(250, 500) & ~M.out]
px = (tr.assign(rpm=tr.posted_rate / tr.distance).groupby("date").rpm.median() * 360)
dt = px - px.rolling(7, center=True, min_periods=7).mean(); dt = dt.dropna()
dow = dt.groupby(dt.index.dayofweek).agg(["mean", "std", "count"]); dow.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
F, p = stats.f_oneway(*[dt[dt.index.dayofweek == k].values for k in range(7)])
kw = stats.kruskal(*[dt[dt.index.dayofweek == k].values for k in range(7)])
# row-level: log residual of M0-like fit by day-of-week (diagnostic, whole train, ratio-rule rows)
import statsmodels.api as sm
mm = M[~M.out]; X = Featurizer(flags=True).fit(label_free(mm)); Xm = X.transform(label_free(mm))
Xm = sm.add_constant(pd.concat([Xm, pd.get_dummies(mm.date.dt.dayofweek, prefix="dow", drop_first=True).astype(float)], axis=1))
fit = sm.OLS(np.log(mm.posted_rate.values), Xm).fit(cov_type="cluster", cov_kwds={"groups": mm.date.dt.strftime("%Y%m%d").astype(int).values})
dcoef = fit.params[[c for c in Xm.columns if c.startswith("dow_")]]; dse = fit.bse[dcoef.index]
print("Daily proxy (Dry Van 250-500mi) detrended by dow (USD on a 360mi load):\n", dow.round(2), f"\nANOVA F={F:.2f} p={p:.2g}; Kruskal p={kw.pvalue:.2g}; amplitude max-min = {dow['mean'].max()-dow['mean'].min():.2f} USD")
print("Row-level log-rate effect of day-of-week vs Monday (cluster by date SE), non-outlier rows:\n", pd.DataFrame({"coef": dcoef, "se": dse}).round(4),
      f"\nWald joint p (6 dow dummies): {fit.wald_test(np.eye(len(Xm.columns))[[list(Xm.columns).index(c) for c in dcoef.index]], scalar=True).pvalue:.3g}")
save(pd.concat([dow.round(3).reset_index().rename(columns={"index": "dow"}), ], axis=1), "p1b_proxy_dow_detrended")
save(pd.DataFrame({"dow": dcoef.index, "coef_log": dcoef.values, "se": dse.values}).round(5), "p1b_row_level_dow_effect")
# figure
fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=False)
for i, key in enumerate(COMMON_ORIGINS):
    d = D[D.origin == key]; ax[i].plot(d.date, d.proxy, "k.-", lw=.8, label="realized proxy (median rpm x 360)")
    for a, c in zip(approaches, ["C0", "C1", "C2", "C3"]): ax[i].plot(d.date, d[a], color=c, label=a)
    ax[i].set_title(f"Origin {key}"); 
ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(FIG / "p1b_daily_reference_shipment.png", dpi=120)
