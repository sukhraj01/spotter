from _common import *
import statsmodels.formula.api as smf
from scipy import stats
tr_all, va = get_data()
d = tr_all.copy(); d["rpm"] = d.posted_rate/d.distance; d["lrpm"] = np.log(d.rpm); d["out"] = (d.rpm>OUTLIER_RPM).astype(int)
d["month"] = d.date.dt.month; d["lane"] = lane(d); d["bucket"] = distance_bucket(d.distance)
b1 = B1().fit(d); d["b1rpm"] = b1.predict(d)/d.distance; d["res"] = d.lrpm - np.log(d.b1rpm)   # diagnostic, full-train B1
# outlier ratio KS vs uniform
o = d[d.out==1]; r = (o.rpm/d.loc[o.index,"b1rpm"]).values
print("outlier ratio: KS vs U(min,max):", stats.kstest(r, "uniform", args=(r.min(), r.max()-r.min())))
x = d[d.out==0]
# ---------------- market_index
mi = d.dropna(subset=["market_index"])
daily = mi.groupby("date").market_index.agg(["mean","std","count"]).reset_index()
tot_var = mi.market_index.var(); within = (mi.market_index - mi.groupby("date").market_index.transform("mean")).var(); between = tot_var - within
print(f"MI total var {tot_var:.5f}  within-date {within:.5f} ({100*within/tot_var:.1f}%)  between-date {between:.5f} ({100*between/tot_var:.1f}%)")
print("within-date std (pooled) %.4f; daily mean std %.4f; mean daily-std %.4f" % (np.sqrt(within), daily["mean"].std(), daily["std"].mean()))
# day-over-day change in daily mean vs within-day sd/sqrt(n)
dm = daily.set_index("date")["mean"]; print("sd of day-to-day diff of daily mean: %.4f ; implied pure sampling noise sd(diff)=%.4f" % (dm.diff().std(), np.sqrt(2*(within/daily["count"].mean()))))
# autocorr of daily mean
print("lag1 autocorr daily mean:", dm.autocorr(1), " lag7:", dm.autocorr(7))
mon = d.groupby("month").agg(mi_mean=("market_index","mean"), rpm_median=("rpm", "median"), rpm_median_excl=("rpm", lambda s: s[s<=4].median()), rate_median=("posted_rate","median"), n=("rpm","size")).reset_index()
# distance-mix-adjusted monthly level: mean residual vs B1
mon["b1_resid_mean_excl"] = x.groupby("month").res.mean().values
save(mon, "g4_monthly_mi_vs_rate")
print("monthly corr MI vs median rpm_excl:", np.corrcoef(mon.mi_mean, mon.rpm_median_excl)[0,1], " vs B1 resid:", np.corrcoef(mon.mi_mean, mon.b1_resid_mean_excl)[0,1])
# daily: daily mean MI vs daily mean B1 residual (excl outliers)
dd = x.groupby("date").agg(res=("res","mean"), mi=("market_index","mean"), n=("res","size")).dropna().reset_index()
print("daily corr MI vs mean B1 resid:", stats.pearsonr(dd.mi, dd.res), "spearman", stats.spearmanr(dd.mi, dd.res))
# row-level correlation with residual, and within-date (demeaned)
xm = x.dropna(subset=["market_index"]).copy()
print("row-level corr(MI, res):", stats.pearsonr(xm.market_index, xm.res))
xm["mi_dm"] = xm.market_index - xm.groupby("date").market_index.transform("mean"); xm["res_dm"] = xm.res - xm.groupby("date").res.transform("mean")
print("within-date corr(MI demeaned, res demeaned):", stats.pearsonr(xm.mi_dm, xm.res_dm))
# slope: res ~ MI (elasticity)
m = smf.ols("res ~ market_index", data=xm).fit(cov_type="HC3"); print("res ~ MI: slope %.4f (se %.4f), R2 %.4f" % (m.params["market_index"], m.bse["market_index"], m.rsquared))
m = smf.ols("lrpm ~ C(equipment):C(bucket) + np.log(market_index)", data=xm).fit(cov_type="HC3"); print("lrpm ~ cell + log MI: elasticity %.3f R2 %.3f" % (m.params["np.log(market_index)"], m.rsquared))
# MI rows whose date-mean is stable? does MI also vary with lane/equipment within date?
xm["lane_mi"] = xm.groupby("lane").market_index.transform("mean")
print("MI by equipment:", xm.groupby("equipment").market_index.mean().round(4).to_dict())
print("within-date: share of MI variance explained by equipment/distance bucket:", smf.ols("mi_dm ~ C(equipment)+C(bucket)", data=xm).fit().rsquared)
# missingness pattern
mm = d.groupby("date").market_index_missing.agg(["sum","count"]); e = mm["count"]*d.market_index_missing.mean(); x2 = ((mm["sum"]-e)**2/e).sum()
print("MI-missing date clustering chi2 %.1f df %d p=%.3g" % (x2, len(mm)-1, 1-stats.chi2.cdf(x2, len(mm)-1)))
print("days with ALL MI missing:", int((mm["sum"]==mm["count"]).sum()), "; max missing in a day", int(mm["sum"].max()))
print("MI missing vs weight_missing overlap:", pd.crosstab(d.market_index_missing, d.weight_missing).to_dict())
print("MI missing by month:", (100*d.groupby("month").market_index_missing.mean()).round(2).to_dict())
# is a missing MI recoverable from same-date rows? count of dates with >=1 non-missing: 
print("train dates with zero non-missing MI:", int((daily["count"]==0).sum()), "of", d.date.nunique())
# quantiles of MI by month
save(d.groupby("month").market_index.describe().reset_index(), "g4_mi_monthly_describe")
fig, ax = plt.subplots(2,1, figsize=(10,6), sharex=True)
ax[0].plot(daily.date, daily["mean"], lw=1, label="daily mean MI"); ax[0].fill_between(daily.date, daily["mean"]-daily["std"], daily["mean"]+daily["std"], alpha=.2, label="±1 within-day sd"); ax[0].legend(); ax[0].set_title("market_index by date (train)")
ax[1].plot(dd.date, dd.res.rolling(7, min_periods=3).mean(), c="C1"); ax[1].set_title("7-day mean of log(rpm / B1) residual (excl outliers)")
plt.tight_layout(); plt.savefig(FIG/"g4_market_index_daily.png", dpi=130)
# ---------------- quote_signal
q = d.quote_signal
save(d.groupby("equipment").quote_signal.describe().reset_index(), "g4_qs_by_equipment")
print("QS corr with res (excl out): overall", stats.pearsonr(x.quote_signal, x.res), "spearman", stats.spearmanr(x.quote_signal, x.res))
print("QS corr with res (all rows):", stats.pearsonr(d.quote_signal, d.res))
# within lane demeaning
x2_ = x.copy(); 
for c in ["quote_signal","res","lrpm"]: x2_[c+"_lm"] = x2_[c] - x2_.groupby("lane")[c].transform("mean")
print("within-lane corr(QS, res):", stats.pearsonr(x2_.quote_signal_lm, x2_.res_lm))
# between-lane: lane mean QS vs lane mean rpm
lm = x.groupby("lane").agg(qs=("quote_signal","mean"), lrpm=("lrpm","mean"), res=("res","mean"), n=("res","size")); lm = lm[lm.n>=10]
print("between-lane corr(mean QS, mean lrpm) n=%d:" % len(lm), stats.pearsonr(lm.qs, lm.lrpm), " vs mean res:", stats.pearsonr(lm.qs, lm.res))
# QS vs MI, distance, rpm
print("corr(QS, MI)", stats.pearsonr(xm.quote_signal, xm.market_index))
print("corr(QS, log distance)", stats.pearsonr(x.quote_signal, np.log(x.distance)))
print("corr(QS, lrpm raw)", stats.pearsonr(x.quote_signal, x.lrpm), " corr(QS, log rate)", stats.pearsonr(x.quote_signal, np.log(x.posted_rate)), " corr(QS,rate)", stats.pearsonr(x.quote_signal, x.posted_rate))
print("corr(QS, rpm) among outliers", stats.pearsonr(o.quote_signal, o.rpm) if len(o)>2 else None)
print("QS mean outlier vs not:", o.quote_signal.mean(), x.quote_signal.mean(), stats.mannwhitneyu(o.quote_signal, x.quote_signal))
# QS time structure: by month and by date
print("QS monthly mean:", d.groupby("month").quote_signal.mean().round(3).to_dict())
dq = d.groupby("date").quote_signal.agg(["mean","std","count"]); tv = d.quote_signal.var(); wv = (d.quote_signal - d.groupby("date").quote_signal.transform("mean")).var()
print(f"QS between-date var share {100*(tv-wv)/tv:.1f}%")
print("corr(daily mean QS, daily mean MI):", stats.pearsonr(dq["mean"].reindex(daily.date).values, daily["mean"].values))
print("corr(daily mean QS, daily mean res):", stats.pearsonr(dq["mean"].reindex(dd.date).values, dd.res.values))
# QS vs MI scaling: QS ~ 2*MI?
print("QS/MI ratio mean %.3f sd %.3f; corr(QS,MI) row" % ((xm.quote_signal/xm.market_index).mean(), (xm.quote_signal/xm.market_index).std()))
# incremental value: B1 resid ~ QS within cell, R2
for nm, form in [("res ~ QS", "res ~ quote_signal"), ("res ~ QS + MI", "res ~ quote_signal + market_index"), ("res ~ QS + MI + log dist + weight", "res ~ quote_signal + market_index + np.log(distance) + weight_abs")]:
    dm_ = x.dropna(subset=["market_index","weight_abs"]); m = smf.ols(form, data=dm_).fit(cov_type="HC3"); print(nm, "R2 %.4f" % m.rsquared, {k: round(v,4) for k,v in m.params.items()}, {k: round(v,3) for k,v in m.pvalues.items()})
# is QS a noisy copy of lane-level / equipment-level price? R2 of QS on lane+equipment dummies vs on cell median
print("QS R2 explained by equipment:", smf.ols("quote_signal ~ C(equipment)", data=d).fit().rsquared, " by lane (adj):", smf.ols("quote_signal ~ C(lane)", data=d).fit().rsquared_adj, " by month:", smf.ols("quote_signal ~ C(month)", data=d).fit().rsquared)
# QS dist shape
print("QS skew %.3f kurt %.3f; q: %s" % (stats.skew(q), stats.kurtosis(q), q.quantile([.001,.01,.5,.99,.999]).round(3).to_dict()))
fig, ax = plt.subplots(1,3, figsize=(14,3.8))
for e, g in d.groupby("equipment"): ax[0].hist(g.quote_signal, bins=80, alpha=.5, label=e, density=True)
ax[0].legend(); ax[0].set_title("quote_signal by equipment")
s = x.sample(5000, random_state=SEED); ax[1].scatter(s.quote_signal, s.res, s=3, alpha=.4); ax[1].set_xlabel("quote_signal"); ax[1].set_ylabel("log(rpm/B1)"); ax[1].set_title("QS vs B1 residual (excl outliers)")
ax[2].scatter(xm.sample(5000, random_state=SEED).market_index, s.res.values, s=3, alpha=.4); ax[2].set_xlabel("market_index"); ax[2].set_title("MI vs B1 residual")
plt.tight_layout(); plt.savefig(FIG/"g4_quote_signal.png", dpi=130)
