from _common import *
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy import stats
tr_all, va = get_data()
d = tr_all.copy(); d["rpm"] = d.posted_rate/d.distance; d["out"] = (d.rpm > OUTLIER_RPM).astype(int); d["month"] = d.date.dt.month
d["lane"] = lane(d)
print("n outliers", d.out.sum(), f"{100*d.out.mean():.3f}%")
# ratio vs B1 (fit on all train for characterization; also fold-wise version)
b1 = B1().fit(tr_all); d["b1"] = b1.predict(d); d["ratio"] = d.posted_rate/d.b1
# leave-month-out B1 (so outliers don't contaminate own cell) - medians are robust, so check both
o = d[d.out == 1]
q = [.01,.05,.1,.25,.5,.75,.9,.95,.99]
rq = pd.DataFrame({"quantile": q, "ratio_outliers": o.ratio.quantile(q).values, "ratio_nonoutliers": d[d.out==0].ratio.quantile(q).values})
save(rq, "g3_ratio_quantiles")
print("ratio outliers: min %.2f max %.2f mean %.2f sd %.2f; n=%d" % (o.ratio.min(), o.ratio.max(), o.ratio.mean(), o.ratio.std(), len(o)))
# clustering: log ratio histogram, dip / modality check; KDE peaks
lr = np.log(o.ratio.values)
from scipy.stats import gaussian_kde
xs = np.linspace(lr.min()-.1, lr.max()+.1, 400); kd = gaussian_kde(lr)(xs)
pk = [(np.exp(xs[i]), kd[i]) for i in range(1,399) if kd[i]>kd[i-1] and kd[i]>kd[i+1]]
print("KDE peaks of ratio (value, density):", [(round(a,2), round(b,2)) for a,b in pk])
# integer-multiple test: distance of ratio to nearest of {2,2.5,3,...}? report rounded ratio counts
rr = pd.Series(np.round(o.ratio.values*2)/2).value_counts().sort_index(); print("ratio rounded to 0.5:\n", rr.to_string())
# CV of ratio relative to a constant-factor hypothesis
print("ratio CV:", o.ratio.std()/o.ratio.mean(), " vs nonoutlier ratio CV:", d[d.out==0].ratio.std()/d[d.out==0].ratio.mean())
# also: ratio of outlier rpm to B1 rpm per equipment
save(o.groupby("equipment").ratio.describe().reset_index(), "g3_ratio_by_equipment")
fig, ax = plt.subplots(1,3,figsize=(14,3.8))
ax[0].hist(o.ratio, bins=40); ax[0].set_title(f"Outliers (rpm>4): posted/B1 ratio, n={len(o)}"); ax[0].set_xlabel("ratio")
ax[1].hist(np.log(o.ratio), bins=40); ax[1].set_title("log ratio")
ax[2].hist(d[d.out==0].ratio.clip(0,3), bins=80); ax[2].set_title("Non-outliers ratio (clipped at 3)")
plt.tight_layout(); plt.savefig(FIG/"g3_outlier_ratio_hist.png", dpi=130)
fig, ax = plt.subplots(figsize=(7,4)); ax.hist(d.rpm.clip(0,12), bins=150); ax.axvline(4, c="r"); ax.set_yscale("log"); ax.set_title("rate per mile (clipped 12, log y)")
plt.tight_layout(); plt.savefig(FIG/"g3_rpm_hist.png", dpi=130)
# rpm gap: is there a gap between regular & outlier?
print("rpm quantiles top:", d.rpm.quantile([.9,.99,.992,.995,.999]).round(3).to_dict(), "| max non-outlier rpm", d[d.out==0].rpm.max(), "min outlier", o.rpm.min())
# per-feature rates
def rate_tab(col, bins=None):
    s = pd.cut(d[col], bins) if bins is not None else d[col]
    t = d.groupby(s, observed=True).out.agg(["count","sum","mean"]).reset_index(); t.columns = ["value","n","n_out","rate"]; t.insert(0,"feature",col); t["value"]=t.value.astype(str); return t
tabs = [rate_tab("month"), rate_tab("equipment"), rate_tab("distance", DIST_BINS), rate_tab("weight_abs", [0,15000,25000,35000,45000,47499,47500]),
        rate_tab("market_index", [0,.8,.95,1.1,1.25,1.5]), rate_tab("quote_signal", [0,1.5,1.9,2.1,2.3,2.7,4])]
save(pd.concat(tabs), "g3_outlier_rate_by_feature")
# lanes
lt = d.groupby("lane").out.agg(["count","sum"]); lt["rate"] = lt["sum"]/lt["count"]
print("lanes with any outlier:", (lt["sum"]>0).sum(), "of", len(lt), "| top lanes by outlier count:\n", lt.sort_values("sum", ascending=False).head(8).to_string())
# is lane concentration beyond chance? chi2 / permutation: dispersion of outlier counts across lanes vs binomial
exp = lt["count"]*d.out.mean(); chi2 = ((lt["sum"]-exp)**2/exp).sum(); print("lane chi2 %.1f df %d p=%.3g" % (chi2, len(lt)-1, 1-stats.chi2.cdf(chi2, len(lt)-1)))
# by pickup city and delivery city
for c in ["pickup","delivery"]:
    t = d.groupby(c).out.agg(["count","sum"]); e = t["count"]*d.out.mean(); x2 = ((t["sum"]-e)**2/e).sum(); print(c, "chi2 %.1f df %d p=%.3g" % (x2, len(t)-1, 1-stats.chi2.cdf(x2, len(t)-1)))
# day clustering: outliers per date
dt = d.groupby("date").out.agg(["count","sum"]); e = dt["count"]*d.out.mean(); x2 = ((dt["sum"]-e)**2/e).sum(); print("date chi2 %.1f df %d p=%.3g" % (x2, len(dt)-1, 1-stats.chi2.cdf(x2, len(dt)-1)))
for k, g in [("month", d.groupby("month")), ("equipment", d.groupby("equipment"))]:
    t = g.out.agg(["count","sum"]); e = t["count"]*d.out.mean(); x2 = ((t["sum"]-e)**2/e).sum(); print(k, "chi2 %.1f df %d p=%.3g" % (x2, len(t)-1, 1-stats.chi2.cdf(x2, len(t)-1)))
# logistic regression + AUC (5-fold stratified CV, no date, plus a time-split AUC)
X = pd.DataFrame({"logd": np.log(d.distance), "w": d.weight_abs.fillna(d.weight_abs.median())/1e4, "mi": d.market_index.fillna(d.market_index.median()),
                  "qs": d.quote_signal, "month": d.month, "wcap": d.weight_at_cap, "wneg": d.weight_was_negative, "wmiss": d.weight_missing, "mimiss": d.market_index_missing,
                  "eq_Flatbed": (d.equipment=="Flatbed")*1, "eq_Reefer": (d.equipment=="Reefer")*1})
Xs = (X - X.mean())/X.std()
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
p = cross_val_predict(LogisticRegression(max_iter=1000), Xs, d.out, cv=skf, method="predict_proba")[:,1]; print("logit CV AUC", roc_auc_score(d.out, p))
lg = LogisticRegression(max_iter=1000).fit(Xs, d.out); save(pd.DataFrame({"feature": X.columns, "std_coef": lg.coef_[0]}).sort_values("std_coef", key=abs, ascending=False), "g3_logit_coefs")
pg = cross_val_predict(HistGradientBoostingClassifier(max_iter=100, random_state=SEED), X, d.out, cv=skf, method="predict_proba")[:,1]; print("HGB CV AUC (sanity, non-linear)", roc_auc_score(d.out, pg))
# + lane id one-hot via lane outlier rate target-encoded out-of-fold?
# time-forward AUC: fit Jan-Aug, test Sep-Oct
trm = d.date<"2025-09-01"; lg2 = LogisticRegression(max_iter=1000).fit(Xs[trm], d.out[trm]); print("logit forward AUC (Jan-Aug -> Sep-Oct)", roc_auc_score(d.out[~trm], lg2.predict_proba(Xs[~trm])[:,1]))
# per-feature univariate AUC
ua = pd.DataFrame({"feature": X.columns, "univariate_AUC": [roc_auc_score(d.out, X[c]) for c in X.columns]}); save(ua, "g3_univariate_auc")
# outlier share per fold + outliers' effect on error
rows=[]
for fk,(a,b) in {**time_folds(tr_all), **random_folds(tr_all)}.items():
    ob = suspected_outlier(b.posted_rate,b.distance); oa = suspected_outlier(a.posted_rate,a.distance)
    rows.append(dict(fold=fk, train_outlier_share=oa.mean(), test_outlier_share=ob.mean(), test_n_outliers=int(ob.sum())))
save(pd.DataFrame(rows), "g3_outlier_share_per_fold")
# share of total abs error from outliers, fold C B3
a,b = time_folds(tr_all)["C"]; pr = B3().fit(a).predict(b); ob = suspected_outlier(b.posted_rate,b.distance); ae = np.abs(pr-b.posted_rate.values)
sq = (pr-b.posted_rate.values)**2
print(f"fold C B3: outliers {ob.mean()*100:.2f}% of rows = {100*ae[ob].sum()/ae.sum():.1f}% of abs error, {100*sq[ob].sum()/sq.sum():.1f}% of squared error")
# are outliers more likely in rows where rate is just above 4? look at rpm of outliers
print(o.rpm.describe())
# is outlier rpm ~ constant multiple of a *different* base (e.g. posted_rate/ (quote_signal*distance))?
print("corr(log rate_outlier, log b1) among outliers:", np.corrcoef(np.log(o.posted_rate), np.log(o.b1))[0,1])
print("corr(quote_signal vs ratio) among outliers", stats.spearmanr(o.quote_signal, o.ratio))
# separation check: is rpm>4 a clean separator in ratio space?
x = d[d.out == 0]
print("SEPARATION: max ratio among non-outliers %.3f; min ratio among outliers %.3f; rows with ratio>1.6: %d, all flagged: %s" % (x.ratio.max(), o.ratio.min(), (d.ratio>1.6).sum(), bool(d[d.ratio>1.6].out.all())))
