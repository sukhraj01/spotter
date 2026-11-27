from _common import *
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.inspection import permutation_importance
tr, va = get_data()
tr = tr.assign(lane=lane(tr)); va = va.assign(lane=lane(va))
# 1. distribution comparison
rows = []
for c in ["distance","weight_abs","market_index","quote_signal"]:
    a, b = tr[c].dropna(), va[c].dropna()
    ks = stats.ks_2samp(a, b)
    rows.append(dict(feature=c, train_mean=a.mean(), val_mean=b.mean(), train_sd=a.std(), val_sd=b.std(), train_median=a.median(), val_median=b.median(), KS=ks.statistic, p=ks.pvalue))
save(pd.DataFrame(rows), "g5_numeric_shift")
eq = pd.DataFrame({"train_pct": 100*tr.equipment.value_counts(normalize=True), "val_pct": 100*va.equipment.value_counts(normalize=True)}).reset_index()
chi = stats.chi2_contingency(pd.crosstab(pd.concat([tr.equipment, va.equipment]), np.r_[np.zeros(len(tr)), np.ones(len(va))]))
print("equipment chi2 p =", chi[1]); save(eq, "g5_equipment_mix")
db = pd.DataFrame({"train_pct": 100*pd.Series(distance_bucket(tr.distance)).value_counts(normalize=True), "val_pct": 100*pd.Series(distance_bucket(va.distance)).value_counts(normalize=True)}).reset_index()
save(db, "g5_distance_bucket_mix")
# lanes / cities
trl, trp, trd = set(tr.lane), set(tr.pickup), set(tr.delivery)
print("val cities pickup not in train:", set(va.pickup)-trp, "| delivery not in train:", set(va.delivery)-trd)
print("val unique lanes %d, of which unseen %d (%.1f%% of lanes); rows unseen %.2f%%" % (va.lane.nunique(), len(set(va.lane)-trl), 100*len(set(va.lane)-trl)/va.lane.nunique(), 100*(~va.lane.isin(trl)).mean()))
print("train unique lanes", tr.lane.nunique(), " possible 64*63=", 64*63)
un = va[~va.lane.isin(trl)]; print("unseen-lane rows: distance median %.0f vs seen %.0f; equipment mix:" % (un.distance.median(), va[va.lane.isin(trl)].distance.median()), un.equipment.value_counts(normalize=True).round(3).to_dict())
# is the share of unseen lanes in validation growing over time (new lanes emerging)? by month in val
print("unseen share by val month:", va.assign(u=~va.lane.isin(trl)).groupby(va.date.dt.month).u.mean().round(4).to_dict())
# for comparison: pseudo-test—unseen lane share if test were the last 2 months vs train of Jan-Aug (0.2%) -> new lane growth
# rows per lane in train and lane frequency of unseen lanes? lane row-count distribution in train
lc = tr.lane.value_counts(); print("train lane rows: median %d, share of lanes with <=3 rows: %.2f" % (lc.median(), (lc<=3).mean()))
# fraction of val rows on lanes seen <=3 times in train
print("val rows on lanes with <=3 train rows (incl. unseen): %.2f%%" % (100*(va.lane.map(lc).fillna(0)<=3).mean()))
# train time-based: lane first-appearance by month cumulative
first = tr.groupby("lane").date.min().dt.month.value_counts().sort_index(); print("train: lanes first appearing by month:", first.to_dict())
# missingness
mr = pd.DataFrame({"flag": FLAGS, "train_pct": [100*tr[f].mean() for f in FLAGS], "val_pct": [100*va[f].mean() for f in FLAGS]}); save(mr, "g5_missingness")
# 2. adversarial validation (date excluded)
def feats(df, mi=True, geo=True, qs=True):
    X = pd.DataFrame({"distance": df.distance, "weight_abs": df.weight_abs, "eq_Flatbed": (df.equipment=="Flatbed")*1, "eq_Reefer": (df.equipment=="Reefer")*1,
                      "weight_missing": df.weight_missing, "weight_was_negative": df.weight_was_negative, "weight_at_cap": df.weight_at_cap, "mi_missing": df.market_index_missing})
    if qs: X["quote_signal"] = df.quote_signal
    if mi: X["market_index"] = df.market_index
    if geo:
        for c in ["pickup_lat","pickup_lon","delivery_lat","delivery_lon"]: X[c] = df[c]
    return X
both = pd.concat([tr, va], ignore_index=True); y = np.r_[np.zeros(len(tr)), np.ones(len(va))]
skf = StratifiedKFold(5, shuffle=True, random_state=SEED); res = []
for nm, kw in [("all features (no date)", {}), ("minus market_index", dict(mi=False)), ("minus market_index & quote_signal", dict(mi=False, qs=False)), ("minus MI, QS, geo (distance/equip/weight only)", dict(mi=False, qs=False, geo=False))]:
    X = feats(both, **kw); clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=.1, random_state=SEED)
    p = cross_val_predict(clf, X, y, cv=skf, method="predict_proba")[:,1]; auc = roc_auc_score(y, p); res.append(dict(feature_set=nm, AUC=auc))
    if nm.startswith("all") or nm.startswith("minus market_index"):
        clf.fit(X, y); idx = np.random.RandomState(SEED).choice(len(X), 8000, replace=False)
        pi = permutation_importance(clf, X.iloc[idx], y[idx], scoring="roc_auc", n_repeats=3, random_state=SEED)
        imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False); print(f"[{nm}] AUC {auc:.4f}; top permutation importances (AUC drop):\n", imp.head(6).round(4).to_string())
save(pd.DataFrame(res), "g5_adversarial_auc")
# 3. validation MI daily
vd = va.dropna(subset=["market_index"]).groupby("date").market_index.agg(["mean","std","count"]).reset_index()
td = tr.dropna(subset=["market_index"]).groupby("date").market_index.agg(["mean","std","count"]).reset_index()
save(vd.assign(date=vd.date.dt.strftime("%Y-%m-%d")), "g5_validation_daily_mi")
print("VAL daily MI: mean of daily means %.3f range [%.3f, %.3f]; mean within-day sd %.4f (train %.4f); rows/day val %.1f train %.1f" % (vd["mean"].mean(), vd["mean"].min(), vd["mean"].max(), vd["std"].mean(), td["std"].mean(), vd["count"].mean(), td["count"].mean()))
print("VAL day-to-day diff sd of daily mean %.4f (train %.4f); lag1 autocorr val %.3f train %.3f" % (vd["mean"].diff().std(), td["mean"].diff().std(), vd["mean"].autocorr(1), td["mean"].autocorr(1)))
print("within-date var share VAL: %.2f%%" % (100*(va.market_index - va.groupby("date").market_index.transform("mean")).var()/va.market_index.var()))
vm = va.groupby(va.date.dt.month).market_index.agg(["mean","std","min","max"]); print("VAL MI by month:\n", vm.round(3).to_string())
print("train MI range:", tr.market_index.min(), tr.market_index.max(), "; val rows outside train range:", int(((va.market_index<tr.market_index.min())|(va.market_index>tr.market_index.max())).sum()))
print("TRAIN last month (Oct) mean MI %.3f; Nov %.3f; Dec %.3f" % (tr[tr.date.dt.month==10].market_index.mean(), va[va.date.dt.month==11].market_index.mean(), va[va.date.dt.month==12].market_index.mean()))
# jump at boundary Oct31->Nov1
print("last 5 train days mean MI:", td.tail(5)["mean"].round(3).tolist(), " first 5 val days:", vd.head(5)["mean"].round(3).tolist())
# the train MI cycle: monthly means, is there an annual pattern? (we only have 10 months)
fig, ax = plt.subplots(figsize=(11,3.8)); ax.plot(td.date, td["mean"], label="train daily mean MI"); ax.plot(vd.date, vd["mean"], c="C3", label="validation daily mean MI"); ax.fill_between(vd.date, vd["mean"]-vd["std"], vd["mean"]+vd["std"], color="C3", alpha=.15); ax.legend(); ax.set_title("market_index daily mean: train vs validation")
plt.tight_layout(); plt.savefig(FIG/"g5_market_index_train_val.png", dpi=130)
# ratio test of day-to-day variance (Levene on diffs)
print("Levene on day-diffs train vs val:", stats.levene(td["mean"].diff().dropna(), vd["mean"].diff().dropna()))
# weight, distance by month stability within train (is val shift larger than train month-to-month?)
print("QS val by month:", va.groupby(va.date.dt.month).quote_signal.mean().round(3).to_dict())
print("val rows by month:", va.date.dt.month.value_counts().sort_index().to_dict(), " train rows by month:", tr.date.dt.month.value_counts().sort_index().to_dict())
