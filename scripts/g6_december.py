from _common import *
tr, va = get_data(); tr["rpm"] = tr.posted_rate/tr.distance; tr["month"] = tr.date.dt.month
L = tr[(tr.pickup=="Lexington")&(tr.delivery=="Fort Wayne")]
print("train rows Lexington->Fort Wayne:", len(L), "| reverse (Fort Wayne->Lexington):", len(tr[(tr.pickup=="Fort Wayne")&(tr.delivery=="Lexington")]))
print("distance: ", L.distance.describe().round(2).to_dict(), "unique:", L.distance.nunique())
print("equipment:", L.equipment.value_counts().to_dict(), "| Dry Van rows:", (L.equipment=="Dry Van").sum())
print("weight (non-missing):", L.weight_abs.describe().round(0).to_dict())
t = L.groupby(["month"]).agg(n=("rpm","size"), n_dryvan=("equipment", lambda s: (s=="Dry Van").sum()), rpm_median=("rpm","median"), rate_median=("posted_rate","median"), mi_mean=("market_index","mean")).reset_index(); save(t, "g6_lane_by_month")
tv = L[L.equipment=="Dry Van"].groupby("month").agg(n=("rpm","size"), rpm_median=("rpm","median"), rate_median=("posted_rate","median")).reset_index(); save(tv, "g6_lane_dryvan_by_month")
# the 32 individual lane rows (ids, labels) are not saved: the public repository holds no row-level assessment data; the monthly aggregates above carry what the report uses
print("lane rows in validation:", len(va[(va.pickup=="Lexington")&(va.delivery=="Fort Wayne")]), "| lane first date in train:", L.date.min(), "last:", L.date.max())
print("Lexington or Fort Wayne appear in train as pickup/delivery:", len(tr[tr.pickup=="Lexington"]), len(tr[tr.delivery=="Fort Wayne"]), "; Dry Van 330-390 mi rows:", len(tr[(tr.equipment=="Dry Van")&tr.distance.between(330,390)]))
# series from validation
dec = load_december(); vd = va.dropna(subset=["market_index"]).groupby("date").market_index.agg(["mean","std","count"]).reset_index()
d = dec[["date"]].merge(vd, on="date", how="left"); d["se"] = d["std"]/np.sqrt(d["count"]); d["dow"] = d.date.dt.day_name().str[:3]
print("December MI series available for all 31 days:", d["mean"].notna().all(), "| count/day min %d max %d | SE of daily mean: mean %.4f max %.4f | day-to-day sd of the series %.4f | range %.3f..%.3f" % (d["count"].min(), d["count"].max(), d.se.mean(), d.se.max(), d["mean"].diff().std(), d["mean"].min(), d["mean"].max()))
print("SNR (day-to-day sd / SE):", d["mean"].diff().std()/d.se.mean())
# alternative: median, and robust to missing; compare mean vs median
vdm = va.groupby("date").market_index.median(); print("max |mean-median| per day:", (vd.set_index("date")["mean"]-vdm).abs().max())
# weekly-cycle + trend fit: how much of the December MI is explained by dow alone (using Nov data), out-of-sample
va2 = va.copy(); va2["dow"] = va2.date.dt.dayofweek; daily = va2.dropna(subset=["market_index"]).groupby(["date"]).agg(mi=("market_index","mean")).reset_index(); daily["dow"] = daily.date.dt.dayofweek
nov, dc = daily[daily.date<"2025-12-01"], daily[daily.date>="2025-12-01"]
pred = dc.dow.map(nov.groupby("dow").mi.mean()); print("Dec daily MI predicted by Nov dow means: RMSE %.4f, corr %.3f (vs sd of Dec series %.4f)" % (np.sqrt(((pred-dc.mi)**2).mean()), np.corrcoef(pred, dc.mi)[0,1], dc.mi.std()))
save(d.assign(date=d.date.dt.strftime("%Y-%m-%d")), "g6_december_mi_series")
# how well does daily MI predict the daily rate for this kind of load in train? : Dry Van 300-450mi daily
x = tr[(tr.equipment=="Dry Van")&tr.distance.between(300,450)&(tr.rpm<=4)]
dd = x.groupby("date").agg(r=("rpm","mean"), mi=("market_index","mean"), n=("rpm","size")); print("Dry Van 300-450mi: n=%d; corr(daily mean rpm, daily MI) = %.3f; rows/day %.1f" % (len(x), dd.r.corr(dd.mi), dd.n.mean()))
dd["dow"] = dd.index.dayofweek; print("rpm by dow:", dd.groupby("dow").r.mean().round(3).to_dict())
fig, ax = plt.subplots(2,1, figsize=(10,6))
ax[0].plot(d.date, d["mean"], marker="o", ms=3); ax[0].fill_between(d.date, d["mean"]-2*d.se, d["mean"]+2*d.se, alpha=.3); ax[0].set_title("December daily market_index from validation features (±2 SE)")
ax[1].scatter(L.date, L.rpm, c=(L.equipment=="Dry Van").map({True:"C0", False:"C1"}), s=14); ax[1].set_title("Lexington -> Fort Wayne, train: rate per mile by date (blue = Dry Van)")
plt.tight_layout(); plt.savefig(FIG/"g6_december_inputs.png", dpi=130)
