from _common import *
import statsmodels.formula.api as smf
from scipy import stats
tr_all, va = get_data()
# 1. counts
cnt = pd.DataFrame([flag_counts(tr_all, "train_test"), flag_counts(va, "validation")])
for f in FLAGS: cnt[f + "_pct"] = 100 * cnt[f] / cnt.rows
save(cnt, "g2_flag_counts")
# detail: sign x cap overlap, weight dist
w = tr_all.weight
det = pd.DataFrame({
  "stat": ["neg & at cap", "neg & not at cap", "pos at cap", "neg share among at-cap", "min |w| non-missing", "p1 |w|", "p99 |w|", "n |w|>47500", "n |w| in [47000,47500)", "neg & equipment Dry Van share", "neg median |w|", "nonneg median w"],
  "value": [((w<0)&(w.abs()==47500)).sum(), ((w<0)&(w.abs()!=47500)).sum(), ((w==47500)).sum(),
            ((w<0)&(w.abs()==47500)).sum()/(w.abs()==47500).sum(), w.abs().min(), w.abs().quantile(.01), w.abs().quantile(.99),
            (w.abs()>47500).sum(), ((w.abs()>=47000)&(w.abs()<47500)).sum(), (tr_all[tr_all.weight<0].equipment=="Dry Van").mean(),
            w[w<0].abs().median(), w[w>=0].median()]})
save(det, "g2_weight_detail")
# 2. informativeness: log rpm ~ eq x bucket cell + flag (HC3)
d = tr_all.copy()
d["lrpm"] = np.log(d.posted_rate / d.distance); d["bucket"] = distance_bucket(d.distance)
d["outlier"] = suspected_outlier(d.posted_rate, d.distance).astype(int)
d["cell"] = d.equipment + "|" + d.bucket
d["month"] = d.date.dt.month
rows = []
for f in FLAGS:
    for sub, dd in [("all rows", d), ("excl outliers", d[d.outlier == 0])]:
        for ctrl, form in [("eq x bucket", f"lrpm ~ C(cell) + {f}"), ("eq x bucket + month", f"lrpm ~ C(cell) + C(month) + {f}")]:
            dd2 = dd.copy()
            if f == "market_index_missing" or True:
                m = smf.ols(form, data=dd2).fit(cov_type="HC3")
            rows.append(dict(flag=f, sample=sub, controls=ctrl, n_flagged=int(dd2[f].sum()), coef_log_rpm=m.params[f], pct_effect=100*(np.exp(m.params[f])-1),
                             se=m.bse[f], p=m.pvalues[f]))
    # raw (uncontrolled) outlier rate and Mann-Whitney on residual
res = pd.DataFrame(rows)
res["informative"] = (res.p < 0.01) & (res.pct_effect.abs() > 1.0)
save(res, "g2_flag_informativeness")
# outlier incidence by flag
oi = pd.DataFrame([dict(flag=f, outlier_rate_flagged=d[d[f]==1].outlier.mean(), outlier_rate_unflagged=d[d[f]==0].outlier.mean(),
     fisher_p=stats.fisher_exact(pd.crosstab(d[f], d.outlier))[1]) for f in FLAGS])
save(oi, "g2_flag_outlier_incidence")
# flag vs month/equipment
fm = pd.DataFrame({f: d.groupby("month")[f].mean()*100 for f in FLAGS}).reset_index(); save(fm, "g2_flag_rate_by_month_pct")
fe = pd.DataFrame({f: d.groupby("equipment")[f].mean()*100 for f in FLAGS}).reset_index(); save(fe, "g2_flag_rate_by_equipment_pct")
# does weight matter at all? coefficient of log weight on lrpm within cell
dw = d[(d.outlier==0)&d.weight_abs.notna()].copy(); dw["wk"] = dw.weight_abs/10000
m = smf.ols("lrpm ~ C(cell) + wk", data=dw).fit(cov_type="HC3")
print("weight slope per 10k lb on log rpm (excl outliers):", m.params["wk"], "p", m.pvalues["wk"])
m2 = smf.ols("lrpm ~ C(cell) + wk", data=d[d.weight.notna()&(d.weight>0)&(d.outlier==0)].assign(wk=lambda x: x.weight/10000)).fit(cov_type="HC3")
print("signed (>0 only) slope:", m2.params["wk"], m2.pvalues["wk"])
# 3. B3 ablation on folds A,B,C
variants = {"B3 no weight": dict(weight_col=None),
            "B3 raw signed weight (neg kept)": dict(weight_col="weight"),
            "B3 weight_abs": dict(weight_col="weight_abs"),
            "B3 weight_abs + flags": dict(weight_col="weight_abs", use_flags=True)}
rows = []
for fk, (tr, te) in time_folds(tr_all).items():
    for vn, kw in variants.items():
        p = B3(**kw).fit(tr).predict(te)
        rows.append(dict(fold=fk, variant=vn, **metrics_flat(te.posted_rate, p, te.distance)))
ab = pd.DataFrame(rows)
save(ab[["fold","variant","MAE","RMSE","MedAPE","RMSLE","MAE_excl","RMSE_excl","MedAPE_excl","RMSLE_excl"]], "g2_b3_cleaning_ablation")
sm = ab.groupby("variant")[["MAE","RMSE","RMSLE","MAE_excl","RMSLE_excl"]].mean().reset_index(); save(sm, "g2_b3_cleaning_ablation_mean")
# capped vs uncapped: residual of B3(weight_abs) on fold B+C test, by cap flag
rows=[]
for fk,(tr,te) in time_folds(tr_all).items():
    p = B3().fit(tr).predict(te); r = np.log(te.posted_rate.values/p); o = suspected_outlier(te.posted_rate,te.distance)
    for f in ["weight_at_cap","weight_was_negative","weight_missing"]:
        for v in (0,1):
            mk = (te[f].values==v)&~o
            rows.append(dict(fold=fk, flag=f, value=v, n=mk.sum(), mean_log_resid=r[mk].mean(), mae=np.abs(p-te.posted_rate.values)[mk].mean()))
save(pd.DataFrame(rows), "g2_b3_resid_by_flag_excl_outliers")
# figure
fig, ax = plt.subplots(1,2,figsize=(10,3.6))
ax[0].hist(tr_all.weight.dropna(), bins=100); ax[0].set_title("weight (signed), train"); 
ax[1].hist(tr_all.weight_abs.dropna(), bins=100); ax[1].set_title("|weight|, train (spike at 47,500 = cap)")
plt.tight_layout(); plt.savefig(FIG/"g2_weight_hist.png", dpi=130)
# 4. cap flag conditional on weight itself (is cap just 'heavy' or censored-heavy?)
dd = d[(d.outlier==0)&d.weight_abs.notna()].copy(); dd["wk"] = dd.weight_abs/10000
rows=[]
for nm, form in [("cap flag, no weight control","lrpm ~ C(cell) + weight_at_cap"),("cap flag + weight_abs (linear)","lrpm ~ C(cell) + wk + weight_at_cap"),
                 ("cap flag + weight_abs (linear+quad)","lrpm ~ C(cell) + wk + I(wk**2) + weight_at_cap")]:
    m = smf.ols(form, data=dd).fit(cov_type="HC3"); rows.append(dict(model=nm, cap_pct_effect=100*(np.exp(m.params["weight_at_cap"])-1), p=m.pvalues["weight_at_cap"], wk_slope=m.params.get("wk", np.nan)))
save(pd.DataFrame(rows), "g2_cap_flag_conditional_on_weight")
# binned: mean lrpm residual by |weight| bin
dd["wbin"] = pd.cut(dd.weight_abs, [0,15000,20000,25000,30000,35000,40000,45000,47499,47500])
m0 = smf.ols("lrpm ~ C(cell)", data=dd).fit(); dd["res"] = m0.resid
save(dd.groupby("wbin", observed=True).res.agg(["count","mean"]).reset_index().astype({"wbin":str}), "g2_resid_by_weight_bin")
# validation shift in flag rates (two-prop z)
from statsmodels.stats.proportion import proportions_ztest
rows=[]
for f in FLAGS:
    c=[int(tr_all[f].sum()), int(va[f].sum())]; n=[len(tr_all), len(va)]
    rows.append(dict(flag=f, train_pct=100*c[0]/n[0], val_pct=100*c[1]/n[1], p=proportions_ztest(c,n)[1]))
save(pd.DataFrame(rows), "g2_flag_rate_train_vs_val")
