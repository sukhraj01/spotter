from _common import *
tr_all, va = get_data()
folds = {**time_folds(tr_all), **random_folds(tr_all)}
rows = []
for fk, (tr, te) in folds.items():
    for B in all_baselines():
        p = B.fit(tr).predict(te)
        assert np.isfinite(p).all() and (p > 0).all()
        rows.append(dict(fold=fk, kind="time" if fk in "ABC" else "random", baseline=B.name, **metrics_flat(te.posted_rate, p, te.distance)))
res = pd.DataFrame(rows)
save(res, "baselines_all_folds")
# aggregate random folds
ag = res.groupby(["kind", "baseline"]).mean(numeric_only=True).reset_index()
save(ag[["kind","baseline","MAE","RMSE","MAPE","MedAPE","R2","RMSLE","MAE_excl","RMSE_excl","MAPE_excl","MedAPE_excl","R2_excl","RMSLE_excl"]], "baselines_kind_means")
# G1 gap: time (A,B,C mean) vs random mean
piv = res.pivot_table(index="baseline", columns="kind", values=["MAE","MAE_excl","RMSE","MedAPE"])
gap = pd.DataFrame({b: {"MAE_time_mean": piv.loc[b, ("MAE","time")], "MAE_random_mean": piv.loc[b, ("MAE","random")],
    "gap_pct": 100*(piv.loc[b, ("MAE","time")]/piv.loc[b, ("MAE","random")]-1),
    "MAE_excl_time": piv.loc[b, ("MAE_excl","time")], "MAE_excl_random": piv.loc[b, ("MAE_excl","random")],
    "gap_excl_pct": 100*(piv.loc[b, ("MAE_excl","time")]/piv.loc[b, ("MAE_excl","random")]-1)} for b in piv.index}).T.reset_index().rename(columns={"index":"baseline"})
save(gap, "g1_time_vs_random_gap")
# stability across folds: ranking and spread
t = res[res.kind == "time"]
stab = t.groupby("baseline").agg(MAE_mean=("MAE","mean"), MAE_std=("MAE","std"), MAE_min=("MAE","min"), MAE_max=("MAE","max"),
                                  MAEx_mean=("MAE_excl","mean"), MAEx_std=("MAE_excl","std")).reset_index()
stab["MAE_cv_pct"] = 100*stab.MAE_std/stab.MAE_mean; stab["MAEx_cv_pct"] = 100*stab.MAEx_std/stab.MAEx_mean
save(stab, "g1_time_fold_stability")
rk = t.pivot(index="baseline", columns="fold", values="MAE").rank().reset_index(); save(rk, "g1_rank_by_fold_MAE")
rkx = t.pivot(index="baseline", columns="fold", values="MAE_excl").rank().reset_index(); save(rkx, "g1_rank_by_fold_MAE_excl")
# outlier share + unseen lane
ul = unseen_lane_report(tr_all, va)
ul["outlier_share"] = [ (suspected_outlier(te.posted_rate, te.distance).mean()) for k,(tr,te) in folds.items()] + [np.nan]
save(ul, "g1_unseen_lane_and_outlier_share")
# fold C segments for the best baseline
best = t[t.fold == "C"].sort_values("MAE").iloc[0].baseline
print("best by fold C MAE:", best)
tr, te = time_folds(tr_all)["C"]
B = [b for b in all_baselines() if b.name == best][0].fit(tr)
seen = te.pickup.str.cat(te.delivery, sep="->").isin(set(lane(tr)))
save(segment_report(te, B.predict(te), seen.values), "g1_segments_foldC_best")
# plot
fig, ax = plt.subplots(figsize=(8,4))
pv = res.pivot_table(index="baseline", columns="fold", values="MAE")
pv[["A","B","C","R1","R2","R3","R4","R5"]].plot.bar(ax=ax); ax.set_ylabel("MAE ($)"); ax.set_title("Baseline MAE: time folds (A,B,C) vs random folds (R1-R5)")
plt.xticks(rotation=20, ha="right"); plt.tight_layout(); plt.savefig(FIG / "g1_time_vs_random.png", dpi=130)
