"""E4 a-c: residual-learning GBM diagnostic, parametric distance terms, outlier predictability (LightGBM classifier)."""
import itertools
from _p2common import *
from src.models import ResidualGBM
from sklearn.metrics import roc_auc_score
M = master(); C0 = load_result("P2A_C0")

def adoption(res, need_origins=4, label=""):
    """Paired CIs vs the incumbent; rule: pooled AND common CI excludes zero in favour, better at >= need_origins of 6 origins, and CI excludes zero in favour on new-city rows."""
    rows = {}
    for sc in ("pooled", "common", "new", "mix"):
        d = compare(res, C0, sc, metrics=("MAE", "MedAPE", "RMSE")); rows[sc] = d
        d2 = d[d.subset == "all"].set_index("metric")
    po = per_origin_mae_diff({"X": res}, "X") if False else None
    pod = pd.DataFrame([dict(origin=k, **compare(res, C0, k, subsets=("all",), metrics=("MAE",)).iloc[0][["diff", "lo", "hi"]].to_dict()) for k in ORIGINS])
    g = lambda sc: rows[sc][(rows[sc].subset == "all") & (rows[sc].metric == "MAE")].iloc[0]
    v = dict(label=label, pooled_diff=g("pooled")["diff"], pooled_lo=g("pooled").lo, pooled_hi=g("pooled").hi, common_diff=g("common")["diff"], common_lo=g("common").lo, common_hi=g("common").hi,
             new_diff=g("new")["diff"], new_lo=g("new").lo, new_hi=g("new").hi, mix_diff=g("mix")["diff"], mix_lo=g("mix").lo, mix_hi=g("mix").hi, origins_better=int((pod["diff"] < 0).sum()))
    v["ADOPT"] = bool(v["pooled_hi"] < 0 and v["common_hi"] < 0 and v["origins_better"] >= need_origins and v["new_hi"] < 0)
    return v, rows, pod

# ---------------------------------------------------------------- (a) residual GBM
G = run_p2("P2A_E4a_resgbm", lambda f: ResidualGBM(CityShrink(LogLinear(f), use_lane=True, region_k=6, symmetric=True)), keep_all, desc="E4a shallow LightGBM on incumbent residuals")
print("trees chosen per origin:", G.meta)
va, rows_a, pod_a = adoption(G, 4, "E4a residual GBM")
save(pd.concat([r.assign(scope=s) for s, r in rows_a.items()]).round(3), "p2a_e4a_paired_vs_incumbent"); save(pod_a.round(3), "p2a_e4a_per_origin_mae_diff")
save(pd.DataFrame([dict(origin=k, n_trees=v) for k, v in G.meta.items()]), "p2a_e4a_trees_per_origin")
# permutation importance + Friedman H^2 on the fitted models (test rows of R4-R6)
imp, inter = [], []
for key in ("R4", "R5", "R6"):
    o = ORIGINS[key]; tr_all, te = rolling_split(M, o); _, end = fold_test_range(o); ctx = build_ctx([label_free(M[M.date <= end])])
    spec = Spec("d", lambda f: ResidualGBM(CityShrink(LogLinear(f), use_lane=True, region_k=6, symmetric=True)), lambda c: Featurizer(ctx=c, **INC_FK), Expanding(), keep_all)
    _, mdl = fit_predict(spec, tr_all, te, o, ctx)
    if mdl.gbm is None: print(key, "0 trees: no residual structure found"); continue
    tf = label_free(te); X = mdl.features(tf); base = mdl.inner.predict_log(tf); y = te.posted_rate.values; cl = ~te.out.values
    mae = lambda c: np.abs(np.exp(base + c) - y).mean(); mae_c = lambda c: np.abs(np.exp(base + c) - y)[cl].mean()
    c0 = mdl.gbm.predict(X.values); rng = np.random.default_rng(42)
    for f in X.columns:
        d_all, d_cl = [], []
        for _ in range(5):
            Xp = X.copy(); Xp[f] = rng.permutation(Xp[f].values); cp = mdl.gbm.predict(Xp.values); d_all.append(mae(cp) - mae(c0)); d_cl.append(mae_c(cp) - mae_c(c0))
        imp.append(dict(origin=key, feature=f, dMAE_all=np.mean(d_all), dMAE_clean=np.mean(d_cl)))
    S = X.sample(300, random_state=42).reset_index(drop=True); pdc = lambda cols: None
    def pd1(cols):
        out = np.zeros(len(S))
        for i in range(len(S)):
            Z = S.copy(); 
            for c in cols: Z[c] = S.loc[i, c]
            out[i] = mdl.gbm.predict(Z.values).mean()
        return out - out.mean()
    pd_single = {c: pd1([c]) for c in X.columns}
    for a_, b_ in itertools.combinations(X.columns, 2):
        j = pd1([a_, b_]); den = (j ** 2).sum()
        inter.append(dict(origin=key, pair=f"{a_} x {b_}", H2=float(((j - pd_single[a_] - pd_single[b_]) ** 2).sum() / den) if den > 1e-12 else np.nan))
if imp:
    I = pd.DataFrame(imp).groupby("feature")[["dMAE_all", "dMAE_clean"]].mean().sort_values("dMAE_all", ascending=False).reset_index(); save(I.round(4), "p2a_e4a_permutation_importance")
    H2 = pd.DataFrame(inter).groupby("pair").H2.mean().sort_values(ascending=False).head(10).reset_index(); save(H2.round(4), "p2a_e4a_top_interactions")

# ---------------------------------------------------------------- (b) parametric distance terms
B = run_p2("P2A_E4b_disterms", inc_factory(), keep_all, feat_kw=dict(dow=True, dist_terms=True), desc="E4b incumbent + (log d)^2 + equipment x log d")
vb, rows_b, pod_b = adoption(B, 4, "E4b distance terms")
save(pd.concat([r.assign(scope=s) for s, r in rows_b.items()]).round(3), "p2a_e4b_paired_vs_incumbent"); save(pod_b.round(3), "p2a_e4b_per_origin_mae_diff")
save(pd.DataFrame([va, vb]).round(3), "p2a_e4ab_decision")

# ---------------------------------------------------------------- (c) outlier predictability: LightGBM classifier, forward chaining
import lightgbm as lgb
from src.stats import week_code
cities = cities_of(M); cmap = {c: i for i, c in enumerate(cities)}
def clf_feats(d):
    return pd.DataFrame(dict(distance=d.distance.values, equip=d.equipment.map({"Dry Van": 0, "Flatbed": 1, "Reefer": 2}).values, weight=d.weight.values, weight_abs=d.weight_abs.values,
        w_neg=d.weight_was_negative.values, w_cap=d.weight_at_cap.values, w_miss=d.weight_missing.values, market_index=d.market_index.values, quote_signal=d.quote_signal.values,
        plat=d.pickup_lat.values, plon=d.pickup_lon.values, dlat=d.delivery_lat.values, dlon=d.delivery_lon.values, dow=d.date.dt.dayofweek.values, dom=d.date.dt.day.values,
        pickup=d.pickup.map(cmap).values, delivery=d.delivery.map(cmap).values), index=d.index)
def mkc(): return lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=8, max_depth=4, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                     random_state=42, n_jobs=4, verbose=-1, deterministic=True, force_row_wise=True)
rows, pim = [], []
for key, o in ORIGINS.items():
    tr, te = rolling_split(M, o); Xtr, Xte = clf_feats(tr), clf_feats(te); ytr, yte = tr.out.values.astype(int), te.out.values.astype(int)
    m = mkc().fit(Xtr, ytr, categorical_feature=["pickup", "delivery"]); s = m.predict_proba(Xte)[:, 1]; auc = roc_auc_score(yte, s)
    wk = te.week.values; P = np.unique(wk); rng = np.random.default_rng(42); bs = []
    for _ in range(500):
        pick = rng.choice(P, len(P)); idx = np.concatenate([np.where(wk == w)[0] for w in pick])
        if yte[idx].sum() > 0 and yte[idx].sum() < len(idx): bs.append(roc_auc_score(yte[idx], s[idx]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    rows.append(dict(origin=key, n_train_pos=int(ytr.sum()), n_test=len(te), n_test_pos=int(yte.sum()), AUC=auc, lo=lo, hi=hi))
    r_ = np.random.default_rng(42)
    for f in Xte.columns:
        dd = []
        for _ in range(10):
            Xp = Xte.copy(); Xp[f] = r_.permutation(Xp[f].values); dd.append(auc - roc_auc_score(yte, m.predict_proba(Xp)[:, 1]))
        pim.append(dict(origin=key, feature=f, dAUC=np.mean(dd)))
A = pd.DataFrame(rows); save(A.round(3), "p2a_e4c_auc_per_origin")
PI = pd.DataFrame(pim).groupby("feature").dAUC.agg(["mean", "std"]).sort_values("mean", ascending=False).reset_index(); save(PI.round(4), "p2a_e4c_permutation_importance")
print("E4c mean AUC over origins %.3f (range %.3f - %.3f); AUC CIs containing 0.5: %d of %d" % (A.AUC.mean(), A.AUC.min(), A.AUC.max(), int(((A.lo <= .5) & (A.hi >= .5)).sum()), len(A)))
