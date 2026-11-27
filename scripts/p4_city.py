"""P4: unseen-city generalisation. usage: p4_city.py <window code> <treatment> <family>   (adopted P2/P3 decisions)"""
import sys
from _p1common import *
from scipy import stats
win_code, treat, family = (sys.argv + ["S0", "T3", "loglin"][len(sys.argv) - 1:])[1:4]
FK = dict(dow=True)                                           # P1-adopted feature set
wl, wrap = strategy(win_code); filt, loss = TREATMENTS[treat]
def base_model(f):
    return wrap(LogLinear(f, loss=loss)) if family == "loglin" else wrap(LGBM(f, loss=loss))
def run(name, desc, mk, **fk):
    r = run_experiment(mk, lambda c: Featurizer(ctx=c, **{**FK, **fk}), wl, filt, name, desc=desc); record(r); return r
R = {}
R["a_none"] = run("P4_a_none", "no city features", base_model)
for k in (4, 6, 8): R[f"b_region{k}"] = run(f"P4_b_region{k}", f"region one-hots k={k}", base_model, region_k=k)
R["c_geo"] = run("P4_c_geo", "coordinate geometry", base_model, geo=True)
# existence of city / lane effects: cross-validated (time-forward) gain only
shr = lambda **kw: (lambda f: CityShrink(base_model(f), **kw))
R["x_origin_only"] = run("P4_x_origin", "shrunk origin effects only", shr(use_origin=True, use_dest=False, region_k=6))
R["x_dest_only"] = run("P4_x_dest", "shrunk destination effects only", shr(use_origin=False, use_dest=True, region_k=6))
R["x_orig_dest"] = run("P4_x_origin_dest_k6", "shrunk origin+destination (k=6)", shr(region_k=6))
R["x_lane_only"] = run("P4_x_lane", "shrunk lane effects only", shr(use_origin=False, use_dest=False, use_lane=True, region_k=6))
R["x_symmetric"] = run("P4_x_symmetric", "one shared city effect for both ends", shr(symmetric=True, region_k=6))
best_k = min((4, 6, 8), key=lambda k: summarize(R[f"b_region{k}"])["common_MAE"])
for k in (4, 8):
    R[f"d_od_shrunk_k{k}"] = run(f"P4_d_od_k{k}", f"(d) shrunk o+d, region fallback k={k}", shr(region_k=k))
R["d_od_shrunk_k6"] = R["x_orig_dest"]
R["e_od_lane"] = run("P4_e_od_lane", "(e) shrunk o+d + shrunk lane (k=6)", shr(use_lane=True, region_k=6))
st = score_table(R); save(st, "p4_scores")
fc = flat_compare(R, "a_none", scopes=("pooled", "common", "mix", "new", "seen"), metrics=("MAE", "MedAPE", "RMSE", "RMSLE"))
save(fc[(fc.metric.isin(["MAE", "MedAPE", "RMSE", "RMSLE"]))].round(4), "p4_vs_none_paired")
for a, b in (("x_orig_dest", "x_symmetric"), ("e_od_lane", "x_orig_dest")):
    d = pd.concat([compare(R[a], R[b], sc, metrics=("MAE", "MedAPE", "RMSE", "RMSLE")).assign(scope=sc, model=a, ref=b) for sc in ("pooled", "common", "mix", "new")])
    save(d.round(4), f"p4_{a}_vs_{b}")
print("best region k by common MAE:", best_k)
# ------------------------------------------------------------------ headhaul / backhaul asymmetry (diagnostic, full-history, base model residuals)
M = master(); o = ORIGINS["R6"]; tr_all, te = rolling_split(M, o); _, end = fold_test_range(o); ctx = build_ctx([label_free(M[M.date <= end])])
spec = Spec("diag", base_model, lambda c: Featurizer(ctx=c, **FK), wl, filt)
_, mdl = fit_predict(spec, tr_all, te.head(5), o, ctx)
inner = mdl; Xf = inner.feat if hasattr(inner, "feat") else inner.inner.feat
pred_tr = np.exp(mdl.predict_log(label_free(tr_all))); r = np.log(tr_all.posted_rate.values) - np.log(pred_tr)
tr = tr_all.assign(r=r)[~tr_all.out]
def eff(d, col, lam=20):
    g = d.groupby(col).r.agg(["sum", "size"]); return (g["sum"] / (g["size"] + lam)), g["size"]
rows = []
for half, name in ((tr.date.dt.isocalendar().week % 2 == 0, "weekparity"),):
    pass
A, B = tr[tr.date.dt.isocalendar().week.values % 2 == 0], tr[tr.date.dt.isocalendar().week.values % 2 == 1]
eo, no_ = eff(tr, "pickup"); ed, nd = eff(tr, "delivery"); eoA, _ = eff(A, "pickup"); eoB, _ = eff(B, "pickup"); edA, _ = eff(A, "delivery"); edB, _ = eff(B, "delivery")
common = [c for c in eo.index if c in ed.index and no_[c] >= 100 and nd[c] >= 100]
cc = [c for c in common if c in eoA.index and c in eoB.index and c in edA.index and c in edB.index]
rel_o = np.corrcoef(eoA[cc], eoB[cc])[0, 1]; rel_d = np.corrcoef(edA[cc], edB[cc])[0, 1]
r_od = np.corrcoef(eo[common], ed[common])[0, 1]; rs_od = stats.spearmanr(eo[common], ed[common])
rows.append(dict(n_cities=len(common), corr_origin_vs_dest_effect=r_od, spearman=rs_od.statistic, spearman_p=rs_od.pvalue,
                 split_half_reliability_origin=rel_o, split_half_reliability_dest=rel_d,
                 disattenuated_corr=r_od / np.sqrt(max(rel_o, 1e-9) * max(rel_d, 1e-9)),
                 sd_origin_effect=eo[common].std(), sd_dest_effect=ed[common].std()))
save(pd.DataFrame(rows).round(4), "p4_headhaul_backhaul")
save(pd.DataFrame({"city": common, "origin_effect": eo[common].values, "dest_effect": ed[common].values, "n_o": no_[common].values, "n_d": nd[common].values}).round(4).sort_values("origin_effect"), "p4_city_effects_sep_origin")
# ------------------------------------------------------------------ does coordinate proximity carry price information?
coords = pd.concat([M[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["c", "lat", "lon"], axis=1), M[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["c", "lat", "lon"], axis=1)]).drop_duplicates("c").set_index("c")
def hav(a, b):
    R_ = 6371.0; p1, p2 = np.deg2rad(a[0]), np.deg2rad(b[0]); dl = np.deg2rad(b[1] - a[1]); dp = p2 - p1
    h = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2; return 2 * R_ * np.arcsin(np.sqrt(h))
def level(d, c):
    x = d[(d.pickup == c) | (d.delivery == c)]; return x.r.mean(), len(x)
pairs = []
for key in HOLDOUT_ORIGINS:
    o = ORIGINS[key]; tr_all, te = rolling_split(M, o); _, end = fold_test_range(o); ctx = build_ctx([label_free(M[M.date <= end])])
    for rep, new in enumerate(city_plan(M, key)):
        trh = tr_all[~touches(tr_all, new)]; held = tr_all[touches(tr_all, new)]
        spec = Spec("diag", base_model, lambda c: Featurizer(ctx=c, **FK), wl, filt)
        ph, m_ = fit_predict(spec, trh, held, o, ctx)
        rh = np.log(held.posted_rate.values) - np.log(ph); held = held.assign(r=rh)[~held.out]
        rk = np.log(trh.posted_rate.values) - m_.predict_log(label_free(trh)); trk = trh.assign(r=rk)[~trh.out]
        known = [c for c in cities_of(trh)]
        for c in new:
            lv, n = level(held, c)
            near = min(known, key=lambda k: hav(coords.loc[c], coords.loc[k])); lk, nk = level(trk, near)
            rnd = np.random.default_rng([42, o.month, rep, len(pairs)]).choice(known); lr, _ = level(trk, rnd)
            pairs.append(dict(origin=key, rep=rep, city=c, n_rows=n, level=lv, nearest=near, km=hav(coords.loc[c], coords.loc[near]), nearest_level=lk, random_level=lr))
P = pd.DataFrame(pairs)
def boot_corr(x, y, B=1000):
    rng = np.random.default_rng(42); n = len(x); out = []
    for _ in range(B):
        i = rng.integers(0, n, n); out.append(np.corrcoef(x[i], y[i])[0, 1])
    return np.percentile(out, [2.5, 97.5])
x, y, z = P.level.values, P.nearest_level.values, P.random_level.values
lo, hi = boot_corr(x, y); lo2, hi2 = boot_corr(x, z)
save(pd.DataFrame([dict(n_pairs=len(P), n_unique_city_origin=P.drop_duplicates(["origin", "city"]).shape[0], corr_nearest=np.corrcoef(x, y)[0, 1], lo=lo, hi=hi,
                        spearman_nearest=stats.spearmanr(x, y).statistic, corr_random_known_city=np.corrcoef(x, z)[0, 1], lo_rand=lo2, hi_rand=hi2, median_km_to_nearest=P.km.median())]).round(4), "p4_proximity_corr")
for key in HOLDOUT_ORIGINS:
    q = P[P.origin == key]; print(key, "corr nearest-known level vs true level: %.3f (n=%d)" % (np.corrcoef(q.level, q.nearest_level)[0, 1], len(q)))
P.to_csv(TAB / "p4_proximity_pairs.csv", index=False)
# leave-one-city-out over all cities at the Sep origin (cleaner: each city once)
tr6 = tr_all = rolling_split(M, ORIGINS["R6"])[0]
# ------------------------------------------------------------------ the 8 real new validation cities
va = clean(load_validation()); trc = cities_of(M); vc = [c for c in cities_of(va) if c not in set(trc)]
rows = []
for c in vc:
    rr = va[(va.pickup == c) | (va.delivery == c)]; row = rr.iloc[0]
    lat, lon = (row.pickup_lat, row.pickup_lon) if row.pickup == c else (row.delivery_lat, row.delivery_lon)
    dist = sorted((hav((lat, lon), (coords.loc[k].lat, coords.loc[k].lon)), k) for k in trc)[:3]
    rows.append(dict(city=c, lat=lat, lon=lon, val_rows=len(rr), nearest1=dist[0][1], km1=dist[0][0], deg1=np.hypot(lat - coords.loc[dist[0][1]].lat, lon - coords.loc[dist[0][1]].lon),
                     nearest2=dist[1][1], km2=dist[1][0], nearest3=dist[2][1], km3=dist[2][0]))
save(pd.DataFrame(rows).round(3), "p4_new_validation_cities")
