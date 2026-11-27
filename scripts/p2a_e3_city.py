"""E3: city-feature challengers. J = joint ridge on city membership + lane membership. N = incumbent + nearest-known-city fallback
(threshold chosen ONLY from the city-holdout experiments)."""
from _p2common import *
from src.models import haversine_km
from src.split import city_plan, cities_of, touches
M = master()
C0 = load_result("P2A_C0")
# ---------------------------------------------------------------- J
J = run_p2("P2A_E3_J", lambda f: JointRidgeCity(f), keep_all, desc="E3 challenger J: joint ridge city+lane membership, nested-CV penalties, region fallback")

# ---------------------------------------------------------------- N: threshold from the holdout experiments
NINF = run_p2("P2A_E3_Ninf", inc_factory(nn_km=1e9), keep_all, desc="E3 N with no threshold (always nearest known city) - used ONLY to choose the threshold")
coords = pd.concat([M[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["c", "lat", "lon"], axis=1), M[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["c", "lat", "lon"], axis=1)]).drop_duplicates("c").set_index("c")
rows = []
for key in HOLDOUT_ORIGINS:
    o = ORIGINS[key]; tr_all, te = rolling_split(M, o)
    for rep, new in enumerate(city_plan(M, key)):
        known = cities_of(tr_all[~touches(tr_all, new)])
        dk = {c: float(haversine_km(coords.loc[c].lat, coords.loc[c].lon, coords.loc[known].lat.values, coords.loc[known].lon.values).min()) for c in new}
        a = C0.hold[(C0.hold.origin == key) & (C0.hold.rep == rep)].set_index("rid").pred
        b = NINF.hold[(NINF.hold.origin == key) & (NINF.hold.rep == rep)].set_index("rid").pred.reindex(a.index)
        m = M.loc[a.index]
        unseen_d = np.maximum(m.pickup.map(dk).fillna(0).values, m.delivery.map(dk).fillna(0).values)   # row distance = farthest unseen endpoint
        y = m.posted_rate.values
        rows.append(pd.DataFrame(dict(origin=key, rep=rep, rid=a.index.values, d_km=unseen_d, y=y, out=m.out.values, err_region=np.abs(a.values - y), err_nearest=np.abs(b.values - y))))
H = pd.concat(rows, ignore_index=True); H.to_csv(TAB / "p2a_e3_holdout_rows.csv", index=False)
edges = np.arange(0, 451, 50).tolist() + [10000]
H["bin"] = pd.cut(H.d_km, edges, right=True, include_lowest=True)
T = H.groupby("bin", observed=True).apply(lambda g: pd.Series(dict(rows=len(g), MAE_region=g.err_region.mean(), MAE_nearest=g.err_nearest.mean(), diff=(g.err_nearest - g.err_region).mean(),
        MAE_clean_region=g.err_region[~g.out].mean(), MAE_clean_nearest=g.err_nearest[~g.out].mean(), share_nearest_better_clean=float((g.err_nearest < g.err_region)[~g.out].mean())))).reset_index()
T["hi_km"] = [iv.right for iv in T["bin"]]; T["bin"] = T["bin"].astype(str); save(T.round(3), "p2a_e3_threshold_by_distance_bin")
cum = []
for D in edges[1:-1]:
    g = H[H.d_km <= D]; cum.append(dict(D_km=D, rows=len(g), cum_diff_MAE=(g.err_nearest - g.err_region).mean()))
save(pd.DataFrame(cum).round(3), "p2a_e3_threshold_cumulative")
thr = 0.0
for i, r in T.iterrows():
    if r["diff"] < 0 and r["rows"] > 0: thr = float(r["hi_km"])
    else: break
if thr >= 10000: thr = float("inf")
print("threshold from holdout (largest D with an unbroken run of bins where nearest beats region):", thr)
fig, ax = plt.subplots(figsize=(6, 3.5)); ax.bar(range(len(T)), T["diff"]); ax.set_xticks(range(len(T))); ax.set_xticklabels(T.bin, rotation=60, fontsize=7); ax.axhline(0, color="k")
ax.set_ylabel("MAE nearest - MAE region (<0: nearest better)"); ax.set_title("E3/N: held-out new-city rows by distance to nearest known city"); plt.tight_layout(); plt.savefig(FIG / "p2a_e3_threshold.png", dpi=120); plt.close()
N = None
if thr > 0:
    N = run_p2("P2A_E3_N", inc_factory(nn_km=thr), keep_all, desc=f"E3 challenger N: nearest-known-city fallback within {thr:.0f} km else region mean")
else:
    print("N rejected: no distance bin where the nearest-city fallback beats the region fallback")

# ---------------------------------------------------------------- compare vs incumbent
def mix_by_origin(res, key):
    nm, sm = [], []
    for rep, new in enumerate(city_plan(M, key)):
        h = res.hold[(res.hold.origin == key) & (res.hold.rep == rep)]; nm.append(np.abs(h.pred.values - M.posted_rate.values[h.rid.values]).mean())
        r = res.rolling[res.rolling.origin == key]; seen = ~touches(M.loc[r.rid.values], new); sm.append(np.abs(r.pred.values[seen] - M.posted_rate.values[r.rid.values][seen]).mean())
    return VAL_SEEN_SHARE * np.mean(sm) + VAL_NEW_SHARE * np.mean(nm), np.mean(nm)
CH = {"J": J}
if N is not None: CH["N"] = N
out, ver = [], []
for n, r in CH.items():
    for sc in ("pooled", "common", "mix", "new", "seen"):
        d = compare(r, C0, sc, metrics=("MAE", "MedAPE", "RMSE")); d.insert(0, "scope", sc); d.insert(0, "challenger", n); out.append(d)
    dm = compare(r, C0, "mix", subsets=("all",), metrics=("MAE",)).iloc[0]
    per = []
    for key in HOLDOUT_ORIGINS:
        a, an = mix_by_origin(r, key); b, bn = mix_by_origin(C0, key); per.append(dict(origin=key, mix_diff=a - b, new_diff=an - bn))
    pd.DataFrame(per).round(3).to_csv(TAB / f"p2a_e3_{n}_per_holdout_origin.csv", index=False); print(n, pd.DataFrame(per).round(3).to_string())
    better = sum(p["mix_diff"] < 0 for p in per)
    ver.append(dict(challenger=n, mix_diff=dm["diff"], mix_lo=dm.lo, mix_hi=dm.hi, ci_favours_challenger=bool(dm.hi < 0), origins_better=better, ADOPT=bool(dm.hi < 0 and better >= 2)))
save(pd.concat(out).round(3), "p2a_e3_paired_vs_incumbent"); V = pd.DataFrame(ver); save(V.round(3), "p2a_e3_decision")
st = score_table({"C0": C0, **CH}); save(st.round(3), "p2a_e3_scores")
adopted = dict(J=bool(V[V.challenger == "J"].ADOPT.iloc[0]), N=bool(len(V[V.challenger == "N"]) and V[V.challenger == "N"].ADOPT.iloc[0]), N_threshold_km=thr,
               decision="keep incumbent city features" if not V.ADOPT.any() else "adopt " + ",".join(V[V.ADOPT].challenger), evidence="reports/tables/p2a_e3_decision.csv")
json.dump(adopted, open(TAB / "p2a_e3_adopted.json", "w"), indent=1); print(adopted)
