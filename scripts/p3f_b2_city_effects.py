"""Phase 3F B2: the shipped model's own city and lane effects, raw (unshrunk) versus shrunk, for the report and the story.
READ-ONLY use of the existing code: the candidate-v3 stack is fitted once on the full training window exactly as src/p3c_final_v3.py does; we then read, for each of the 20 bag members, its
shrunk city effects `E['eo']` (symmetric: one effect per city), its lane effects `E['el']` and its shrinkage strength lambda_city; the RAW effect is the same backfitting with lambda_city = 0
(the weighted mean residual of the city's ends), recomputed with the member's own function `_fit_effects`. Effects are log-rate points, averaged over the 20 members (partitions differ only through the
region prior, which only matters when shrinking). Nothing is written to outputs/ and no shipped number changes."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[_v] = "1"
import json
from _common import *
from src.features import LABEL, build_ctx, label_free
from src.final_model import ORIGIN, load_config
from src.harness import master
from src.p3c_final_v3 import build_spec_v3
from src.clean import clean
from src.io import load_validation

cfg = load_config(); M = master(); Mc = M.iloc[np.argsort(M.load_id.values, kind="stable")]; va = clean(load_validation()); vac = va.iloc[np.argsort(va.load_id.values, kind="stable")]
ctx = build_ctx([label_free(Mc), label_free(vac)]); spec = build_spec_v3(cfg)
tr, _ = spec.window.select(Mc, ORIGIN); frame = label_free(tr); y = np.log(tr[LABEL].values)
model = spec.model_factory(spec.feature_fn(ctx)); model.fit(frame, y, None, ORIGIN)
bag = model.stack.m.members; w = model.stack.m._wser if hasattr(model.stack.m, "_wser") else None
mem0 = bag[0]; wt = mem0._wser.values

ends = pd.concat([pd.DataFrame({"c": frame.pickup.values, "w": wt}), pd.DataFrame({"c": frame.delivery.values, "w": wt})])
cnt = ends.groupby("c").agg(n_ends=("w", "size"), w_ends=("w", "sum"))
raw, shr, lam = [], [], []
for m in bag:
    base = m.base.predict_log(frame); r = y - base
    E0 = m._fit_effects(frame, r, 0.0, 1e9)["eo"]; raw.append(pd.Series(E0)); shr.append(pd.Series(m.E["eo"])); lam.append(m.lam_c)
raw = pd.concat(raw, axis=1).mean(axis=1); shr = pd.concat(shr, axis=1).mean(axis=1); lam_arr = np.array(lam)
C = cnt.join(raw.rename("raw_effect")).join(shr.rename("shrunk_effect"))
C["weight_on_own_data"] = C.w_ends / (C.w_ends + lam_arr.mean())           # n/(n+lambda) at the mean lambda_city of the bag (the effect is a mean of such mixtures)
C["lambda_city_bag_mean"] = lam_arr.mean()
C = C.reset_index().rename(columns={"index": "city", "c": "city"}).sort_values("n_ends")
save(C.round(4), "p3f_b2_city_effects")

# new validation cities: the fallback effect the model gives them (mean over members of the region mean of their coordinates)
from src.regions import city_table
vc = city_table(vac).set_index("c"); train_cities = set(C.city)
rows = []
for c, r_ in vc.iterrows():
    if c in train_cities: continue
    xy = np.array([[r_.lat, r_.lon]]); fb = np.mean([m.E["mo"][int(m.km.predict(xy)[0])] for m in bag])
    rows.append(dict(city=c, fallback_effect=fb, n_validation_rows=int(((vac.pickup == c) | (vac.delivery == c)).sum())))
NC = pd.DataFrame(rows).sort_values("city"); save(NC.round(4), "p3f_b2_new_city_fallback")

# lanes: count of training rows per lane vs the shrunk lane effect (bag mean)
lane = (frame.pickup.values + "->" + frame.delivery.values); ln = pd.DataFrame({"l": lane, "w": wt}).groupby("l").agg(n=("w", "size"), w=("w", "sum"))
el = pd.concat([pd.Series(m.E["el"]) for m in bag], axis=1).mean(axis=1).rename("lane_effect")
el_raw = []
for m in bag:
    r = y - m.base.predict_log(frame); el_raw.append(pd.Series(m._fit_effects(frame, r, m.lam_c, 0.0)["el"]))     # same city effects, lane lambda = 0: weighted mean lane residual
el_raw = pd.concat(el_raw, axis=1).mean(axis=1).rename("lane_raw_effect"); LN = ln.join(el).join(el_raw)
LN["lambda_lane_bag_mean"] = np.mean([m.lam_l for m in bag]); LN["weight_on_own_data"] = LN.w / (LN.w + LN.lambda_lane_bag_mean)
LN = LN.reset_index().rename(columns={"l": "lane"}); save(LN.round(4), "p3f_b2_lane_effects"); LNs = LN.describe().loc[["count", "mean", "std", "min", "50%", "max"]].reset_index().rename(columns={"index": "stat"})
save(LNs.round(4), "p3f_b2_lane_effects_summary")
info = dict(n_cities=int(len(C)), lambda_city_min=float(lam_arr.min()), lambda_city_max=float(lam_arr.max()), lambda_city_mean=float(lam_arr.mean()), lambda_lane_mean=float(LN.lambda_lane_bag_mean.iloc[0]),
            min_n_ends=int(C.n_ends.min()), median_n_ends=float(C.n_ends.median()), max_n_ends=int(C.n_ends.max()), n_lanes=int(len(LN)), median_lane_rows=float(LN.n.median()),
            raw_sd=float(C.raw_effect.std()), shrunk_sd=float(C.shrunk_effect.std()), lane_raw_sd=float(LN.lane_raw_effect.std()), lane_shrunk_sd=float(LN.lane_effect.std()), lane_median_weight_on_own_data=float(LN.weight_on_own_data.median()), lane_min_rows=int(LN.n.min()), lane_max_rows=int(LN.n.max()), lane_share_below_5_rows=float((LN.n < 5).mean()), n_unseen_cities=int(len(NC)),
            max_abs_raw=float(C.raw_effect.abs().max()), max_abs_shrunk=float(C.shrunk_effect.abs().max()))
json.dump(info, open(TAB / "p3f_b2_summary.json", "w"), indent=1); print(info)

# ---------------------------------------------------------------- figure: lanes (where shrinkage bites) and cities (where it barely does)
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9))
L_ = LN.sort_values("n", ascending=False); lim = 0.12; n_out = int((L_.lane_raw_effect.abs() > lim).sum()); big = L_.loc[L_.lane_raw_effect.abs().idxmax()]
ax[0].plot([-lim, lim], [-lim, lim], color="#bbb", lw=.8, ls="--"); s0 = ax[0].scatter(L_.lane_raw_effect, L_.lane_effect, c=np.log10(L_.n), cmap="viridis_r", s=7, edgecolor="none", alpha=.85)
ax[0].set_xlim(-lim, lim); ax[0].set_ylim(-lim, lim); ax[0].text(0.03, 0.96, f"{n_out} lane{'s' if n_out != 1 else ''} with |raw| > {lim} off-chart\n(largest {big.lane_raw_effect:+.2f} on a lane with {int(big.n)} row(s))", transform=ax[0].transAxes, fontsize=6.2, va="top"); ax[0].set_xlabel("raw lane effect (no shrinkage), log points"); ax[0].set_ylabel("shrunk lane effect (shipped), log points")
ax[0].set_title(f"Lanes ({len(L_):,}, median {int(L_.n.median())} rows): pulled hard to 0", fontsize=9.5)
cb = plt.colorbar(s0, ax=ax[0], fraction=.046); cb.set_label("log10 of training rows on the lane", fontsize=8)
ax[1].plot([-.2, .2], [-.2, .2], color="#bbb", lw=.8, ls="--"); ax[1].scatter(C.raw_effect, C.shrunk_effect, s=18, color="#1f6f8b")
ax[1].set_xlim(C.raw_effect.min() * 1.15, C.raw_effect.max() * 1.15); ax[1].set_ylim(C.raw_effect.min() * 1.15, C.raw_effect.max() * 1.15)
ax[1].set_xlabel("raw city effect, log points"); ax[1].set_ylabel("shrunk city effect, log points"); ax[1].set_title(f"Cities ({len(C)}, each {int(C.n_ends.min()):,}+ row-ends): barely moved", fontsize=9.5)
for a in ax: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / "p3f_b2_city_shrinkage.png", dpi=160); plt.close()
