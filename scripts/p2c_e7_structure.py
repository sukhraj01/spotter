"""E7: targeted parametric structure experiment (S1 spline, S2 region x equipment, S3 day-of-week x equipment, S4 weight x equipment).
Each family tested alone vs the CURRENT CANDIDATE (incumbent + E4b distance terms + E6-adopted region partition), 98.75% paired CIs
(Bonferroni over 4 families). Then the combination of adopted families ONCE. No further searching."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"   # one thread per worker process
import json
from _p2common import *
from joblib import Parallel, delayed
from src.final_model import build_spec, load_config
from src.metrics import distance_bucket, point_metrics

CI = 98.75
cfg0 = load_config(); REG = json.load(open(TAB / "p2c_regions_adopted.json")); M = master()
def mkcfg(feat_over, regions=None):
    c = json.loads(json.dumps(cfg0)); c["regions"] = regions or REG["regions_config"]; c["features"].update(feat_over); return c
def _job(name, cfg, desc):
    sp = build_spec(cfg); r = run_experiment(sp.model_factory, sp.feature_fn, Expanding(), keep_all, name, desc=desc); return name
def run_many(jobs):
    """jobs: list of (name, cfg, desc); fitted in parallel worker processes, results (pickled by run_experiment) loaded and recorded here."""
    Parallel(n_jobs=min(len(jobs), 7))(delayed(_job)(*j) for j in jobs)
    out = {}
    for n, _, _ in jobs: out[n] = load_result(n); record2(out[n])
    return out

FAM = {"S1a": {"dist_terms": False, "spline": "S1a"}, "S1b": {"dist_terms": False, "spline": "S1b"}, "S2": {"reg_equip": True}, "S3": {"dow_equip": True}, "S4": {"w_equip": True}}
JOBS = [("P2C_INC", mkcfg({"dist_terms": False}), "incumbent WITHOUT distance terms, E6-adopted partition (reference for the S1 segment check)")]
if REG["adopted"] == "legacy": BASE = load_result("P2A_E4b_disterms")
else: BASE = load_result(REG["result_name"])           # identical configuration to P2C_BASE: reuse the E6 run instead of repeating it
JOBS += [("P2C_" + n, mkcfg(f), f"E7 {n}: {f}") for n, f in FAM.items()]
R0 = run_many(JOBS); INC = R0.pop("P2C_INC"); RES = {n: R0["P2C_" + n] for n in FAM}
BASE.name = "P2C_BASE"; BASE.save()

WB = [-1, 10000, 20000, 30000, 40000, 47499, 1e9]; WL = ["<=10k", "10-20k", "20-30k", "30-40k", "40-47.5k", "at cap 47.5k"]
def seg_frame(r):
    x = r.rolling.merge(M[["rid", "equipment", "distance", "weight_abs", "posted_rate"]], on="rid")
    x["distance_bucket"] = distance_bucket(x.distance); x["weight_bin"] = pd.cut(x.weight_abs, WB, labels=WL).astype(object).fillna("missing")
    x["mid"] = (x.distance > 500) & (x.distance <= 1200); x["ae"] = (x.pred - x.posted_rate).abs(); return x

def evaluate(name, res):
    rows, sc = [], {}
    for s in ("pooled", "common", "mix", "new"):
        d = compare(res, BASE, s, metrics=("MAE", "MedAPE", "RMSE"), ci=CI); sc[s] = d[d.subset == "all"].set_index("metric")
        for m, r in sc[s].iterrows(): rows.append(dict(family=name, scope=s, metric=m, diff=r["diff"], lo=r.lo, hi=r.hi))
    po = [dict(origin=k, **compare(res, BASE, k, subsets=("all",), metrics=("MAE",), ci=CI).iloc[0][["diff", "lo", "hi"]].to_dict()) for k in ORIGINS]
    xr, xb, xi = seg_frame(res), seg_frame(BASE), seg_frame(INC)
    mid = dict(family_mid_MAE=xr.ae[xr.mid].mean(), base_mid_MAE=xb.ae[xb.mid].mean(), incumbent_noterms_mid_MAE=xi.ae[xi.mid].mean())
    v = dict(family=name, pooled_diff=sc["pooled"].loc["MAE", "diff"], pooled_lo=sc["pooled"].loc["MAE", "lo"], pooled_hi=sc["pooled"].loc["MAE", "hi"],
             common_diff=sc["common"].loc["MAE", "diff"], common_lo=sc["common"].loc["MAE", "lo"], common_hi=sc["common"].loc["MAE", "hi"],
             mix_diff=sc["mix"].loc["MAE", "diff"], mix_hi=sc["mix"].loc["MAE", "hi"], new_diff=sc["new"].loc["MAE", "diff"], new_lo=sc["new"].loc["MAE", "lo"], new_hi=sc["new"].loc["MAE", "hi"],
             origins_better=int(sum(p["diff"] < 0 for p in po)), RMSE_pooled_diff=sc["pooled"].loc["RMSE", "diff"], RMSE_pooled_lo=sc["pooled"].loc["RMSE", "lo"],
             RMSE_common_diff=sc["common"].loc["RMSE", "diff"], RMSE_common_lo=sc["common"].loc["RMSE", "lo"], MedAPE_common_diff=sc["common"].loc["MedAPE", "diff"], **mid)
    v["c1_pooled_common_ci_in_favour"] = bool(v["pooled_hi"] < 0 and v["common_hi"] < 0)
    v["c2_origins_ge4"] = v["origins_better"] >= 4
    v["c3_new_hi_le0"] = bool(v["new_hi"] <= 0)
    v["c4_rmse_not_worse"] = bool(v["RMSE_pooled_lo"] <= 0 and v["RMSE_common_lo"] <= 0)
    v["c5_mid_segment_ok"] = bool(v["family_mid_MAE"] <= v["incumbent_noterms_mid_MAE"]) if name.startswith("S1") or name == "COMBO_S1" else None
    cs = [v["c1_pooled_common_ci_in_favour"], v["c2_origins_ge4"], v["c3_new_hi_le0"], v["c4_rmse_not_worse"]] + ([v["c5_mid_segment_ok"]] if v["c5_mid_segment_ok"] is not None else [])
    v["ADOPT"] = bool(all(cs)); return v, pd.DataFrame(rows), pd.DataFrame(po).assign(family=name), xr

def segments(name, res, xr):
    xb, xi = seg_frame(BASE), seg_frame(INC); out = []
    for seg in ("distance_bucket", "equipment", "weight_bin"):
        for k in xr[seg].unique():
            a, b, c = xr[xr[seg] == k], xb[xb[seg] == k], xi[xi[seg] == k]
            out.append(dict(family=name, segment=seg, value=k, n=len(a), MAE_family=a.ae.mean(), MAE_candidate=b.ae.mean(), MAE_incumbent_noterms=c.ae.mean(), diff_vs_candidate=a.ae.mean() - b.ae.mean(), diff_vs_incumbent_noterms=a.ae.mean() - c.ae.mean()))
    out.append(dict(family=name, segment="distance 500-1200 mi", value="all", n=int(xr.mid.sum()), MAE_family=xr.ae[xr.mid].mean(), MAE_candidate=xb.ae[xb.mid].mean(), MAE_incumbent_noterms=xi.ae[xi.mid].mean(),
                    diff_vs_candidate=xr.ae[xr.mid].mean() - xb.ae[xb.mid].mean(), diff_vs_incumbent_noterms=xr.ae[xr.mid].mean() - xi.ae[xi.mid].mean()))
    return out

V, P, O, SEG = [], [], [], []
for n, r in RES.items():
    v, p, o, xr = evaluate(n, r); V.append(v); P.append(p); O.append(o); SEG += segments(n, r, xr)
# segment table for the current candidate itself and the incumbent-without-terms (reference)
xb, xi = seg_frame(BASE), seg_frame(INC)
V = pd.DataFrame(V); save(V.round(4), "p2c_e7_decision"); save(pd.concat(P).round(3), "p2c_e7_paired_ci"); save(pd.concat(O).round(3), "p2c_e7_per_origin"); save(pd.DataFrame(SEG).round(3), "p2c_e7_segments")
adopted = []
s1 = V[V.family.str.startswith("S1") & V.ADOPT]
if len(s1): adopted.append(s1.sort_values("pooled_diff").iloc[0].family)
adopted += [f for f in ("S2", "S3", "S4") if bool(V[V.family == f].ADOPT.iloc[0])]
out = dict(rule=f"{CI}% paired CI (Bonferroni 0.05/4): pooled AND common MAE CI in favour; >=4/6 origins; new-city CI upper <= 0; RMSE CI not above zero (pooled and common); S1: 500-1200 mi MAE <= incumbent without distance terms",
           regions=REG["regions_config"], per_family={r.family: bool(r.ADOPT) for r in V.itertuples()}, adopted_families=adopted, combination=None)
if len(adopted) >= 2:
    over = {}
    for f in adopted: over.update(FAM[f])
    C = run_many([("P2C_COMBO", mkcfg(over), f"E7 combination of {adopted}")])["P2C_COMBO"]
    v, p, o, xr = evaluate("COMBO_S1" if any(a.startswith("S1") for a in adopted) else "COMBO", C)
    save(pd.DataFrame([v]).round(4), "p2c_e7_combination_decision"); save(p.round(3), "p2c_e7_combination_paired_ci"); save(pd.DataFrame(segments("COMBO", C, xr)).round(3), "p2c_e7_combination_segments")
    out["combination"] = dict(families=adopted, ADOPT=bool(v["ADOPT"]), features=over)
    final_over = over if v["ADOPT"] else None
    if not v["ADOPT"]: out["final_note"] = "combination fails the rule: keep the current candidate unchanged (no further searching)"
elif len(adopted) == 1:
    out["final_note"] = f"only {adopted[0]} adopted: no combination to test"; final_over = FAM[adopted[0]]
else:
    out["final_note"] = "no family adopted: current candidate unchanged"; final_over = None
out["final_feature_overrides"] = final_over
json.dump(out, open(TAB / "p2c_e7_adopted.json", "w"), indent=1, default=str); print(json.dumps(out, indent=1, default=str))
