"""E6b/c/d: F1 (canonical partition), F2a (bag of 20 at k=6), F2b (bag over k in {6,8}, 10 each) on rolling origins + city holdout,
paired vs the CURRENT CANDIDATE (= P2A_E4b_disterms, Phase 1 incumbent + E4b distance terms; the quarter-end term applies to December only so it
does not enter any rolling-origin score). Decision rule in the Phase 2C spec."""
import json, sys, time
from _p2common import *
from src.final_model import build_spec, load_config, train_and_predict
from src.clean import clean
from src.io import load_validation

cfg0 = load_config(); M = master(); va = clean(load_validation())
CAND = load_result("P2A_E4b_disterms")
VARIANTS = {"P2C_F1": dict(choice="canonical"), "P2C_F2a": dict(choice="bagged", ks=[6], n_per_k=20, n_init=10),
            "P2C_F2b": dict(choice="bagged", ks=[6, 8], n_per_k=10, n_init=10)}
RES = {}
for name, reg in VARIANTS.items():
    cfg = json.loads(json.dumps(cfg0)); cfg["regions"] = reg; sp = build_spec(cfg)
    RES[name] = run_experiment(sp.model_factory, sp.feature_fn, Expanding(), keep_all, name, desc=f"E6 {name}: {reg}"); record2(RES[name])

def table(res, ref, label):
    rows = []
    for sc in ("pooled", "common", "mix", "new"):
        d = compare(res, ref, sc, metrics=("MAE", "MedAPE", "RMSE"))
        for _, r in d[d.subset == "all"].iterrows():
            rows.append(dict(challenger=label[0], reference=label[1], scope=sc, metric=r.metric, diff=r["diff"], lo=r.lo, hi=r.hi))
    return pd.DataFrame(rows)
T = pd.concat([table(RES[n], CAND, (n, "candidate")) for n in RES] + [table(RES[n], RES["P2C_F1"], (n, "F1")) for n in ("P2C_F2a", "P2C_F2b")])
save(T.round(3), "p2c_e6_paired")
PO = pd.DataFrame([dict(model=n, origin=k, **compare(RES[n], CAND, k, subsets=("all",), metrics=("MAE",)).iloc[0][["diff", "lo", "hi"]].to_dict()) for n in RES for k in ORIGINS])
save(PO.round(3), "p2c_e6_per_origin_vs_candidate")
SC = pd.DataFrame([dict(model=n, **{k: v for k, v in summarize(r).items() if k.split("_")[0] in ("pooled", "common", "mix", "new") and k.endswith(("MAE", "MedAPE", "RMSE"))}) for n, r in {"candidate (legacy partition)": CAND, **RES}.items()])
save(SC.round(3), "p2c_e6_scores")

# ---- cross-partition spread of the 12,000 validation predictions
def spread_of(Pm):
    mean = Pm.mean(0); sd = Pm.std(0, ddof=1)
    pw = np.mean([np.abs(Pm[i] - Pm[j]) for i in range(len(Pm)) for j in range(i + 1, len(Pm))], axis=0)
    return dict(sd_pct_mean=float((100 * sd / mean).mean()), range_pct_mean=float((100 * (Pm.max(0) - Pm.min(0)) / mean).mean()), mean_pairwise_abs_change_usd=float(pw.mean()))
cand = json.load(open(TAB / "p2c_e6a_candidate_spread.json")); sp_rows = [dict(model="candidate (50 random orderings, n_init=10)", sd_pct_mean=cand["candidate_sd_pct_mean"], range_pct_mean=cand["candidate_range_pct_mean"], mean_pairwise_abs_change_usd=cand["candidate_mean_pairwise_abs_change_usd"])]
# F1: shuffled training-row order (the only thing a random ordering can change; F1 sorts cities itself)
cfgF1 = json.loads(json.dumps(cfg0)); cfgF1["regions"] = VARIANTS["P2C_F1"]
base = train_and_predict(cfgF1)["validation"]
shuf = [train_and_predict(cfgF1, train=M.sample(frac=1.0, random_state=i).reset_index(drop=True))["validation"] for i in range(5)]
sp_rows.append(dict(model="F1 (5 shuffled training-row orders)", **spread_of(np.array(shuf)), max_abs_diff_vs_unshuffled_usd=float(np.abs(np.array(shuf) - base).max())))
for name in ("P2C_F2a", "P2C_F2b"):          # 5 independent bags (disjoint seed sets) = the spread a user would see if the bag were redrawn
    Pm = []
    for j in range(5):
        c = json.loads(json.dumps(cfg0)); c["regions"] = dict(VARIANTS[name], seed_offset=1000 * j); Pm.append(train_and_predict(c)["validation"]); print(name, "bag draw", j, flush=True)
    sp_rows.append(dict(model=f"{name} (5 independent bags)", **spread_of(np.array(Pm))))
SP = pd.DataFrame(sp_rows); SP["reduction_vs_candidate_sd_pct"] = 100 * (1 - SP.sd_pct_mean / SP.sd_pct_mean.iloc[0]); save(SP.round(5), "p2c_e6_spread_comparison")

# ---- decision rule
g = lambda n, ref, sc, m="MAE": T[(T.challenger == n) & (T.reference == ref) & (T.scope == sc) & (T.metric == m)].iloc[0]
F1_hi = float(g("P2C_F1", "candidate", "mix").hi); adopt_F1 = F1_hi <= 0.10
dec = dict(rule="ADOPT F1 if validation-mix paired CI upper bound <= +0.10 MAE; ADOPT F2a/F2b over F1 only if non-inferior to F1 (mix CI upper <= +0.10) AND spread reduction >= 50% vs the candidate; lower pooled MAE if both qualify",
           F1=dict(mix_diff=float(g("P2C_F1", "candidate", "mix")["diff"]), mix_hi=F1_hi, adopt=bool(adopt_F1)))
q = {}
for n in ("P2C_F2a", "P2C_F2b"):
    hi = float(g(n, "F1", "mix").hi); red = float(SP[SP.model.str.startswith(n)].reduction_vs_candidate_sd_pct.iloc[0])
    q[n] = dict(vs_F1_mix_diff=float(g(n, "F1", "mix")["diff"]), vs_F1_mix_hi=hi, non_inferior_to_F1=bool(hi <= 0.10), spread_reduction_pct=red, spread_ok=bool(red >= 50),
                qualifies=bool(adopt_F1 and hi <= 0.10 and red >= 50), vs_candidate_mix_hi=float(g(n, "candidate", "mix").hi),
                pooled_MAE=float(SC[SC.model == n]["pooled_MAE"].iloc[0]))
    dec[n] = q[n]
qual = [n for n in q if q[n]["qualifies"]]
if not adopt_F1:
    final = "legacy"; dec["flag"] = "F1 is not non-inferior: KEEP the current candidate and flag the order-dependence (blind-rebuild note D5); F2 not considered by the rule"
else:
    final = min(qual, key=lambda n: q[n]["pooled_MAE"]) if qual else "P2C_F1"
dec["adopted"] = final
dec["regions_config"] = {"legacy": dict(choice="legacy"), "P2C_F1": VARIANTS["P2C_F1"], "P2C_F2a": VARIANTS["P2C_F2a"], "P2C_F2b": VARIANTS["P2C_F2b"]}[final]
dec["result_name"] = {"legacy": "P2A_E4b_disterms"}.get(final, final)
json.dump(dec, open(TAB / "p2c_regions_adopted.json", "w"), indent=1); print(json.dumps(dec, indent=1))
