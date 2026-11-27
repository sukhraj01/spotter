"""Full fit on ALL training rows (origin 2025-11-01, the candidate protocol) for every challenger -> validation and December-chart predictions (pre quarter-end,
log scale) in reports/cache/full__<id>.pkl, plus the December sanity table (condition (e), chart part)."""
import pickle
from joblib import Parallel, delayed
from _p3bcommon import *
from src.harness import CACHE
from p3b_stack_runs import REG
from p3b_b_gbm import spec as gbm_spec
STACK_IDS = ["B4a", "B4b", "B4c", "B5", "C1a", "C1b", "C1c", "C2a", "C2b", "C3a", "C3b", "C5"]

def one(i):
    v, d, m = full_fit(REG[i][1]("full_" + i)); return i, v[""], d[""], {"chosen": getattr(m, "chosen_eps", None)}

if __name__ == "__main__":
    r0 = train_and_predict(CFG, qe_lambda=0.0); F_val, F_dec = np.log(r0["validation"]), np.log(r0["december"]); out = {"FINAL": (F_val, F_dec, {})}
    for i, v, d, info in Parallel(n_jobs=6)(delayed(one)(i) for i in STACK_IDS): out[i] = (v, d, info)
    V, D, m = full_fit(gbm_spec(), multi=True)
    info = m.info; b3 = info["B3"]; G = lambda P, F: {"B1": P["B1"], "B2": F + P["B2"]}
    Gv, Gd = G(V, F_val), G(D, F_dec)
    out["B1"] = (V["B1"], D["B1"], info["B1"]); out["B1c"] = (V["B1c"], D["B1c"], info["B1c"]); out["B4d"] = (V["B4d"], D["B4d"], info["B4d"]); out["B6"] = (V["B6"], D["B6"], info["B6"])
    out["B2"] = (F_val + V["B2"], F_dec + D["B2"], info["B2"])
    out["B3"] = (F_val, F_dec, b3) if b3["which"] == "none" else ((1 - b3["w"]) * F_val + b3["w"] * Gv[b3["which"]], (1 - b3["w"]) * F_dec + b3["w"] * Gd[b3["which"]], b3)
    for fam in ("C6a", "C6b", "C6c", "C6d"):
        dl = pickle.load(open(CACHE / f"P3B_{fam}__delta.pkl", "rb"))["FINAL"]; out[fam] = (F_val + dl, F_dec + dl, {"delta_log": dl})
    rows = []; dates = pd.to_datetime(load_december().date); wd = dates.dt.dayofweek.values
    def dev(lg): return np.array([lg[wd == k].mean() for k in range(7)]) - lg.mean()
    dF = dev(F_dec)
    for i, (v, d, info) in out.items():
        pickle.dump(dict(val_log=v, dec_log=d, info=info), open(CACHE / f"full__{i}.pkl", "wb"))
        dc = dev(d); chk = np.abs(dF) > 0.001
        rows.append(dict(id=i, dec_chart_mean=float(np.exp(d).mean()), dec_level_ratio_pct=100 * (float(np.exp(d).mean() / np.exp(F_dec).mean()) - 1),
                         weekdays_checked=int(chk.sum()), weekday_sign_flips=int((np.sign(dc[chk]) != np.sign(dF[chk])).sum()),
                         val_mean=float(np.exp(v).mean()), val_level_ratio_pct=100 * (float(np.exp(v).mean() / np.exp(F_val).mean()) - 1),
                         dec_min=float(np.exp(d).min()), dec_max=float(np.exp(d).max())))
    save(pd.DataFrame(rows).round(4), "p3b_full_fit_december")
