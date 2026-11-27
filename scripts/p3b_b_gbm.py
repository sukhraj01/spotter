"""B1, B1c, B2, B3, B4d, B6 (+ transparency blends): one GBMSuite fit per (origin, repeat); B2/B3 composed with the CACHED FINAL predictions."""
import pickle
from _p3bcommon import *
from src.harness import CACHE, Result
from src.windows import Expanding, keep_all
from src.harness import Spec
from p3b_stack_runs import record3

DESC = {"B1": "LightGBM on log rate (structure + OOF city/lane effects)", "B1c": "CatBoost, same inputs", "B2": "residual LightGBM on FINAL's OOF residuals added to FINAL",
        "B3": "inner-fold blend of FINAL and the better of B1/B2", "B4d": "B1 with Huber objective", "B6": "B1 with monotone constraints (distance, structure)",
        "T_B1_80_20": "[transparency] 0.8 FINAL + 0.2 B1 (log space)", "T_B1_50_50": "[transparency] 0.5/0.5 FINAL/B1", "T_B2_80_20": "[transparency] FINAL + 0.2 B2 correction", "T_B2_50_50": "[transparency] FINAL + 0.5 B2 correction"}

def spec(): return Spec("gbm", lambda f: GBMSuite(f), lambda c: Featurizer3(ctx=c, **FINAL_FK), Expanding(), keep_all)

def compose(raw, F):
    fr = F.rolling.set_index(["origin", "rid"]).pred; fh = F.hold.set_index(["origin", "rep", "rid"]).pred
    names = list(DESC); R = {n: ([], []) for n in names}
    for (k, rep), (rid, P) in raw["raw"].items():
        info = raw["fits"][(k, rep)]
        Fl = np.log((fr.reindex(pd.MultiIndex.from_arrays([[k] * len(rid), rid])) if rep is None else fh.reindex(pd.MultiIndex.from_arrays([[k] * len(rid), [rep] * len(rid), rid]))).values)
        b3 = info["B3"]; G = {"B1": P["B1"], "B2": Fl + P["B2"]}
        out = {"B1": P["B1"], "B1c": P["B1c"], "B4d": P["B4d"], "B6": P["B6"], "B2": Fl + P["B2"],
               "B3": Fl if b3["which"] == "none" else (1 - b3["w"]) * Fl + b3["w"] * G[b3["which"]],
               "T_B1_80_20": 0.8 * Fl + 0.2 * P["B1"], "T_B1_50_50": 0.5 * Fl + 0.5 * P["B1"], "T_B2_80_20": Fl + 0.2 * P["B2"], "T_B2_50_50": Fl + 0.5 * P["B2"]}
        for n in names:
            df = pd.DataFrame({"origin": k, "rid": rid, "pred": np.exp(out[n])}) if rep is None else pd.DataFrame({"origin": k, "rep": rep, "rid": rid, "pred": np.exp(out[n])})
            R[n][0 if rep is None else 1].append(df)
    res = {}
    for n in names:
        roll = pd.concat(R[n][0], ignore_index=True); hold = pd.concat(R[n][1], ignore_index=True)
        res[n] = Result("P3B_" + n, roll, hold, pd.DataFrame(), {"fits": raw["fits"]}, DESC[n]); res[n].save(); record3(res[n], DESC[n])
    return res

if __name__ == "__main__":
    run(spec(), "P3B_GBM", multi=True, desc="GBM suite")
    raw = pickle.load(open(CACHE / "P3B_GBM__raw.pkl", "rb")); F = final()
    res = compose(raw, F)
    for n, r in res.items():
        s = summarize(r); print(f"  {n}: common MAE {s['common_MAE']:.2f} mix {s['mix_MAE']:.2f} new {s['new_MAE']:.2f} pooled {s['pooled_MAE']:.2f}", flush=True)
