"""Part B runs (pre-registered family K1, K2, K3, K5; docs/p3c_preregistration.md): one GBMSuiteW fit per (origin, repeat) on the C3b-weighted structure;
K1 = C3b + residual GBM, K2 = inner-fold blend, K3 = Huber-objective GBM on the weighted stack, K5 = C3b + Huber residual GBM, all composed with the CACHED C3b bagged stack
predictions (P3B_C3b), exactly as B2/B3 were composed with FINAL. Results cached as P3C_K1..K5 (+ raw) under reports/cache."""
import pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _p3bcommon import *
from src.harness import CACHE, Result, Spec
from src.p3c_models import GBMSuiteW
from src.windows import Expanding, keep_all

DESC = {"K1": "C3b + residual LightGBM (L2) on the weighted-stack OOF residuals", "K2": "C3b blended with the better of B1'/K1 (inner-fold weight)",
        "K3": "Huber-objective LightGBM on the weighted stack (standalone)", "K5": "C3b + Huber-objective residual LightGBM"}
def spec(): return Spec("gbmw", lambda f: GBMSuiteW(f), lambda c: Featurizer3(ctx=c, **FINAL_FK), Expanding(), keep_all)

def compose_one(P, Fl, info):
    k2 = info["K2"]; G = {"B1": P["B1"], "B2": Fl + P["B2"]}
    return {"K1": Fl + P["B2"], "K5": Fl + P["B2h"], "K3": P["B4d"], "K2": Fl if k2["which"] == "none" else (1 - k2["w"]) * Fl + k2["w"] * G[k2["which"]]}

def compose(raw, F):
    fr = F.rolling.set_index(["origin", "rid"]).pred; fh = F.hold.set_index(["origin", "rep", "rid"]).pred
    R = {n: ([], []) for n in DESC}
    for (k, rep), (rid, P) in raw["raw"].items():
        info = raw["fits"][(k, rep)]
        Fl = np.log((fr.reindex(pd.MultiIndex.from_arrays([[k] * len(rid), rid])) if rep is None else fh.reindex(pd.MultiIndex.from_arrays([[k] * len(rid), [rep] * len(rid), rid]))).values)
        out = compose_one(P, Fl, info)
        for n in DESC:
            df = pd.DataFrame({"origin": k, "rid": rid, "pred": np.exp(out[n])}) if rep is None else pd.DataFrame({"origin": k, "rep": rep, "rid": rid, "pred": np.exp(out[n])})
            R[n][0 if rep is None else 1].append(df)
    res = {}
    for n in DESC:
        res[n] = Result("P3C_" + n, pd.concat(R[n][0], ignore_index=True), pd.concat(R[n][1], ignore_index=True), pd.DataFrame(), {"fits": raw["fits"]}, DESC[n]); res[n].save()
    return res

if __name__ == "__main__":
    run(spec(), "P3C_GBMW", multi=True, desc="GBM suite on the C3b stack")
    raw = pickle.load(open(CACHE / "P3C_GBMW__raw.pkl", "rb")); F = load_result("P3B_C3b"); res = compose(raw, F)
    for n, r in res.items():
        s = summarize(r); print(f"  {n}: common MAE {s['common_MAE']:.2f} mix {s['mix_MAE']:.2f} new {s['new_MAE']:.2f} pooled {s['pooled_MAE']:.2f}", flush=True)
