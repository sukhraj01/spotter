"""Full fit on ALL training rows (origin 2025-11-01, the candidate protocol) for the Part B family: validation and December-chart log predictions (pre quarter-end)
in reports/cache/full3c__<id>.pkl and the December sanity table reports/tables/p3c_full_fit_december.csv (condition (g) of section 3 and (e) of the gate)."""
import pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _p3bcommon import *
from src.harness import CACHE
from p3c_b_run import spec, compose_one

if __name__ == "__main__":
    ref = {n: pickle.load(open(CACHE / f"full__{n}.pkl", "rb")) for n in ("C3b",)}
    F_final = pickle.load(open(CACHE / "full__FINAL.pkl", "rb"))
    Fv, Fd = ref["C3b"]["val_log"], ref["C3b"]["dec_log"]
    V, D, m = full_fit(spec(), multi=True); info = m.info
    out = {"FINAL": (F_final["val_log"], F_final["dec_log"], {}), "R": (Fv, Fd, {})}
    cv, cd = compose_one(V, Fv, info), compose_one(D, Fd, info)
    for k in ("K1", "K2", "K3", "K5"): out[k] = (cv[k], cd[k], {"info": {x: info[x] for x in ("B1", "B2", "B4d", "B2h", "K2")}})
    dates = pd.to_datetime(load_december().date); wd = dates.dt.dayofweek.values
    def dev(lg): return np.array([lg[wd == k].mean() for k in range(7)]) - lg.mean()
    rows = []
    for ref_name in ("R", "FINAL"):
        dR = dev(out[ref_name][1]); chk = np.abs(dR) > 0.001
        for i, (v, d, inf) in out.items():
            pickle.dump(dict(val_log=v, dec_log=d, info=inf), open(CACHE / f"full3c__{i}.pkl", "wb"))
            if i == ref_name: continue
            dc = dev(d)
            rows.append(dict(id=i, ref=ref_name, dec_level_ratio_pct=100 * (float(np.exp(d).mean() / np.exp(out[ref_name][1]).mean()) - 1), weekdays_checked=int(chk.sum()),
                             weekday_sign_flips=int((np.sign(dc[chk]) != np.sign(dR[chk])).sum()), val_level_ratio_pct=100 * (float(np.exp(v).mean() / np.exp(out[ref_name][0]).mean()) - 1),
                             dec_min=float(np.exp(d).min()), dec_max=float(np.exp(d).max())))
    save(pd.DataFrame(rows).round(4), "p3c_full_fit_december")
    print("K2 inner choice", info["K2"], {k: info[k]["n_trees"] for k in ("B2", "B4d", "B2h", "B1") if k in info})
