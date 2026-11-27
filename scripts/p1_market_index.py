"""P1: market_index slow vs fast. Log-linear family only. Train filter = ratio rule (provisional default)."""
from _p1common import *
E_ = Expanding()
def run(name, desc, **fk):
    r = run_experiment(lambda f: LogLinear(f), lambda c: Featurizer(ctx=c, **fk), E_, ratio_rule, name, desc=desc); record(r); return r
R = {}
R["B3_ref"] = load_result("B3_ref")   # Phase 0 baseline (no flags, outliers kept), fixed reference
R["M0"] = run("P1_M0_none", "M0: logd+equip+weight+flags, ratio-rule train", flags=True)
R["M1"] = run("P1_M1_slow", "M1: + slow (trailing 28d)", market=("slow",))
R["M2"] = run("P1_M2_fast", "M2: + fast (log MI - trailing 7d)", market=("fast",))
R["M3"] = run("P1_M3_slow_fast", "M3: + slow + fast", market=("slow", "fast"))
R["M4"] = run("P1_M4_dow", "M4: + day-of-week dummies", dow=True)
R["M5"] = run("P1_M5_dow_fast", "M5: + dow + fast", dow=True, market=("fast",))
R["M6"] = run("P1_M6_logmi", "M6: + raw log MI_d (naive)", market=("logmi",))
R["M1c"] = run("P1_M1c_slow_centered", "M1c: + slow centered", market=("slow_c",))
R["M2c"] = run("P1_M2c_fast_centered", "M2c: + fast centered", market=("fast_c",))
R["M3c"] = run("P1_M3c_slow_fast_centered", "M3c: + slow_c + fast_c", market=("slow_c", "fast_c"))
import pickle; pickle.dump({k: v.name for k, v in R.items()}, open(ROOT / "reports/cache/p1_names.pkl", "wb"))

save(score_table(R), "p1_scores")
fc = flat_compare(R, "M0"); save(fc[(fc.metric.isin(["MAE", "MedAPE", "RMSE"]))].round(3), "p1_vs_M0_paired")
po = per_origin_mae_diff(R, "M0"); save(po, "p1_per_origin_mae_diff_vs_M0")
# stability of the estimated coefficients
rows = []
for m, comps in (("M1", ["slow"]), ("M2", ["fast"]), ("M3", ["slow", "fast"]), ("M5", ["fast"]), ("M6", ["logmi"]), ("M1c", ["slow_c"]), ("M2c", ["fast_c"]), ("M3c", ["slow_c", "fast_c"])):
    for c in comps:
        row = {"model": m, "coef": c}; row.update({k: R[m].coefs.loc[c, k] for k in R[m].coefs.columns}); rows.append(row)
save(pd.DataFrame(rows).round(4), "p1_coef_by_origin")
dow = R["M4"].coefs.loc[[f"dow{k}" for k in range(1, 7)]].T.round(4).reset_index().rename(columns={"index": "origin"}); save(dow, "p1_dow_coef_by_origin")
# centered vs trailing, incremental slow given fast, fast given slow
extra = []
for a, b in (("M1c", "M1"), ("M2c", "M2"), ("M3c", "M3"), ("M3", "M2"), ("M3", "M1"), ("M5", "M2"), ("M5", "M4"), ("M2", "M4"), ("M6", "M0")):
    for sc in ("pooled", "common", "mix"):
        d = compare(R[a], R[b], sc); d = d[d.metric.isin(["MAE", "MedAPE", "RMSE"])]; d.insert(0, "scope", sc); d.insert(0, "ref", b); d.insert(0, "model", a); extra.append(d)
save(pd.concat(extra).round(3), "p1_pairwise_extra")
# fold C naive reproduction
s = {k: summarize(v) for k, v in R.items()}
print("R6 (fold C) MAE:", {k: round(v["R6_MAE"], 2) for k, v in s.items()})
