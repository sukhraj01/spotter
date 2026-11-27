"""Phase 3B stack-style experiments (full harness: R1-R6 + city holdout), run in parallel by (origin, repeat). Usage: p3b_stack_runs.py ID [ID ...]
Every experiment = FINAL's stack (20 bagged partitions, T0, dow + E4b distance terms) with ONE modification."""
import sys
from _p3bcommon import *
from src.regions import LEGACY

FK = dict(FINAL_FK)
def S(name, **kw): return build_stack_spec(name, kw.pop("recipes", RECIPES), kw.pop("fk", FK), **kw)
HW = lambda f, make_bag, make_single: HuberWeighted(f, make_bag)
RW = lambda f, make_bag, make_single: RecencySelect(make_single, make_bag)
REG = {
 "B4a": ("FINAL with L1 (median) base loss (= T1)", lambda n: S(n, loss="l1")),
 "B4b": ("FINAL with Huber base loss, delta by nested CV (= T2)", lambda n: S(n, loss="huber")),
 "B4c": ("FINAL with quantile base loss, tau by inner folds", lambda n: S(n, loss="quantile")),
 "B5": ("empirical-Bayes city/lane shrinkage (estimated variance components)", lambda n: S(n, city="W", city_kw=dict(eb=True))),
 "C1a": ("FINAL + hinge distance terms at the 5th/95th percentile", lambda n: S(n, feat_extra=dict(hinge_dist=True))),
 "C1b": ("FINAL + log-distance x origin-region interaction", lambda n: S(n, feat_extra=dict(dist_reg=dict(k=6, **SINGLE)))),
 "C1c": ("FINAL + weight hinge above 40,000 lb", lambda n: S(n, feat_extra=dict(w_hinge=True))),
 "C2a": ("recency-weighted city effects, half-life by inner folds", lambda n: S(n, city="W", city_kw=dict(hl_grid=(None, 8, 16, 26, 52)))),
 "C2b": ("FINAL + shrunk city x day-of-week effects", lambda n: S(n, city="dow")),
 "C3a": ("S2 recency sample weights on the final stack, half-life by inner folds", lambda n: S(n, wrapper=RW)),
 "C3b": ("Huber-style outlier down-weights (structure + city/lane sums)", lambda n: S(n, city="W", wrapper=HW)),
 "C5": ("quote_signal as lagged city-level aggregate (past training rows only)", lambda n: S(n, feat_extra=dict(qs=True))),
 "A3_Ninf": ("unthresholded nearest-known-city fallback inside FINAL", lambda n: S(n, city="nn")),
 # ablations of adopted components (A4)
 "A4_nodow": ("FINAL without day-of-week", lambda n: S(n, fk={**FK, "dow": False})),
 "A4_nolane": ("FINAL without the lane effect", lambda n: S(n, city="nolane")),
 "A4_nocity": ("FINAL structure only (no city, no lane effects)", lambda n: S(n, city="none", bagged=False)),
 # C4 downstream re-runs under T1 / T2
 "C4_T1_nodist": ("T1 stack without E4b distance terms", lambda n: S(n, loss="l1", fk={**FK, "dist_terms": False})),
 "C4_T1_legacy": ("T1 stack with the legacy single partition", lambda n: S(n, loss="l1", recipes=[(6, dict(LEGACY))], bagged=False)),
 "C4_T2_nodist": ("T2 stack without E4b distance terms", lambda n: S(n, loss="huber", fk={**FK, "dist_terms": False})),
 "C4_T2_legacy": ("T2 stack with the legacy single partition", lambda n: S(n, loss="huber", recipes=[(6, dict(LEGACY))], bagged=False)),
}
P3B_CSV = TAB / "p3b_results.csv"
def record3(res, name_desc):
    row = {"name": res.name, "desc": name_desc, **summarize(res)}
    df = pd.read_csv(P3B_CSV) if P3B_CSV.exists() else pd.DataFrame()
    df = pd.concat([df[df.name != res.name], pd.DataFrame([row])], ignore_index=True) if len(df) else pd.DataFrame([row]); df.to_csv(P3B_CSV, index=False)

if __name__ == "__main__":
    ids = sys.argv[1:] or list(REG)
    for i in ids:
        desc, mk = REG[i]; nm = "P3B_" + i
        r = run(mk(nm), nm, desc=desc)[""]; record3(r, desc)
        s = summarize(r); print(f"  {i}: common MAE {s['common_MAE']:.2f} mix {s['mix_MAE']:.2f} new {s['new_MAE']:.2f} pooled {s['pooled_MAE']:.2f}", flush=True)
