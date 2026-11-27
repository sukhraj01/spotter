"""A3: unthresholded nearest-city fallback: paired CIs vs its own reference from the cached Phase 2A runs, and inside the FINAL stack (P3B_A3_Ninf vs FINAL)."""
from _p3bcommon import *
pairs = [("P2A_E3_Ninf", "P2A_C0", "Phase 2A cached: unthresholded N vs incumbent"), ("P2A_E3_N", "P2A_C0", "Phase 2A cached: N (150 km) vs incumbent"), ("P3B_A3_Ninf", "P2C_BASE", "FINAL stack: unthresholded N vs FINAL")]
rows = []
for a, b, lab in pairs:
    ra, rb = load_result(a), load_result(b)
    for sc in ("pooled", "common", "mix", "new"):
        d = compare(ra, rb, sc, metrics=("MAE", "MedAPE", "RMSE"))
        for _, r in d.iterrows(): rows.append(dict(comparison=lab, scope=sc, subset=r.subset, metric=r.metric, A=r.A, B=r.B, diff=r["diff"], lo=r.lo, hi=r.hi, ci_excludes_zero=bool(r.excludes_zero)))
T = pd.DataFrame(rows); save(T.round(3), "p3b_a3_nearest_city_paired")
