"""Phase 3F: headline scores and paired CIs of the SHIPPED model (candidate-v3, cached evaluation P3C_V3_shipped) against the Phase 0 baseline B3 and against candidate-final,
for the report's results table. Same paired week-block bootstrap as every other comparison (src/stats.py, 1000 draws, seed 42, 95% percentile CI). Cached predictions only. Written at 6 decimals (not 3) so that a document rounds once from the unrounded cell (Phase 3H)."""
from _p1common import *
from src.harness import compare, summarize, load_result
R = {"candidate-v3": load_result("P3C_V3_shipped"), "candidate-final": load_result("P2C_BASE"), "B3": load_result("B3_ref")}
sc = pd.DataFrame([{"model": n, **{f"{s}_{m}": summarize(r).get(f"{s}_{m}", np.nan) for s in ("mix", "common", "pooled", "new", "seen", "R1", "R2", "R3", "R4", "R5", "R6") for m in ("MAE", "MedAPE", "RMSE")}} for n, r in R.items()])
save(sc.round(6), "p3f_headline_scores")
rows = []
for a, b in (("candidate-v3", "B3"), ("candidate-v3", "candidate-final"), ("candidate-final", "B3")):
    for scope in ("mix", "common", "pooled", "new", "seen") + tuple(ORIGINS):
        d = compare(R[a], R[b], scope, subsets=("all",), metrics=("MAE", "MedAPE", "RMSE")); d.insert(0, "scope", scope); d.insert(0, "ref", b); d.insert(0, "model", a); rows.append(d)
H = pd.concat(rows, ignore_index=True); save(H.round(6), "p3f_headline_paired")
