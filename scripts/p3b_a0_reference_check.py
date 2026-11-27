"""A0: FINAL re-fitted from scratch at R6 (and R4 holdout rep 0) must equal the cached P2C_BASE predictions."""
from _p3bcommon import *
from src.p3b_run import _task
F = final(); rows = []
SPECS = {"src.final_model.build_spec": build_spec(CFG), "src.p3b_models.build_stack_spec (default hooks)": build_stack_spec("ref", RECIPES, FINAL_FK)}
for (nm, sp), (key, rep) in [(a, b) for a in SPECS.items() for b in (("R6", None), ("R4", 0))]:
    k, r, rid, out, info = _task(sp, key, rep, False); p = np.exp(out[""])
    c = (F.rolling[F.rolling.origin == key] if rep is None else F.hold[(F.hold.origin == key) & (F.hold.rep == rep)]).set_index("rid").pred.reindex(rid).values
    rows.append(dict(builder=nm, origin=key, rep=rep, n=len(rid), max_abs_diff=float(np.abs(p - c).max()), max_rel_diff=float(np.abs(p / c - 1).max()), secs=info["secs"]))
save(pd.DataFrame(rows), "p3b_a0_reference_check")
assert max(r["max_rel_diff"] for r in rows) < 1e-9, "cached FINAL does not reproduce"
