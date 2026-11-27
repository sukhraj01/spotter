"""P4 extra (post-hoc combinations of the groups already tested; exploratory, flagged as such)."""
from _p1common import *
base = lambda f: LogLinear(f)
def run(name, desc, mk, **fk):
    r = run_experiment(mk, lambda c: Featurizer(ctx=c, dow=True, **fk), Expanding(), keep_all, name, desc=desc); record(r); return r
R = {"a_none": load_result("P4_a_none"), "e_od_lane": load_result("P4_e_od_lane"), "x_symmetric": load_result("P4_x_symmetric")}
R["sym_lane"] = run("P4X_sym_lane", "symmetric shrunk city + lane (k=6)", lambda f: CityShrink(base(f), symmetric=True, use_lane=True, region_k=6))
R["geo_sym"] = run("P4X_geo_sym", "geometry + symmetric shrunk city", lambda f: CityShrink(base(f), symmetric=True, region_k=6), geo=True)
R["geo_sym_lane"] = run("P4X_geo_sym_lane", "geometry + symmetric shrunk city + lane", lambda f: CityShrink(base(f), symmetric=True, use_lane=True, region_k=6), geo=True)
save(score_table(R), "p4x_scores")
out = []
for a, b in (("sym_lane", "x_symmetric"), ("sym_lane", "e_od_lane"), ("geo_sym", "x_symmetric"), ("geo_sym_lane", "sym_lane"), ("geo_sym_lane", "a_none"), ("sym_lane", "a_none")):
    for sc in ("pooled", "common", "mix", "new"):
        out.append(compare(R[a], R[b], sc, metrics=("MAE", "MedAPE", "RMSE")).assign(model=a, ref=b, scope=sc))
save(pd.concat(out).query("subset=='all'").round(3), "p4x_paired")
