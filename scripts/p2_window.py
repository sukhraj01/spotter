"""P2: window / recency strategies on the P1-adopted feature set (M4 = day-of-week) and on plain M0."""
from _p1common import *
FEATS = {"M4": dict(dow=True), "M0": dict()}
def strategies():
    yield "S0", Expanding(), lambda inner: inner
    for k in (1, 2, 3, 4, 6): yield f"S1_k{k}m", Sliding(k), lambda inner: inner
    for h in (1, 2, 3, 4, 6): yield f"S2_hl{h}m", ExpWeighted(h), lambda inner: inner
    for w in (2, 4, 8, 12): yield f"S3_last{w}w", Expanding(), (lambda inner, w=w: TwoStageLevel(inner, weeks=w))
    for h in (2, 4, 8): yield f"S3_ewhl{h}w", Expanding(), (lambda inner, h=h: TwoStageLevel(inner, half_life_weeks=h))
R = {}
for fname, fk in FEATS.items():
    for sname, win, wrap in strategies():
        name = f"P2_{fname}_{sname}"
        r = run_experiment(lambda f, wrap=wrap: wrap(LogLinear(f)), lambda c, fk=fk: Featurizer(ctx=c, **fk), win, ratio_rule, name, desc=f"{fname} + {sname}")
        record(r); R[(fname, sname)] = r
for fname in FEATS:
    res = {s: R[(fname, s)] for (f, s) in R if f == fname}
    st = score_table(res); save(st, f"p2_scores_{fname}")
    fc = flat_compare(res, "S0", scopes=("pooled", "common", "mix", "new", "seen"))
    save(fc[fc.metric.isin(["MAE", "MedAPE", "RMSE"]) & (fc.subset == "all")].round(3), f"p2_vs_S0_{fname}")
    save(per_origin_mae_diff(res, "S0").round(3), f"p2_per_origin_mae_diff_{fname}")
