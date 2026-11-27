"""A4: leave-one-origin-out ablation of every adopted component of FINAL. Each component is removed from FINAL (one at a time); the table gives the MAE
contribution (ablated - FINAL; positive = the component helps) per origin R1-R6 with paired 95% CIs, and the 'drop one of R4/R5/R6 in turn' views."""
from _p3bcommon import *
from src.stats import Group, paired_diff
F = final()
ABL = {"city+lane effects": "P3B_A4_nocity", "lane effect": "P3B_A4_nolane", "F2a bag (vs legacy single partition)": "P2A_E4b_disterms",
       "E4b distance terms": "P2C_INC", "day-of-week": "P3B_A4_nodow"}
R = {k: load_result(v) for k, v in ABL.items()}
def merge(gs):
    return Group(np.concatenate([g.y for g in gs]), np.concatenate([g.week for g in gs]), np.concatenate([g.out for g in gs]),
                 {m: np.concatenate([g.preds[m] for g in gs]) for m in gs[0].preds})
rows = []
for comp, r in R.items():
    for view in list(ORIGINS) + ["pooled", "common", "R5+R6 (drop R4)", "R4+R6 (drop R5)", "R4+R5 (drop R6)"]:
        if view in ORIGINS or view in ("pooled", "common"): gs = scope_groups(view, {"A": r, "B": F})
        else: gs = [merge([scope_groups(o, {"A": r, "B": F})[0] for o in view.split(" ")[0].split("+")])]
        d = paired_diff(gs, "A", "B", subsets=("all",), metrics=("MAE",)).iloc[0]
        rows.append(dict(component_removed=comp, view=view, MAE_FINAL=d.B, MAE_without=d.A, contribution=d["diff"], lo=d.lo, hi=d.hi, ci_excludes_zero=bool(d.excludes_zero)))
T = pd.DataFrame(rows); save(T.round(3), "p3b_a4_ablation_long")
P = T[T.view.isin(list(ORIGINS) + ["common", "pooled"])].pivot(index="component_removed", columns="view", values="contribution")[list(ORIGINS) + ["common", "pooled"]].reset_index(); save(P.round(2), "p3b_a4_ablation_contribution_by_origin")
