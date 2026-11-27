"""C4: do the downstream decisions that rested on T0 flip under T1 / T2? Same adoption rule (MAE and MedAPE improve, RMSE not significantly worse), mix + common."""
from _p3bcommon import *
from _p1common import rule_ok
pairs = [("E4b distance terms (with vs without)", "T0", "P2C_BASE", "P2C_INC"), ("E4b distance terms (with vs without)", "T1", "P3B_B4a", "P3B_C4_T1_nodist"), ("E4b distance terms (with vs without)", "T2", "P3B_B4b", "P3B_C4_T2_nodist"),
         ("E6 bagged partition vs legacy single partition", "T0", "P2C_BASE", "P2A_E4b_disterms"), ("E6 bagged partition vs legacy single partition", "T1", "P3B_B4a", "P3B_C4_T1_legacy"), ("E6 bagged partition vs legacy single partition", "T2", "P3B_B4b", "P3B_C4_T2_legacy")]
rows = []
for dec, t, a, b in pairs:
    ra, rb = load_result(a), load_result(b); row = dict(decision=dec, treatment=t, challenger=a, reference=b)
    for sc in ("mix", "common"):
        d = compare(ra, rb, sc, metrics=("MAE", "MedAPE", "RMSE")); g = d[d.subset == "all"].set_index("metric")
        row.update({f"{sc}_MAE_diff": g.loc["MAE", "diff"], f"{sc}_MAE_lo": g.loc["MAE", "lo"], f"{sc}_MAE_hi": g.loc["MAE", "hi"], f"{sc}_rule_ok": rule_ok(d)})
    rows.append(row)
T = pd.DataFrame(rows); save(T.round(3), "p3b_c4_downstream"); q = pd.read_csv(TAB / "p3b_c4_qe_loo_by_treatment.csv")
save(q[(q.held_out.str.startswith("pooled")) & (q.lam == 0.5)].round(3), "p3b_c4_qe_lambda05_by_treatment")
