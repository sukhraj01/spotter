"""E1: outlier treatment x level adaptation. E1a: T0..T4 under S0. E1b: C0..C3 (+ h grid). E1c: level uncertainty."""
from _p2common import *
from src.level import level_error_stats, level_band
M = master()
# ---------------------------------------------------------------- reproduce the incumbent through the new code path
C0 = run_p2("P2A_C0", inc_factory(), keep_all, desc="C0 = incumbent: dow + shared shrunk city + lane, S0, T0")
ref = load_result("P4X_sym_lane")
assert np.allclose(np.sort(C0.rolling.pred.values), np.sort(ref.rolling.pred.values)), "incumbent not reproduced"
assert np.allclose(C0.hold.pred.values, ref.hold.pred.values), "incumbent holdout not reproduced"
print("incumbent reproduces P4X_sym_lane exactly (rolling + holdout predictions)")

# ---------------------------------------------------------------- E1a  T0..T4 under S0 with the incumbent's other components
E1a = {}
for t, (filt, loss) in TREATMENTS.items():
    E1a[t] = C0 if t == "T0" else run_p2(f"P2A_E1a_{t}", inc_factory(loss=loss), filt, desc=f"E1a incumbent components, treatment {t}, S0")
st = score_table(E1a); save(st.round(3), "p2a_e1a_scores")
fc = flat_compare(E1a, "T0", scopes=("pooled", "common", "mix", "new"), metrics=("MAE", "MedAPE", "RMSE"))
save(fc[fc.subset == "all"].round(3), "p2a_e1a_paired_vs_T0")
rows = []
for t in E1a:
    if t == "T0": continue
    for sc in ("pooled", "common", "mix"):
        d = compare(E1a[t], E1a["T0"], sc, metrics=("MAE", "MedAPE", "RMSE"))
        g = d[d.subset == "all"].set_index("metric")
        rows.append(dict(treatment=t, scope=sc, MAE_diff=g.loc["MAE", "diff"], MAE_lo=g.loc["MAE", "lo"], MAE_hi=g.loc["MAE", "hi"],
                         MedAPE_diff=g.loc["MedAPE", "diff"], RMSE_diff=g.loc["RMSE", "diff"], RMSE_lo=g.loc["RMSE", "lo"], RMSE_hi=g.loc["RMSE", "hi"], A22_rule_met=rule_ok(d)))
save(pd.DataFrame(rows).round(3), "p2a_e1a_rule_check")
bt = bias_table(E1a); save(bt.pivot(index="model", columns="origin", values="bias_pct").round(2).reset_index(), "p2a_e1a_level_bias_pct")
# cross-check with the Phase-1 dow-only (no city features) S0 runs
x = pd.DataFrame([{"model": f"dow-only {t}", **{k: summarize(load_result(f"P3rob_P2_S0_{t}"))[k] for k in ("common_MAE", "pooled_MAE", "common_MedAPE", "common_RMSE")}} for t in TREATMENTS])
save(x.round(3), "p2a_e1a_dowonly_crosscheck")

# ---------------------------------------------------------------- E1b candidates
H_GRID = (4, 8, 12, 16)
E1b = {"C0": C0, "C1": run_p2("P2A_C1", inc_factory(), ratio_rule, desc="C1 = T3 (ratio-rule drop), expanding")}
for h in H_GRID:
    E1b[f"C2_h{h}"] = run_p2(f"P2A_C2_h{h}", inc_factory(level_hl=h), ratio_rule, desc=f"C2 = T3 + level adaptation h={h}w")
    E1b[f"C3_h{h}"] = run_p2(f"P2A_C3_h{h}", inc_factory(level_hl=h), keep_all, desc=f"C3 = T0 + level adaptation h={h}w")
E1b["C2"] = E1b["C2_h8"]; E1b["C3"] = E1b["C3_h8"]
names = ["C0", "C1", "C2", "C3"] + [f"C{i}_h{h}" for h in H_GRID for i in (2, 3)]
st = score_table({n: E1b[n] for n in dict.fromkeys(names)}); save(st.round(3), "p2a_e1b_scores")
fc = flat_compare({n: E1b[n] for n in dict.fromkeys(names)}, "C0", scopes=("pooled", "common", "mix", "new"), metrics=("MAE", "MedAPE", "RMSE"))
save(fc.round(3), "p2a_e1b_paired_vs_C0")
bt = bias_table({n: E1b[n] for n in dict.fromkeys(names)}); save(bt.round(3), "p2a_e1b_per_origin_long")
save(bt.pivot(index="model", columns="origin", values="bias_pct").round(2).reset_index(), "p2a_e1b_level_bias_pct")
for m in ("MAE", "RMSE", "MAE_excl"): save(bt.pivot(index="model", columns="origin", values=m).round(2).reset_index(), f"p2a_e1b_per_origin_{m}")
pod = per_origin_mae_diff({n: E1b[n] for n in dict.fromkeys(names)}, "C0"); save(pod.round(3), "p2a_e1b_per_origin_mae_diff")

# ---------------------------------------------------------------- decision rule (h = 8 pre-specified)
chk = []
b0 = bt[bt.model == "C0"].set_index("origin").bias_pct
for c in ("C1", "C2", "C3"):
    g = {sc: compare(E1b[c], C0, sc, subsets=("all",), metrics=("MAE",)).iloc[0] for sc in ("pooled", "common")}
    po = pod[pod.model == c].set_index("origin").diff_MAE
    bc = bt[bt.model == c].set_index("origin").bias_pct
    row = dict(candidate=c,
               pooled_diff=g["pooled"]["diff"], pooled_hi=g["pooled"].hi, common_diff=g["common"]["diff"], common_hi=g["common"].hi,
               worst_origin=po.idxmax(), worst_origin_diff=po.max(),
               R4_absbias_excess_pp=abs(bc["R4"]) - abs(b0["R4"]), R5_absbias_excess_pp=abs(bc["R5"]) - abs(b0["R5"]),
               pooled_MAE=summarize(E1b[c])["pooled_MAE"])
    row["cond1_point_better_pooled_and_common"] = bool(row["pooled_diff"] < 0 and row["common_diff"] < 0)
    row["cond2_CI_hi_le_1"] = bool(row["pooled_hi"] <= 1.0 and row["common_hi"] <= 1.0)
    row["cond3_no_origin_worse_than_3"] = bool(row["worst_origin_diff"] <= 3.0)
    row["cond4_R4R5_bias_excess_le_0.3pp"] = bool(row["R4_absbias_excess_pp"] <= 0.3 and row["R5_absbias_excess_pp"] <= 0.3)
    row["ADOPT"] = bool(all(row[k] for k in row if k.startswith("cond")))
    chk.append(row)
CK = pd.DataFrame(chk); save(CK.round(3), "p2a_e1b_decision_rule")
q = CK[CK.ADOPT]
if len(q):
    best = q.sort_values("pooled_MAE").iloc[0].candidate
else:
    best = "C0"
cfg = {"C0": dict(treatment="T0", level_adaptation=None), "C1": dict(treatment="T3", level_adaptation=None),
       "C2": dict(treatment="T3", level_adaptation=dict(half_life_weeks=8)), "C3": dict(treatment="T0", level_adaptation=dict(half_life_weeks=8))}[best]
adopted = dict(chosen=best, **cfg, qualifiers=list(q.candidate), rule="E1b non-inferiority rule, prespecified h=8", evidence="reports/tables/p2a_e1b_decision_rule.csv")
json.dump(adopted, open(TAB / "p2a_adopted.json", "w"), indent=1); print("E1b verdict:", adopted)

# ---------------------------------------------------------------- E1c level uncertainty of the adopted method
bb = bt[bt.model == best].set_index("origin").bias_pct
stt = level_error_stats(bb.values)
save(pd.DataFrame([dict(method=best, **stt)]).round(3), "p2a_e1c_level_error_stats")
save(bb.round(3).reset_index(), "p2a_e1c_level_error_by_origin")
json.dump(stt, open(TAB / "p2a_level_uncertainty.json", "w"), indent=1)
print("E1c", stt)
