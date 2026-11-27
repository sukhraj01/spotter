"""Part D1: the four corrections, as tables generated from existing tables (docs/p3c_preregistration.md section 6). Nothing is estimated here."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *
t = lambda n: pd.read_csv(TAB / n)
# (i) day-of-week per rolling origin (Phase 3B leave-one-origin-out ablation of candidate-final)
ab = t("p3b_a4_ablation_long.csv"); dw = ab[(ab.component_removed == "day-of-week") & ab.view.isin(["R1", "R2", "R3", "R4", "R5", "R6", "common", "pooled"])].copy()
dw["verdict"] = np.where(dw.ci_excludes_zero & (dw.contribution > 0), "helps (CI excludes zero)", np.where(dw.contribution > 0, "helps (CI includes zero)", np.where(dw.ci_excludes_zero, "hurts (CI excludes zero)", "hurts slightly (CI includes zero)")))
save(dw[["view", "MAE_FINAL", "MAE_without", "contribution", "lo", "hi", "verdict"]].round(3), "p3c_d1_dow_by_origin")
# (ii) residual GBM: in-sample residuals (Phase 2A E4a) vs out-of-fold effects (Phase 3B B2, Phase 3C K1/K5)
e4 = t("p2a_e4ab_decision.csv").query("label=='E4a residual GBM'").iloc[0]; fam = t("p3b_family_results.csv").set_index("id"); k = t("p3c_family_vs_final.csv").set_index("id")
rows = [dict(model="E4a residual GBM, IN-SAMPLE residuals (Phase 2A, on the Phase 2A incumbent)", reference="Phase 2A incumbent", mix_MAE_diff=e4.mix_diff, common_MAE_diff=e4.common_diff, verdict="worse")]
for i, nm in (("B2", "B2 residual GBM, out-of-fold effects (Phase 3B)"), ("B4d", "B4d Huber-objective GBM (Phase 3B)")): rows.append(dict(model=nm, reference="candidate-final", mix_MAE_diff=fam.loc[i, "mix_MAE_diff"], common_MAE_diff=fam.loc[i, "common_MAE_diff"], verdict=fam.loc[i, "verdict"]))
for i, nm in (("K1", "K1 C3b + L2 residual GBM (Phase 3C)"), ("K5", "K5 C3b + Huber residual GBM (Phase 3C)")): rows.append(dict(model=nm, reference="candidate-final", mix_MAE_diff=k.loc[i, "mix_MAE_diff"], common_MAE_diff=k.loc[i, "common_MAE_diff"], verdict="see p3c_family_vs_final"))
save(pd.DataFrame(rows).round(3), "p3c_d1_gbm_in_sample_vs_oof")
# (iii) scale-sweep asymmetry reading
om = t("p3c_c4_optimal_multiplier.csv").query("labels=='all rows'"); ed = t("p3c_c4_edge_over_b3.csv").query("scope=='common' and labels=='all rows'").set_index("level_error_pct")
sw = t("p3c_c4_scale_sweep.csv").query("scope=='common' and labels=='all rows'")
rows = []
for m in ("FINAL", "V2", "V3", "B3"):
    s = sw[sw.model == m].set_index("s").MAE; o = om[(om.model == m) & (om.scope == "common")].iloc[0]
    rows.append(dict(model=m, MAE_at_0_990=s.loc[0.99], MAE_at_1_000=s.loc[1.0], MAE_at_1_010=s.loc[1.01], steeper_side="downward (s < 1)" if s.loc[0.99] > s.loc[1.01] else "upward (s > 1)", MAE_optimal_multiplier=o.s_opt, gain_at_optimum=o.gain_vs_1, optimum_is_above_one=bool(o.s_opt > 1)))
save(pd.DataFrame(rows).round(4), "p3c_d1_scale_asymmetry")
# (iv) T0 vs weighting: per-origin level error (signed, percent) of the unweighted stack, the dropped-rows treatment (T3) and the weighted stacks
lb = t("p2a_e1a_level_bias_pct.csv").set_index("model"); po = t("p3c_c4_past_origin_level_errors.csv").pivot(index="origin", columns="model", values="level_error_pct")
rows = []
for o in ("R1", "R2", "R3", "R4", "R5", "R6"):
    rows.append(dict(origin=o, T0_phase2A_incumbent=lb.loc["T0", o], T3_drop_outlier_rows=lb.loc["T3", o], T3_minus_T0=lb.loc["T3", o] - lb.loc["T0", o], candidate_final=po.loc[o, "FINAL"], C3b_weights_v2=po.loc[o, "V2"], K5_v3=po.loc[o, "V3"],
                     v2_minus_final=po.loc[o, "V2"] - po.loc[o, "FINAL"], v3_minus_final=po.loc[o, "V3"] - po.loc[o, "FINAL"]))
T4 = pd.DataFrame(rows); T4.loc[len(T4)] = dict(origin="max |shift|", T3_minus_T0=T4.T3_minus_T0.abs().max(), v2_minus_final=T4.v2_minus_final.abs().max(), v3_minus_final=T4.v3_minus_final.abs().max())
save(T4.round(3), "p3c_d1_t0_vs_weighting")
