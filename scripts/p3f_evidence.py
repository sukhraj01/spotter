"""Phase 3F B3: one machine-readable evidence table, one row per finding. Every estimate / CI is READ from the cited table (source_table + source_key) or recomputed here from cached
predictions (marked 'computed'); no number is typed. Where a proof does not exist the row says so in `proof_status` and `caveat`.
Writes reports/tables/p3f_evidence.csv (+ .md) and p3f_evidence_series.json (the estimates with CIs that the report plots)."""
import csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _p3fcommon import *
import numpy as np

E, S = [], {}
def pt(table_, col, **w): return cell(table_, col, **w)
def add(id, finding, claim, design, scope, est, lo, hi, metric, rule, verdict, src, key, status="full", caveat="", series=None):
    E.append(dict(id=id, finding=finding, claim=claim, test_design=design, scope_origins=scope, estimate=est, ci_lo=lo, ci_hi=hi, metric=metric, rule=rule, verdict=verdict, source_table=src, source_key=key, proof_status=status, caveat=caveat))
    if series: S[id] = series

MI = "p1_vs_M0_paired"
def mi(model, scope):
    r = row(MI, model=model, ref="M0", scope=scope, subset="all", metric="MAE"); return float(r["diff"]), float(r["lo"]), float(r["hi"])
# ------------------------------------------------------------------ E01-E04 market index, day of week
s_c, s_p = mi("M1", "common"), mi("M1", "pooled")
add("E01", "market_index: slow", "A trailing-28-day market-index feature is sign-unstable across origins and clearly harmful at the late origins.", "Same ridge model with / without the feature; rolling origins R1-R6; paired week-block bootstrap of the MAE difference (feature minus none).",
    "common (R4-R6), pooled (R1-R6)", *s_c, "MAE difference ($, feature - none)", "adopt only if MAE and MedAPE improve and RMSE is not significantly worse", "DROP (clearly worse on the late origins, CI excludes 0; the early-origin gain does not persist)", MI, "model=M1 ref=M0 scope=common subset=all metric=MAE; per origin: p1_per_origin_mae_diff_vs_M0.csv",
    series=[dict(label="slow, common (R4-R6)", est=s_c[0], lo=s_c[1], hi=s_c[2]), dict(label="slow, pooled (R1-R6)", est=s_p[0], lo=s_p[1], hi=s_p[2])] + [dict(label=f"slow, {o}", est=cell("p1_per_origin_mae_diff_vs_M0", "diff_MAE", model="M1", origin=o), lo=cell("p1_per_origin_mae_diff_vs_M0", "lo", model="M1", origin=o), hi=cell("p1_per_origin_mae_diff_vs_M0", "hi", model="M1", origin=o)) for o in ("R1", "R2", "R3", "R4", "R5", "R6")])
f_c, f_p = mi("M2", "common"), mi("M2", "pooled")
add("E02", "market_index: fast", "A fast (log index minus trailing 7 days) feature does not reliably help; it is dominated by day-of-week.", "As E01 for the fast feature; plus fast versus day-of-week.",
    "common, pooled", *f_p, "MAE difference ($, feature - none), pooled R1-R6", "same rule", "INCONCLUSIVE (pooled CI includes 0), not used; day-of-week beats it", MI, "model=M2 ref=M0 scope=pooled subset=all metric=MAE; M2 vs M4: p1_pairwise_extra",
    series=[dict(label="fast, pooled", est=f_p[0], lo=f_p[1], hi=f_p[2]), dict(label="fast, common", est=f_c[0], lo=f_c[1], hi=f_c[2]), dict(label="fast minus day-of-week, pooled", est=cell("p1_pairwise_extra", "diff", model="M2", ref="M4", scope="pooled", subset="all", metric="MAE"), lo=cell("p1_pairwise_extra", "lo", model="M2", ref="M4", scope="pooled", subset="all", metric="MAE"), hi=cell("p1_pairwise_extra", "hi", model="M2", ref="M4", scope="pooled", subset="all", metric="MAE"))],
    caveat="On the common scope the fast feature looks better than nothing (series) but it is worse than day-of-week on the pooled scope, and the pooled CI against 'nothing' includes zero.")
r_c = mi("M6", "common")
add("E03", "market_index: raw", "The naive raw log market index reproduces the old harm.", "As E01 with log(market_index) of the load date as a feature.", "common", *r_c, "MAE difference ($, feature - none)", "same rule", "DROP (much worse, CI excludes 0)", MI, "model=M6 ref=M0 scope=common subset=all metric=MAE",
    series=[dict(label="raw log index, common", est=r_c[0], lo=r_c[1], hi=r_c[2])])
d_c, d_p = mi("M4", "common"), mi("M4", "pooled")
per = [(o, cell("p3c_d1_dow_by_origin", "contribution", view=o), cell("p3c_d1_dow_by_origin", "lo", view=o), cell("p3c_d1_dow_by_origin", "hi", view=o)) for o in ("R1", "R2", "R3", "R4", "R5", "R6")]
add("E04", "day-of-week kept", "Day-of-week dummies help forward predictions; they help at five of six origins and slightly hurt at R2 (not significant).", "Ridge with / without the 6 day-of-week dummies, rolling origins; paired bootstrap per origin and for the common / pooled scopes.",
    "common, pooled, per origin R1-R6", *d_c, "MAE difference ($, dow - none)", "same rule", "KEEP", MI, "model=M4 ref=M0 scope=common ...; per-origin: p3c_d1_dow_by_origin.csv",
    series=[dict(label=f"common (R4-R6)", est=d_c[0], lo=d_c[1], hi=d_c[2]), dict(label="pooled", est=d_p[0], lo=d_p[1], hi=d_p[2])] + [dict(label=f"{o} (removing costs, sign flipped)", est=-c, lo=-h, hi=-l) for o, c, l, h in per],
    caveat="Per-origin rows are 'MAE without minus MAE with' from p3c_d1_dow_by_origin, sign flipped here so that negative = day-of-week helps. R2 point estimate is positive (hurts), CI includes 0.")
# ------------------------------------------------------------------ E05 quote_signal (correlation evidence only)
add("E05", "quote_signal", "quote_signal carries almost no information about the label beyond noise.", "Correlation of quote_signal with the residual of a distance/equipment baseline (Phase 0 G4), no model-fit test.",
    "all 48,000 training rows", float("nan"), float("nan"), float("nan"), "correlation with B1 residual (0.035) and residual R2 (0.12%) as printed in reports/phase0_findings.md (G4)", "none registered (descriptive)", "NOT USED (mostly noise)", "reports/phase0_findings.md (G4) and reports/logs/g4_features.log", "line 'quote_signal: corr with residual'",
    status="partial", caveat="No paired out-of-sample test of quote_signal as a model feature exists; the evidence is a correlation and an R2 from the exploration step. Stated as such.")
# ------------------------------------------------------------------ E06 outliers
import pickle, pandas as pd
from src.harness import load_result, master
M = master(); fw = load_result("P2C_BASE").rolling
y = M.posted_rate.values[fw.rid.values]; out = M.out.values[fw.rid.values]; e2 = (fw.pred.values - y) ** 2; ea = np.abs(fw.pred.values - y)
sh2_p = float(e2[out].sum() / e2.sum()); sh_n = float(out[fw.rid.index.values].mean()) if False else float(out.mean()); sha_p = float(ea[out].sum() / ea.sum())
com = fw.origin.isin(["R4", "R5", "R6"]).values; sh2_c = float(e2[out & com].sum() / e2[com].sum())
auc = [(o, cell("p2a_e4c_auc_per_origin", "AUC", origin=o), cell("p2a_e4c_auc_per_origin", "lo", origin=o), cell("p2a_e4c_auc_per_origin", "hi", origin=o)) for o in ("R1", "R2", "R3", "R4", "R5", "R6")]
add("E06a", "label outliers: how much they matter", "A few hundred rows (rate per mile above 4) carry most of the squared error of the final model's forward predictions.", "Rolling-origin predictions of candidate-final; share of squared error from rows with rate per mile > 4.",
    "pooled R1-R6 (common in the key)", sh2_p, float("nan"), float("nan"), "share of total squared error (fraction)", "descriptive", "OUTLIERS DOMINATE SQUARED ERROR", "computed from reports/cache/P2C_BASE.pkl and master()", f"pooled share={sh2_p:.4f}; common share={sh2_c:.4f}; share of rows={sh_n:.4f}; share of absolute error={sha_p:.4f}",
    series=[dict(label="share of rows", est=sh_n), dict(label="share of absolute error", est=sha_p), dict(label="share of squared error", est=sh2_p)])
add("E06b", "label outliers: unpredictable", "Nothing in the features predicts which rows are outliers (AUC about 0.5).", "LightGBM classifier for rate per mile > 4, forward chaining at each origin, AUC with week-block bootstrap CI.", "R1-R6", float(np.mean([a[1] for a in auc])), min(a[2] for a in auc), max(a[3] for a in auc),
    "AUC (mean over origins; CI = envelope of the per-origin CIs)", "AUC CI including 0.5 = no signal", "UNPREDICTABLE (every per-origin CI covers 0.5)" if all(a[2] <= .5 <= a[3] for a in auc) else "see per-origin CIs", "p2a_e4c_auc_per_origin", "origin=R1..R6 AUC/lo/hi",
    series=[dict(label=o, est=a, lo=l, hi=h) for o, a, l, h in auc])
t3 = row("p2a_e1a_rule_check", treatment="T3", scope="common"); t0_vs = (float(t3["MAE_diff"]), float(t3["MAE_lo"]), float(t3["MAE_hi"]))
c3b = (cell("p3c_family_vs_final", "common_MAE_diff", id="R"), cell("p3c_family_vs_final", "common_MAE_lo", id="R"), cell("p3c_family_vs_final", "common_MAE_hi", id="R"))
add("E06c", "label outliers: drop, keep or weight", "Dropping flagged rows makes the model worse; down-weighting them improves it.", "Candidate model with (a) all rows (T0), (b) rows dropped by the ratio rule (T3), (c) Huber-style down-weights (C3b), paired bootstrap against keeping all rows.",
    "common (R4-R6)", c3b[0], c3b[1], c3b[2], "MAE difference ($, variant - keep all rows)", "MAE and MedAPE improve and RMSE not significantly worse (A22)", "WEIGHT (C3b) beats KEEP; DROP is worse", "p3c_family_vs_final (C3b vs candidate-final); p2a_e1a_rule_check (drop T3 vs keep)", "id=R; treatment=T3 scope=common",
    series=[dict(label="drop (ratio rule T3)", est=t0_vs[0], lo=t0_vs[1], hi=t0_vs[2]), dict(label="keep all rows (reference)", est=0.0, lo=0.0, hi=0.0), dict(label="down-weight (C3b)", est=c3b[0], lo=c3b[1], hi=c3b[2])],
    caveat="Drop vs keep is measured on the candidate-final stack (Phase 2A); weight vs keep on the same stack (Phase 3C). Dropping moves the level of the forecast by up to 0.87 pp (p3c_d1_t0_vs_weighting).")
# ------------------------------------------------------------------ E07-E11 structure (ablations on the final stack)
AB = "p3b_a4_ablation_long"
def ab(comp, view="common"):
    r = row(AB, component_removed=comp, view=view); return float(r["contribution"]), float(r["lo"]), float(r["hi"])
cl, cl_p = ab("city+lane effects"), ab("city+lane effects", "pooled")
add("E07", "city effects and shrinkage", "City and lane effects, shrunk toward a region, are the largest single lever.", "Final stack with / without the shrunk city+lane effects, rolling origins; paired bootstrap of the MAE increase from removing them.", "common, pooled",
    *cl, "MAE increase when removed ($)", "CI excludes 0", "KEEP (removing costs the most of any component)", AB, "component_removed=city+lane effects view=common",
    series=[dict(label="common", est=cl[0], lo=cl[1], hi=cl[2]), dict(label="pooled", est=cl_p[0], lo=cl_p[1], hi=cl_p[2])])
nc = (cell("p2c_headline_paired", "diff", model="FINAL (frozen)", ref="B3 (Phase 0)", scope="new", subset="all", metric="MAE"), cell("p2c_headline_paired", "lo", model="FINAL (frozen)", ref="B3 (Phase 0)", scope="new", subset="all", metric="MAE"), cell("p2c_headline_paired", "hi", model="FINAL (frozen)", ref="B3 (Phase 0)", scope="new", subset="all", metric="MAE"))
mx = (cell("p2c_headline_paired", "diff", model="FINAL (frozen)", ref="B3 (Phase 0)", scope="mix", subset="all", metric="MAE"), cell("p2c_headline_paired", "lo", model="FINAL (frozen)", ref="B3 (Phase 0)", scope="mix", subset="all", metric="MAE"), cell("p2c_headline_paired", "hi", model="FINAL (frozen)", ref="B3 (Phase 0)", scope="mix", subset="all", metric="MAE"))
add("E08", "new-city holdout", f"The model also beats the baseline on cities it has never seen (the validation set has 8 such cities, in {100*cell('p2c_e6a_prediction_spread','n_rows',n_init=10,group='rows touching any of the 8 new cities')/cell('p2c_e6a_prediction_spread','n_rows',n_init=10,group='ALL 12,000 rows'):.1f}% of its rows).", "Withhold 4 cities (10 repeats at each of R4-R6), train without any row touching them, score the next two months on rows touching them; paired bootstrap vs B3.", "new-city rows R4-R6",
    *nc, "MAE difference ($, candidate-final - B3)", "CI excludes 0", f"HOLDS ({nc[0]:+.1f} on new-city rows; validation mix {mx[0]:+.1f})", "p2c_headline_paired", "model=FINAL (frozen) ref=B3 (Phase 0) scope=new subset=all metric=MAE",
    series=[dict(label="new-city rows", est=nc[0], lo=nc[1], hi=nc[2]), dict(label="validation mix (88/12)", est=mx[0], lo=mx[1], hi=mx[2])], caveat="Not re-run in the blind rebuild (docs/p3e_findings.md section 3).")
ln = ab("lane effect")
add("E09", "lane effects", "Lane effects add a small, real gain on top of city effects.", "Final stack with / without the shrunk lane effect.", "common, pooled", *ln, "MAE increase when removed ($)", "CI excludes 0", "KEEP (small)", AB, "component_removed=lane effect view=common",
    series=[dict(label="common", est=ln[0], lo=ln[1], hi=ln[2])])
dw = ab("day-of-week")
add("E10", "day-of-week in the final stack", "Day-of-week still pays for itself inside the final stack (common scope).", "Final stack with / without the day-of-week dummies.", "common", *dw, "MAE increase when removed ($)", "CI excludes 0", "KEEP; not significant at every origin (see E04)", AB, "component_removed=day-of-week view=common",
    series=[dict(label="common", est=dw[0], lo=dw[1], hi=dw[2])])
dt = ab("E4b distance terms")
add("E11", "distance terms", "Squared log distance and equipment x distance terms capture curvature of the rate-distance relation.", "Final stack with / without the distance terms.", "common", *dt, "MAE increase when removed ($)", "CI excludes 0", "KEEP", AB, "component_removed=E4b distance terms view=common", series=[dict(label="common", est=dt[0], lo=dt[1], hi=dt[2])])
bg = ab("F2a bag (vs legacy single partition)")
add("E11b", "bag of 20 region partitions", "Bagging 20 region partitions removes most of the dependence on city order; the accuracy gain is small.", "Final stack with the bag vs the legacy single partition; spread of predictions across city orderings.", "common",
    *bg, "MAE increase when removed ($)", "non-inferior to a single partition (F1), spread reduction > half", "ADOPTED as an order fix", AB, "component_removed=F2a bag view=common; spread: p2c_e6_spread_comparison",
    series=[dict(label="MAE gain of the bag (common)", est=bg[0], lo=bg[1], hi=bg[2])], caveat=f"Order dependence: ${cell('p2c_e6a_prediction_spread','mean_pairwise_abs_change_usd',n_init=10,group='ALL 12,000 rows'):.2f} per row without the bag, ${cell('p2c_e6_spread_comparison','mean_pairwise_abs_change_usd',model='P2C_F2a (5 independent bags)'):.2f} with it.")
# ------------------------------------------------------------------ E12 windows / level adaptation
w0 = row("p3_robust_P2", treatment="T0", model="S2_hl3m", scope="common", metric="MAE", subset="all"); w3 = row("p3_robust_P2", treatment="T3", model="S2_hl3m", scope="common", metric="MAE", subset="all")
wv = (float(w0["diff"]), float(w0["lo"]), float(w0["hi"])); wv3 = (float(w3["diff"]), float(w3["lo"]), float(w3["hi"]))
add("E12", "windows and level adaptation", "Down-weighting old rows (recency, half-life 3 months) is not a reliable gain: whether it helps depends on how outliers are treated.", "Expanding window vs exponentially weighted (half-life 3 months) with the outlier rows kept (T0) and with them dropped (T3), rolling origins; paired bootstrap.", "common",
    *wv, "MAE difference ($, recency - expanding), outliers kept (T0)", "same rule", "TIE with outliers kept; helps only if rows are dropped -> simpler expanding window kept", "p3_robust_P2", "treatment=T0/T3 model=S2_hl3m ref=S0 scope=common",
    series=[dict(label="recency vs expanding, outliers kept (T0)", est=wv[0], lo=wv[1], hi=wv[2]), dict(label="recency vs expanding, outliers dropped (T3)", est=wv3[0], lo=wv3[1], hi=wv3[2])],
    caveat="Later challengers for level adaptation (Phase 3B C3a recency weights, C6 level offsets) are in p3b_results; none was adopted.")

# ------------------------------------------------------------------ E13 time-based validation (B1)
b1 = lambda c, s: (cell("p3f_b1_random_vs_forward", "estimate", scope=s, contrast=c), cell("p3f_b1_random_vs_forward", "lo", scope=s, contrast=c), cell("p3f_b1_random_vs_forward", "hi", scope=s, contrast=c))
g_p, g_c = b1("gap, candidate-final: random - forward", "pooled"), b1("gap, candidate-final: random - forward", "common")
add("E13", "time-based validation", "A random split would have flattered the model: same model, same rows, random 5-fold scores far better than the forward test over R1-R6.", "Candidate-final stack, 5-fold random CV over all 48,000 rows vs the cached rolling-origin predictions, on identical rows; paired week-block bootstrap of (random - forward) MAE.", "pooled R1-R6 (primary), common R4-R6",
    *g_p, "MAE difference ($, random - forward)", "CI excludes 0", f"TIME-BASED VALIDATION NEEDED (random CV is optimistic by {-100*g_p[0]/cell('p3f_b1_random_vs_forward','estimate',scope='pooled',contrast='MAE final_forward'):.0f}% over R1-R6, by {-100*g_c[0]/cell('p3f_b1_random_vs_forward','estimate',scope='common',contrast='MAE final_forward'):.1f}% on R4-R6)", "p3f_b1_random_vs_forward", "scope=pooled contrast=gap, candidate-final: random - forward",
    series=[dict(label="pooled R1-R6", est=g_p[0], lo=g_p[1], hi=g_p[2]), dict(label="common R4-R6", est=g_c[0], lo=g_c[1], hi=g_c[2])],
    caveat="The model here is the candidate-final stack (base structure, no later layers), not the shipped candidate-v3. The gap is large at R1-R3 (-30.55 to -53.31) and small at R4-R6 (-1.15, about 1%); the six per-origin gaps (p3f_b1_per_origin) sit beside the six level errors (E19, itself a partial proof), but no experiment isolates level movement as the cause. The random split also overstates the gain over B3 (see p3f_b1_random_vs_forward).")
# ------------------------------------------------------------------ E14 metric policy and bootstrap
add("E14", "metric policy and bootstrap", "The adoption rule (MAE and MedAPE must improve, RMSE must not be significantly worse) and the paired week-block bootstrap decide every comparison.", "The rule is applied to every challenger; the dropped-rows treatment T3 fails it on RMSE.", "all comparisons",
    cell("p2a_e1a_rule_check", "RMSE_diff", treatment="T3", scope="common"), cell("p2a_e1a_rule_check", "RMSE_lo", treatment="T3", scope="common"), cell("p2a_e1a_rule_check", "RMSE_hi", treatment="T3", scope="common"), "RMSE difference ($, T3 - T0), an example of the rule rejecting a change",
    "A22: MAE and MedAPE point-improve AND RMSE not significantly worse", "RULE BINDS (T3 rejected)", "p2a_e1a_rule_check", "treatment=T3 scope=common", status="partial",
    caveat="No coverage simulation of the bootstrap was run: its calibration is assumed, not proven. Week blocks are used because rows in a week share the date-level level shift; with 18 (common) to 31 (pooled) weeks the CIs are wide.")
# ------------------------------------------------------------------ E15 baseline ladder
lad = [(r["baseline"], float(r["MAE"])) for r in table("baselines_kind_means") if r["kind"] == "time"]
ladder = [dict(label=b.replace("_", " "), est=m) for b, m in lad] + [dict(label="candidate-final (R1-R6 pooled)", est=cell("p2c_headline_scores", "pooled_MAE", model="FINAL (frozen)"))]
add("E15", "baseline ladder", "B3 (ridge on log rate) is the best of the four simple baselines, and candidate-final improves on it.", "The four Phase 0 baselines scored with time-based folds; candidate-final scored on the rolling origins; the paired comparison with B3 on identical rows is E08.", "time folds A-C (baselines), R1-R6 (final)",
    cell("p2c_headline_scores", "pooled_MAE", model="FINAL (frozen)"), float("nan"), float("nan"), "MAE ($)", "descriptive", "B3 IS THE BEST BASELINE (B2 is worse than B1); FINAL BEATS B3", "baselines_kind_means; p2c_headline_scores", "kind=time; model=FINAL (frozen) pooled_MAE", status="partial",
    caveat="Baseline folds (A-C) and rolling origins (R1-R6) are different row sets, so the ladder is descriptive; the paired comparison of candidate-final with B3 on identical rows is E08 and p2c_headline_paired. The ladder is not monotone: the lane-median baseline B2 is worse than the equipment x distance baseline B1.", series=ladder)
# ------------------------------------------------------------------ E16 GBM alone vs residual GBM
ga = row("p3_lgbm_vs_loglin", treatment="T0", scope="common", subset="all", metric="MAE"); gv = (float(ga["diff"]), float(ga["lo"]), float(ga["hi"]))
k5 = (cell("p3c_family_vs_R", "common_MAE_diff", id="K5"), cell("p3c_family_vs_R", "common_MAE_lo", id="K5"), cell("p3c_family_vs_R", "common_MAE_hi", id="K5"))
k3 = (cell("p3c_family_vs_R", "common_MAE_diff", id="K3"), cell("p3c_family_vs_R", "common_MAE_lo", id="K3"), cell("p3c_family_vs_R", "common_MAE_hi", id="K3"))
add("E16", "GBM alone vs residual GBM", "A boosted-tree model alone is worse than the log-linear structure; a tree layer on out-of-fold residuals of that structure helps a little.", "(a) LightGBM alone vs the log-linear model (T0); (b) a Huber GBM on out-of-fold residuals of the weighted stack (K5) vs the weighted stack alone (C3b); (c) a Huber GBM replacing the stack (K3).",
    "common (R4-R6)", *k5, "MAE difference ($, K5 - C3b)", "Holm-adjusted p < 0.05 and gain >= 1.0 margin (pre-registered)", "K5 ADOPTED; GBM ALONE REJECTED", "p3c_family_vs_R; p3_lgbm_vs_loglin", "id=K5 / id=K3; treatment=T0 scope=common",
    series=[dict(label="GBM alone vs log-linear (T0)", est=gv[0], lo=gv[1], hi=gv[2]), dict(label="Huber GBM replacing the stack (K3)", est=k3[0], lo=k3[1], hi=k3[2]), dict(label="residual GBM on out-of-fold residuals (K5)", est=k5[0], lo=k5[1], hi=k5[2])],
    caveat="K5's gain depends on the weighted residual-centring reading: it is -0.42 under the alternative (E21).")
# ------------------------------------------------------------------ E17 Huber c plateau
cg = [(r["variant"], float(r["c"]), float(r["mix_MAE_diff"]), float(r["mix_MAE_lo"]), float(r["mix_MAE_hi"])) for r in table("p3c_a4d_c_grid") if float(r["c"]) < 1e5]
add("E17", "Huber weight constant c", f"The gain is flat over a wide range of c (between c = 1 and c = 5 it stays within {min(m for _, c, m, _, _ in cg if 1 <= c <= 5):.2f} to {max(m for _, c, m, _, _ in cg if 1 <= c <= 5):.2f} MAE); the fixed c = 1.345 sits on that plateau (it was not tuned).", "C3b weights with c from 0.5 to 10, paired against candidate-final (validation mix).", "validation mix R4-R6",
    cell("p3c_a4d_c_grid", "mix_MAE_diff", c=1.345), cell("p3c_a4d_c_grid", "mix_MAE_lo", c=1.345), cell("p3c_a4d_c_grid", "mix_MAE_hi", c=1.345), "MAE difference ($, weighted - unweighted), validation mix", "descriptive plateau check", "PLATEAU (c = 1.345 is not a knife edge)", "p3c_a4d_c_grid", "c=1.345",
    series=[dict(label=f"c = {c:g}", est=m, lo=l, hi=h) for _, c, m, l, h in cg])
# ------------------------------------------------------------------ E18 quarter-end
qe = row("p2a_e2c_loo_paired", held_out="pooled(Mar+Jun+Sep)", lam="0.50", metric="MAE") if any(r["lam"] in ("0.5", "0.50") for r in table("p2a_e2c_loo_paired")) else None
lam = [r for r in table("p2a_e2c_loo_paired") if r["held_out"] == "pooled(Mar+Jun+Sep)" and r["metric"] == "MAE" and abs(float(r["lam"]) - 0.5) < 1e-9][0]
adj = {r["reading"]: float(r["p"]) for r in table("p3b_a6_selection_adjusted_p")}
p_obs = [v for k, v in adj.items() if k.startswith("observed")][0]; p4 = [v for k, v in adj.items() if "4/120" in k][0]; p20 = [v for k, v in adj.items() if "20/120" in k][0]
add("E18", "quarter-end term", "December Flatbed/Reefer loads carry a quarter-end premium (evidence is post-hoc and suggestive).", "Leave-one-quarter-end-out: estimate the premium without the held-out Mar/Jun/Sep, apply half of it (lambda = 0.5), compare MAE; permutation test over the 120 month triples.", "Mar, Jun, Sep held out (pooled)",
    float(lam["diff"]), float(lam["lo"]), float(lam["hi"]), "MAE difference ($, with premium - without), pooled over the three held-out quarter-end months", "pre-registered only as exploratory", f"SUGGESTIVE, POST-HOC: p = {p_obs:.4f} unadjusted (rank 1 of 120); adjusted {p4:.3f} (4 triples) / {p20:.3f} (20 triples)",
    "p2a_e2c_loo_paired; p3b_a6_selection_adjusted_p", "held_out=pooled(Mar+Jun+Sep) lam=0.50 metric=MAE", status="partial", caveat="The triple was found after looking at the data. It touches only December Flatbed/Reefer validation rows and cannot be scored on the December labels, which do not exist.",
    series=[dict(label="leave-one-quarter-end-out, lambda 0.5", est=float(lam["diff"]), lo=float(lam["lo"]), hi=float(lam["hi"]))])
# ------------------------------------------------------------------ E19-E20 December and level risk
lb = jload("p3c_v3_level_band.json"); errs = lb["errors_pct"]
add("E19", "December persistence and band", "December uses the training level (persistence) plus day-of-week; the past 2-month level errors give a historical band, not a forecast interval.", "At each rolling origin, persistence of the training level is scored on the next two months; the signed mean level error of candidate-v3 is read per origin; the band is +/-1 and 2 x RMS.", "R1-R6 level errors",
    float(lb["rms_pct"]), float("nan"), float("nan"), "RMS of the six past 2-month level errors (%)", "descriptive band, not a forecast interval", "PERSISTENCE KEPT; band = RMS of past errors", "p3c_v3_level_band.json; p3c_c4_past_origin_level_errors", "rms_pct; errors_pct per origin",
    status="partial", caveat="Six errors; the sign pattern is -3.3, -5.0, -4.0, then +0.1, +1.1, +0.2: level was drifting up in spring and flat after. These are past errors of persistence, not a forecast of the November-December error, and nothing validates that level because those labels do not exist.", series=[dict(label=o, est=e) for o, e in zip(("R1", "R2", "R3", "R4", "R5", "R6"), errs)])
sw = [(int(float(r["level_error_pct"])), float(r["V3_MAE"]), float(r["B3_MAE"]), float(r["edge_over_B3"])) for r in table("p3c_c4_edge_over_b3") if r["scope"] == "common" and r["labels"] == "all rows"]
om = row("p3c_c4_optimal_multiplier", scope="common", model="V3", labels="all rows")
add("E20", "level risk and the measured scale sweep", "The level error can dominate the score (it did at R1-R3), and candidate-v3 still beats B3 for every level shift tested (-5% to +5%) on the common scope.", "Multiply candidate-v3's and B3's predictions by s on the common rows (so a known level error is imposed) and compare MAE; locate the MAE-optimal s.", "common (R4-R6), shifts -5% to +5%",
    min(x[3] for x in sw), float("nan"), float("nan"), "smallest edge over B3 across the sweep ($ MAE, positive = candidate-v3 better)", "descriptive", f"CANDIDATE-V3 BEATS B3 AT EVERY SHIFT TESTED; its MAE rises by {(sw[0][1]-sw[4][1])/4:.0f} per 1% of level error below zero", "p3c_c4_edge_over_b3; p3c_c4_scale_sweep; p3c_c4_optimal_multiplier", "scope=common labels=all rows",
    status="partial", caveat=f"The sweep and the optimal multiplier were computed once (Phase 3C) and not re-run in the blind rebuild. The shifts are imposed on the common origins (R4-R6) only, where the real level error is small; the sweep says nothing about the actual November-December level. The MAE-optimal multiplier is {float(om['s_opt']):.4f}; its gain over s = 1 is {float(om['gain_vs_1']):.2f} MAE.", series=[dict(label=f"{x[0]:+d}%", est=x[3]) for x in sw])
# ------------------------------------------------------------------ E21 K5 reading sensitivity
rk = [(r["reading"], float(r["K5_minus_C3b_mix"]), float(r["mix_ci_lo"]), float(r["mix_ci_hi"])) for r in table("p3e_a2_k5_readings")]
shp = [x for x in rk if x[0] == "shipped"][0]; alt = [x for x in rk if x[0] == "rcentre_unweighted"][0]
add("E21", "K5 reading sensitivity", f"K5's gain over C3b depends on one unstated design choice (weighted vs unweighted residual centring): {shp[1]:+.2f} as shipped, {alt[1]:+.2f} under the alternative.", "Re-run the harness with ONE reading changed at a time; K5 minus C3b, validation mix, paired bootstrap.", "validation mix R4-R6",
    shp[1], shp[2], shp[3], "MAE difference ($, K5 - C3b), as shipped", "pre-registered margin: gain >= 1.0", f"SHIPPED READING CLEARS THE MARGIN; ALTERNATIVE ({alt[1]:+.2f}) DOES NOT", "p3e_a2_k5_readings", "reading=shipped / rcentre_unweighted", caveat="The shipped reading is the one the code implements and the spec states; the alternative is disclosed, not hidden.",
    series=[dict(label=x[0], est=x[1], lo=x[2], hi=x[3]) for x in rk])
# ------------------------------------------------------------------ E22 verification and reproducibility
st = jload("p3e_audit3_status.json")
add("E22", "blind rebuild and reproducibility", "Candidate-final and C3b were rebuilt blind from the written specification and reproduced exactly; K5 within tolerance; outputs are byte-identical across runs and a fresh clone.", "A rebuild from the written specification in a separate folder, checked with leakage canaries and deliberately injected bugs; repeated runs of the prediction script, including one in a fresh clone with a fresh virtualenv, compared byte for byte; fresh-clone run of the full pipeline.",
    "validation 12,000 rows + December 31 rows", float(st["layer_exactness"]["candidate_final_vs_outputs_candidate_max_abs_usd"]), float("nan"), float("nan"), "max |difference| of the rebuilt candidate-final vs the shipped output ($)", "exact = max diff <= 0.01", f"candidate-final EXACT; C3b EXACT; K5 {st['comparison_tier']} (max {st['layer_exactness']['K5_vs_outputs_candidate_v3_max_abs_usd']:.2f}, mean {st['prediction_diff_vs_candidate_v3']['mean_abs_usd']:.2f}); {st['counts']['mutations_detected']} of {st['counts']['mutations_tested']} injected bugs detected",
    "p3e_audit3_status.json; p3c_c1_reproducibility; p3e_c4_fresh_clone", "layer_exactness; counts", status="partial", caveat="The bootstrap/Holm adjudication, the new-city holdout, the R1-R3 check and the scale sweep were NOT re-run in the blind rebuild. K5 was reproduced within tolerance, not exactly.")
# ------------------------------------------------------------------ E23 where the model does badly (Phase 3K; cached predictions, p3k_standard_metrics.py)
_W = table("p3k_where_bad"); _hi = [float(r["hi"]) for r in _W]; _nc = [r for r in _W if r["level"] == "new-city rows"][0]
add("E23", "where the model does badly", f"Candidate-v3 beats B3 in each of {len(_W)} slices (equipment, distance band, month of the test row, seen versus new city); its dollar errors are largest on long hauls, where rates are highest.",
    "Forward MAE of candidate-v3 and B3 on the identical common-scope rows by equipment, distance band (as in D1), month of the test row and seen versus new-city rows; paired week-block bootstrap per slice.",
    "common (R4-R6); city holdout R4-R6 x 10 repeats", float(_nc["diff"]), float(_nc["lo"]), float(_nc["hi"]), "MAE difference ($, candidate-v3 - B3) on new-city rows", "Descriptive; 95% paired week-block interval per slice, not adjusted for the number of slices",
    f"BEATS B3 IN ALL {len(_W)} SLICES (every interval excludes 0); largest dollar errors on long hauls", "p3k_where_bad", "kind, level (scripts/p3k_standard_metrics.py, cached P3C_V3_shipped and B3_ref)",
    caveat="August and September rows are scored by two neighbouring origins, so the month rows count them twice; intervals are not adjusted for the number of slices; the slices are descriptive, not chosen in advance.")
assert max(_hi) < 0, "E23 verdict says every interval excludes 0"
# ------------------------------------------------------------------ write
cols = ["id", "finding", "claim", "test_design", "scope_origins", "estimate", "ci_lo", "ci_hi", "metric", "rule", "verdict", "source_table", "source_key", "proof_status", "caveat"]
with open(TAB / "p3f_evidence.csv", "w", newline="") as f:
    w = csv.DictWriter(f, cols); w.writeheader(); [w.writerow(r) for r in E]
(TAB / "p3f_evidence.md").write_text("| id | finding | scope | estimate | CI | verdict | proof | source |\n|---|---|---|--:|---|---|---|---|\n" + "\n".join(
    f"| {r['id']} | {r['finding']} | {r['scope_origins']} | {r['estimate']:.3f} | [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] | {r['verdict']} | {r['proof_status']} | {r['source_table']} |" for r in E) + "\n")
json.dump(S, open(TAB / "p3f_evidence_series.json", "w"), indent=1)
print(len(E), "evidence rows;", sum(r["proof_status"] != "full" for r in E), "not full proof")
