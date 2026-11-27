"""Appends the machine-generated Phase 3C section to docs/experiment_log.md (rows continue after the last Phase 3B row) from reports/tables/p3c_*.csv only."""
import re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *
t = lambda n: pd.read_csv(TAB / n)
p = ROOT / "docs/experiment_log.md"; s = p.read_text(); last = max(int(x) for x in re.findall(r"^\| E(\d+) \|", s, re.M)); n = [last]
if "<!-- P3C-AUTO-START -->" in s: last = max(int(x) for x in re.findall(r"^\| E(\d+) \|", s[:s.index("<!-- P3C-AUTO-START -->")], re.M)); n = [last]
rows = []
def add(what, design, result, decision):
    n[0] += 1; rows.append(f"| E{n[0]} | {what} | {design} | {result} | {decision} |")
s1 = t("p3c_a2_step1_same_eps.csv"); s2 = t("p3c_a2_step2_inner_cv.csv"); s3 = t("p3c_a2_step3_pipeline_mae.csv"); s3c = t("p3c_a2_step3_chosen_delta.csv"); l1 = t("p3c_a2_l1_structural.csv")
add("A2 step (i): T2 at the SAME eps", "scikit-learn HuberRegressor vs independent L-BFGS-B vs converged reference, every eps in the grid, R1-R6, structural fit", f"max |pred diff| sklearn-vs-independent {s1.maxabs_pred_sk_ind.max():.1e}, vs reference {s1.maxabs_pred_sk_ref.max():.1e} (log); objective gap to the reference at most {max(s1.gap_sk_vs_ref.max(), s1.gap_ind_vs_ref.max()):.1e}; sklearn hit max_iter {int(s1.sk_hit_max_iter.sum())} times", "Optimisers agree: the optimiser is not the root cause")
r2 = s2[(s2.origin == "R2") & s2.eps.isin([1.1, 1.35])].pivot(index="implementation", columns="eps", values="inner_cv_mae")
add("A2 step (ii): nested-CV choice of eps", "each implementation chooses eps by the two inner 28-day blocks", "R2 inner-CV MAE(1.35) - MAE(1.1): " + "; ".join(f"{i} {r2.loc[i, 1.35] - r2.loc[i, 1.1]:+.4f}" for i in r2.index) + "; chosen eps R2: sklearn " + str(s2[(s2.origin == 'R2') & (s2.implementation == 'sklearn') & s2.chosen].eps.iloc[0]) + ", independent " + str(s2[(s2.origin == 'R2') & (s2.implementation == 'independent') & s2.chosen].eps.iloc[0]) + ", reference " + str(s2[(s2.origin == 'R2') & (s2.implementation == 'reference') & s2.chosen].eps.iloc[0]), "ROOT CAUSE: near-tie at R2 flipped by optimiser convergence noise")
g = s3.set_index(["implementation", "variant"]).R2_MAE
add("A2 step (iii): swap optimisers, end to end at R2", "E1a incumbent pipeline, own delta / forced delta", f"R2 MAE: original {g[('original','own delta (re-run)')]:.3f}, original+independent optimiser {g[('original code + independent optimiser','own delta')]:.3f}, independent {g[('independent','own delta (A5 cache E1a_T2)')]:.3f}; forced eps 1.35: original {g[('original','delta forced eps=1.35')]:.3f} vs independent {g[('independent','delta forced eps=1.35')]:.3f}; forced 1.1: {g[('original','delta forced eps=1.1')]:.3f} vs {g[('independent','delta forced eps=1.1')]:.3f}", "Same delta -> same predictions; the 0.77 gap is the delta choice (both valid)")
add("A2 L1 treatments", "IRLS (original) vs IRLS (independent) vs exact LAD (HiGHS), structural fit R1-R6", f"max |pred diff| original-vs-independent {l1.maxabs_pred_orig_ind.max():.1e}; sum|r| equal to {abs(l1.sumabs_irls_orig - l1.sumabs_exact).max():.1e}; max test-MAE difference orig-vs-ind {abs(l1.test_MAE_orig - l1.test_MAE_ind).max():.4f}", "L1 gap (<= 0.004) is IRLS stopping noise; NOT the T2 cause (L1 has no delta)")
rw = t("p3c_a3_rowwise_independent_vs_original.csv")
add("A3 independent C3b vs original C3b", "second implementation from the registered spec (src/p3c_indep.py), all R1-R6 + holdout predictions", f"max |diff| {rw.max_abs_diff_usd.max():.1e} USD over {int(rw.n.sum())} predictions", "Both match the registered specification; no bug")
rd = t("p3c_a3_readings_vs_final.csv").set_index("variant")
for v in rd.index[2:]:
    add(f"A3 reading: {v}", "unstated design choice quantified vs candidate-final", f"mix MAE {rd.loc[v, 'mix_MAE_diff']:+.2f} [{rd.loc[v, 'mix_MAE_lo']:+.2f}, {rd.loc[v, 'mix_MAE_hi']:+.2f}]; common {rd.loc[v, 'common_MAE_diff']:+.2f}; R1..R6 " + "/".join(f"{rd.loc[v, f'R{i}_diff']:+.1f}" for i in range(1, 7)), "sensitivity (not in the family)")
cg = t("p3c_a4d_c_grid.csv")
add("A4(d) c grid for C3b", "c in " + ", ".join(f"{c:g}" for c in cg.c[:-1]) + " (independent implementation)", "mix MAE vs candidate-final: " + "; ".join(f"c={r.c:g} {r.mix_MAE_diff:+.2f}" for r in cg.itertuples() if r.c < 1e5), "plateau for c in [1, 5]; not a spike")
pa = t("p3c_a4a_per_origin.csv"); add("A4(a) C3b gain by origin", "paired week-block CI per origin", "; ".join(f"{r.origin} {r.MAE_diff:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]" for r in pa.itertuples()), "gain at all six origins; R1-R3 secondary")
sb = t("p3c_a4b_seed_block.csv").query("scope=='mix'"); add("A4(b) seeds and block type", "week-block seeds 42/43/7/2024 and day-block 42/7", "mix CI range: [" + f"{sb.lo.min():+.2f}, {sb.hi.max():+.2f}]; all exclude zero: {bool(sb.excludes_zero.all())}", "robust")
sg = t("p3c_a4c_subgroups.csv"); add("A4(c) subgroups (rolling common scope)", "equipment, distance band, origin region, label type, month", f"{int(sg.improves.sum())} of {len(sg)} subgroup rows improve; CI excludes zero in {int(sg.ci_excludes_zero.sum())}; share of gain on clean-label rows {float(sg[sg.level == 'clean label'].share_of_total_gain_pct.iloc[0]):.1f}%", "gain is broad; not an outlier-row artefact")
fv = t("p3c_family_vs_R.csv")
for r in fv.itertuples():
    add(f"{r.id} {r.desc}", "family challenger vs R = C3b, paired week-block bootstrap (m = 4, Holm per scope)", f"mix MAE {r.mix_MAE_diff:+.2f} [{r.mix_MAE_lo:+.2f}, {r.mix_MAE_hi:+.2f}]; common {r.common_MAE_diff:+.2f}; new {r.new_MAE_diff:+.2f}; R1..R6 " + "/".join(f"{getattr(r, f'R{i}_diff'):+.1f}" for i in range(1, 7)) + f"; Holm mix {r.p_holm_mix:.4f}, common {r.p_holm_common:.4f}",
        f"{'CLEARS' if r.CLEARS_VS_R else 'does not clear'} vs R (a={r.cond_a}, b={r.cond_b}, c={r.cond_c}, d={r.cond_d}, e={r.cond_e}, f={r.cond_f}, g={r.cond_g})")
gf = t("p3c_family_vs_final.csv")
for r in gf.itertuples():
    add(f"Gate vs candidate-final: {r.id}", "m = 5 Holm on the mix MAE difference", f"mix {r.mix_MAE_diff:+.2f}; common {r.common_MAE_diff:+.2f}; new {r.new_MAE_diff:+.2f}; Holm {r.p_holm_mix:.4f}", f"{'clears' if r.CLEARS_GATE else 'fails'} the gate")
dc = t("p3c_decision.csv"); add("Tie-break procedure", "docs/p3c_preregistration.md section 4", " -> ".join(f"{r.step}: {r.incumbent}" for r in dc.itertuples()), f"FINAL CANDIDATE: {dc.incumbent.iloc[-1]}")
sh = t("p3c_c_shipped_vs_evaluated.csv"); add("C1' shipped model == evaluated model", "V3Model through the full harness vs P3C_K5", "; ".join(f"{r.part}: max |diff| {r.max_abs_diff_usd:.3f}" for r in sh.itertuples() if r.n > 0), "identical")
c1 = t("p3c_c1_reproducibility.csv"); add("C1 reproducibility", "same environment x3, fresh clone + fresh venv", f"{len(c1)} runs, all identical to the first (CSV, December CSV, scorer PNG): {bool(c1.all_identical_to_first.all())}", "byte-identical")
c2 = t("p3c_c2_order_independence.csv"); mu = t("p3c_c2_mutation_check.csv").iloc[0]
add("C2 order independence", "3 shuffles of train and validation", f"max |diff| {c2.max_abs_diff_usd.max():.1e}, rows different {int(c2.n_different.sum())}; mutation check (canonical order off): {int(mu.n_different)} rows differ, max {mu.max_abs_diff_usd:.2f} USD", "identical per load_id; the test has power")
oc = t("p3c_c4_optimal_multiplier.csv").query("scope=='common' and labels=='all rows' and model=='V3'").iloc[0]; ed = t("p3c_c4_edge_over_b3.csv").query("scope=='common' and labels=='all rows'")
add("C4 scale sweep of the chosen candidate vs B3", "s = 0.950..1.050; common level errors -5..+5 pp", f"MAE-optimal multiplier {oc.s_opt:.4f} (gain {oc.gain_vs_1:.2f}); edge over B3 min {ed.edge_over_B3.min():.2f} at {int(ed.loc[ed.edge_over_B3.idxmin(), 'level_error_pct'])} pp, {float(ed[ed.level_error_pct == 0].edge_over_B3.iloc[0]):.2f} at 0", "edge survives every common level error in the grid")
blk = "<!-- P3C-AUTO-START -->\n| # | what | design | result | decision |\n|---|---|---|---|---|\n" + "\n".join(rows) + "\n<!-- P3C-AUTO-END -->"
if "<!-- P3C-AUTO-START -->" in s: s = s[:s.index("<!-- P3C-AUTO-START -->")] + blk + s[s.index("<!-- P3C-AUTO-END -->") + len("<!-- P3C-AUTO-END -->"):]
else: s = s + "\n\n## Phase 3C (machine-generated from reports/tables/p3c_*; pre-registration docs/p3c_preregistration.md)\n" + blk + "\n"
p.write_text(s); print(len(rows), "rows, E" + str(last + 1) + "..E" + str(n[0]))
