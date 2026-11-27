"""Appends the machine-generated Phase 3B section (E46+) to docs/experiment_log.md from reports/tables/p3b_*.csv only."""
from _p3bcommon import *
t = lambda n: pd.read_csv(TAB / n)
fam = t("p3b_family_results.csv"); rows = []; n = [45]
def add(what, design, result, decision):
    n[0] += 1; rows.append(f"| E{n[0]} | {what} | {design} | {result} | {decision} |")
a0 = t("p3b_a0_reference_check.csv")
add("Cached FINAL reproduces", "re-fit at R6 and R4 rep 0 with both builders", f"max relative difference {a0.max_rel_diff.max():.1e} over {len(a0)} fits", "Reference trusted")
o = t("p3b_a1_optimal_multiplier.csv").query("scope=='common' and labels=='all rows'").set_index("model")
add("A1 scale sweep (measured)", "cached predictions x 0.950..1.050; FINAL, B3, incumbent", f"MAE-optimal s: FINAL {o.loc['FINAL','s_opt']:.4f} (gain {o.loc['FINAL','gain_vs_1']:.2f}), B3 {o.loc['B3','s_opt']:.4f}; tables p3b_a1_*", "Verification; no change")
a2 = t("p3b_a2_level_error_distribution.csv").query("model=='FINAL'")
add("A2 level-error distribution", "empirical / normal / shifted +-1pp", "; ".join(f"{r.distribution}: E[MAE] {r.expected_MAE_at_policy_s1:.1f}, s* {r.s_opt:.3f}" for r in a2.itertuples()), "Policy not changed (owner decision, see open questions)")
a3 = t("p3b_a3_nearest_city_paired.csv"); x = a3[(a3.comparison.str.startswith("FINAL stack")) & (a3.scope == "mix") & (a3.subset == "all") & (a3.metric == "MAE")].iloc[0]
add("A3 unthresholded nearest city", "inside FINAL", f"mix MAE {x['diff']:+.2f} [{x.lo:+.2f}, {x.hi:+.2f}]", "Informational (not in m)")
ab = t("p3b_a4_ablation_contribution_by_origin.csv")
add("A4 leave-one-origin-out ablation", "remove each adopted component from FINAL", "common-scope contribution: " + "; ".join(f"{r.component_removed} {r.common:+.2f}" for r in ab.itertuples()), "All components help on R4-R6; see p3b_a4_*")
s5 = t("p3b_a5_summary.csv")
add("A5 independent reproduction", "separate code path, E1-E3, E7", f"{int(s5.cells.sum())} cells compared, {int(s5.discrepant_cells.sum())} discrepant (" + ", ".join(f"{r.table}: {int(r.discrepant_cells)}" for r in s5.itertuples() if r.discrepant_cells) + ")", "See findings")
a6 = t("p3b_a6_selection_adjusted_p.csv")
add("A6 quarter-end sensitivity", "lambda grid, validation rows, LOO MAE, adjusted p", "; ".join(f"{r.reading}: p={r.p:.3f}" for r in a6.itertuples()), "No candidate change")
for r in fam.itertuples():
    if r.verdict == "infeasible": add(f"{r.id} {r.desc}", "registered", r.reason, "infeasible"); continue
    add(f"{r.id} {r.desc}", "family challenger vs FINAL, paired week-block bootstrap", f"mix MAE {r.mix_MAE_diff:+.2f} [{r.mix_MAE_lo:+.2f}, {r.mix_MAE_hi:+.2f}]; common {r.common_MAE_diff:+.2f}; new {r.new_MAE_diff:+.2f}; origins R4/R5/R6 {r.R4_diff:+.1f}/{r.R5_diff:+.1f}/{r.R6_diff:+.1f}; p {r.p_raw:.4f}, Holm {r.p_holm:.4f}",
        f"{r.verdict} (a={r.cond_a}, b={r.cond_b}, c={r.cond_c}, d={r.cond_d}, e={r.cond_e})")
p = ROOT / "docs/experiment_log.md"; s = p.read_text(); a, b = "<!-- P3B-AUTO-START -->", "<!-- P3B-AUTO-END -->"
blk = f"{a}\n| # | what | design | result | decision |\n|---|---|---|---|---|\n" + "\n".join(rows) + f"\n{b}"
s = s[:s.index(a)] + blk + s[s.index(b) + len(b):] if a in s else s + "\n\n## Phase 3B (machine-generated from reports/tables/p3b_*; pre-registration docs/p3b_preregistration.md)\n" + blk + "\n"
p.write_text(s); print(len(rows), "rows")
