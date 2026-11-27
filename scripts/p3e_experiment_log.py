"""Appends the machine-generated Phase 3E section to docs/experiment_log.md (rows continue after the Phase 3C block) from reports/tables/p3e_*.csv only. Idempotent."""
import re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *
t = lambda n: pd.read_csv(TAB / (n if n.endswith(".csv") else n + ".csv"))
p = ROOT / "docs/experiment_log.md"; s = p.read_text(); A, B = "<!-- P3E-AUTO-START -->", "<!-- P3E-AUTO-END -->"
H = "## Phase 3E (machine-generated"
if H in s: s = s[:s.index(H)].rstrip("\n") + "\n"          # the whole Phase 3E section (heading, table header, rows) is regenerated
elif A in s: s = s[:s.index(A)].rstrip("\n") + "\n"
last = max(int(x) for x in re.findall(r"^\| E(\d+) \|", s, re.M)); n = [last]; rows = []
def add(what, design, result, decision):
    n[0] += 1; rows.append(f"| E{n[0]} | {what} | {design} | {result} | {decision} |")
rd = t("p3e_a2_k5_readings").set_index("reading")
for r in rd.itertuples():
    add(f"A2 K5 reading: {r.Index}", "harness re-run (R1-R6 + holdout) of the C3b stack and of K5 under one reading", f"C3b common {r.C3b_common_MAE:.3f} mix {r.C3b_mix_MAE:.3f}; K5 common {r.K5_common_MAE:.3f} mix {r.K5_mix_MAE:.3f}; K5 - C3b mix {r.K5_minus_C3b_mix:+.3f} [{r.mix_ci_lo:+.3f}, {r.mix_ci_hi:+.3f}], common {r.K5_minus_C3b_common:+.3f}",
        "gain >= 1.0 margin: " + ("yes" if r.K5_gain_mix >= 1.0 and r.K5_gain_common >= 1.0 else "NO (information only; no candidate change)"))
fi = t("p3e_final_fit_info").set_index("item").value
add("A1 spec check", "every free parameter read from the code and looked up in docs/model_spec.md", (ROOT / "docs/model_spec_parameters.md").read_text().strip().splitlines()[-1], "spec states every parameter with its value (textual check, not a re-implementation)")
add("Shipped fit: selected values", "read from the fitted candidate-v3 model", f"K5 trees {fi['K5 trees at refit']}; lambdas (city, lane) {fi['single partition: lambda_city, lambda_lane']}; down-weighted share {float(fi['share of window rows with weight < 0.999']):.3f}", "documented in docs/model_spec.md section 3.5")
fc = TAB / "p3e_c4_fresh_clone.csv"
if fc.exists():
    for r in pd.read_csv(fc).itertuples():
        add(f"C4 fresh clone: {r.entry}", "fresh clone of the release branch, fresh virtualenv from requirements.txt", f"wall {r.wall_seconds:.0f} s; {r.note}", "byte-identical shipped outputs" if "identical" in str(r.note) else "")
blk = "\n".join([A] + rows + [B])
s = s.rstrip("\n") + "\n\n## Phase 3E (machine-generated from reports/tables/p3e_*.csv)\n\n| # | what | design | result | decision |\n|---|---|---|---|---|\n" + blk + "\n"
p.write_text(s); print("appended", len(rows), "rows")
