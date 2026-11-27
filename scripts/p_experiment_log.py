"""Regenerate the machine-written Phase 1 section of docs/experiment_log.md from reports/tables/phase1_results.csv."""
from _p1common import *
df = pd.read_csv(RESULTS_CSV).sort_values("name")
lines = ["| experiment | description | common MAE | common MedAPE | mix MAE | new-city MAE | pooled MAE (feasible origins) |", "|---|---|--:|--:|--:|--:|--:|"]
for _, r in df.iterrows():
    lines.append(f"| {r['name']} | {r['desc']} | {r.get('common_MAE', np.nan):.2f} | {r.get('common_MedAPE', np.nan):.3f} | {r.get('mix_MAE', np.nan):.2f} | {r.get('new_MAE', np.nan):.2f} | {r.get('pooled_MAE', np.nan):.2f} |")
p = ROOT / "docs/experiment_log.md"; s = p.read_text()
a, b = "<!-- P1-AUTO-START -->", "<!-- P1-AUTO-END -->"
block = f"{a}\n" + "\n".join(lines) + f"\n{b}"
if a in s: s = s[:s.index(a)] + block + s[s.index(b) + len(b):]
else: s += "\n\n## Phase 1 machine-generated results (every experiment run through the harness; paired CIs are in reports/tables/p*_paired*.csv)\n" + block + "\n"
p.write_text(s)
print(len(df), "experiments logged")
