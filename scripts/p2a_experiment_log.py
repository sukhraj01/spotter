"""Machine-written Phase 2A section of docs/experiment_log.md from reports/tables/phase2a_results.csv."""
from _p2common import *
df = pd.read_csv(P2A_CSV).sort_values("name")
lines = ["| experiment | description | common MAE | common MedAPE | mix MAE | new-city MAE | pooled MAE |", "|---|---|--:|--:|--:|--:|--:|"]
for _, r in df.iterrows():
    lines.append(f"| {r['name']} | {r['desc']} | {r.get('common_MAE', np.nan):.2f} | {r.get('common_MedAPE', np.nan):.3f} | {r.get('mix_MAE', np.nan):.2f} | {r.get('new_MAE', np.nan):.2f} | {r.get('pooled_MAE', np.nan):.2f} |")
p = ROOT / "docs/experiment_log.md"; s = p.read_text()
a, b = "<!-- P2A-AUTO-START -->", "<!-- P2A-AUTO-END -->"
block = f"{a}\n" + "\n".join(lines) + f"\n{b}"
if a in s: s = s[:s.index(a)] + block + s[s.index(b) + len(b):]
else: s += "\n\n## Phase 2A machine-generated results (candidate; paired CIs in reports/tables/p2a_*paired*.csv)\n" + block + "\n"
p.write_text(s); print(len(df), "Phase 2A experiments logged")
