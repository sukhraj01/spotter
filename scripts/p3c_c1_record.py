"""C1: byte-identity record. Usage: p3c_c1_record.py LABEL=DIR [LABEL=DIR ...]; each DIR holds validation_predictions.csv, december_chart_inputs.csv, scorer_results/candidate_december.png.
Writes reports/tables/p3c_c1_reproducibility.csv (sha256 per file per label, identical-to-first flag)."""
import hashlib, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
rows = []
for a in sys.argv[1:]:
    lab, d = a.split("=", 1); d = Path(d)
    rows.append(dict(run=lab, validation_predictions=sha(d / "validation_predictions.csv"), december_chart_inputs=sha(d / "december_chart_inputs.csv"), candidate_december_png=sha(d / "scorer_results" / "candidate_december.png")))
T = pd.DataFrame(rows)
for c in ("validation_predictions", "december_chart_inputs", "candidate_december_png"): T[c + "_identical_to_first"] = T[c] == T[c].iloc[0]
T["all_identical_to_first"] = T[[c for c in T.columns if c.endswith("_identical_to_first")]].all(axis=1)
T["identical_flag"] = T["all_identical_to_first"].astype(int)          # numeric copy (1 = all three outputs byte-identical to the first run)
save(T.assign(**{c: T[c].str[:16] for c in ("validation_predictions", "december_chart_inputs", "candidate_december_png")}), "p3c_c1_reproducibility")
