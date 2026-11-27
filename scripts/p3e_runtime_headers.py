"""Phase 3E C1: writes the MEASURED runtimes of the fresh-clone reproduction (reports/tables/p3e_c4_fresh_clone.csv) into the header of scripts/run_all.sh and into the README.
Idempotent: the placeholders RUNTIME_PLACEHOLDER / RUNTIME_README are replaced the first time, the generated text is replaced afterwards."""
import re
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
t = pd.read_csv(ROOT / "reports/tables/p3e_c4_fresh_clone.csv").set_index("entry")
g = lambda prefix: float(t[t.index.str.startswith(prefix)].wall_seconds.iloc[0])
full, cold, warm, final, tests = g("scripts/run_all.sh"), g("scripts/predict.sh (candidate-v3, first"), g("scripts/predict.sh (second"), g("scripts/predict_candidate_final.sh"), g("pytest")
hm = lambda s: f"{int(s // 3600)} h {int(round((s % 3600) / 60))} min"
head = (f"about {hm(full)} ({full:,.0f} s) measured on one machine, fresh clone with a fresh virtualenv, 8 cores (reports/tables/p3e_c4_fresh_clone.md); "
        f"run_all_through_2c.sh alone is about 78 minutes (reports/logs/run_all_runtime.log); scripts/predict.sh {cold:.0f} s cold / {warm:.0f} s warm.")
p = ROOT / "scripts/run_all.sh"; s = p.read_text()
s = re.sub(r"# Runtime: (RUNTIME_PLACEHOLDER|about [^\n]*)", lambda m: "# Runtime: " + head, s, count=1); p.write_text(s)
p = ROOT / "README.md"; s = p.read_text()
s = re.sub(r"# (RUNTIME_README|about \d+ h [^\n]*)", lambda m: f"# about {hm(full)} ({full:,.0f} s measured, fresh clone; see reports/tables/p3e_c4_fresh_clone.md)", s, count=1)
s = re.sub(r"sh scripts/predict.sh            # candidate-v3: about \d+ s of fitting[^\n]*", f"sh scripts/predict.sh            # candidate-v3: about 30 s of fitting; {cold:.0f} s end to end on the first run in a fresh clone (probably one-time import and font caches, not investigated), {warm:.0f} s afterwards", s, count=1)
p.write_text(s)
p = ROOT / "scripts/predict.sh"; s = p.read_text()
s = re.sub(r"# Runtime: (RUNTIME_PREDICT|about [^\n]*)", lambda m: f"# Runtime: about 30 s of model fitting; {warm:.0f} s end to end when warm and {cold:.0f} s on the first run in a fresh clone with a fresh virtualenv (slower: probably one-time import and font caches, not investigated) (reports/tables/p3e_c4_fresh_clone.md; reports/tables/p3c_c3_runtime.md).", s, count=1); p.write_text(s)
p = ROOT / "README.md"; s = p.read_text()
s = re.sub(r"## Fast path: the shipped predictions \([^)]*\)", f"## Fast path: the shipped predictions (about {warm:.0f} s warm, {cold:.0f} s on the first run in a fresh clone)", s, count=1); p.write_text(s)
print(head)
