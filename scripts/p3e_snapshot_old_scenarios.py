"""Phase 3E (B4): scripts/p3b_findings.py read the decision register's OLD interpolated scenario table from a directory outside the repository (../submission-private/...), which breaks a fresh
clone anywhere else and changes whenever that private file is regenerated. The three numbers the generated sentences quote (MAE at -1% and +1% for the earlier model, and its level-error cost at -3%)
are recovered here from the committed text of docs/phase3b_findings.md at the start of the release branch and stored as reports/tables/p3b_old_interpolated_scenarios.csv, which the generator now reads.
Run once; the CSV is tracked."""
import re, subprocess
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
t = subprocess.run(["git", "show", "1a4671b:docs/phase3b_findings.md"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
m1 = re.search(r"\(([0-9.]+) at -1%, ([0-9.]+) at \+1% for an earlier model\)", t); m2 = re.search(r"interpolated \(\+[0-9.]+ at -3% vs (\+[0-9.]+) before\)", t)
rows = [dict(metric="MAE", labels="all rows (labels include outliers)", level_error_pct=-3, value=None, delta_vs_zero=float(m2.group(1))),
        dict(metric="MAE", labels="all rows (labels include outliers)", level_error_pct=-1, value=float(m1.group(1)), delta_vs_zero=None),
        dict(metric="MAE", labels="all rows (labels include outliers)", level_error_pct=1, value=float(m1.group(2)), delta_vs_zero=None)]
pd.DataFrame(rows).to_csv(ROOT / "reports/tables/p3b_old_interpolated_scenarios.csv", index=False); print(pd.DataFrame(rows))
