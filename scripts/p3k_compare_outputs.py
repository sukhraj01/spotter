"""Phase 3K (A2): compares the predictions written by predict.sh in ANOTHER environment with the recorded outputs (docs/reference_outputs/candidate_v3, sha256-checked against docs/recorded_hashes.sha256)
and appends one row to reports/tables/p3k_environment_check.csv.
  usage: python scripts/p3k_compare_outputs.py LABEL OUT_DIR PYTHON_EXE PREDICT_SECONDS INSTALL_FILE [--reset]
The Python executable is queried for its version and for the versions of the packages the shipped path uses."""
import csv, hashlib, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; TAB = ROOT / "reports" / "tables" / "p3k_environment_check.csv"
label, out, py, secs, inst = sys.argv[1:6]; out = Path(out)
ref = ROOT / "docs" / "reference_outputs" / "candidate_v3"
rec = {l.split()[1].lstrip("*"): l.split()[0] for l in (ROOT / "docs" / "recorded_hashes.sha256").read_text().splitlines() if len(l.split()) == 2}
for f in ("validation_predictions.csv", "december_chart_inputs.csv"):
    assert hashlib.sha256((ref / f).read_bytes()).hexdigest() == rec[f"candidate_v3/{f}"], f"reference copy {f} is not the recorded file"
PROBE = """import platform, importlib.metadata as m
def v(p):
    try: return m.version(p)
    except m.PackageNotFoundError: return 'not-installed'
print(platform.python_version(), *[v(p) for p in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'lightgbm', 'statsmodels', 'matplotlib', 'catboost')])"""
ver = subprocess.run([py, "-c", PROBE], capture_output=True, text=True, check=True).stdout.split()
row = dict(label=label, install_file=inst, python=ver[0], numpy=ver[1], pandas=ver[2], scipy=ver[3], scikit_learn=ver[4], lightgbm=ver[5], statsmodels=ver[6], matplotlib=ver[7], catboost=ver[8], predict_seconds=secs)
for tag, f in (("val", "validation_predictions.csv"), ("dec", "december_chart_inputs.csv")):
    a = pd.read_csv(out / f); b = pd.read_csv(ref / f); assert len(a) == len(b) and (a.iloc[:, 0] == b.iloc[:, 0]).all()
    d = (a.predicted_rate - b.predicted_rate).abs()
    row.update({f"{tag}_rows": len(a), f"{tag}_max_abs_diff": f"{d.max():.6f}", f"{tag}_mean_abs_diff": f"{d.mean():.8f}", f"{tag}_rows_over_0.01": int((d > 0.01).sum()), f"{tag}_rows_over_1": int((d > 1).sum()), f"{tag}_bytes_identical": (out / f).read_bytes() == (ref / f).read_bytes()})
png = out / "scorer_results" / "candidate_december.png"
row["png_sha256_equals_recorded"] = hashlib.sha256(png.read_bytes()).hexdigest() == rec["candidate_v3/scorer_results/candidate_december.png"]
rows = list(csv.DictReader(open(TAB))) if TAB.exists() and "--reset" not in sys.argv else []
rows = [r for r in rows if r["label"] != label] + [row]
with open(TAB, "w", newline="") as fh:
    w = csv.DictWriter(fh, list(row)); w.writeheader(); w.writerows(rows)
print(row)
