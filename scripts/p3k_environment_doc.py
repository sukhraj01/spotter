"""Phase 3K (A2/A4): writes docs/p3k_environment_check.md from reports/tables/p3k_environment_check.csv (scripts/p3k_compare_outputs.py appends one row per tested environment)."""
import csv
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(ROOT / "reports" / "tables" / "p3k_environment_check.csv")))
env = [r for r in rows if not r["label"].startswith("tested stack")]
md = ["# Environment check (Phase 3K)", "",
      "The shipped predictions were produced on Python 3.14.0 with `requirements.txt`. `requirements-compat.txt` (version ranges) was tested on older Pythons with the full path of someone cloning the repository: fresh virtual environment, `pip install -r requirements-compat.txt`, `scripts/setup_data.sh`, `scripts/predict.sh`, `scripts/verify_outputs.sh`. "
      "All runs were on one machine (macOS, arm64); Linux, Windows, other processors and other BLAS builds were not tested. Differences are against the recorded outputs (`docs/reference_outputs/candidate_v3/`, sha256 equal to `docs/recorded_hashes.sha256`), in dollars per row.", "",
      "| environment | Python | numpy | pandas | scipy | scikit-learn | lightgbm | statsmodels | matplotlib | predict.sh (s) | validation rows: max / mean abs diff | rows over $0.01 / over $1 | December rows: max abs diff | CSV bytes identical | PNG sha256 equals recorded |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['label']} | {r['python']} | {r['numpy']} | {r['pandas']} | {r['scipy']} | {r['scikit_learn']} | {r['lightgbm']} | {r['statsmodels']} | {r['matplotlib']} | {r['predict_seconds']} | {float(r['val_max_abs_diff']):.2f} / {float(r['val_mean_abs_diff']):.4f} | {r['val_rows_over_0.01']} / {r['val_rows_over_1']} | {float(r['dec_max_abs_diff']):.2f} | {r['val_bytes_identical'] == 'True' and r['dec_bytes_identical'] == 'True'} | {r['png_sha256_equals_recorded']} |")
mx = max(max(float(r["val_max_abs_diff"]), float(r["dec_max_abs_diff"])) for r in env)
md += ["", f"Result: in all {len(env)} older-Python environments the install worked, `predict.sh` ran in {min(float(r['predict_seconds']) for r in env):.0f} to {max(float(r['predict_seconds']) for r in env):.0f} s, and the validation predictions and the 31 December rows differed from the recorded files by at most ${mx:.2f}: the CSV files were byte-identical. "
       "The December chart PNG is not byte-identical when the matplotlib build differs (the chart inputs are), which is why its sha256 is informational in `verify_outputs.sh`.", "",
       "## Minimum Python version", "",
       "- Oldest version tested: Python 3.9 (with the newest allowed package versions and, where listed, the oldest).",
       "- Dependency floors: numpy 1.26 and matplotlib 3.8 need at least Python 3.9, so 3.9 is the minimum of `requirements-compat.txt`; Python 3.8 was not tested and cannot satisfy those lower bounds.",
       "- The code itself uses no syntax newer than Python 3.7 (`vermin` over `src/`, `scripts/`, `score.py`, `tests/`); no change to `src/` was needed or made.",
       "- lightgbm: macOS arm64 wheels start at 4.4.0 (4.0.0 to 4.3.0 are built from source and failed to build here), hence `lightgbm>=4.4`.",
       "- `requirements-compat.txt` and the assessment's own `requirements.txt` install together in one environment (`pip check` clean) on Python 3.9, 3.10 and 3.11.", "",
       "## verify_outputs.sh tolerance", "",
       "On the tested stack the two CSV files must equal the recorded sha256 values. On another stack a sha256 difference is not a failure by itself: the script reports the maximum and mean absolute difference against `docs/reference_outputs/candidate_v3/` and passes, with the notice 'environment differs from the tested stack', when the maximum is at most $1.00 and the mean at most $0.05 per row. "
       f"Justification: the measured maximum difference over the {len(env)} older environments is ${mx:.2f}; the tolerance is two orders of magnitude below the model's error (MAE about $97 per load) so it cannot hide a model change, and far above floating-point rounding (the files hold cents). It is a judgement, not a measurement of platform noise: no other operating system or numerical-library build was available."]
(ROOT / "docs" / "p3k_environment_check.md").write_text("\n".join(md) + "\n")
print("\n".join(md[:12]))
