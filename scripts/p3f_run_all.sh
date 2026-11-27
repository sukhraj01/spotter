#!/bin/sh
# Phase 3F evidence for the report (analysis only; changes no shipped model or output). Run AFTER scripts/run_all.sh (needs the cached predictions in reports/cache/):
#   raw-data facts -> headline scores/paired CIs of the shipped model -> standard metrics and where-the-model-does-badly (3K, cached predictions) -> random-vs-forward demonstration (B1, B1b) -> shrunk city/lane effects (B2) -> evidence table (B3).
# Then, in the optional report environment (see scripts/build_report.py): .venv-report/bin/python scripts/build_report.py --out report.pdf; .venv-report/bin/python scripts/check_report.py --pdf report.pdf
# Runtime: 640 s measured (the city-holdout demonstration B1b dominates). Re-running it reproduced every table byte for byte.
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}; [ -x "$PY" ] || PY=python3
START=$(date +%s)
for s in p3f_data_facts p3f_headline p3k_standard_metrics p3f_b1_random_vs_forward p3f_b1b_city_holdout p3f_b2_city_effects p3f_evidence; do
  echo "== $s"; "$PY" "scripts/$s.py" > "reports/logs/$s.log" 2>&1 || { echo "$s FAILED (see reports/logs/$s.log)"; exit 1; }
done
echo "p3f_run_all.sh runtime: $(( $(date +%s) - START )) s"
