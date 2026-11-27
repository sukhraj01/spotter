#!/bin/sh
# FULL reproduction from the raw data: every experiment of Phases 0-3C, the candidate-final and candidate-v3 outputs, the generated reports, the documentation corrections, and the whole test suite.
# Run from anywhere: sh scripts/run_all.sh        Needs data/*.csv (sh scripts/setup_data.sh <folder with the original files>) and the pinned requirements.
# Runtime: about 3 h 23 min (12,171 s) measured on one machine, fresh clone with a fresh virtualenv, 8 cores (reports/tables/p3e_c4_fresh_clone.md); run_all_through_2c.sh alone is about 78 minutes (reports/logs/run_all_runtime.log); scripts/predict.sh 63 s cold / 27 s warm.
# Stages (each is also runnable alone): run_all_through_2c.sh (Phases 0-2C = candidate-final), p3b_run_all.sh (Phase 3B), p3c_run_all.sh (Phase 3C = candidate-v3), then p3e_* (reading sensitivity, spec check, corrections).
# The shipped outputs are written to outputs/candidate_v3/ by scripts/predict.sh inside the Phase 3C stage; verify them with: sh scripts/verify_outputs.sh
set -e
cd "$(dirname "$0")/.."; mkdir -p reports/logs reports/cache
START=$(date +%s)
sh scripts/run_all_through_2c.sh
sh scripts/p3b_run_all.sh
sh scripts/p3c_run_all.sh
PY=${PYTHON:-.venv/bin/python}; [ -x "$PY" ] || PY=python3
"$PY" -u scripts/p3e_a2_k5_readings.py            > reports/logs/p3e_a2_k5_readings.log 2>&1     # A2: K5 / C3b under each unstated-design-choice reading (harness re-runs)
"$PY" -u scripts/p3e_final_fit_info.py            > reports/logs/p3e_final_fit_info.log 2>&1     # values selected by the shipped fit
"$PY" -u scripts/p3e_findings.py                  > reports/logs/p3e_findings.log 2>&1           # docs/p3e_findings.md, README model overview (generated from tables)
"$PY" -u scripts/p3e_experiment_log.py          > reports/logs/p3e_experiment_log.log 2>&1     # appends the Phase 3E rows to docs/experiment_log.md
"$PY" scripts/p3e_spec_check.py                   > reports/logs/p3e_spec_check.log 2>&1         # every free parameter stated in docs/model_spec.md (exit 1 otherwise)
"$PY" scripts/p3e_corrections.py                  > reports/logs/p3e_corrections.log 2>&1        # re-applies the documentation corrections to regenerated reports
sh scripts/sanitize_logs.sh > /dev/null
"$PY" -m pytest -q tests                          > reports/logs/pytest.log 2>&1
sh scripts/verify_outputs.sh                      > reports/logs/verify_outputs.log 2>&1
sh scripts/sanitize_logs.sh
END=$(date +%s); echo "run_all.sh finished OK in $((END - START)) s" | tee reports/logs/run_all_full_runtime.log
