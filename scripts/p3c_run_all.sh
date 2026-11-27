#!/bin/sh
# Phase 3C pipeline from the Phase 0-3B caches (reports/cache, produced by scripts/run_all.sh and the Phase 3B scripts): Part A diagnostics, Part B family + adjudication,
# Part C checks and candidate-v3 outputs, Part D tables, documents, decision register self-check, tests. Seeds 42, single-threaded numerical libraries where it matters.
# Run from anywhere: sh scripts/p3c_run_all.sh
set -e
cd "$(dirname "$0")"; mkdir -p ../reports/logs
START=$(date +%s)
PY=${PYTHON:-../.venv/bin/python}; [ -x "$PY" ] || PY=python3
for s in p3c_a2_huber p3c_a2b_pipeline p3c_a3_c3b p3c_a4_winners_curse; do $PY -u $s.py > ../reports/logs/$s.log 2>&1; done        # Part A (diagnostics)
$PY -u p3c_b_run.py        > ../reports/logs/p3c_b_run.log 2>&1                                                                   # Part B: K1, K2, K3, K5
$PY -u p3c_full_fits.py    > ../reports/logs/p3c_full_fits.log 2>&1
$PY -u p3c_adjudicate.py   > ../reports/logs/p3c_adjudicate.log 2>&1
$PY -u p3c_b_fit_info.py   > ../reports/logs/p3c_b_fit_info.log 2>&1
$PY -u p3c_c_checks.py c1 c2 > ../reports/logs/p3c_c_checks.log 2>&1                                                              # Part C: shipped model == evaluated model, order independence
cd ..; sh scripts/p3c_predict.sh > reports/logs/p3c_predict.log 2>&1; cd scripts                                                  # candidate-v3 outputs + scorer
$PY -u p3c_c4_report.py    > ../reports/logs/p3c_c4_report.log 2>&1                                                               # row-level changes, hashes, December band
$PY -u p3c_c4_scale_sweep.py > ../reports/logs/p3c_c4_scale_sweep.log 2>&1
$PY -u p3c_d_corrections.py > ../reports/logs/p3c_d_corrections.log 2>&1                                                          # Part D tables
$PY -u p3c_experiment_log.py > ../reports/logs/p3c_experiment_log.log 2>&1
$PY -u p3c_findings.py     > ../reports/logs/p3c_findings.log 2>&1
sh sanitize_logs.sh > /dev/null                                                                                                      # the full suite checks that no log carries a local absolute path
$PY -m pytest -q ../tests  > ../reports/logs/p3c_pytest.log 2>&1
END=$(date +%s); echo "p3c_run_all.sh finished OK in $((END - START)) s" | tee ../reports/logs/p3c_run_all_runtime.log
