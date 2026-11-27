#!/bin/sh
# Phase 3B pipeline (Part A verification, the 22 registered challengers, adjudication, candidate-v2) from the Phase 0-2C caches (reports/cache, produced by scripts/run_all_through_2c.sh).
# Part of scripts/run_all.sh. Seeds 42; the stack runs use 7 worker processes. Order matters: later steps read earlier results from reports/cache and reports/tables.
set -e
cd "$(dirname "$0")"; mkdir -p ../reports/logs
START=$(date +%s)
PY=${PYTHON:-../.venv/bin/python}; [ -x "$PY" ] || PY=python3
L=../reports/logs
$PY -u p3b_a0_reference_check.py   > $L/p3b_a0.log 2>&1       # A0: FINAL re-fitted from scratch == cached P2C_BASE
$PY -u p3b_a1_a2_scale.py          > $L/p3b_a1_a2.log 2>&1    # A1/A2: scale sweep, scenarios, level-error distribution (cached predictions)
$PY -u p3b_stack_runs.py           > $L/p3b_stack.log 2>&1    # all stack-style challengers and ablations (B4a-c, B5, C1-C5, A3_Ninf, A4_*, C4_*)
$PY -u p3b_b_gbm.py                > $L/p3b_gbm.log 2>&1      # B1, B1c, B2, B3, B4d, B6 (+ blends)
$PY -u p3b_c6_level.py             > $L/p3b_c6.log 2>&1       # C6a-d level models
$PY -u p3b_a3_nearest.py           > $L/p3b_a3.log 2>&1
$PY -u p3b_a4_ablation.py          > $L/p3b_a4.log 2>&1
$PY -u p3b_a5_reproduce.py         > $L/p3b_a5.log 2>&1       # A5: independent implementation vs original tables
$PY -u p3b_a6_quarter_end.py       > $L/p3b_a6.log 2>&1
$PY -u p3b_c4_downstream.py        > $L/p3b_c4.log 2>&1
$PY -u p3b_full_fits.py            > $L/p3b_full_fits.log 2>&1
$PY -u p3b_adjudicate.py           > $L/p3b_adjudicate.log 2>&1
(cd .. && P=${PYTHON:-.venv/bin/python}; [ -x "$P" ] || P=python3; "$P" -m src.p3b_final_v2 --out outputs/candidate_v2) > $L/p3b_final_v2.log 2>&1   # candidate-v2 outputs (C3b alone)
$PY -u p3b_v2_report.py            > $L/p3b_v2_report.log 2>&1
$PY -u p3b_experiment_log.py       > $L/p3b_experiment_log.log 2>&1
$PY -u p3b_findings.py             > $L/p3b_findings.log 2>&1
$PY -m pytest -q ../tests/test_p3b.py > $L/p3b_pytest.log 2>&1
END=$(date +%s); echo "p3b_run_all.sh finished OK in $((END - START)) s" | tee $L/p3b_run_all_runtime.log
