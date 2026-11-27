#!/bin/sh
# Reproduction of every experiment of Phase 0, Phase 1, Phase 2A and Phase 2C (= candidate-final), its outputs and the tests. Called by scripts/run_all.sh.
# Run from anywhere: sh scripts/run_all_through_2c.sh        (about 78 minutes: 4,693 s measured, reports/logs/run_all_runtime.log; Phase 1 is the long part)
set -e
cd "$(dirname "$0")"; mkdir -p ../reports/logs ../reports/cache
START=$(date +%s)
PY=../.venv/bin/python; [ -x "$PY" ] || PY=python3
for s in g1_baselines g2_cleaning_audit g3_outliers g4_features g5_shift g6_december; do $PY $s.py > ../reports/logs/$s.log 2>&1; done
# Phase 1 (order matters: later steps read earlier results from reports/cache)
$PY -c "from _p1common import *; r=run_experiment(lambda f:LogLinear(f),lambda c:Featurizer(flags=False),Expanding(),keep_all,'B3_ref',desc='Phase 0 B3 through the harness'); record(r)" > ../reports/logs/p1_b3_ref.log 2>&1
$PY p1_ratio_rule.py    > ../reports/logs/p1_ratio_rule.log 2>&1
$PY p1_market_index.py  > ../reports/logs/p1_market_index.log 2>&1      # P1
$PY p1b_december.py fast > ../reports/logs/p1b_december.log 2>&1        # P1b
$PY p2_window.py        > ../reports/logs/p2_window.log 2>&1            # P2
$PY p3_outliers.py S2_hl3m > ../reports/logs/p3_outliers.log 2>&1       # P3 (+ robustness P1/P2)
$PY p3_level_bias.py    > ../reports/logs/p3_level_bias.log 2>&1
$PY p4_city.py S0 T0 loglin > ../reports/logs/p4_city.log 2>&1          # P4 under the adopted S0 / T0
$PY p4_extra.py         > ../reports/logs/p4_extra.log 2>&1             # P4 post-hoc combinations
$PY p6_quarter_end.py   > ../reports/logs/p6_quarter_end.log 2>&1       # Phase 1 side test (report only)
$PY p_headline.py       > ../reports/logs/p_headline.log 2>&1
$PY p_experiment_log.py > ../reports/logs/p_experiment_log.log 2>&1
$PY tracer.py           > ../reports/logs/tracer.log 2>&1               # Phase 1 tracer (reads reports/tables/p1_adopted.json)
# Phase 2A (candidate)
$PY -u p2a_e1_outliers_level.py > ../reports/logs/p2a_e1.log 2>&1       # E1a/E1b/E1c -> p2a_adopted.json, p2a_level_uncertainty.json
$PY -u p2a_e2_quarter_end.py    > ../reports/logs/p2a_e2.log 2>&1       # E2 -> p2a_qe_adopted.json
$PY -u p2a_e3_city.py           > ../reports/logs/p2a_e3.log 2>&1       # E3 -> p2a_e3_adopted.json
$PY -u p2a_e4_residuals.py      > ../reports/logs/p2a_e4.log 2>&1       # E4a-c -> p2a_e4ab_decision.csv
$PY p2a_adopt.py                > ../reports/logs/p2a_adopt.log 2>&1    # -> adopted_config.json
$PY p2a_e4d_segments.py         > ../reports/logs/p2a_e4d.log 2>&1      # E4d
$PY p2a_headline.py             > ../reports/logs/p2a_headline.log 2>&1
# Phase 2C (these read adopted_config.json as WRITTEN BY p2a_adopt.py = the Phase 2A candidate; p2c_adopt.py then extends it)
$PY -u p2c_e6a_sensitivity.py   > ../reports/logs/p2c_e6a.log 2>&1      # E6a: ordering sensitivity of the KMeans region partition (blind-rebuild note D5)
$PY -u p2c_e6c_regions.py       > ../reports/logs/p2c_e6c.log 2>&1      # E6b-d: F1 / F2a / F2b -> p2c_regions_adopted.json
$PY -u p2c_e7_structure.py      > ../reports/logs/p2c_e7.log 2>&1       # E7: S1-S4 (parallel worker processes) -> p2c_e7_adopted.json
$PY p2c_adopt.py                > ../reports/logs/p2c_adopt.log 2>&1    # -> final adopted_config.json
$PY p2c_headline.py             > ../reports/logs/p2c_headline.log 2>&1
$PY p2c_findings.py             > ../reports/logs/p2c_findings.log 2>&1    # regenerates reports/phase2c_findings.md from the tables (the release corrections are re-applied by p3e_corrections.py at the end of run_all.sh)
cd ..
sh scripts/predict_candidate_final.sh > reports/logs/p2a_predict.log 2>&1     # candidate outputs + score.py
cd scripts
$PY p2c_december_band.py        > ../reports/logs/p2c_december_band.log 2>&1
$PY p2a_experiment_log.py       > ../reports/logs/p2a_experiment_log.log 2>&1
$PY p2c_experiment_log.py       > ../reports/logs/p2c_experiment_log.log 2>&1
sh sanitize_logs.sh > /dev/null                                       # the full suite checks that no log carries a local absolute path
$PY -m pytest -q ../tests       > ../reports/logs/pytest.log 2>&1
END=$(date +%s); echo "run_all.sh finished OK in $((END - START)) s" | tee ../reports/logs/run_all_runtime.log
