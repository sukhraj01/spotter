#!/bin/sh
# FAST PATH for candidate-final (the Phase 2C frozen model, tag candidate-final; NOT the shipped candidate-v3, whose command is scripts/predict.sh).
# Writes outputs/candidate/ and runs score.py. About 15 seconds (measured: 14 s model, 15-16 s wall; reports/logs/p2a_predict.log).
# Output sha256 values to reproduce: docs/recorded_hashes.sha256 (lines candidate/...); check with: sh scripts/verify_outputs.sh outputs/candidate
# Needs data/train_test.csv, data/validation.csv, data/validation_predictions_template.csv, data/december_chart_inputs.csv
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}; [ -x "$PY" ] || PY=python3
START=$(date +%s)
"$PY" -m src.final_model --out outputs/candidate
END=$(date +%s)
echo "predict_candidate_final.sh runtime: $((END - START)) s"
