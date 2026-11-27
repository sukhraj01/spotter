#!/bin/sh
# FAST PATH for the shipped model, candidate-v3 (C3b weights + K5 residual GBM + quarter-end term): predictions from the raw data, no experiments.
# Writes validation_predictions.csv, december_chart_inputs.csv and scorer_results/candidate_december.png to outputs/candidate_v3/ (or to the directory given as $1) and runs score.py.
# Single-threaded and fully seeded: byte-identical from run to run and from a fresh clone (docs/recorded_hashes.sha256; check with: sh scripts/verify_outputs.sh).
# Runtime: about 30 s of model fitting; 27 s end to end when warm and 63 s on the first run in a fresh clone with a fresh virtualenv (slower: probably one-time import and font caches, not investigated) (reports/tables/p3e_c4_fresh_clone.md; reports/tables/p3c_c3_runtime.md).
# Needs data/train_test.csv, data/validation.csv, data/validation_predictions_template.csv, data/december_chart_inputs.csv (sh scripts/setup_data.sh <folder with the original files> creates them).
# candidate-final (the Phase 2C model) is reproduced by scripts/predict_candidate_final.sh.
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}; [ -x "$PY" ] || PY=python3
OUT=${1:-outputs/candidate_v3}
START=$(date +%s)
"$PY" -m src.p3c_final_v3 --out "$OUT"
END=$(date +%s)
echo "predict.sh runtime: $((END - START)) s"
