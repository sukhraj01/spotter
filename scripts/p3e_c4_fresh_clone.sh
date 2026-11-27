#!/bin/sh
# C4: reproduction from a FRESH CLONE of the release branch with a FRESH virtualenv built from requirements.txt: setup_data, predict.sh (cold, then warm), verify_outputs.sh,
# predict_candidate_final.sh, the whole test suite, then the full run_all.sh. Every step is timed with `/usr/bin/time -l`; results are collected by scripts/p3e_c4_collect.py.
#   usage: sh scripts/p3e_c4_fresh_clone.sh <path of this repository> <new clone directory> <directory for the time files> <folder with the original data files>
set -u
REPO=$1; D=$2; TD=$3; DATA=$4
mkdir -p "$TD"; rm -rf "$D"; git clone -q --branch release "$REPO" "$D" || exit 1
cd "$D"; echo "clone HEAD $(git rev-parse HEAD)" > "$TD/c4_steps.log"
T() { name=$1; shift; /usr/bin/time -l "$@" > "$TD/c4_$name.out" 2> "$TD/c4_$name.time"; echo "$name exit $?" >> "$TD/c4_steps.log"; }
T venv python3 -m venv .venv
T pip .venv/bin/pip install -q -r requirements.txt
T setup sh scripts/setup_data.sh "$DATA"
T predict sh scripts/predict.sh
T verify sh scripts/verify_outputs.sh
T warm sh scripts/predict.sh
T predict_final sh scripts/predict_candidate_final.sh
T verify_final sh scripts/verify_outputs.sh outputs/candidate
T pytest .venv/bin/python -m pytest -q tests
echo "predict+tests done $(date)" >> "$TD/c4_steps.log"
T run_all sh scripts/run_all.sh
echo "ALL DONE $(date)" >> "$TD/c4_steps.log"
