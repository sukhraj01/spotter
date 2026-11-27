#!/bin/sh
# Creates data/ with the file names this repository (and the assessment README) use, from the folder that holds the ORIGINAL assessment files.
# The originals are hyphenated (train-test.csv, validation.csv, validation-predictions-template.csv, december-chart-inputs.csv); the code reads
# data/train_test.csv, data/validation.csv, data/validation_predictions_template.csv, data/december_chart_inputs.csv.
# Copies (never renames or modifies the originals), then checks sha256 against docs/data_checksums.sha256.
#   usage: sh scripts/setup_data.sh /path/to/folder/with/the/original/files
set -e
cd "$(dirname "$0")/.."
SRC=${1:?usage: sh scripts/setup_data.sh /path/to/folder/with/the/original/files}
mkdir -p data
for pair in train-test.csv:train_test.csv validation.csv:validation.csv validation-predictions-template.csv:validation_predictions_template.csv december-chart-inputs.csv:december_chart_inputs.csv; do
  from=${pair%%:*}; to=${pair##*:}
  if [ -f "$SRC/$from" ]; then cp "$SRC/$from" "data/$to"
  elif [ -f "$SRC/$to" ]; then cp "$SRC/$to" "data/$to"          # already underscored
  else echo "missing: $SRC/$from" >&2; exit 1; fi
done
if command -v sha256sum >/dev/null 2>&1; then SUM="sha256sum"; else SUM="shasum -a 256"; fi
$SUM data/*.csv
$SUM -c docs/data_checksums.sha256 && echo "data/ ready: all four files match the recorded checksums"
