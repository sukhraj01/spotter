#!/bin/sh
# Kept for the Phase 3C pipeline (scripts/p3c_run_all.sh): identical to scripts/predict.sh.
exec sh "$(dirname "$0")/predict.sh" "$@"
