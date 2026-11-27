#!/bin/sh
# Replaces absolute paths of the machine that produced the logs by placeholders (<repo>, <home>), so the committed logs do not carry local directory names.
# Run at the end of scripts/run_all.sh (idempotent).
cd "$(dirname "$0")/.."
ROOT=$(pwd)
for f in reports/logs/*.log; do
  [ -f "$f" ] || continue
  # exact checkout path first, then any other checkout of the same project, then whatever remains under a home directory
  sed -i.bak -e "s|$ROOT|<repo>|g" -e 's|/Users/[^/ ]*/[^ ]*/freight-rate-[A-Za-z0-9_-]*|<repo>|g' -e 's|/Users/[^/ ]*|<home>|g' -e 's|/home/[^/ ]*|<home>|g' "$f" && rm -f "$f.bak"
done
echo "logs sanitised"
