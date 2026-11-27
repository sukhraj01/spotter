#!/bin/sh
# Checks the shipped predictions: 12,000-row schema, ID set equal to the template's, no NaN / non-positive values, the 31-row December file, the official scorer
# (score.py) on the outputs, and the outputs against the values recorded in docs/recorded_hashes.sha256.
#   usage: sh scripts/verify_outputs.sh [OUT_DIR]        (default outputs/candidate_v3, i.e. what scripts/predict.sh writes)
# HARD checks (FAIL on any miss, on every environment): schema, IDs, finite and positive values, score.py validation, and the outputs themselves:
#   - on the tested stack (Python 3.14.0 with requirements.txt) the sha256 of the two CSV files equals the recorded value (byte-identical);
#   - on another stack (older Python, requirements-compat.txt) a sha256 difference is NOT a failure by itself: the files are compared with the reference copies in
#     docs/reference_outputs/ and the check PASSES, with an explicit notice, when max |difference| <= TOL_MAX and mean |difference| <= TOL_MEAN dollars per row.
#     Tolerance: TOL_MAX = 1.00 and TOL_MEAN = 0.05 (docs/p3k_environment_check.md): the measured difference on every tested older stack (Python 3.9 to 3.11, newest and oldest
#     allowed package versions, same machine) was 0.00; the tolerance is two orders of magnitude below the model's error scale (MAE about $97 per load, mean rate about $2,360),
#     so it cannot hide a model change, and far above floating-point rounding (the files hold cents).
# INFORMATIONAL: the sha256 of the December chart PNG (it depends on the matplotlib and font build). Instead it is checked that the chart INPUTS (december_chart_inputs.csv) match
#   and that score.py created a valid PNG.
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}; [ -x "$PY" ] || PY=python3
OUT=${1:-outputs/candidate_v3}
TOL_MAX=${TOL_MAX:-1.00}; TOL_MEAN=${TOL_MEAN:-0.05}
"$PY" - "$OUT" <<'PYEOF'
import sys, numpy as np, pandas as pd
out = sys.argv[1]
v = pd.read_csv(f"{out}/validation_predictions.csv"); t = pd.read_csv("data/validation_predictions_template.csv"); va = pd.read_csv("data/validation.csv")
d = pd.read_csv(f"{out}/december_chart_inputs.csv"); dt = pd.read_csv("data/december_chart_inputs.csv")
assert list(v.columns) == list(t.columns) == ["load_id", "predicted_rate"], v.columns
assert len(v) == 12000, len(v)
assert v.load_id.is_unique and set(v.load_id) == set(t.load_id) == set(va.load_id) and list(v.load_id) == list(t.load_id), "ID set / order"
assert v.predicted_rate.notna().all() and np.isfinite(v.predicted_rate).all() and (v.predicted_rate > 0).all(), "NaN or non-positive"
assert list(d.columns) == list(dt.columns) and len(d) == len(dt) == 31 and d.predicted_rate.notna().all() and (d.predicted_rate > 0).all(), "december file"
print(f"schema OK: {len(v)} validation rows, IDs match the template; {len(d)} December rows; min {v.predicted_rate.min():.2f} max {v.predicted_rate.max():.2f}; no NaN, none <= 0")
PYEOF
TMP=$(mktemp -d)
"$PY" score.py --predictions "$OUT/validation_predictions.csv" --december-predictions "$OUT/december_chart_inputs.csv" --output-dir "$TMP"
if command -v sha256sum >/dev/null 2>&1; then SUM="sha256sum"; else SUM="shasum -a 256"; fi
case "$OUT" in outputs/candidate_v3|outputs/candidate_v3/) KEY=candidate_v3;; outputs/candidate|outputs/candidate/) KEY=candidate;; *) KEY=candidate_v3;; esac
FAIL=0; EXACT=1
for f in validation_predictions.csv december_chart_inputs.csv; do
  want=$(grep " $KEY/$f\$" docs/recorded_hashes.sha256 | cut -d' ' -f1); got=$($SUM "$OUT/$f" | cut -d' ' -f1)
  if [ "$want" = "$got" ]; then echo "sha256 OK   $f ($KEY)"; else echo "sha256 DIFF $f ($KEY): recorded $want, got $got"; EXACT=0; fi
done
if [ $EXACT -eq 0 ]; then
  REF=docs/reference_outputs/$KEY
  if [ ! -f "$REF/validation_predictions.csv" ] || [ ! -f "$REF/december_chart_inputs.csv" ]; then
    echo "no reference copies in $REF to compare with: the sha256 difference is a FAILURE"; FAIL=1
  else
    "$PY" - "$OUT" "$REF" "$TOL_MAX" "$TOL_MEAN" "$SUM" <<'PYEOF' || FAIL=1
import hashlib, sys, numpy as np, pandas as pd
out, ref, tmax, tmean = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]); key = ref.rstrip("/").split("/")[-1]
rec = {l.split()[1].lstrip("*"): l.split()[0] for l in open("docs/recorded_hashes.sha256") if len(l.split()) == 2}
ok = True
for f in ("validation_predictions.csv", "december_chart_inputs.csv"):      # the reference copies must themselves be the recorded files
    h = hashlib.sha256(open(f"{ref}/{f}", "rb").read()).hexdigest()
    if h != rec.get(f"{key}/{f}"): print(f"reference copy {ref}/{f} does not match its recorded sha256: cannot be used"); ok = False
if not ok: sys.exit(1)
print("")
for f in ("validation_predictions.csv", "december_chart_inputs.csv"):
    a = pd.read_csv(f"{out}/{f}"); b = pd.read_csv(f"{ref}/{f}")
    if len(a) != len(b) or list(a.columns) != list(b.columns): print(f"{f}: shape differs from the recorded output"); ok = False; continue
    for c in [c for c in a.columns if c not in ("predicted_rate", "pickup", "delivery", "equipment", "date")]:
        if not (a[c] == b[c]).all(): print(f"{f}: column {c} differs from the recorded output"); ok = False
    dd = (a.predicted_rate - b.predicted_rate).abs()
    good = dd.max() <= tmax and dd.mean() <= tmean
    print(f"{f}: max |difference| to the recorded output ${dd.max():.4f}, mean ${dd.mean():.6f}, rows differing by more than $0.01: {int((dd > 0.01).sum())}, by more than $1: {int((dd > 1).sum())} "
          f"(tolerance: max <= ${tmax:.2f}, mean <= ${tmean:.2f}) -> {'within tolerance' if good else 'OUTSIDE TOLERANCE'}")
    ok = ok and good
if ok:
    print("NOTICE: this environment differs from the tested stack (Python 3.14.0 with requirements.txt): the outputs are not byte-identical to the recorded files but are within the stated tolerance.")
sys.exit(0 if ok else 1)
PYEOF
  fi
else
  echo "both CSV files are byte-identical to the recorded outputs (recorded on Python 3.14.0 with requirements.txt; running here: Python $("$PY" -c 'import platform; print(platform.python_version())'))"
fi
# the chart PNG: informational hash; the chart inputs were compared above, and score.py must have created a valid PNG
if [ -f "$TMP/candidate_december.png" ] && [ "$(head -c 4 "$TMP/candidate_december.png" | od -An -tx1 | tr -d ' \n')" = "89504e47" ] && [ "$(wc -c < "$TMP/candidate_december.png")" -gt 1000 ]; then
  echo "chart OK    score.py created candidate_december.png ($(wc -c < "$TMP/candidate_december.png" | tr -d ' ') bytes) from the verified chart inputs"
else echo "chart FAIL  score.py did not create a valid candidate_december.png"; FAIL=1; fi
if [ -f "$TMP/candidate_december.png" ]; then
  want=$(grep " $KEY/scorer_results/candidate_december.png\$" docs/recorded_hashes.sha256 | cut -d' ' -f1); got=$($SUM "$TMP/candidate_december.png" | cut -d' ' -f1)
  if [ "$want" = "$got" ]; then echo "info        candidate_december.png sha256 equals the recorded value"; else echo "info        candidate_december.png sha256 differs from the recorded value (informational only: PNG bytes depend on the matplotlib and font build; the recorded value holds on the tested stack only)"; fi
fi
rm -rf "$TMP"
[ $FAIL -eq 0 ] && echo "verify_outputs: PASS" || { echo "verify_outputs: FAIL"; exit 1; }
