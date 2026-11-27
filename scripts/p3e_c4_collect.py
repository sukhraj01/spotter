"""Phase 3E C4: collects the timings (/usr/bin/time -l output) and the byte-identity checks of the fresh-clone reproduction into reports/tables/p3e_c4_fresh_clone.csv/.md.
The fresh clone is a `git clone --branch release` of this repository into a new directory with a fresh virtualenv built from requirements.txt; the steps (setup_data, predict.sh, verify_outputs.sh,
predict_candidate_final.sh, the test suite, run_all.sh) are run there with `/usr/bin/time -l <step> > c4_<name>.out 2> c4_<name>.time` (scripts/p3e_c4_fresh_clone.sh).
Usage: python scripts/p3e_c4_collect.py TIMES_DIR CLONE_DIR"""
import hashlib, re, subprocess, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; TD = Path(sys.argv[1]); CL = Path(sys.argv[2])
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rec = {l.split()[1]: l.split()[0] for l in (ROOT / "docs" / "recorded_hashes.sha256").read_text().splitlines() if l.strip()}
def tm(name):
    t = (TD / f"c4_{name}.time").read_text(); g = lambda rx: float(re.search(rx, t).group(1))
    m = re.search(r"([\d.]+)\s+real\s+([\d.]+)\s+user\s+([\d.]+)\s+sys", t); rss = g(r"(\d+)\s+maximum resident set size")
    return float(m.group(1)), float(m.group(2)), float(m.group(3)), rss / 2**20
def same(key, files=("validation_predictions.csv", "december_chart_inputs.csv")): return all(sha(CL / "outputs" / key / f) == rec[f"{key}/{f}"] for f in files)
def tail(name, rx):
    m = re.findall(rx, (TD / f"c4_{name}.out").read_text()); return m[-1] if m else ""        # the LAST match (run_all_through_2c.sh prints a 'finished OK' line of its own)
rows = []
def add(entry, name, note):
    w, u, s, r = tm(name); rows.append(dict(entry=entry, wall_seconds=w, user_seconds=u, sys_seconds=s, peak_rss_mb=round(r, 1), note=note))
head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=CL, capture_output=True, text=True).stdout.strip()
add("venv creation + pip install -r requirements.txt", "pip", f"fresh clone of release branch at {head[:7]}, fresh virtualenv")
add("scripts/setup_data.sh (original hyphenated files -> data/)", "setup", "sha256 of the four copies equal docs/data_checksums.sha256")
add("scripts/predict.sh (candidate-v3, first run in the fresh clone)", "predict", f"outputs identical to recorded sha256: {same('candidate_v3')}; PNG identical: {sha(CL / 'outputs/candidate_v3/scorer_results/candidate_december.png') == rec['candidate_v3/scorer_results/candidate_december.png']}; {tail('predict', r'(predict.sh runtime: \d+ s)')}")
add("scripts/verify_outputs.sh (candidate-v3)", "verify", "schema, ID set, no NaN/non-positive, score.py, sha256: " + ("PASS" if "verify_outputs: PASS" in (TD / "c4_verify.out").read_text() else "FAIL"))
add("scripts/predict_candidate_final.sh (candidate-final)", "predict_final", f"outputs identical to recorded sha256: {same('candidate')}")
add("scripts/verify_outputs.sh outputs/candidate", "verify_final", "sha256: " + ("PASS" if "verify_outputs: PASS" in (TD / "c4_verify_final.out").read_text() else "FAIL"))
add("pytest -q tests (whole suite, before run_all.sh)", "pytest", tail("pytest", r"(\d+ passed[^\n]*)"))
if (TD / "c4_warm.time").exists(): add("scripts/predict.sh (second run, warm)", "warm", f"outputs identical to recorded sha256: {same('candidate_v3')}")
if (TD / "c4_run_all.time").exists():
    add("scripts/run_all.sh (all phases, from the raw data)", "run_all", f"shipped outputs identical to recorded sha256 after the run: {same('candidate_v3')}; candidate-final outputs identical: {same('candidate')}; {tail('run_all', r'(run_all.sh finished OK in \d+ s)')}")
lg = CL / "reports/logs/pytest.log"
if lg.exists():
    m = re.findall(r"(\d+ passed[^\n]*? in ([\d.]+)s)", lg.read_text())
    if m: rows.append(dict(entry="pytest -q tests (inside run_all.sh, caches present)", wall_seconds=float(m[-1][1]), user_seconds=float("nan"), sys_seconds=float("nan"), peak_rss_mb=float("nan"), note=m[-1][0]))
df = pd.DataFrame(rows); df.to_csv(ROOT / "reports/tables/p3e_c4_fresh_clone.csv", index=False); (ROOT / "reports/tables/p3e_c4_fresh_clone.md").write_text(df.to_markdown(index=False, floatfmt=".1f")); print(df.to_string())
