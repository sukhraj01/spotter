"""C3: wall time and peak memory, parsed from the `/usr/bin/time -l` logs in reports/logs (macOS; maximum resident set size is in bytes)."""
import re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *
LOG = ROOT / "reports" / "logs"
def tl(name):
    s = (LOG / name).read_text(); m = re.search(r"([0-9.]+)\s+real\s+([0-9.]+)\s+user\s+([0-9.]+)\s+sys", s); r = re.search(r"(\d+)\s+maximum resident set size", s)
    return float(m.group(1)), float(m.group(2)), float(m.group(3)), int(r.group(1)) / 2 ** 20
rows = []
def add(what, log, note):
    real, user, sys_, rss = tl(log); rows.append(dict(entry=what, wall_seconds=real, user_seconds=user, sys_seconds=sys_, peak_rss_mb=rss, note=note))
add("scripts/p3c_predict.sh (candidate-v3 fast path)", "p3c_c3_predict_time.log", "single-threaded, 20 bagged partitions + weights + GBM correction; includes score.py")
s = (LOG / "p3c_c3_predict_time.log").read_text(); rows[-1]["note"] += f"; pipeline-internal runtime {float(re.search(r'candidate-v3 runtime ([0-9.]+)s', s).group(1)):.1f} s"
if (LOG / "p3c_c3_run_all_time.log").exists(): add("scripts/p3c_run_all.sh (Phase 3C pipeline from the Phase 0-3B caches)", "p3c_c3_run_all_time.log", "Parts A-D incl. the harness re-run of the shipped model, 54+ tests; reads reports/cache")
add("scripts/run_all.sh (original Phases 0-2C full reproduction, fresh clone + fresh venv)", "p3c_c3_legacy_run_all_fresh_clone.log", "run on the phase3c clone; regenerates candidate-final's outputs (byte-identical to the frozen ones) and runs pytest")
p = (LOG / "p3c_c3_legacy_predict_fresh_clone.log").read_text(); rows.append(dict(entry="scripts/predict.sh (candidate-final fast path, fresh clone)", wall_seconds=float(re.search(r"predict\.sh runtime: ([0-9]+) s", p).group(1)), user_seconds=float("nan"), sys_seconds=float("nan"), peak_rss_mb=float("nan"), note=f"final_model internal runtime {float(re.search(r'final_model runtime ([0-9.]+)s', p).group(1)):.1f} s"))
save(pd.DataFrame(rows).round(1), "p3c_c3_runtime")
