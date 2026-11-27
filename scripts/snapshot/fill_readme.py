"""Fills scripts/snapshot/README_template.md from the tables (stdlib only). usage: fill_readme.py <template> <out> <python-version> <os> <arch>"""
import csv, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; TAB = ROOT / "reports" / "tables"
def rows(n): return list(csv.DictReader(open(TAB / f"{n}.csv")))
def one(n, **w):
    r = [x for x in rows(n) if all(x[k] == str(v) for k, v in w.items())]
    assert len(r) == 1, (n, w, len(r)); return r[0]
from decimal import Decimal, ROUND_HALF_UP
def hu(v, k, plus=False):
    """round once, half-up, from the unrounded cell"""
    s = format(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-k), rounding=ROUND_HALF_UP), f"{'+' if plus else ''}.{k}f"); return s
sc = {r["model"]: r for r in rows("p3f_headline_scores")}
d = one("p3f_headline_paired", model="candidate-v3", ref="B3", scope="mix", subset="all", metric="MAE")
sha = {l.split("  ")[1].strip(): l.split("  ")[0] for l in (ROOT / "docs" / "recorded_hashes.sha256").read_text().splitlines() if l.strip()}
fc = one("p3e_c4_fresh_clone", entry="scripts/run_all.sh (all phases, from the raw data)")
vals = {"v3_mix_mae": hu(sc['candidate-v3']['mix_MAE'], 2), "b3_mix_mae": hu(sc['B3']['mix_MAE'], 2), "mix_diff_ci": f"{hu(d['diff'], 2, True)} [{hu(d['lo'], 2, True)}, {hu(d['hi'], 2, True)}]",
        "sha_val": sha["candidate_v3/validation_predictions.csv"], "sha_dec": sha["candidate_v3/december_chart_inputs.csv"], "sha_png": sha["candidate_v3/scorer_results/candidate_december.png"], "sha_cf_val": sha["candidate/validation_predictions.csv"], "sha_cf_dec": sha["candidate/december_chart_inputs.csv"],
        "runall_h": f"{float(fc['wall_seconds']) / 3600:.1f}", "runall_s": f"{float(fc['wall_seconds']):,.0f}", "py": sys.argv[3], "os": sys.argv[4], "arch": sys.argv[5]}
env = [r for r in rows("p3k_environment_check") if not r["label"].startswith("tested stack")]
pys = sorted({".".join(r["python"].split(".")[:2]) for r in env}, key=lambda v: tuple(map(int, v.split("."))))
secs = [float(r["predict_seconds"]) for r in env]; maxd = max(max(float(r["val_max_abs_diff"]), float(r["dec_max_abs_diff"])) for r in env)
vals.update({"env_n": str(len(env)), "env_pythons": ", ".join(pys[:-1]) + " and " + pys[-1], "env_min_py": pys[0], "env_secs": f"{min(secs):.0f} to {max(secs):.0f}", "env_max_diff": f"{maxd:.2f}",
             "env_over_001": str(sum(int(r["val_rows_over_0.01"]) + int(r["dec_rows_over_0.01"]) for r in env)), "env_over_1": str(sum(int(r["val_rows_over_1"]) + int(r["dec_rows_over_1"]) for r in env))})
assert maxd == 0, "the README text says the older environments reproduced the recorded files exactly"
t = Path(sys.argv[1]).read_text()
for k, v in vals.items(): t = t.replace("{{" + k + "}}", v)
assert "{{" not in t, "unfilled placeholder"
Path(sys.argv[2]).write_text(t)
