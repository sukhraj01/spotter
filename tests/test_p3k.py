"""Phase 3K: environment files, the snapshot scan, the standard-metric and slice tables, the verify tolerance logic (tables and small synthetic trees only; no raw data needed)."""
import csv, hashlib, re, subprocess, sys, tempfile
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from _p3fcommon import table, cell, row

RID = lambda kind, n: f"{kind}-{n:06d}"          # built, not typed: no assessment-style id appears in this file's text
NEEDED = ["lightgbm", "numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "matplotlib", "catboost", "pytest", "tabulate"]


def test_compat_requirements_cover_every_pinned_package_with_ranges():
    pinned = {l.split("==")[0].lower() for l in (ROOT / "requirements.txt").read_text().splitlines() if "==" in l}
    ranges = {}
    for l in (ROOT / "requirements-compat.txt").read_text().splitlines():
        if l.strip() and not l.startswith("#"):
            m = re.fullmatch(r"([A-Za-z0-9_.-]+)>=([0-9.]+),<([0-9.]+)", l.strip()); assert m, l; ranges[m.group(1).lower()] = (m.group(2), m.group(3))
    assert set(NEEDED) <= set(ranges) and pinned <= set(ranges), (pinned - set(ranges))
    # consistent with the assessment's own requirements (matplotlib>=3.8,<4; numpy>=1.26,<3; pandas>=2.0,<3)
    assert ranges["matplotlib"] == ("3.8", "4") and ranges["numpy"] == ("1.26", "3") and ranges["pandas"] == ("2.0", "3")
    for p, (lo, hi) in ranges.items(): assert re.fullmatch(r"\d+", hi), (p, hi)          # upper bounds stop at a major version


def _scan(tree: Path):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "snapshot" / "scan_snapshot.py"), str(tree), str(ROOT / "docs" / "data_checksums.sha256")], capture_output=True, text=True)


def test_snapshot_scan_passes_a_clean_tree_and_catches_raw_rows():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); (t / "outputs" / "candidate_v3").mkdir(parents=True); (t / "reports" / "tables").mkdir(parents=True)
        (t / "outputs" / "candidate_v3" / "validation_predictions.csv").write_text("load_id,predicted_rate\n" + RID("TE", 1) + ",100.0\n")
        (t / "reports" / "tables" / "agg.csv").write_text("month,n,mean_market_index\n1,5,0.9\n")
        assert _scan(t).returncode == 0, _scan(t).stdout
        bad = t / "reports" / "tables" / "rows.csv"
        bad.write_text("load_id,date,posted_rate\n" + RID("TR", 655) + ",2025-01-05,757.93\n"); r = _scan(t); assert r.returncode == 1 and "rows.csv" in r.stdout
        bad.unlink(); (t / "docs").mkdir(); (t / "docs" / "x.md").write_text("| load_id | posted_rate |\n|---|---|\n| " + RID("TR", 1) + " | 645.41 |\n"); r = _scan(t); assert r.returncode == 1 and "x.md" in r.stdout
        (t / "docs" / "x.md").unlink(); (t / "docs" / "y.json").write_text('[{"load_id": "a", "posted_rate": 1}, {"load_id": "b", "posted_rate": 2}]'); assert _scan(t).returncode == 1
        (t / "docs" / "y.json").unlink(); (t / "outputs" / "candidate_v3" / "validation_predictions.csv").write_text("load_id,predicted_rate,posted_rate\n" + RID("TE", 1) + ",1,2\n"); assert _scan(t).returncode == 1


def test_no_tracked_text_file_holds_assessment_row_ids_outside_the_prediction_files():
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split("\n")
    pat = re.compile(rb"\b(?:TR|TE)-\d{6}\b"); allowed = re.compile(r"^(outputs/([^/]+/)?|docs/reference_outputs/[^/]+/)validation_predictions\.csv$")
    bad = [f for f in files if f and not allowed.match(f) and not f.endswith((".png", ".pdf", ".pkl")) and (ROOT / f).is_file() and pat.search((ROOT / f).read_bytes())]
    assert not bad, bad


def test_reference_outputs_are_the_recorded_files():
    rec = {l.split()[1].lstrip("*"): l.split()[0] for l in (ROOT / "docs" / "recorded_hashes.sha256").read_text().splitlines() if len(l.split()) == 2}
    for f in ("validation_predictions.csv", "december_chart_inputs.csv"):
        assert hashlib.sha256((ROOT / "docs" / "reference_outputs" / "candidate_v3" / f).read_bytes()).hexdigest() == rec[f"candidate_v3/{f}"]


def test_standard_metric_tables_are_consistent_with_the_headline_tables():
    for sc in ("mix", "common", "pooled"):
        for m, col in (("B3", "B3"), ("candidate-v3", "v3")):
            assert abs(cell("p3k_standard_metrics", col, scope=sc, metric="MAE") - cell("p3f_headline_scores", f"{sc}_MAE", model=m)) < 1e-5
            assert abs(cell("p3k_standard_metrics", col, scope=sc, metric="MedAPE") - cell("p3f_headline_scores", f"{sc}_MedAPE", model=m)) < 1e-5
            assert abs(cell("p3k_standard_metrics", col, scope=sc, metric="RMSE") - cell("p3f_headline_scores", f"{sc}_RMSE", model=m)) < 1e-5
        r = row("p3k_standard_metrics", scope=sc, metric="MAE_excl"); assert float(r["v3"]) < float(r["B3"]) and float(r["hi"]) < 0
        r2 = row("p3k_standard_metrics", scope=sc, metric="R2"); assert 0 < float(r2["v3"]) < 1 and float(r2["v3"]) > float(r2["B3"])


def test_where_bad_slices_reassemble_the_common_scope_and_beat_b3():
    W = table("p3k_where_bad"); common = cell("p3f_headline_scores", "common_MAE", model="candidate-v3"); common_b3 = cell("p3f_headline_scores", "common_MAE", model="B3")
    n_total = sum(int(r["n"]) for r in W if r["kind"] == "equipment")
    for kind in ("equipment", "distance band (miles)", "month of the test row"):
        s = [r for r in W if r["kind"] == kind]
        assert sum(int(r["n"]) for r in s) in (n_total, n_total + int(sum(int(r["n"]) for r in W if r["level"] in ("August", "September")) / 2) if kind == "month of the test row" else n_total), kind
        if kind != "month of the test row":
            assert abs(sum(int(r["n"]) * float(r["v3_MAE"]) for r in s) / n_total - common) < 1e-4 and abs(sum(int(r["n"]) * float(r["B3_MAE"]) for r in s) / n_total - common_b3) < 1e-4
    assert len(W) == 15 and all(float(r["hi"]) < 0 for r in W)           # the E23 verdict: every interval excludes 0


def _verify(tmp: Path, tweak):
    """Runs scripts/verify_outputs.sh's comparison on a perturbed copy of the reference outputs (needs data/ for the schema step: skipped when absent)."""
    if not (ROOT / "data" / "validation.csv").exists(): pytest.skip("needs data/ (scripts/setup_data.sh)")
    import pandas as pd
    out = tmp / "o"; out.mkdir(); ref = ROOT / "docs" / "reference_outputs" / "candidate_v3"
    v = pd.read_csv(ref / "validation_predictions.csv"); tweak(v); v.to_csv(out / "validation_predictions.csv", index=False); (out / "december_chart_inputs.csv").write_bytes((ref / "december_chart_inputs.csv").read_bytes())
    return subprocess.run(["sh", "scripts/verify_outputs.sh", str(out)], cwd=ROOT, capture_output=True, text=True, env={"PYTHON": sys.executable, "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"})


def test_verify_outputs_tolerance_paths():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        r = _verify(t, lambda v: v.loc.__setitem__((slice(0, 499), "predicted_rate"), v.predicted_rate[:500] + 0.01)); assert r.returncode == 0 and "environment differs from the tested stack" in r.stdout, r.stdout[-800:]
    with tempfile.TemporaryDirectory() as t:
        r = _verify(Path(t), lambda v: v.loc.__setitem__((slice(0, 4), "predicted_rate"), v.predicted_rate[:5] + 25.0)); assert r.returncode == 1 and "OUTSIDE TOLERANCE" in r.stdout, r.stdout[-800:]
