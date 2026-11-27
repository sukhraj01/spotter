"""Phase 3H: one rounding rule (half-up, once, from the unrounded cell). Tables only; no caches needed."""
import csv, json, sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from _p3fcommon import table, cell

def hu(v, k): return format(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-k), rounding=ROUND_HALF_UP), f".{k}f")


def test_headline_tables_are_stored_unrounded():
    """The common-scope MAE of the shipped model is 96.48548...: half-up at two decimals is 96.49 (the 3-decimal cell 96.485 would be a second rounding and float-format to 96.48)."""
    v = cell("p3f_headline_scores", "common_MAE", model="candidate-v3")
    assert abs(v - 96.48547766) < 1e-6 and hu(v, 2) == "96.49"
    assert hu(cell("p3f_headline_scores", "new_MAE", model="B3"), 2) == "116.59"          # unrounded 116.5947, not 116.60
    assert hu(cell("p3f_headline_paired", "lo", model="candidate-v3", ref="B3", scope="common", subset="all", metric="MAE"), 2) == "-22.56"


def test_precise_overlay_is_consistent_with_the_stored_cells():
    cells = json.load(open(ROOT / "reports" / "tables" / "p3h_precise_cells.json"))
    assert cells
    for c in cells:
        raw = [r for r in csv.DictReader(open(ROOT / "reports" / "tables" / f"{c['table']}.csv")) if all(str(r.get(k)) == str(v) or abs(float(r.get(k, "nan")) - float(v)) < 1e-9 if str(v).replace(".", "", 1).replace("-", "", 1).isdigit() else str(r.get(k)) == str(v) for k, v in c["where"].items())]
        assert len(raw) == 1, c
        assert abs(float(raw[0][c["col"]]) - c["value"]) < 6e-4, c                    # the stored 3-decimal cell is the rounding of the unrounded value
    assert hu(cell("p3f_b1_random_vs_forward", "estimate", scope="pooled", contrast="MAE final_random"), 2) == "116.82"   # stored cell 116.825, unrounded 116.8245


def test_report_manifest_has_no_double_rounded_headline_numbers():
    texts = {r["text"] for r in csv.DictReader(open(ROOT / "reports" / "tables" / "p3f_numbers_manifest.csv"))}
    assert "96.49" in texts and "116.82" in texts
    assert "96.48" not in texts and "116.83" not in texts
