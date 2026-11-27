"""Phase 3I: the data-findings tables behind report section 2 are internally consistent and agree with the older tables (tables only, no caches; one test reads data/ when present)."""
import csv, sys
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from _p3fcommon import table, cell, row


def kv(name, key): return float(row(name, key=key)["value"])


def test_rpm_table_covers_all_training_rows():
    assert sum(int(r["n"]) for r in table("p3i_rpm_equip_band")) == int(row("p3f_data_facts", key="n_train")["value"])
    assert len(table("p3i_rpm_equip_band")) == 18


def test_rate_per_mile_falls_with_distance_and_equipment_ordering():
    for eq in ("Dry Van", "Flatbed", "Reefer"):
        v = [float(r["median_rpm"]) for r in table("p3i_rpm_equip_band") if r["equipment"] == eq]
        assert all(a > b for a, b in zip(v, v[1:])), eq
    assert kv("p3i_regression", "flatbed_pct") < kv("p3i_regression", "reefer_pct")


def test_quadratic_term_is_real_but_small():
    assert kv("p3i_regression", "t_ld2") > 5 and kv("p3i_regression", "r2_quadratic") - kv("p3i_regression", "r2_linear") < 0.01
    assert kv("p3i_regression", "slope_p05") < kv("p3i_regression", "slope_p50") < kv("p3i_regression", "slope_p95")


def test_market_index_is_mostly_a_date_signal_and_validation_sits_below_training():
    assert 0.9 < kv("p3i_mi_summary", "train_between_date_share") < 1 and 0.8 < kv("p3i_mi_summary", "validation_between_date_share") < 1
    assert kv("p3i_mi_summary", "val_dates_below_train_mean") == kv("p3i_mi_summary", "validation_n_dates") == 61
    assert len([r for r in table("p3i_mi_daily") if r["file"] == "validation"]) == 61


def test_weekday_table_is_anchored_on_monday():
    r = table("p3i_weekday"); assert [x["weekday"] for x in r][:2] == ["Mon", "Tue"] and float(r[0]["rate_effect_pct_vs_mon"]) == 0.0
    assert max(float(x["rate_effect_pct_vs_mon"]) for x in r) < 5


def test_december_lane_matches_the_data_facts_and_the_lane_effect_table():
    assert kv("p3i_dec_lane_summary", "lane_rows") == float(row("p3f_data_facts", key="dec_lane_rows_train")["value"]) == sum(int(x["rows"]) for x in table("p3i_dec_lane"))
    assert int(row("p3f_b2_lane_effects", lane="Lexington->Fort Wayne")["n"]) == 32
    assert kv("p3i_dec_lane_summary", "n_lanes") == float(row("p3f_data_facts", key="n_lanes_train")["value"])


def test_shift_drivers_are_the_market_columns():
    u = {r["feature"]: float(r["auc_one_feature"]) for r in table("p3i_shift_univariate")}
    assert u["market_index"] > 0.7 and max(u["distance"], u["weight_abs"]) < 0.55


def test_raw_data_agrees_with_the_lane_table_when_data_is_present():
    f = ROOT / "data" / "train_test.csv"
    if not f.exists(): pytest.skip("data/train_test.csv not present (run scripts/setup_data.sh)")
    n = sum(1 for r in csv.DictReader(open(f)) if r["pickup"] == "Lexington" and r["delivery"] == "Fort Wayne")
    assert n == kv("p3i_dec_lane_summary", "lane_rows")
