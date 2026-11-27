"""Phase 3F: raw-data facts the report quotes, computed from data/*.csv (never typed): row counts, date ranges, outlier counts, city / lane counts, validation composition.
Writes reports/tables/p3f_data_facts.csv (key,value,note)."""
from _common import *
from src.clean import clean
from src.io import load_train, load_validation, load_december
tr = clean(load_train()); va = clean(load_validation()); dc = load_december()
rpm = tr.posted_rate / tr.distance; cs_tr = set(tr.pickup) | set(tr.delivery); cs_va = set(va.pickup) | set(va.delivery); new = sorted(cs_va - cs_tr)
touch = (va.pickup.isin(new) | va.delivery.isin(new))
lanes_tr = set(tr.pickup + "->" + tr.delivery); unseen_lane = ~(va.pickup + "->" + va.delivery).isin(lanes_tr)
rows = [("n_train", len(tr), "rows of train_test.csv"), ("n_val", len(va), "rows of validation.csv"), ("n_dec", len(dc), "rows of december_chart_inputs.csv"),
        ("train_first", str(tr.date.min().date()), "first labelled date"), ("train_last", str(tr.date.max().date()), "last labelled date"),
        ("val_first", str(va.date.min().date()), "first validation date"), ("val_last", str(va.date.max().date()), "last validation date"),
        ("val_nov_rows", int((va.date.dt.month == 11).sum()), "validation rows dated November"), ("val_dec_rows", int((va.date.dt.month == 12).sum()), "validation rows dated December"),
        ("dec_first", str(pd.to_datetime(dc.date).min().date()) if "date" in dc else "", "first December chart date"), ("dec_last", str(pd.to_datetime(dc.date).max().date()) if "date" in dc else "", "last December chart date"),
        ("n_outliers", int((rpm > 4).sum()), "training rows with posted_rate / distance > 4"), ("outlier_share_pct", 100 * float((rpm > 4).mean()), "percent of training rows"),
        ("n_cities_train", len(cs_tr), "cities appearing in training (pickup or delivery)"), ("n_new_cities", len(new), "validation cities absent from training"), ("new_cities", ", ".join(new), "names"),
        ("n_val_touching_new", int(touch.sum()), "validation rows with a new city at either end"), ("new_city_share_pct", 100 * float(touch.mean()), "percent of validation rows"),
        ("n_lanes_train", len(lanes_tr), "distinct lanes in training"), ("val_unseen_lane_pct", 100 * float(unseen_lane.mean()), "percent of validation rows on a lane absent from training"),
        ("train_month_rows_min", int(tr.groupby(tr.date.dt.month).size().min()), "fewest training rows in a month"), ("train_month_rows_max", int(tr.groupby(tr.date.dt.month).size().max()), "most training rows in a month"),
        ("dec_lane_rows_train", int(((tr.pickup == "Lexington") & (tr.delivery == "Fort Wayne")).sum()), "training rows on the December chart lane")]
from src.split import ORIGINS, fold_test_range, rolling_split
from src.harness import master
M = master()
for k, o in ORIGINS.items():
    a, b = rolling_split(M, o); rows += [(f"{k}_origin", str(o.date()), f"origin {k}"), (f"{k}_test_end", str(fold_test_range(o)[1].date()), f"last test day of {k}"), (f"{k}_train_rows", len(a), f"training rows before {k}"), (f"{k}_test_rows", len(b), f"test rows of {k}")]
save(pd.DataFrame(rows, columns=["key", "value", "note"]), "p3f_data_facts")
