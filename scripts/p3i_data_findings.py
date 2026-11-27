"""Phase 3I: the exploratory findings the assessment brief asks for ("key findings from exploring the data"), computed from the RAW data files only.
No model from src/ is fitted and nothing shipped changes: this reads data/train_test.csv, data/validation.csv and data/december_chart_inputs.csv, applies src/clean.py
(the same flag-based cleaning the model uses) and writes full-precision tables to reports/tables/p3i_*.csv (values are stored unrounded: scripts/build_report.py rounds once, half-up).
    python scripts/p3i_data_findings.py
Tables:
  p3i_rpm_equip_band        rate per mile (posted_rate / distance): count, median, mean by equipment x distance band, all 48,000 training rows
  p3l_rpm_band_distance     median distance of the same equipment x band cells (Phase 3L, for the log-log figure)
  p3i_regression            key,value: OLS of log rate on log distance (+ squared log distance), equipment, weight; label outliers (rate per mile > 4) excluded, as stated in the report
  p3i_loglog_bins           20 distance-quantile bins: mean log distance, mean equipment-adjusted log rate, and both fits (for the figure)
  p3i_weekday               weekday effect on the rate (OLS with calendar-week fixed effects, HC1 intervals) and weekday deviation of the daily market_index, training and validation
  p3i_mi_daily              daily mean market_index per file
  p3i_mi_summary            key,value: between-date variance share of market_index and daily ranges, training and validation
  p3i_shift_univariate      train-vs-validation AUC of each single numeric feature (a rank statistic: 0.5 = same distribution)
  p3i_dec_lane              training rows on the December chart lane, by month (all equipment and Dry Van)
  p3i_dec_lane_summary      key,value: the lane's rows against the distribution of lane sizes
  p3i_flags                 key,value: share of rows with at least one weight flag (negative, capped, missing), training and validation
"""
import csv, sys
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.clean import clean
TAB = ROOT / "reports" / "tables"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
BANDS = [(0, 300, "up to 300"), (300, 500, "300-500"), (500, 800, "500-800"), (800, 1200, "800-1,200"), (1200, 2000, "1,200-2,000"), (2000, 1e9, "over 2,000")]

def write(name, rows, cols):
    with open(TAB / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in rows: w.writerow([repr(float(v)) if isinstance(v, (float, np.floating)) else v for v in r])

def kv(name, items): write(name, [(k, v, n) for k, v, n in items], ["key", "value", "note"])

tr = clean(pd.read_csv(ROOT / "data" / "train_test.csv", parse_dates=["date"])); va = clean(pd.read_csv(ROOT / "data" / "validation.csv", parse_dates=["date"]))
dec = pd.read_csv(ROOT / "data" / "december_chart_inputs.csv")
tr["rpm"] = tr.posted_rate / tr.distance

# ---------------------------------------------------------------- 1. rate per mile by equipment and distance band
rows = []
for eq in sorted(tr.equipment.unique()):
    for lo, hi, lab in BANDS:
        s = tr[(tr.equipment == eq) & (tr.distance > lo) & (tr.distance <= hi)].rpm
        rows.append((eq, lab, len(s), s.median(), s.mean()))
write("p3i_rpm_equip_band", rows, ["equipment", "band_miles", "n", "median_rpm", "mean_rpm"])
# Phase 3L: median distance of the same cells, so that the log-log figure on page 2 of the report places each band at its true median distance
write("p3l_rpm_band_distance", [(eq, lab, tr[(tr.equipment == eq) & (tr.distance > lo) & (tr.distance <= hi)].distance.median()) for eq in sorted(tr.equipment.unique()) for lo, hi, lab in BANDS], ["equipment", "band_miles", "median_distance"])

# ---------------------------------------------------------------- 2. log-log shape (label outliers excluded; same rule as the report's outlier definition)
d = tr[tr.rpm <= 4].copy(); n_used = len(d)
d["ly"] = np.log(d.posted_rate); d["ld"] = np.log(d.distance); ldm = d.ld.mean(); d["ld2"] = (d.ld - ldm) ** 2
d["w"] = d.weight_abs.fillna(d.weight_abs.median()) / 1e4
m1 = smf.ols("ly ~ ld + C(equipment) + w", d).fit(); m2 = smf.ols("ly ~ ld + ld2 + C(equipment) + w", d).fit(cov_type="HC1")
slope = lambda q: m2.params["ld"] + 2 * m2.params["ld2"] * (np.log(np.quantile(d.distance, q)) - ldm)
vdv = tr[tr.equipment == "Dry Van"]
med = lambda lo, hi: vdv[(vdv.distance > lo) & (vdv.distance <= hi)].rpm.median()
kv("p3i_regression", [
    ("n_rows", n_used, "training rows with rate per mile <= 4 (label outliers excluded)"),
    ("r2_linear", m1.rsquared, "log rate ~ log distance + equipment + weight"),
    ("r2_quadratic", m2.rsquared, "same plus squared log distance"),
    ("elasticity_linear", m1.params["ld"], "coefficient of log distance, linear model"),
    ("b_ld2", m2.params["ld2"], "coefficient of squared (centred) log distance"),
    ("t_ld2", m2.tvalues["ld2"], "HC1 t statistic of the squared term"),
    ("slope_p05", slope(0.05), "local slope of log rate on log distance at the 5th percentile distance"),
    ("slope_p50", slope(0.50), "same at the median distance"),
    ("slope_p95", slope(0.95), "same at the 95th percentile distance"),
    ("dist_p05", float(np.quantile(d.distance, 0.05)), "5th percentile distance, miles"),
    ("dist_p95", float(np.quantile(d.distance, 0.95)), "95th percentile distance, miles"),
    ("flatbed_pct", 100 * (np.exp(m1.params["C(equipment)[T.Flatbed]"]) - 1), "Flatbed premium over Dry Van at equal distance and weight, percent"),
    ("reefer_pct", 100 * (np.exp(m1.params["C(equipment)[T.Reefer]"]) - 1), "Reefer premium over Dry Van, percent"),
    ("weight_pct_per_10k", 100 * (np.exp(m1.params["w"]) - 1), "rate change per 10,000 lb of weight, percent"),
    ("dryvan_rpm_short_over_long", med(0, 300) / med(2000, 1e9), "Dry Van median rate per mile, up to 300 miles divided by over 2,000 miles"),
])
# binned points for the figure: equipment-adjusted log rate against log distance in 20 quantile bins, with both fitted curves
adj = d.ly - m1.params["C(equipment)[T.Flatbed]"] * (d.equipment == "Flatbed") - m1.params["C(equipment)[T.Reefer]"] * (d.equipment == "Reefer") - m1.params["w"] * d.w
bins = pd.qcut(d.ld, 20, labels=False, duplicates="drop"); rows = []
b0 = adj.groupby(bins).mean(); x0 = d.ld.groupby(bins).mean()
lin = smf.ols("adj ~ ld", d.assign(adj=adj)).fit(); quad = smf.ols("adj ~ ld + ld2", d.assign(adj=adj)).fit()
for b in sorted(b0.index): rows.append((int(b), x0[b], b0[b], lin.params["Intercept"] + lin.params["ld"] * x0[b], quad.params["Intercept"] + quad.params["ld"] * x0[b] + quad.params["ld2"] * (x0[b] - ldm) ** 2))
write("p3i_loglog_bins", rows, ["bin", "mean_log_distance", "mean_adj_log_rate", "linear_fit", "quadratic_fit"])

# ---------------------------------------------------------------- 3. weekly pattern of the rate and of market_index
d["wk"] = d.date.dt.to_period("W").astype(str); d["dow"] = d.date.dt.dayofweek
mw = smf.ols("ly ~ ld + ld2 + C(equipment) + w + C(wk) + C(dow)", d).fit(cov_type="HC1")
def mi_dev(frame):
    x = frame.dropna(subset=["market_index"]).groupby("date").market_index.mean().to_frame("mi"); x["wk"] = x.index.to_period("W").astype(str)
    full = x.groupby("wk").mi.transform("size") == 7                                        # complete Monday-Sunday weeks only
    x = x[full]; x["dev"] = x.mi - x.groupby("wk").mi.transform("mean"); return x.groupby(x.index.dayofweek).dev.mean(), int(x.wk.nunique())
dt_, nwt = mi_dev(tr); dv_, nwv = mi_dev(va); rows = []
for k in range(7):
    if k == 0: b = se = lo = hi = 0.0
    else:
        b = mw.params[f"C(dow)[T.{k}]"]; se = mw.bse[f"C(dow)[T.{k}]"]; lo, hi = b - 1.96 * se, b + 1.96 * se
    rows.append((DAYS[k], k, 100 * (np.exp(b) - 1), 100 * (np.exp(lo) - 1), 100 * (np.exp(hi) - 1), dt_[k], dv_[k], nwt, nwv))
write("p3i_weekday", rows, ["weekday", "dow", "rate_effect_pct_vs_mon", "lo", "hi", "mi_dev_train", "mi_dev_val", "mi_weeks_train", "mi_weeks_val"])

# ---------------------------------------------------------------- 4. market_index by date, train vs validation
rows = []; summ = []
for name, f in (("train", tr), ("validation", va)):
    x = f.dropna(subset=["market_index"]); g = x.groupby("date").market_index
    for dt, m, n in zip(g.mean().index, g.mean().values, g.size().values): rows.append((name, dt.date().isoformat(), m, n))
    dm = g.mean()
    share = float(x.groupby("date").market_index.transform("mean").var() / x.market_index.var())
    summ += [(f"{name}_between_date_share", share, "variance of the per-row date mean / variance of market_index (share of its variance that sits between dates)"),
             (f"{name}_n_dates", int(dm.size), "dates with a market_index"),
             (f"{name}_daily_mean_min", float(dm.min()), "lowest daily mean"), (f"{name}_daily_mean_max", float(dm.max()), "highest daily mean"), (f"{name}_daily_mean_mean", float(dm.mean()), "mean of the daily means")]
dmt = tr.dropna(subset=["market_index"]).groupby("date").market_index.mean(); dmv = va.dropna(subset=["market_index"]).groupby("date").market_index.mean()
summ += [("val_dates_inside_train_daily_range", int(((dmv >= dmt.min()) & (dmv <= dmt.max())).sum()), "validation dates whose daily mean lies inside the training daily range"),
         ("val_dates_below_train_mean", int((dmv < dmt.mean()).sum()), "validation dates whose daily mean is below the training mean of daily means"),
         ("mi_weekday_peak_to_trough_train", float(dt_.max() - dt_.min()), "peak minus trough of the weekday deviation from the calendar-week mean, training, index points"),
         ("mi_weekday_peak_to_trough_val", float(dv_.max() - dv_.min()), "same, validation")]
write("p3i_mi_daily", rows, ["file", "date", "mean_market_index", "rows"]); kv("p3i_mi_summary", summ)

# ---------------------------------------------------------------- 5. what separates the files, feature by feature
isv = np.r_[np.zeros(len(tr)), np.ones(len(va))]; rows = []
for f in ("distance", "weight_abs", "market_index", "quote_signal"):
    x = np.r_[tr[f].values, va[f].values]; ok = ~np.isnan(x); a = roc_auc_score(isv[ok], x[ok]); rows.append((f, max(a, 1 - a), int(ok.sum())))
write("p3i_shift_univariate", rows, ["feature", "auc_one_feature", "rows_used"])

# ---------------------------------------------------------------- 6. the December chart lane
lane = tr[(tr.pickup == dec.pickup.iloc[0]) & (tr.delivery == dec.delivery.iloc[0])].copy(); lane["m"] = lane.date.dt.month
rows = [(int(m), int((lane.m == m).sum()), int(((lane.m == m) & (lane.equipment == dec.equipment.iloc[0])).sum())) for m in range(1, 11)]
write("p3i_dec_lane", rows, ["month", "rows", "rows_chart_equipment"])
sizes = tr.groupby(["pickup", "delivery"]).size(); nl = len(lane); nd = int((lane.equipment == dec.equipment.iloc[0]).sum())
kv("p3i_dec_lane_summary", [("lane_rows", nl, "training rows on the chart lane (pickup, delivery as in the chart file)"), ("lane_rows_chart_equipment", nd, "of which the chart's equipment"),
    ("month_rows_min", min(r[1] for r in rows), "fewest rows in one month"), ("month_rows_max", max(r[1] for r in rows), "most rows in one month"),
    ("n_lanes", int(len(sizes)), "distinct lanes in training"), ("lane_median_rows", float(sizes.median()), "median rows per lane"),
    ("lanes_larger", int((sizes > nl).sum()), "lanes with more rows than the chart lane"),
    ("share_of_train_pct", 100 * nl / len(tr), "chart-lane share of all training rows, percent")])
# ---------------------------------------------------------------- 7. how many rows have a weight problem at all
F3 = ["weight_was_negative", "weight_at_cap", "weight_missing"]
kv("p3i_flags", [(f"{n}_any_weight_flag_pct", 100 * float((f[F3].sum(axis=1) > 0).mean()), f"percent of {n} rows with a negative, capped or missing weight (union of the three flags)") for n, f in (("train", tr), ("validation", va))] +
   [(f"{n}_{fl}_pct", 100 * float(f[fl].mean()), f"percent of {n} rows") for n, f in (("train", tr), ("validation", va)) for fl in F3])
print("p3i tables written:", nl, "lane rows;", n_used, "regression rows")
