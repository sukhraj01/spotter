"""Metrics. Every metric is computed on all rows and on rows excluding suspected outliers
(rate-per-mile > 4; flag only, nothing is removed from data)."""
import numpy as np
import pandas as pd

OUTLIER_RPM = 4.0
DIST_BINS = [0, 150, 300, 500, 800, 1200, 2000, 4000]


def rpm(rate, distance):
    return np.asarray(rate, float) / np.asarray(distance, float)


def suspected_outlier(rate, distance):
    return rpm(rate, distance) > OUTLIER_RPM


def point_metrics(y, p) -> dict:
    y = np.asarray(y, float); p = np.asarray(p, float)
    if len(y) == 0:
        return {k: np.nan for k in ["n", "MAE", "RMSE", "MAPE", "MedAPE", "R2", "RMSLE"]}
    e = p - y
    ape = np.abs(e) / np.abs(y)
    ss_res = (e ** 2).sum(); ss_tot = ((y - y.mean()) ** 2).sum()
    return dict(n=len(y), MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()),
                MAPE=100 * ape.mean(), MedAPE=100 * np.median(ape),
                R2=1 - ss_res / ss_tot if ss_tot > 0 else np.nan,
                RMSLE=np.sqrt(np.mean((np.log1p(np.clip(p, 0, None)) - np.log1p(y)) ** 2)))


def metrics_both(y, p, distance) -> dict:
    """{'all': {...}, 'excl_outliers': {...}}"""
    y = np.asarray(y, float); p = np.asarray(p, float)
    m = ~suspected_outlier(y, distance)
    return {"all": point_metrics(y, p), "excl_outliers": point_metrics(y[m], p[m])}


def metrics_flat(y, p, distance) -> dict:
    b = metrics_both(y, p, distance)
    out = {}
    for k, v in b["all"].items():
        out[k if k == "n" else f"{k}"] = v
    for k, v in b["excl_outliers"].items():
        out["n_excl" if k == "n" else f"{k}_excl"] = v
    return out


def distance_bucket(distance):
    return pd.cut(pd.Series(np.asarray(distance, float)), DIST_BINS, include_lowest=True).astype(str).values


def segment_report(df: pd.DataFrame, pred, seen_lane_mask=None) -> pd.DataFrame:
    """df needs equipment, distance, posted_rate. seen_lane_mask: bool array (True = lane in train)."""
    d = df[["equipment", "distance", "posted_rate"]].copy()
    d["pred"] = np.asarray(pred, float)
    d["distance_bucket"] = distance_bucket(d.distance)
    if seen_lane_mask is not None:
        d["lane_seen"] = np.where(np.asarray(seen_lane_mask), "seen", "unseen")
    rows = []
    for col in ["equipment", "distance_bucket"] + (["lane_seen"] if seen_lane_mask is not None else []):
        for key, g in d.groupby(col, observed=True):
            rows.append(dict(segment=col, value=key, **metrics_flat(g.posted_rate, g.pred, g.distance)))
    return pd.DataFrame(rows)
