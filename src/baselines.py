"""Dumb-on-purpose baselines. B0-B2 predict rate-per-mile * distance."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .metrics import DIST_BINS, distance_bucket
from .split import lane


def _rpm(df):
    return df["posted_rate"] / df["distance"]


class B0:
    name = "B0_global_median_rpm"
    def fit(self, tr):
        self.m = _rpm(tr).median(); return self
    def predict(self, te):
        return self.m * te["distance"].values


class B1:
    name = "B1_equip_x_distbucket_median_rpm"
    def fit(self, tr):
        d = pd.DataFrame({"eq": tr.equipment.values, "b": distance_bucket(tr.distance), "r": _rpm(tr).values})
        self.tab = d.groupby(["eq", "b"]).r.median()
        self.glob = d.r.median(); return self
    def predict(self, te):
        keys = pd.MultiIndex.from_arrays([te.equipment.values, distance_bucket(te.distance)])
        r = self.tab.reindex(keys).values
        r = np.where(np.isnan(r), self.glob, r)
        return r * te["distance"].values
    def rpm_pred(self, te):
        return self.predict(te) / te["distance"].values


class B2:
    name = "B2_lane_median_rpm_fallback_B1"
    def fit(self, tr):
        self.b1 = B1().fit(tr)
        self.tab = pd.DataFrame({"l": lane(tr).values, "r": _rpm(tr).values}).groupby("l").r.median(); return self
    def predict(self, te):
        r = self.tab.reindex(lane(te).values).values
        fb = self.b1.predict(te) / te["distance"].values
        return np.where(np.isnan(r), fb, r) * te["distance"].values


class B3:
    """Ridge (alpha=1, untuned) on log(rate) ~ log(distance) + equipment + weight.
    weight_col: 'weight_abs' (cleaned), 'weight' (raw signed). Missing weight imputed with TRAIN median.
    use_cap_flags: add weight_at_cap / weight_was_negative / weight_missing indicators."""
    def __init__(self, weight_col="weight_abs", use_flags=False, name="B3_ridge_log"):
        self.weight_col = weight_col; self.use_flags = use_flags; self.name = name

    def _X(self, df):
        X = pd.DataFrame({"logd": np.log(df.distance.values)})
        for e in self.eq: X["eq_" + e] = (df.equipment.values == e).astype(float)
        if self.weight_col:
            w = df[self.weight_col].fillna(self.wmed).values
            X["w"] = (w - self.wmean) / self.wstd
        if self.use_flags:
            for f in ["weight_was_negative", "weight_at_cap", "weight_missing"]:
                X[f] = df[f].values.astype(float)
        return X.values

    def fit(self, tr):
        self.eq = sorted(tr.equipment.unique())[1:]  # drop-first
        if self.weight_col:
            w = tr[self.weight_col]; self.wmed = w.median(); wf = w.fillna(self.wmed)
            self.wmean, self.wstd = wf.mean(), wf.std()
        self.m = Ridge(alpha=1.0).fit(self._X(tr), np.log(tr.posted_rate.values)); return self

    def predict(self, te):
        return np.exp(self.m.predict(self._X(te)))


def all_baselines():
    return [B0(), B1(), B2(), B3()]
