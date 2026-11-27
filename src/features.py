"""Label-free feature construction. Nothing in this module may see `posted_rate`:
frames given to Featurizer.fit/transform are stripped of it by the harness (and a test enforces that).

Transductive date-level protocol: the daily market state MI_d is the mean market_index over ALL rows of date d
in the frames being scored (train + test feature rows). Only features, never labels, enter it."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .io import SEED
from .regions import fit_regions

SPLINE_Q = (0.10, 0.30, 0.50, 0.70, 0.90)      # Phase 2C S1: knot quantiles of the TRAINING-window log-distance


def ns_basis(x, knots):
    """Non-linear part of a natural cubic spline (Hastie-Tibshirani-Friedman 5.4; len(knots)-2 columns, each divided by
    (last knot - first knot)^2 as in Harrell's rcs). Together with the linear term x it spans the natural cubic spline."""
    t = np.asarray(knots, float); K = len(t)
    d = lambda k: (np.clip(x - t[k], 0, None) ** 3 - np.clip(x - t[K - 1], 0, None) ** 3) / (t[K - 1] - t[k])
    return np.column_stack([d(k) - d(K - 2) for k in range(K - 2)]) / (t[K - 1] - t[0]) ** 2

LABEL = "posted_rate"
FLAGS3 = ["weight_was_negative", "weight_at_cap", "weight_missing"]
MARKET_COMPONENTS = ("slow", "fast", "slow_c", "fast_c", "logmi")


def label_free(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[LABEL], errors="ignore")


def build_ctx(frames) -> pd.DataFrame:
    """Daily market-state table indexed by date. frames: iterable of label-free frames with date, market_index.
    Per-load market_index is only used through its date mean; missing per-load values are thereby imputed
    with their date's MI_d (within-date variance is 2.2% of the total, so nothing is lost)."""
    d = pd.concat([f[["date", "market_index"]] for f in frames])
    mi = d.groupby("date").market_index.mean()
    mi = mi.reindex(pd.date_range(mi.index.min(), mi.index.max(), freq="D")).interpolate(limit_direction="both")
    ctx = pd.DataFrame({"MI": mi})
    ctx["logmi"] = np.log(mi)
    # trailing (dates <= d): partial windows at the start of the series (min_periods=1)
    ctx["slow"] = np.log(mi.rolling(28, min_periods=1).mean())
    ctx["fast"] = np.log(mi) - np.log(mi.rolling(7, min_periods=1).mean())
    # centered variants (secondary comparison only; use dates after d)
    ctx["slow_c"] = np.log(mi.rolling(29, center=True, min_periods=1).mean())
    ctx["fast_c"] = np.log(mi) - np.log(mi.rolling(7, center=True, min_periods=1).mean())
    ctx["dow"] = ctx.index.dayofweek
    return ctx


def _bearing_sincos(df):
    dy = df.delivery_lat.values - df.pickup_lat.values
    dx = (df.delivery_lon.values - df.pickup_lon.values) * np.cos(np.deg2rad((df.delivery_lat.values + df.pickup_lat.values) / 2))
    th = np.arctan2(dx, dy)
    return np.sin(th), np.cos(th)


class Featurizer:
    """Design matrix: logd, equipment dummies, weight_abs (standardised, train-median imputed), [weight flags],
    [market-state components], [day-of-week dummies], [region one-hots], [coordinate geometry].
    Fitted statistics come from the training frame only."""

    def __init__(self, ctx=None, market=(), dow=False, flags=True, region_k=0, geo=False, raw_distance=False, dist_terms=False,
                 spline=None, reg_equip=None, dow_equip=False, w_equip=False):
        self.ctx, self.market, self.dow, self.flags = ctx, tuple(market), dow, flags
        self.region_k, self.geo = region_k, geo
        self.dist_terms = dist_terms          # Phase 2A (E4b): (log d)^2 and equipment x log d, both centred at the training mean
        # Phase 2C E7 structure families (all default off). spline: None | 'S1a' | 'S1b' (replaces dist_terms; do not combine);
        # reg_equip: dict(k=..., **src.regions recipe) -> S2 region x equipment dummies (origin region); dow_equip: S3; w_equip: S4
        self.spline, self.reg_equip, self.dow_equip, self.w_equip = spline, reg_equip, dow_equip, w_equip
        assert spline in (None, "S1a", "S1b") and not (spline and dist_terms)
        assert not dow_equip or dow
        for m in self.market:
            assert m in MARKET_COMPONENTS, m
        if self.market or self.dow:
            assert ctx is not None

    def fit(self, tr: pd.DataFrame):
        assert LABEL not in tr.columns, "feature builder received the label column"
        self.eq = sorted(tr.equipment.unique())[1:]
        w = tr["weight_abs"]; self.wmed = w.median(); wf = w.fillna(self.wmed)
        self.wmean, self.wstd = wf.mean(), wf.std()
        self.ldm = float(np.log(tr.distance.values).mean())
        if self.spline:
            self.knots = np.quantile(np.log(tr.distance.values), SPLINE_Q)       # training-window statistics only
        if self.reg_equip:
            re = dict(self.reg_equip); self.km_eq = fit_regions(tr, re.pop("k"), **re); self.k_eq = self.km_eq.n_clusters
        if self.region_k:
            c = pd.concat([tr[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["c", "lat", "lon"], axis=1),
                           tr[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["c", "lat", "lon"], axis=1)]).drop_duplicates("c")
            self.km = KMeans(self.region_k, n_init=10, random_state=SEED).fit(c[["lat", "lon"]].values)
        return self

    def region_of(self, lat, lon):
        return self.km.predict(np.c_[lat, lon])

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        assert LABEL not in df.columns, "feature builder received the label column"
        X = {"logd": np.log(df.distance.values)}
        for e in self.eq:
            X["eq_" + e] = (df.equipment.values == e).astype(float)
        if self.dist_terms:
            ld = np.log(df.distance.values) - self.ldm
            X["logd2"] = ld ** 2
            for e in self.eq:
                X["eqx_" + e] = (df.equipment.values == e).astype(float) * ld
        if self.spline:
            B = ns_basis(np.log(df.distance.values), self.knots)
            for j in range(B.shape[1]): X[f"ns{j}"] = B[:, j]
            if self.spline == "S1b":
                ld = np.log(df.distance.values) - self.ldm
                for e in self.eq: X["eqx_" + e] = (df.equipment.values == e).astype(float) * ld
        X["w"] = ((df["weight_abs"].fillna(self.wmed).values - self.wmean) / self.wstd)
        if self.w_equip:
            for e in self.eq: X["wx_" + e] = X["w"] * (df.equipment.values == e).astype(float)
        if self.flags:
            for f in FLAGS3:
                X[f] = df[f].values.astype(float)
        if self.market or self.dow:
            c = self.ctx.reindex(df.date.values)
            assert not c.isna().any().any(), "date missing from market context"
            for m in self.market:
                X[m] = c[m].values
            if self.dow:
                for k in range(1, 7):
                    X[f"dow{k}"] = (c["dow"].values == k).astype(float)
        if self.dow_equip:
            for k in range(1, 7):
                for e in self.eq: X[f"dow{k}x{e}"] = (c["dow"].values == k).astype(float) * (df.equipment.values == e).astype(float)
        if self.reg_equip:
            r0 = self.km_eq.predict(np.c_[df.pickup_lat.values, df.pickup_lon.values])
            for r in range(self.k_eq):
                for e in self.eq: X[f"rq{r}x{e}"] = (r0 == r).astype(float) * (df.equipment.values == e).astype(float)
        if self.region_k:
            ro = self.region_of(df.pickup_lat.values, df.pickup_lon.values)
            rd = self.region_of(df.delivery_lat.values, df.delivery_lon.values)
            for r in range(self.region_k - 1):
                X[f"oreg{r}"] = (ro == r).astype(float)
                X[f"dreg{r}"] = (rd == r).astype(float)
        if self.geo:
            s, co = _bearing_sincos(df)
            X.update(olat=df.pickup_lat.values, olon=df.pickup_lon.values, dlat=df.delivery_lat.values, dlon=df.delivery_lon.values,
                     ew=df.delivery_lon.values - df.pickup_lon.values, ns=df.delivery_lat.values - df.pickup_lat.values,
                     bear_sin=s, bear_cos=co)
        return pd.DataFrame(X, index=df.index)
