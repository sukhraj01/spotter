"""Phase 3E (A2): reading variants of the candidate-v3 weight / GBM layers, for a sensitivity table only. Nothing here is imported by the shipped pipeline.

The registered text of C3b is silent on four choices (docs/model_spec.md section 4; AUDIT3_AMBIGUITIES.md section B, rows 1, 2, 6, 7). The shipped code makes one reading of each; this
module re-implements the SAME computation with a switch per choice and, with the default Reading(), reproduces the shipped numbers exactly (tests/test_p3e.py checks this).
Existing modules are not edited: the variants are installed by temporarily replacing the module-level names `CityShrinkW` / `huber_weights` that `src.p3b_models` and
`src.p3c_models` look up at call time (context manager `installed`)."""
import contextlib
import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import p3b_models as B, p3c_models as C
from .models import LogLinear


@dataclass(frozen=True)
class Reading:
    centre: str = "median"        # weight rule: |r - median(r)| (shipped) | |r - mean(r)| (s unchanged) | |r| (centre at zero)
    cv_w: bool = True             # weights enter the inner CV that selects the city / lane shrinkage strengths (shipped: yes)
    prior_w: bool = True          # region-mean prior = weighted mean (shipped) | plain mean
    rcentre_w: bool = True        # residual centred by the weighted mean (shipped) | plain mean

    def label(self):
        d = [f"{k}={getattr(self, k)}" for k in ("centre", "cv_w", "prior_w", "rcentre_w") if getattr(self, k) != getattr(Reading(), k)]
        return "shipped reading" if not d else ", ".join(d)


def _centre(r, centre):
    return {"median": np.median(r), "mean": np.mean(r), "zero": 0.0}[centre]


def make_classes(rd: Reading):
    def huber_weights_r(feat, frame, y_log, origin, c=C.C):
        first = LogLinear(copy.copy(feat), loss="l2").fit(frame, y_log, None, origin)
        r = y_log - first.predict_log(frame); s = 1.4826 * np.median(np.abs(r - np.median(r)))
        return np.minimum(1.0, c * s / np.maximum(np.abs(r - _centre(r, rd.centre)), 1e-12))

    class CityShrinkWR(B.CityShrinkW):
        def _effects_w(self, keys, r, region, lam, n_reg, w):
            df = pd.DataFrame({"k": keys, "r": r, "g": region, "w": w, "wr": w * r})
            pw = w if rd.prior_w else np.ones_like(w)
            df["pw"], df["pwr"] = pw, pw * r
            gs = df.groupby("g"); reg_mean = (gs.pwr.sum() / gs.pw.sum()).reindex(range(n_reg)).fillna(np.average(r, weights=pw)).values
            g = df.groupby("k").agg(s=("wr", "sum"), n=("w", "sum"), g=("g", "first"))
            lam_c = lam[g.g.values] if np.ndim(lam) else lam
            return ((g.s + lam_c * reg_mean[g.g.values]) / (g.n + lam_c)).to_dict(), reg_mean

        def _fit_effects(self, df, r, lam_c, lam_l):
            w = self._w(df); r = r - (np.average(r, weights=w) if rd.rcentre_w else r.mean())
            po, pd_ = df.pickup.values, df.delivery.values
            ro, rd_ = self._reg(df, "pickup"), self._reg(df, "delivery")
            eo_row = np.zeros(len(r)); ed_row = np.zeros(len(r)); e = None
            for _ in range(3):
                keys = np.concatenate([po, pd_]); reg = np.concatenate([ro, rd_])
                e, m = self._effects_w(keys, np.concatenate([r - ed_row, r - eo_row]), reg, lam_c, self.k, np.concatenate([w, w]))
                eo_row = pd.Series(po).map(e).values; ed_row = pd.Series(pd_).map(e).values
            el = {}
            if self.ul:
                lane = po + "->" + pd_; res = r - eo_row - ed_row
                g = pd.DataFrame({"l": lane, "s": w * res, "w": w, "g": ro}).groupby("l").agg(s=("s", "sum"), w=("w", "sum"), g=("g", "first"))
                ll = lam_l[g.g.values] if np.ndim(lam_l) else lam_l
                el = (g.s / (g.w + ll)).to_dict()
            kn = pd.concat([df[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["c", "lat", "lon"], axis=1),
                            df[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["c", "lat", "lon"], axis=1)]).drop_duplicates("c")
            return dict(eo=e, ed=e, mo=m, md=m, el=el, kn=(kn.c.values, kn.lat.values, kn.lon.values))

        def fit(self, frame, y_log, w=None, origin=None):
            """CityShrinkW.fit (hl_grid = (None,), eb = False) with the inner-CV weights optional."""
            self._origin = pd.Timestamp(origin); self._wser = None if w is None else pd.Series(np.asarray(w, float), index=frame.index)
            self.base.fit(frame, y_log, w, origin); base = self.base.predict_log(frame); r = y_log - base; self._regions(frame)
            o = pd.Timestamp(origin); cut = o - pd.Timedelta(days=61)
            if frame.date.min() > cut - pd.Timedelta(days=30): cut = frame.date.min() + (o - frame.date.min()) / 2
            tr, va = (frame.date < cut).values, (frame.date >= cut).values
            yv = np.exp(y_log[va]); ok = (yv / frame.distance.values[va]) <= 4.0
            full_w = self._wser
            def score(lc, ll):
                self._wser = full_w if rd.cv_w else None
                try: E = self._fit_effects(frame[tr], r[tr], lc, ll)
                finally: self._wser = full_w
                return np.abs(np.exp(base[va] + self._apply(E, frame[va])) - yv)[ok].mean()
            self.hl = None
            lc = min(self.grid, key=lambda g: score(g, 1e9)); ll = min(self.grid, key=lambda g: score(lc, g)) if self.ul else 1.0
            self.lam_c, self.lam_l = lc, ll
            self.E = self._fit_effects(frame, r, self.lam_c, self.lam_l); self.coef_ = self.base.coef_
            return self

    class HuberWeightedR(B.HuberWeighted):
        def fit(self, frame, y_log, w=None, origin=None):
            first = LogLinear(copy.copy(self.feat), loss="l2").fit(frame, y_log, w, origin)
            r = y_log - first.predict_log(frame); s = 1.4826 * np.median(np.abs(r - np.median(r)))
            wt = np.minimum(1.0, self.c * s / np.maximum(np.abs(r - _centre(r, rd.centre)), 1e-12)) * (1.0 if w is None else w)
            self.m = self.make_inner(); self.m.fit(frame, y_log, wt, origin); self.coef_ = self.m.coef_
            self.frac_down = float((wt < 0.999).mean()); self.chosen_eps = self.frac_down
            return self

    return huber_weights_r, CityShrinkWR, HuberWeightedR


@contextlib.contextmanager
def installed(rd: Reading):
    hw, cs, _ = make_classes(rd)
    old = (B.CityShrinkW, C.CityShrinkW, C.huber_weights)
    B.CityShrinkW = C.CityShrinkW = cs; C.huber_weights = hw
    try: yield
    finally: B.CityShrinkW, C.CityShrinkW, C.huber_weights = old


class GBMSuiteWR(C.GBMSuiteW):
    """GBMSuiteW whose weights / effects follow `reading` (fit and predict run with the variants installed)."""
    def __init__(self, feat, reading=Reading(), which=("B2h",)):
        super().__init__(feat, which=which); self.reading = reading

    def fit(self, frame, y_log, w=None, origin=None):
        with installed(self.reading): return super().fit(frame, y_log, w, origin)


class StackR:
    """The C3b bagged stack (HuberWeighted over the 20-partition bag) under `reading`; same protocol as the shipped stack model."""
    def __init__(self, feat, stack_factory, reading=Reading()):
        self.reading, self.feat, self.stack_factory = reading, feat, stack_factory; self.chosen_eps = None

    def fit(self, frame, y_log, w=None, origin=None):
        _, _, HW = make_classes(self.reading)
        with installed(self.reading):
            self.stack = self.stack_factory(self.feat)
            if isinstance(self.stack, B.HuberWeighted): self.stack.__class__ = HW
            self.stack.fit(frame, y_log, w, origin)
        self.coef_ = self.stack.coef_; return self

    def predict_log(self, frame): return self.stack.predict_log(frame)
