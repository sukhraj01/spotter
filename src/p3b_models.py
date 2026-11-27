"""Phase 3B model components. New code only; everything here imports from (and never edits) the frozen modules.
All models follow the repo protocol: fit(frame, y_log, w, origin) with a label-free frame and training labels only as y_log;
predict_log(frame). Every choice made inside a fit (shrinkage, half-lives, tau, tree counts, blend weights) is made on inner
temporal folds of that fit's own training window."""
import copy
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .features import Featurizer
from .models import (HUBER_GRID, SHRINK_GRID, Bagged, CityShrink, LogLinear, _inner_blocks, irls_lad)
from .regions import fit_regions
from .io import SEED

warnings.filterwarnings("ignore")
PKGS = Path(__file__).resolve().parents[1] / ".pkgs"          # catboost lives here (pip --no-deps --target; not in the shared venv)

SINGLE = dict(mode="random", n_init=10, seed=0, order_seed=0)  # one deterministic region partition (= bag member 0)
FINAL_FK = dict(dow=True, dist_terms=True, spline=None, dow_equip=False, w_equip=False)


# --------------------------------------------------------------------------------------------- features
class Featurizer3(Featurizer):
    """FINAL's design plus optional Phase 3B columns. hinge_dist (C1a), dist_reg (C1b), w_hinge (C1c), qs (C5)."""
    QS_LAG, QS_WIN = 30, 28

    def __init__(self, *a, hinge_dist=False, dist_reg=None, w_hinge=False, qs=False, **kw):
        super().__init__(*a, **kw)
        self.hinge_dist, self.dist_reg, self.w_hinge, self.qs = hinge_dist, dist_reg, w_hinge, qs

    def fit(self, tr):
        super().fit(tr)
        ld = np.log(tr.distance.values)
        if self.hinge_dist: self.q05, self.q95 = np.quantile(ld, [0.05, 0.95])
        if self.dist_reg:
            re = dict(self.dist_reg); self.k_dr = re.pop("k"); self.km_dr = fit_regions(tr, self.k_dr, **re); self.ldm3 = float(ld.mean())
        if self.qs: self._qs_fit(tr)
        return self

    # ---- C5: lagged city-level quote_signal aggregate, TRAINING rows only
    def _qs_fit(self, tr):
        self.t0 = pd.Timestamp("2025-01-01"); self.tmax = tr.date.max()
        c = pd.concat([tr[["pickup", "date", "quote_signal"]].set_axis(["c", "d", "q"], axis=1),
                       tr[["delivery", "date", "quote_signal"]].set_axis(["c", "d", "q"], axis=1)]).dropna()
        self.qs_cities = {k: i for i, k in enumerate(sorted(c.c.unique()))}
        nd = (self.tmax - self.t0).days + 2
        S = np.zeros((len(self.qs_cities), nd)); N = np.zeros_like(S)
        ci = c.c.map(self.qs_cities).values; di = (c.d - self.t0).dt.days.values
        np.add.at(S, (ci, di), c.q.values); np.add.at(N, (ci, di), 1.0)
        self.qS, self.qN = np.cumsum(S, 1), np.cumsum(N, 1)           # cumulative sums over days
        self.qs_gmean = float(c.q.mean())
        raw = self._qs_raw(tr); self.qs_mu, self.qs_sd = float(raw.mean()), float(raw.std() or 1.0)

    def _qs_city(self, names, hi, lo):
        """mean quote_signal of each city over day indices (lo, hi] (cumulative-sum differences); arrays hi/lo per row."""
        idx = pd.Series(names).map(self.qs_cities)
        ok = idx.notna().values; ii = idx.fillna(0).astype(int).values
        nd = self.qS.shape[1]
        hi = np.clip(hi, -1, nd - 1); lo = np.clip(lo, -1, nd - 1)
        g = lambda A, t: np.where(t >= 0, A[ii, np.maximum(t, 0)], 0.0)
        s = g(self.qS, hi) - g(self.qS, lo); n = g(self.qN, hi) - g(self.qN, lo)
        return np.where(ok & (n > 0), s / np.maximum(n, 1), self.qs_gmean)

    def _qs_raw(self, df):
        d = (df.date - self.t0).dt.days.values
        intr = (df.date <= self.tmax).values
        hi = np.where(intr, d - self.QS_LAG, (self.tmax - self.t0).days)            # window (lo, hi]; training rows: ends QS_LAG days before the row
        lo = hi - self.QS_WIN
        return self._qs_city(df.pickup.values, hi, lo) + self._qs_city(df.delivery.values, hi, lo)

    def transform(self, df):
        X = super().transform(df)
        ld = np.log(df.distance.values)
        if self.hinge_dist:
            X["hg_lo"] = np.clip(self.q05 - ld, 0, None); X["hg_hi"] = np.clip(ld - self.q95, 0, None)
        if self.dist_reg:
            r0 = self.km_dr.predict(np.c_[df.pickup_lat.values, df.pickup_lon.values])
            for r in range(1, self.k_dr): X[f"drg{r}"] = (ld - self.ldm3) * (r0 == r)
        if self.w_hinge:
            X["w_hinge"] = np.clip(df["weight_abs"].fillna(self.wmed).values - 40000.0, 0, None) / 10000.0
        if self.qs:
            X["qs"] = (self._qs_raw(df) - self.qs_mu) / self.qs_sd
        return X


# --------------------------------------------------------------------------------------------- quantile base loss
def irls_quantile(X, y, tau, w=None, n_iter=100, eps=1e-6, tol=1e-9):
    n = len(y); w = np.ones(n) if w is None else np.asarray(w, float)
    X1 = np.c_[np.ones(n), X]
    beta = np.linalg.lstsq(X1 * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    for _ in range(n_iter):
        r = y - X1 @ beta
        wt = w * np.where(r >= 0, tau, 1 - tau) / np.maximum(np.abs(r), eps)
        A = X1.T @ (X1 * wt[:, None]); b = X1.T @ (wt * y)
        new = np.linalg.solve(A + 1e-10 * np.eye(A.shape[0]), b)
        if np.max(np.abs(new - beta)) < tol: beta = new; break
        beta = new
    return beta[0], beta[1:]


TAUS = (0.40, 0.45, 0.50, 0.55, 0.60)


class LogLinearQ:
    """B4c: log-linear with a quantile loss; tau chosen on the two inner temporal blocks (rate-space MAE on rows with rpm <= 4)."""
    def __init__(self, feat): self.feat, self.chosen_eps = feat, None

    def fit(self, frame, y_log, w=None, origin=None):
        self.feat.fit(frame); X = self.feat.transform(frame); self.names = list(X.columns); Xv = X.values
        blocks = _inner_blocks(frame.date, origin); best = None
        for tau in TAUS:
            errs = []
            for tr, va in blocks:
                b0, b = irls_quantile(Xv[tr], y_log[tr], tau, None if w is None else w[tr])
                yv = np.exp(y_log[va]); ok = yv / frame.distance.values[va] <= 4.0
                errs.append(np.abs(np.exp(b0 + Xv[va] @ b) - yv)[ok].mean())
            s = np.mean(errs) if errs else 0
            if best is None or s < best[0]: best = (s, tau)
        self.chosen_eps = best[1]
        self.b0, self.b = irls_quantile(Xv, y_log, self.chosen_eps, w)
        self.coef_ = pd.Series(np.r_[self.b0, self.b], index=["intercept"] + self.names)
        return self

    def predict_log(self, frame): return self.b0 + self.feat.transform(frame).values @ self.b


# --------------------------------------------------------------------------------------------- city-effect variants
class CityShrinkW(CityShrink):
    """CityShrink with row weights in the effect sums (all of: city, lane) and optional recency half-life for the effects (C2a),
    and optional empirical-Bayes shrinkage (B5: per-region lambda from estimated variance components instead of the CV grid).
    Weighted effect = (sum w r + lam * prior) / (sum w + lam). With w = 1 and no options this reproduces CityShrink exactly."""
    HL_GRID = (None, 8, 16, 26, 52)

    def __init__(self, base, hl_grid=(None,), eb=False, **kw):
        super().__init__(base, **kw); self.hl_grid, self.eb = tuple(hl_grid), eb; self.hl = None; self._wser = None

    def _w(self, df):
        w = np.ones(len(df)) if self._wser is None else self._wser.reindex(df.index).values
        if self.hl:
            age = (self._origin - df.date).dt.days.values.astype(float)
            w = w * 0.5 ** (age / (7.0 * self.hl))
        return w

    def _effects_w(self, keys, r, region, lam, n_reg, w):
        df = pd.DataFrame({"k": keys, "r": r, "g": region, "w": w, "wr": w * r})
        gs = df.groupby("g"); reg_mean = (gs.wr.sum() / gs.w.sum()).reindex(range(n_reg)).fillna(np.average(r, weights=w)).values
        g = df.groupby("k").agg(s=("wr", "sum"), n=("w", "sum"), g=("g", "first"))
        lam_c = lam[g.g.values] if np.ndim(lam) else lam
        return ((g.s + lam_c * reg_mean[g.g.values]) / (g.n + lam_c)).to_dict(), reg_mean

    def _fit_effects(self, df, r, lam_c, lam_l):
        w = self._w(df); r = r - np.average(r, weights=w)
        po, pd_ = df.pickup.values, df.delivery.values
        ro, rd = self._reg(df, "pickup"), self._reg(df, "delivery")
        eo_row = np.zeros(len(r)); ed_row = np.zeros(len(r)); e = None
        for _ in range(3):
            keys = np.concatenate([po, pd_]); reg = np.concatenate([ro, rd])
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

    # --- empirical Bayes variance components (B5): training labels only, clean rows (rpm <= 4)
    def _eb_params(self, frame, r, clean):
        eq = frame.equipment.values; ro, rd = self._reg(frame, "pickup"), self._reg(frame, "delivery")
        lane = frame.pickup.values + "->" + frame.delivery.values
        rc = r - np.average(r[clean]); d = pd.DataFrame({"r": rc, "lane": lane, "eq": eq, "g": ro, "c": frame.pickup.values})[clean]
        lm = d.groupby("lane").r.transform("mean"); nl = d.groupby("lane").r.transform("size")
        within = (d.r - lm) ** 2 * (nl / np.maximum(nl - 1, 1))
        s2e = within.groupby(d["eq"]).mean(); s2 = float(within.mean())                      # noise variance by equipment, pooled
        wrow = s2 / s2e.reindex(eq).fillna(s2).values                                       # row weight = sigma_ref^2 / sigma_e^2
        # city effect variance by region: between-city variance of stacked endpoint means minus sampling variance
        kk = np.r_[frame.pickup.values, frame.delivery.values][np.r_[clean, clean]]
        gg = np.r_[ro, rd][np.r_[clean, clean]]; rr = np.r_[rc, rc][np.r_[clean, clean]]
        cm = pd.DataFrame({"k": kk, "g": gg, "r": rr}).groupby("k").agg(m=("r", "mean"), n=("r", "size"), g=("g", "first"))
        s2c = float(np.var(rr))                                                              # total within-city variance (noise + lane effects)
        tc = {}; allv = max(float(np.var(cm.m.values) - np.mean(s2c / cm.n.values)), 1e-4 * s2)
        for g in range(self.k):
            x = cm[cm.g == g]
            tc[g] = max(float(np.var(x.m.values, ddof=1) - np.mean(s2c / x.n.values)), 1e-4 * s2) if len(x) >= 3 else allv
        ln = d.groupby("lane").agg(m=("r", "mean"), n=("r", "size"), g=("g", "first"))
        tl_all = max(float(np.var(ln.m.values) - np.mean(s2 / ln.n.values)), 1e-4 * s2); tl = {}
        for g in range(self.k):
            x = ln[ln.g == g]
            tl[g] = max(float(np.var(x.m.values, ddof=1) - np.mean(s2 / x.n.values)), 1e-4 * s2) if len(x) >= 3 else tl_all
        lam_c = np.array([s2 / tc[g] for g in range(self.k)]); lam_l = np.array([s2 / tl[g] for g in range(self.k)])
        return wrow, lam_c, lam_l

    def fit(self, frame, y_log, w=None, origin=None):
        self._origin = pd.Timestamp(origin)
        self._wser = None if w is None else pd.Series(np.asarray(w, float), index=frame.index)
        self.base.fit(frame, y_log, w, origin)
        base = self.base.predict_log(frame); r = y_log - base
        self._regions(frame)
        o = pd.Timestamp(origin); cut = o - pd.Timedelta(days=61)
        if frame.date.min() > cut - pd.Timedelta(days=30): cut = frame.date.min() + (o - frame.date.min()) / 2
        tr, va = (frame.date < cut).values, (frame.date >= cut).values
        yv = np.exp(y_log[va]); ok = (yv / frame.distance.values[va]) <= 4.0
        if self.eb:
            clean = (np.exp(y_log) / frame.distance.values) <= 4.0
            wrow, self.lam_c, self.lam_l = self._eb_params(frame, r, clean)
            self._wser = pd.Series(wrow * (1.0 if w is None else np.asarray(w, float)), index=frame.index)
            self.hl = None
            self.E = self._fit_effects(frame, r, self.lam_c, self.lam_l)
            self.coef_ = self.base.coef_
            return self
        def score(lc, ll):
            E = self._fit_effects(frame[tr], r[tr], lc, ll)
            return np.abs(np.exp(base[va] + self._apply(E, frame[va])) - yv)[ok].mean()
        best = None
        for hl in self.hl_grid:
            self.hl = hl
            lc = min(self.grid, key=lambda g: score(g, 1e9)); ll = min(self.grid, key=lambda g: score(lc, g)) if self.ul else 1.0
            s = score(lc, ll)
            if best is None or s < best[0]: best = (s, hl, lc, ll)
        _, self.hl, self.lam_c, self.lam_l = best
        self.E = self._fit_effects(frame, r, self.lam_c, self.lam_l)
        self.coef_ = self.base.coef_
        return self


class CityDow(CityShrink):
    """C2b: FINAL's city + lane effects, plus shrunk (city, day-of-week) effects (symmetric: residual split between the endpoints);
    lam_cd chosen on the same single inner split (infinity = no effect)."""
    LAMS = (5, 20, 50, 200, 1000, 1e12)

    def _cd(self, df, r2, lam):
        dw = df.date.dt.dayofweek.astype(str).values
        k = np.r_[df.pickup.values + "|" + dw, df.delivery.values + "|" + dw]; v = np.r_[r2, r2] / 2.0
        g = pd.DataFrame({"k": k, "v": v}).groupby("k").v.agg(["sum", "size"])
        return (g["sum"] / (g["size"] + lam)).to_dict()

    def _cd_apply(self, df, e):
        dw = df.date.dt.dayofweek.astype(str).values
        return (pd.Series(df.pickup.values + "|" + dw).map(e).fillna(0.0).values + pd.Series(df.delivery.values + "|" + dw).map(e).fillna(0.0).values)

    def fit(self, frame, y_log, w=None, origin=None):
        super().fit(frame, y_log, w, origin)
        base = self.base.predict_log(frame); r = y_log - base
        o = pd.Timestamp(origin); cut = o - pd.Timedelta(days=61)
        if frame.date.min() > cut - pd.Timedelta(days=30): cut = frame.date.min() + (o - frame.date.min()) / 2
        tr, va = (frame.date < cut).values, (frame.date >= cut).values
        yv = np.exp(y_log[va]); ok = (yv / frame.distance.values[va]) <= 4.0
        Etr = self._fit_effects(frame[tr], r[tr], self.lam_c, self.lam_l)
        r2 = r[tr] - self._apply(Etr, frame[tr]) - (r[tr] - self._apply(Etr, frame[tr])).mean()
        pv0 = base[va] + self._apply(Etr, frame[va])
        sc = lambda lam: np.abs(np.exp(pv0 + self._cd_apply(frame[va], self._cd(frame[tr], r2, lam))) - yv)[ok].mean()
        self.lam_cd = min(self.LAMS, key=sc)
        res = r - self._apply(self.E, frame); res = res - res.mean()
        self.cd = self._cd(frame, res, self.lam_cd)
        return self

    def predict_log(self, frame): return super().predict_log(frame) + self._cd_apply(frame, self.cd)

    def components(self, df, E=None):
        return super().components(df, E)


class RecencySelect:
    """C3a: S2 re-test inside the final stack. The half-life of the exponential sample weights is chosen on the single inner split
    (inner training weights relative to the inner cut; evaluation on the inner validation rows with rpm <= 4); `make_sel` (single partition, cheap)
    builds the model used to rank the candidates, `make_final` the bag. Weights enter exactly as in S2 (structure only; the city effects stay unweighted)."""
    HLS = (None, 2, 3, 4, 6)

    def __init__(self, make_sel, make_final): self.make_sel, self.make_final = make_sel, make_final; self.chosen_eps = None

    @staticmethod
    def weights(dates, ref, hl):
        if hl is None: return None
        return 0.5 ** ((pd.Timestamp(ref) - dates).dt.days.values / 30.4375 / hl)

    def fit(self, frame, y_log, w=None, origin=None):
        o = pd.Timestamp(origin); cut = o - pd.Timedelta(days=61)
        if frame.date.min() > cut - pd.Timedelta(days=30): cut = frame.date.min() + (o - frame.date.min()) / 2
        tr, va = (frame.date < cut).values, (frame.date >= cut).values
        yv = np.exp(y_log[va]); ok = (yv / frame.distance.values[va]) <= 4.0
        best = None
        for hl in self.HLS:
            m = self.make_sel(); wt = self.weights(frame.date[tr], cut, hl)
            m.fit(frame[tr], y_log[tr], wt, cut)
            s = np.abs(np.exp(m.predict_log(frame[va])) - yv)[ok].mean()
            if best is None or s < best[0]: best = (s, hl)
        self.chosen_eps = best[1]
        self.m = self.make_final(); self.m.fit(frame, y_log, self.weights(frame.date, o, best[1]), origin)
        self.coef_ = self.m.coef_
        return self

    def predict_log(self, frame): return self.m.predict_log(frame)


class HuberWeighted:
    """C3b: first-pass L2 structure -> residuals -> Huber-style weights min(1, c s/|r|), s = 1.4826 MAD; weights go into the structural
    fit and into the city/lane sums of the inner model (which must be a CityShrinkW). Training labels only."""
    def __init__(self, feat, make_inner, c=1.345): self.feat, self.make_inner, self.c = feat, make_inner, c; self.chosen_eps = None

    def fit(self, frame, y_log, w=None, origin=None):
        first = LogLinear(copy.copy(self.feat), loss="l2").fit(frame, y_log, w, origin)
        r = y_log - first.predict_log(frame); s = 1.4826 * np.median(np.abs(r - np.median(r)))
        wt = np.minimum(1.0, self.c * s / np.maximum(np.abs(r - np.median(r)), 1e-12)) * (1.0 if w is None else w)
        self.m = self.make_inner(); self.m.fit(frame, y_log, wt, origin); self.coef_ = self.m.coef_
        self.frac_down = float((wt < 0.999).mean()); self.chosen_eps = self.frac_down
        return self

    def predict_log(self, frame): return self.m.predict_log(frame)


# --------------------------------------------------------------------------------------------- stack builder
def stack_member(cfg_like, ctx_feat, k, rec, loss="l2", city="std", city_kw=None, feat_kw=None, base="loglin"):
    """One bagged-member model with the FINAL structure and the Phase 3B hooks. ctx_feat is an unfitted Featurizer3.
    city: std (FINAL) | W (weights / recency / empirical Bayes) | dow (C2b) | nolane | none (structure only) | nn (unthresholded nearest city, A3)."""
    f = copy.copy(ctx_feat)
    if getattr(f, "dist_reg", None): f.dist_reg = dict(k=k, **rec)             # C1b: the interaction uses the member's own partition
    city_kw = dict(city_kw or {})
    inner = (lambda ff: LogLinearQ(ff)) if loss == "quantile" else (lambda ff: LogLinear(ff, loss=loss))
    kw = dict(use_lane=True, region_k=k, symmetric=True, regions=rec)
    if city == "std": return CityShrink(inner(f), **kw)
    if city == "nn": return CityShrink(inner(f), **kw, nn_km=1e9)
    if city == "nolane": return CityShrink(inner(f), **{**kw, "use_lane": False})
    if city == "none": return inner(f)
    if city == "W": return CityShrinkW(inner(f), **kw, **city_kw)
    if city == "dow": return CityDow(inner(f), **kw)
    raise ValueError(city)


def build_stack_spec(name, recipes, fk, loss="l2", city="std", city_kw=None, feat_extra=None, wrapper=None, bagged=True):
    """Spec for the FINAL stack (20 bagged partitions by default) with the requested modification. recipes = src.final_model.region_recipes(cfg)."""
    from .harness import Spec
    from .windows import Expanding, keep_all
    feat_extra = dict(feat_extra or {})
    def mk_feat(c): return Featurizer3(ctx=c, **fk, **feat_extra)
    def member(f, k, rec): return stack_member(None, f, k, rec, loss=loss, city=city, city_kw=city_kw)
    def mk(f):
        if wrapper is not None: return wrapper(f, lambda: _mk_bag(f, recipes, member, bagged), lambda: _mk_bag(f, recipes[:1], member, False))
        return _mk_bag(f, recipes, member, bagged)
    return Spec(name, mk, mk_feat, Expanding(), keep_all)


def _mk_bag(f, recipes, member, bagged):
    return Bagged([member(f, k, rec) for k, rec in recipes]) if bagged else member(f, *recipes[0])


# --------------------------------------------------------------------------------------------- GBM machinery (B1, B1c, B2, B3, B4d, B6)
FEATS = ["base", "logd", "equip", "weight_abs", "wneg", "wcap", "wmiss", "dow", "reg_o", "reg_d", "city_o", "city_d", "lane"]
LGB_SPACE = dict(num_leaves=(7, 15, 31), max_depth=(3, 4, 6, -1), min_child_samples=(20, 50, 100, 200), learning_rate=(0.03, 0.06),
                 feature_fraction=(0.6, 0.8, 1.0), bagging_fraction=(0.7, 0.9), lambda_l2=(0.0, 1.0, 10.0, 100.0))
CB_SPACE = dict(depth=(4, 6, 8), learning_rate=(0.03, 0.06), l2_leaf_reg=(1.0, 3.0, 10.0))
HUBER_ALPHAS = (0.05, 0.1, 0.2)
VARIANTS = {"B1": 1, "B1c": 2, "B2": 3, "B4d": 4, "B6": 5}          # model ids for the search seeds
N_CFG_LGB, N_CFG_CB, N_FOLDS_OOF, MAX_TREES, PATIENCE = 12, 8, 5, 800, 50


def draw_configs(space, n, seed_parts, extra=None):
    rng = np.random.default_rng(list(seed_parts)); out = []
    for _ in range(n):
        c = {k: v[int(rng.integers(len(v)))] for k, v in space.items()}
        if extra: c.update({k: v[int(rng.integers(len(v)))] for k, v in extra.items()})
        out.append(c)
    return out


class Prepared:
    """A single-partition FINAL-structure fit on `frame` (label y_log) with out-of-fold shrunk city/lane effects for the rows of `frame`
    and full-window effects for any other rows. Nested by construction: instances are rebuilt from scratch inside every inner block."""
    def __init__(self, feat, frame, y_log, origin, rec=SINGLE, k=6):
        self.cs = CityShrink(LogLinear(copy.copy(feat), loss="l2"), use_lane=True, region_k=k, symmetric=True, regions=dict(rec))
        self.cs.fit(frame, y_log, None, origin)
        self.wmed = frame.weight_abs.median()
        base = self.cs.base.predict_log(frame); r = y_log - base
        n = len(frame); rng = np.random.default_rng(SEED); fold = rng.integers(0, N_FOLDS_OOF, n)
        co, cd, cl = np.zeros(n), np.zeros(n), np.zeros(n)
        for j in range(N_FOLDS_OOF):
            m = fold == j; E = self.cs._fit_effects(frame[~m], r[~m], self.cs.lam_c, self.cs.lam_l)
            co[m], cd[m], cl[m] = self.cs.components(frame[m], E)
        self.base_tr, self.oof = base, (co, cd, cl)
        self.struct_oof = base + co + cd + cl                          # the FINAL structure with out-of-fold effects
        self.X_tr = self._X(frame, base, co, cd, cl)

    def _X(self, frame, base, co, cd, cl):
        eq = frame.equipment.map({"Dry Van": 0, "Flatbed": 1, "Reefer": 2}).values
        return np.c_[base, np.log(frame.distance.values), eq, frame.weight_abs.fillna(self.wmed).values, frame.weight_was_negative.values,
                     frame.weight_at_cap.values, frame.weight_missing.values, frame.date.dt.dayofweek.values,
                     self.cs._reg(frame, "pickup"), self.cs._reg(frame, "delivery"), co, cd, cl]

    def X(self, frame):
        co, cd, cl = self.cs.components(frame)
        return self._X(frame, self.cs.base.predict_log(frame), co, cd, cl), self.cs.base.predict_log(frame) + co + cd + cl


def _lgb(cfg, n, obj="regression", alpha=None, mono=None):
    import lightgbm as lgb
    kw = dict(objective=obj, n_estimators=n, learning_rate=cfg["learning_rate"], num_leaves=cfg["num_leaves"], max_depth=cfg["max_depth"],
              min_child_samples=cfg["min_child_samples"], colsample_bytree=cfg["feature_fraction"], subsample=cfg["bagging_fraction"], subsample_freq=1,
              reg_lambda=cfg["lambda_l2"], random_state=SEED, n_jobs=1, verbose=-1, deterministic=True, force_row_wise=True)
    if obj == "huber": kw["alpha"] = alpha
    if mono is not None: kw["monotone_constraints"] = mono; kw["monotone_constraints_method"] = "basic"
    return lgb.LGBMRegressor(**kw)


def _cb(cfg, n):
    if str(PKGS) not in sys.path: sys.path.insert(0, str(PKGS))
    from catboost import CatBoostRegressor
    return CatBoostRegressor(iterations=n, depth=cfg["depth"], learning_rate=cfg["learning_rate"], l2_leaf_reg=cfg["l2_leaf_reg"], loss_function="RMSE",
                             random_seed=SEED, thread_count=1, verbose=0, allow_writing_files=False, od_type="Iter", od_wait=PATIENCE)


class GBMSuite:
    """Fits B1 / B1c / B2 / B4d / B6 (and the inputs of B3) on one training window. predict_multi(frame) -> {label: log-prediction},
    with B2 returned as the correction to add to FINAL and B3's inputs (G candidates + chosen (which, w)) in self.info."""
    def __init__(self, feat, which=("B1", "B1c", "B2", "B4d", "B6")):
        self.feat, self.which = feat, tuple(which); self.info = {}

    def _mk(self, variant, cfg, n, alpha=None):
        if variant == "B1c": return _cb(cfg, n)
        mono = [1 if f in ("base", "logd") else 0 for f in FEATS] if variant == "B6" else None
        return _lgb(cfg, n, "huber" if variant == "B4d" else "regression", alpha, mono)

    def _target(self, variant, P, y):
        return y - P.struct_oof if variant == "B2" else y

    def _tune(self, variant, blocks_prep, seed_parts):
        """blocks_prep: list of (Prepared on inner train, frame_tr, y_tr, frame_va, y_va). Returns (cfg, n_trees, score)."""
        extra = dict(alpha=HUBER_ALPHAS) if variant == "B4d" else None
        space, ncfg = (CB_SPACE, N_CFG_CB) if variant == "B1c" else (LGB_SPACE, N_CFG_LGB)
        cfgs = draw_configs(space, ncfg, seed_parts + (VARIANTS[variant],), extra)
        pre = []
        for P, ftr, ytr, fva, yva in blocks_prep:
            Xva, struct_va = P.X(fva); yv = np.exp(yva); ok = yv / fva.distance.values <= 4.0
            pre.append((P, self._target(variant, P, ytr), Xva, struct_va, (yva - struct_va) if variant == "B2" else yva, ok, yv))
        out = []
        for cfg in cfgs:
            sc, its = [], []
            for P, tgt_tr, Xva, struct_va, tgt_va, ok, yv in pre:
                m = self._mk(variant, cfg, MAX_TREES, cfg.get("alpha"))
                if variant == "B1c":
                    m.fit(P.X_tr, tgt_tr, eval_set=(Xva[ok], tgt_va[ok]), early_stopping_rounds=PATIENCE); it = int(m.get_best_iteration()) + 1
                    pred = m.predict(Xva)
                else:
                    import lightgbm as lgb
                    m.fit(P.X_tr, tgt_tr, eval_set=[(Xva[ok], tgt_va[ok])], eval_metric="l2", callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
                    it = int(m.best_iteration_ or MAX_TREES); pred = m.predict(Xva, num_iteration=it)
                tot = pred + (struct_va if variant == "B2" else 0.0)
                sc.append(np.abs(np.exp(tot) - yv)[ok].mean()); its.append(it)
            out.append((float(np.mean(sc)), cfg, int(round(np.mean(its)))))
        return min(out, key=lambda t: t[0])

    def fit(self, frame, y_log, w=None, origin=None):
        o = pd.Timestamp(origin); seed_parts = (SEED, o.month)
        self.wmed = frame.weight_abs.median()
        blocks = _inner_blocks(frame.date, origin)
        bp, F_inner = [], []
        for tr, va in blocks:
            v0 = pd.Timestamp(frame.date[va].min().normalize())
            Pi = Prepared(self.feat, frame[tr], y_log[tr], v0)
            bp.append((Pi, frame[tr], y_log[tr], frame[va], y_log[va]))
            _, sva = Pi.X(frame[va]); F_inner.append(sva)
        self.P = Prepared(self.feat, frame, y_log, origin)
        yv_all = [np.exp(b[4]) for b in bp]; ok_all = [yv / b[3].distance.values <= 4.0 for yv, b in zip(yv_all, bp)]
        self.models, self.cfgs, self.info = {}, {}, {}
        self.G_inner = {}
        for v in self.which:
            if not bp: self.models[v] = None; continue
            score, cfg, n = self._tune(v, bp, seed_parts)
            base_score = float(np.mean([np.abs(np.exp(s) - yv)[ok].mean() for s, yv, ok in zip(F_inner, yv_all, ok_all)]))   # FINAL-structure (zero correction) inner score
            self.info[v] = dict(score=score, n_trees=n, cfg={k: (float(x) if not isinstance(x, (int, float)) else x) for k, x in cfg.items()}, zero_score=base_score)
            if v == "B2" and score >= base_score:
                self.models[v] = None; self.info[v]["n_trees"] = 0; continue
            n = max(n, 1)
            m = self._mk(v, cfg, n, cfg.get("alpha")); tgt = self._target(v, self.P, y_log)
            m.fit(self.P.X_tr, tgt); self.models[v] = m
            # inner-fold predictions for B3's choice: refit on each inner train block with the same configuration
            gi = []
            for (Pi, ftr, ytr, fva, yva), s in zip(bp, F_inner):
                mm = self._mk(v, cfg, n, cfg.get("alpha")); mm.fit(Pi.X_tr, self._target(v, Pi, ytr)); Xv, sv = Pi.X(fva)
                gi.append(mm.predict(Xv) + (sv if v == "B2" else 0.0))
            self.G_inner[v] = gi
        # B3: choose G in {B1, B2} and w on the inner blocks
        self.info["B3"] = dict(which="none", w=0.0, score=None)
        if bp and "B1" in self.G_inner or "B2" in self.G_inner:
            best = (float(np.mean([np.abs(np.exp(s) - yv)[ok].mean() for s, yv, ok in zip(F_inner, yv_all, ok_all)])), "none", 0.0)
            for v in ("B1", "B2"):
                if v not in self.G_inner: continue
                for wt in np.round(np.arange(0.1, 1.01, 0.1), 1):
                    sc = np.mean([np.abs(np.exp((1 - wt) * s + wt * g) - yv)[ok].mean() for s, g, yv, ok in zip(F_inner, self.G_inner[v], yv_all, ok_all)])
                    if sc < best[0]: best = (float(sc), v, float(wt))
            self.info["B3"] = dict(which=best[1], w=best[2], score=best[0])
        self.chosen_eps = None; self.coef_ = pd.Series(dtype=float)
        return self

    def predict_multi(self, frame):
        X, struct = self.P.X(frame); out = {}
        for v, m in self.models.items():
            if m is None: out[v] = np.zeros(len(frame)) if v == "B2" else None; continue
            out[v] = m.predict(X)
        for v in ("B1", "B1c", "B4d", "B6"):
            if v in out and out[v] is None: out[v] = struct          # no inner blocks: fall back to the FINAL structure
        out["struct"] = struct
        return out
