"""Models operate on label-free frames; labels come in only as y_log at fit time (training rows only).
Protocol: fit(frame, y_log, w=None, origin=None); predict_log(frame)."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import HuberRegressor, Ridge

from .io import SEED
from .features import LABEL
from .regions import LEGACY, fit_regions

HUBER_GRID = (1.1, 1.35, 2.0, 3.0)          # sklearn epsilon (units of estimated scale)
LGBM_HUBER_GRID = (0.05, 0.1, 0.2)         # LightGBM alpha = delta on the log-rate scale
SHRINK_GRID = (2, 5, 10, 20, 50, 100, 300, 1000)


def irls_lad(X, y, w=None, n_iter=100, eps=1e-6, tol=1e-9):
    """Least-absolute-deviation fit (median regression) by iteratively reweighted least squares.
    (HiGHS QuantileRegressor takes ~25 s per fit on 40k rows; tests/test_models.py checks the two agree.)"""
    n = len(y); w = np.ones(n) if w is None else np.asarray(w, float)
    X1 = np.c_[np.ones(n), X]
    beta = np.linalg.lstsq(X1 * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    for _ in range(n_iter):
        r = y - X1 @ beta
        wt = w / np.maximum(np.abs(r), eps)
        A = X1.T @ (X1 * wt[:, None]); b = X1.T @ (wt * y)
        new = np.linalg.solve(A + 1e-10 * np.eye(A.shape[0]), b)
        if np.max(np.abs(new - beta)) < tol:
            beta = new; break
        beta = new
    return beta[0], beta[1:]


class _Lin:
    """Tiny container so every loss exposes intercept_/coef_/predict."""
    def __init__(self, b0, b): self.intercept_, self.coef_ = b0, np.asarray(b)
    def predict(self, X): return self.intercept_ + np.asarray(X) @ self.coef_


def _fit_lin(loss, X, y, w, alpha=1.0, eps=1.35):
    if loss == "l2":
        m = Ridge(alpha=alpha).fit(X, y, sample_weight=w); return _Lin(m.intercept_, m.coef_)
    if loss == "l1":
        return _Lin(*irls_lad(X, y, w))
    if loss == "huber":
        m = HuberRegressor(epsilon=eps, alpha=0.0, max_iter=500, tol=1e-7).fit(X, y, sample_weight=w); return _Lin(m.intercept_, m.coef_)
    raise ValueError(loss)


def _inner_blocks(dates, origin):
    """Two nested time folds inside the training window: validate on the last and the second-to-last 28 days."""
    d = pd.to_datetime(dates).values
    o = np.datetime64(pd.Timestamp(origin))
    out = []
    for b in (1, 2):
        v0, v1 = o - np.timedelta64(28 * b, "D"), o - np.timedelta64(28 * (b - 1), "D")
        tr, va = d < v0, (d >= v0) & (d < v1)
        if tr.sum() > 500 and va.sum() > 100:
            out.append((tr, va))
    return out


class LogLinear:
    """log(rate) ~ features. loss: 'l2' (ridge alpha=1, = Phase-0 B3 family), 'l1' (median), 'huber' (delta by nested time CV)."""
    def __init__(self, feat, loss="l2", alpha=1.0, eps=None):
        self.feat, self.loss, self.alpha, self.eps = feat, loss, alpha, eps
        self.chosen_eps = None

    def fit(self, frame, y_log, w=None, origin=None):
        self.feat.fit(frame); X = self.feat.transform(frame); self.names = list(X.columns); Xv = X.values
        eps = self.eps
        if self.loss == "huber" and eps is None:
            blocks = _inner_blocks(frame.date, origin)
            best = None
            for e in HUBER_GRID:
                errs = []
                for tr, va in blocks:
                    m = _fit_lin("huber", Xv[tr], y_log[tr], None if w is None else w[tr], eps=e)
                    errs.append(np.abs(np.exp(m.predict(Xv[va])) - np.exp(y_log[va])).mean())
                s = np.mean(errs) if errs else 0
                if best is None or s < best[0]: best = (s, e)
            eps = best[1]
        self.chosen_eps = eps
        self.m = _fit_lin(self.loss, Xv, y_log, w, alpha=self.alpha, eps=eps or 1.35)
        self.coef_ = pd.Series(np.r_[self.m.intercept_, self.m.coef_], index=["intercept"] + self.names)
        return self

    def predict_log(self, frame):
        return self.m.predict(self.feat.transform(frame).values)


class LGBM:
    """Fixed small LightGBM config on the log target. No tuning (Phase 2)."""
    def __init__(self, feat, loss="l2", delta=None):
        self.feat, self.loss, self.delta = feat, loss, delta

    def _mk(self, delta=None):
        import lightgbm as lgb
        kw = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50, random_state=SEED,
                  n_jobs=4, verbose=-1, deterministic=True, force_row_wise=True)
        obj = {"l2": "regression", "l1": "regression_l1", "huber": "huber"}[self.loss]
        if self.loss == "huber": kw["alpha"] = delta
        return lgb.LGBMRegressor(objective=obj, **kw)

    def fit(self, frame, y_log, w=None, origin=None):
        self.feat.fit(frame); X = self.feat.transform(frame); self.names = list(X.columns); Xv = X.values
        delta = self.delta
        if self.loss == "huber" and delta is None:
            blocks = _inner_blocks(frame.date, origin); best = None
            for dl in LGBM_HUBER_GRID:
                errs = []
                for tr, va in blocks:
                    m = self._mk(dl).fit(Xv[tr], y_log[tr], sample_weight=None if w is None else w[tr])
                    errs.append(np.abs(np.exp(m.predict(Xv[va])) - np.exp(y_log[va])).mean())
                s = np.mean(errs) if errs else 0
                if best is None or s < best[0]: best = (s, dl)
            delta = best[1]
        self.chosen_eps = delta
        self.m = self._mk(delta).fit(Xv, y_log, sample_weight=w)
        self.coef_ = pd.Series(self.m.feature_importances_, index=self.names)
        return self

    def predict_log(self, frame):
        return self.m.predict(self.feat.transform(frame).values)


class TwoStageLevel:
    """S3. Stage 1: structure from ALL given rows (inner model). Stage 2: only the level is re-estimated, as the
    mean residual of the most recent `weeks` (or an exponentially weighted mean with half-life `half_life_weeks`),
    then held constant over the test horizon (no labels exist there)."""
    def __init__(self, inner, weeks=None, half_life_weeks=None):
        assert (weeks is None) != (half_life_weeks is None)
        self.inner, self.weeks, self.hl = inner, weeks, half_life_weeks

    def fit(self, frame, y_log, w=None, origin=None):
        assert (frame.date < pd.Timestamp(origin)).all(), "level adaptation may only use rows strictly before the origin"
        self.inner.fit(frame, y_log, w, origin)
        r = y_log - self.inner.predict_log(frame)
        age = (pd.Timestamp(origin) - frame.date).dt.days.values.astype(float)
        if self.weeks is not None:
            m = age <= 7 * self.weeks
            self.delta = float(r[m].mean())
        else:
            ww = 0.5 ** (age / (7 * self.hl)); self.delta = float((ww * r).sum() / ww.sum())
        self.coef_ = self.inner.coef_
        return self

    def predict_log(self, frame):
        return self.inner.predict_log(frame) + self.delta


def haversine_km(lat, lon, lats, lons):
    """Distance in km from one point to arrays of points."""
    p1, p2 = np.deg2rad(lat), np.deg2rad(np.asarray(lats, float)); dl = np.deg2rad(np.asarray(lons, float) - lon); dp = p2 - p1
    h = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


class CityShrink:
    """P4 (d)/(e): after a base model, add shrunk origin / destination (and optionally lane) residual effects.
    effect_c = (sum r_c + lam * prior) / (n_c + lam); prior = mean residual of the city's KMeans region
    (cities with n=0, i.e. unseen, get exactly the region mean). Lane effects shrink to 0.
    lam chosen by nested time CV inside the training window (never the test fold)."""
    def __init__(self, base, use_origin=True, use_dest=True, use_lane=False, region_k=6, grid=SHRINK_GRID, symmetric=False,
                 nn_km=None, regions=None):
        self.base, self.uo, self.ud, self.ul, self.k, self.grid = base, use_origin, use_dest, use_lane, region_k, grid
        self.regions = dict(LEGACY) if regions is None else dict(regions)     # Phase 2C: explicit partition recipe (src/regions.py)
        self.sym = symmetric                  # one city effect used at both ends (no headhaul/backhaul asymmetry)
        self.nn_km = nn_km                    # Phase 2A challenger N: unseen city -> nearest known city's effect if within nn_km, else region mean

    # --- helpers
    def _regions(self, df):
        self.km = fit_regions(df, self.k, **self.regions)

    def _reg(self, df, side):
        return self.km.predict(np.c_[df[f"{side}_lat"].values, df[f"{side}_lon"].values])

    @staticmethod
    def _effects(keys, r, region, lam, n_reg):
        """-> (dict key->effect, region mean array). keys: array of city names, region: array of region ids per row."""
        df = pd.DataFrame({"k": keys, "r": r, "g": region})
        reg_mean = df.groupby("g").r.mean().reindex(range(n_reg)).fillna(df.r.mean()).values
        g = df.groupby("k").agg(s=("r", "sum"), n=("r", "size"), g=("g", "first"))
        eff = (g.s + lam * reg_mean[g.g.values]) / (g.n + lam)
        return eff.to_dict(), reg_mean

    def _fit_effects(self, df, r, lam_c, lam_l):
        r = r - r.mean()          # effects are deviations from the level; the base intercept owns the level
        po, pd_ = df.pickup.values, df.delivery.values
        ro, rd = self._reg(df, "pickup"), self._reg(df, "delivery")
        eo = ed = {}; mo = md = np.zeros(self.k); el = {}
        eo_row = np.zeros(len(r)); ed_row = np.zeros(len(r))
        for _ in range(3):                                    # backfitting
            if self.sym:
                keys = np.concatenate([po, pd_]); reg = np.concatenate([ro, rd])
                e, m = self._effects(keys, np.concatenate([r - ed_row, r - eo_row]), reg, lam_c, self.k)
                eo = ed = e; mo = md = m
                eo_row = pd.Series(po).map(e).values; ed_row = pd.Series(pd_).map(e).values
                continue
            if self.uo:
                eo, mo = self._effects(po, r - ed_row, ro, lam_c, self.k); eo_row = pd.Series(po).map(eo).values
            if self.ud:
                ed, md = self._effects(pd_, r - eo_row, rd, lam_c, self.k); ed_row = pd.Series(pd_).map(ed).values
        if self.ul:
            lane = df.pickup.values + "->" + df.delivery.values
            res = r - eo_row - ed_row
            g = pd.DataFrame({"l": lane, "r": res}).groupby("l").r.agg(["sum", "size"])
            el = (g["sum"] / (g["size"] + lam_l)).to_dict()
        kn = pd.concat([df[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["c", "lat", "lon"], axis=1),
                        df[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["c", "lat", "lon"], axis=1)]).drop_duplicates("c")
        return dict(eo=eo, ed=ed, mo=mo, md=md, el=el, kn=(kn.c.values, kn.lat.values, kn.lon.values))

    def _city_eff(self, df, side, emap, marr, E):
        names = df[side].values
        eff = pd.Series(names).map(emap)
        miss = eff.isna().values
        out = np.where(miss, marr[self._reg(df, side)], eff.values)
        if self.nn_km is not None and miss.any():
            kc, klat, klon = E["kn"]
            lat, lon = df[f"{side}_lat"].values, df[f"{side}_lon"].values
            for c in np.unique(names[miss]):
                idx = names == c
                d = haversine_km(lat[idx][0], lon[idx][0], klat, klon); j = int(np.argmin(d))
                if d[j] <= self.nn_km and kc[j] in emap: out[idx] = emap[kc[j]]
        return out

    def components(self, df, E=None):
        """(origin-city effect, destination-city effect, lane effect) per row, as used in the prediction."""
        E = E or self.E; z = np.zeros(len(df))
        co = self._city_eff(df, "pickup", E["eo"], E["mo"], E) if self.uo else z
        cd = self._city_eff(df, "delivery", E["ed"], E["md"], E) if self.ud else z
        cl = pd.Series(df.pickup.values + "->" + df.delivery.values).map(E["el"]).fillna(0.0).values if self.ul else z
        return co, cd, cl

    def _apply(self, E, df):
        return sum(self.components(df, E))

    def fit(self, frame, y_log, w=None, origin=None):
        self.base.fit(frame, y_log, w, origin)
        base = self.base.predict_log(frame); r = y_log - base
        self._regions(frame)
        o = pd.Timestamp(origin); cut = o - pd.Timedelta(days=61)
        if frame.date.min() > cut - pd.Timedelta(days=30):
            cut = frame.date.min() + (o - frame.date.min()) / 2
        tr, va = (frame.date < cut).values, (frame.date >= cut).values
        yv = np.exp(y_log[va])
        # robust selection criterion: ignore rate-per-mile > 4 rows of the INNER validation block (training labels only);
        # all-row MAE here is dominated by a handful of outliers and picked lam=2 in some origins
        ok = (yv / frame.distance.values[va]) <= 4.0
        def score(lc, ll):
            E = self._fit_effects(frame[tr], r[tr], lc, ll)
            return np.abs(np.exp(base[va] + self._apply(E, frame[va])) - yv)[ok].mean()
        self.lam_c, self.lam_l = 1.0, 1.0
        if self.uo or self.ud:
            self.lam_c = min(self.grid, key=lambda g: score(g, 1e9))
        if self.ul:
            self.lam_l = min(self.grid, key=lambda g: score(self.lam_c, g))
        self.E = self._fit_effects(frame, r, self.lam_c, self.lam_l)
        self.coef_ = self.base.coef_
        return self

    def predict_log(self, frame):
        return self.base.predict_log(frame) + self._apply(self.E, frame)


class Bagged:
    """Phase 2C F2: average the PREDICTIONS (in rate space) of several complete models, each built on its own region partition.
    Every member is fitted on exactly the same rows; nothing is shared except the data."""
    def __init__(self, members):
        self.members = list(members)

    def fit(self, frame, y_log, w=None, origin=None):
        for m in self.members: m.fit(frame, y_log, w, origin)
        self.coef_ = self.members[0].coef_; self.chosen_eps = None
        return self

    def predict_log(self, frame):
        return np.log(np.mean([np.exp(m.predict_log(frame)) for m in self.members], axis=0))


class JointRidgeCity:
    """Phase 2A challenger J. One joint ridge regression: log(rate) ~ base features (unpenalised intercept, ridge alpha on the
    base coefficients exactly as LogLinear) + shared city membership (+1 for EITHER endpoint, one coefficient per city,
    penalty lam_c) + lane membership (penalty lam_l). Penalties chosen by the same nested time CV as CityShrink (inner
    validation rows with rate-per-mile <= 4, training labels only). Unseen city -> row-weighted mean of the fitted city
    coefficients of its KMeans region (the incumbent's region fallback); unseen lane -> 0."""
    def __init__(self, feat, region_k=6, grid=SHRINK_GRID, use_lane=True, alpha=1.0):
        self.feat, self.k, self.grid, self.ul, self.alpha = feat, region_k, grid, use_lane, alpha

    def _design(self, frame):
        from scipy import sparse
        n = len(frame)
        Xb = self.feat.transform(frame).values
        base = sparse.csr_matrix(np.c_[np.ones(n), Xb])
        po, pdl = frame.pickup.values, frame.delivery.values
        ci = {c: i for i, c in enumerate(self.cities)}
        rows = np.r_[np.arange(n), np.arange(n)]
        cols = np.r_[[ci.get(c, -1) for c in po], [ci.get(c, -1) for c in pdl]]
        ok = cols >= 0
        C = sparse.csr_matrix((np.ones(ok.sum()), (rows[ok], cols[ok])), shape=(n, len(self.cities)))
        mats = [base, C]
        if self.ul:
            li = {l: i for i, l in enumerate(self.lanes)}
            lc = np.array([li.get(l, -1) for l in po + "->" + pdl]); okl = lc >= 0
            L = sparse.csr_matrix((np.ones(okl.sum()), (np.where(okl)[0], lc[okl])), shape=(n, len(self.lanes)))
            mats.append(L)
        return sparse.hstack(mats).tocsr()

    def _pen(self, lc, ll):
        nb = 1 + len(self.names)
        pen = np.r_[0.0, np.full(nb - 1, self.alpha), np.full(len(self.cities), lc)]
        if self.ul: pen = np.r_[pen, np.full(len(self.lanes), ll)]
        return pen

    def _solve(self, XtX, Xty, lc, ll):
        from scipy import sparse
        from scipy.sparse.linalg import spsolve
        A = (XtX + sparse.diags(self._pen(lc, ll) + 1e-9)).tocsc()          # lane block is diagonal: sparse solve is ~100x faster than dense
        return spsolve(A, Xty)

    def fit(self, frame, y_log, w=None, origin=None):
        self.feat.fit(frame); self.names = list(self.feat.transform(frame.head(2)).columns)
        self.cities = sorted(set(frame.pickup) | set(frame.delivery))
        self.lanes = sorted(set(frame.pickup + "->" + frame.delivery)) if self.ul else []
        c = pd.concat([frame[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["c", "lat", "lon"], axis=1),
                       frame[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["c", "lat", "lon"], axis=1)]).drop_duplicates("c")
        self.km = KMeans(self.k, n_init=10, random_state=SEED).fit(c[["lat", "lon"]].values)
        X = self._design(frame)
        o = pd.Timestamp(origin); cut = o - pd.Timedelta(days=61)
        if frame.date.min() > cut - pd.Timedelta(days=30):
            cut = frame.date.min() + (o - frame.date.min()) / 2
        tr, va = (frame.date < cut).values, (frame.date >= cut).values
        yv = np.exp(y_log[va]); ok = (yv / frame.distance.values[va]) <= 4.0
        Xtr, Xva = X[tr], X[va]; A = (Xtr.T @ Xtr).tocsc(); b = Xtr.T @ y_log[tr]
        def score(lc, ll):
            th = self._solve(A, b, lc, ll)
            return np.abs(np.exp(Xva @ th) - yv)[ok].mean()
        self.lam_c, self.lam_l = 1.0, 1.0
        self.lam_c = min(self.grid, key=lambda g: score(g, 1e9))
        if self.ul: self.lam_l = min(self.grid, key=lambda g: score(self.lam_c, g))
        th = self._solve((X.T @ X).tocsc(), X.T @ y_log, self.lam_c, self.lam_l)
        nb = 1 + len(self.names); self.theta = th
        self.beta = th[:nb]; self.city_eff = dict(zip(self.cities, th[nb:nb + len(self.cities)]))
        self.lane_eff = dict(zip(self.lanes, th[nb + len(self.cities):])) if self.ul else {}
        # region fallback: row-weighted mean of fitted city coefficients over endpoint occurrences in the region
        keys = np.r_[frame.pickup.values, frame.delivery.values]
        reg = np.r_[self._reg(frame, "pickup"), self._reg(frame, "delivery")]
        e = pd.Series(keys).map(self.city_eff).values
        self.region_mean = pd.Series(e).groupby(reg).mean().reindex(range(self.k)).fillna(np.mean(e)).values
        self.coef_ = pd.Series(self.beta, index=["intercept"] + self.names)
        return self

    def _reg(self, df, side):
        return self.km.predict(np.c_[df[f"{side}_lat"].values, df[f"{side}_lon"].values])

    def predict_log(self, frame):
        Xb = self.feat.transform(frame).values
        out = self.beta[0] + Xb @ self.beta[1:]
        for side in ("pickup", "delivery"):
            eff = pd.Series(frame[side].values).map(self.city_eff)
            out = out + np.where(eff.isna().values, self.region_mean[self._reg(frame, side)], eff.values)
        if self.ul:
            out = out + pd.Series(frame.pickup.values + "->" + frame.delivery.values).map(self.lane_eff).fillna(0.0).values
        return out


class ResidualGBM:
    """Phase 2A (E4a) diagnostic: one shallow, strongly regularised LightGBM fitted on the log residuals of an inner model
    (CityShrink over LogLinear). Fixed config: max_depth 3, num_leaves 8, min_child_samples 200, learning_rate 0.03,
    subsample 0.8, colsample 0.8. The NUMBER of trees is chosen by nested time CV inside the training window (the last two
    28-day blocks; early stopping on clean validation rows, 0 trees if the validation loss never beats the zero correction).
    Features: log-distance, equipment, weight_abs + flags, day-of-week, regions, shrunk city effects, lane effect."""
    FEATS = ["logd", "equip", "weight_abs", "weight_was_negative", "weight_at_cap", "weight_missing", "dow", "reg_o", "reg_d", "city_o", "city_d", "lane"]

    def __init__(self, inner, max_trees=800, patience=50):
        self.inner, self.max_trees, self.patience = inner, max_trees, patience

    def _mk(self, n):
        import lightgbm as lgb
        return lgb.LGBMRegressor(objective="regression", n_estimators=n, learning_rate=0.03, max_depth=3, num_leaves=8, min_child_samples=200,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, n_jobs=4, verbose=-1,
                                 deterministic=True, force_row_wise=True, boost_from_average=False)

    def features(self, frame):
        co, cd, cl = self.inner.components(frame)
        eq = frame.equipment.map({"Dry Van": 0, "Flatbed": 1, "Reefer": 2}).values
        return pd.DataFrame(dict(logd=np.log(frame.distance.values), equip=eq, weight_abs=frame.weight_abs.fillna(self.wmed).values,
                                 weight_was_negative=frame.weight_was_negative.values, weight_at_cap=frame.weight_at_cap.values,
                                 weight_missing=frame.weight_missing.values, dow=frame.date.dt.dayofweek.values,
                                 reg_o=self.inner._reg(frame, "pickup"), reg_d=self.inner._reg(frame, "delivery"),
                                 city_o=co, city_d=cd, lane=cl), index=frame.index)[self.FEATS]

    def fit(self, frame, y_log, w=None, origin=None):
        import lightgbm as lgb
        self.inner.fit(frame, y_log, w, origin); self.wmed = frame.weight_abs.median()
        r = y_log - self.inner.predict_log(frame); X = self.features(frame).values
        clean = (np.exp(y_log) / frame.distance.values) <= 4.0             # training labels only
        counts = []
        for tr, va in _inner_blocks(frame.date, origin):
            v = va & clean
            if v.sum() < 50: continue
            m = self._mk(self.max_trees).fit(X[tr], r[tr], eval_set=[(X[v], r[v])], callbacks=[lgb.early_stopping(self.patience, verbose=False)])
            loss0 = float(np.mean(r[v] ** 2)); best = float(m.best_score_["valid_0"]["l2"])
            counts.append(int(m.best_iteration_) if best < loss0 else 0)
        self.n_trees = int(round(np.mean(counts))) if counts else 0
        self.gbm = self._mk(self.n_trees).fit(X, r) if self.n_trees > 0 else None
        self.chosen_eps = self.n_trees; self.coef_ = self.inner.coef_
        return self

    def correction(self, frame):
        return np.zeros(len(frame)) if self.gbm is None else self.gbm.predict(self.features(frame).values)

    def predict_log(self, frame):
        return self.inner.predict_log(frame) + self.correction(frame)
