"""Phase 3C A3: second, separate implementation of C3b (Huber-style outlier down-weights) written from the REGISTERED SPECIFICATION
(docs/p3b_preregistration.md section 4, C3b; weighted effect formula of C2a) using only the independent A5 building blocks (src.p3b_indep: data loading, design matrix, KMeans
partitions, inner blocks). It imports nothing from the model code in src/p3b_models.py, src/models.py or the harness.
Honest caveat: it was written by the same author who had read src/p3b_models.py HuberWeighted/CityShrinkW, so it is a re-implementation from the spec, not a blind one.

Where the registered text is silent, each choice is an explicit flag (`readings` below) so the alternatives can be quantified:
  centre   : residual centring in the weight rule. 'median' (code: |r - median(r)|) or 'zero' (spec wording: c s / |r|).
  cv_w     : whether the weights also enter the inner temporal CV that selects the city/lane shrinkage strengths (code: yes).
  prior_w  : whether the region-mean prior of the shrunk effects is the WEIGHTED mean (code: yes) or the unweighted mean.
  rcentre_w: whether the residual is centred by the weighted (code) or unweighted mean before the effects are formed.
  w_struct / w_city: where the weights enter (spec: both).
"""
import numpy as np
import pandas as pd

from . import p3b_indep as I

C = 1.345
BASE = dict(c=C, centre="median", cv_w=True, prior_w=True, rcentre_w=True, w_struct=True, w_city=True)


def wridge(X, y, w, alpha=1.0):
    """weighted ridge with unpenalised intercept: min sum w (y - b0 - X b)^2 + alpha |b|^2 (centred at weighted means)."""
    W = w / 1.0; sw = W.sum(); xm = (W[:, None] * X).sum(0) / sw; ym = (W * y).sum() / sw; Xc = X - xm
    b = np.linalg.solve(Xc.T @ (W[:, None] * Xc) + alpha * np.eye(X.shape[1]), Xc.T @ (W * (y - ym)))
    return ym - xm @ b, b


def huber_weights(r, c=C, centre="median"):
    """w = min(1, c s / |r - m|), s = 1.4826 MAD(r) (MAD about the median), m = median(r) or 0."""
    med = np.median(r); s = 1.4826 * np.median(np.abs(r - med)); m = med if centre == "median" else 0.0
    return np.minimum(1.0, c * s / np.maximum(np.abs(r - m), 1e-12))


class WShrink(I.Shrink):
    """shared shrunk city effect (symmetric) + shrunk lane effect, with row weights: effect = (sum w r + lam mu) / (sum w + lam); lane effect = sum w res / (sum w + lam_l)."""
    def effects_w(self, d, r, lam_c, lam_l, w, prior_w=True, rcentre_w=True):
        r = r - (np.average(r, weights=w) if rcentre_w else r.mean())
        po, dd = d.po.values, d.do.values; ro, rd = self.reg(d, "pickup"), self.reg(d, "delivery"); k = self.km.n_clusters
        eo = np.zeros(len(r)); ed = np.zeros(len(r)); keys = np.r_[po, dd]; reg = np.r_[ro, rd]; ww = np.r_[w, w]
        cityreg = np.full(self.nc, -1); cityreg[keys[::-1]] = reg[::-1]
        for _ in range(3):
            v = np.r_[r - ed, r - eo]
            cnt = np.bincount(keys, weights=ww, minlength=self.nc); s = np.bincount(keys, weights=ww * v, minlength=self.nc)
            pw = ww if prior_w else np.ones_like(ww)
            rc = np.bincount(reg, weights=pw, minlength=k); rs = np.bincount(reg, weights=pw * v, minlength=k); rm = np.where(rc > 0, rs / np.maximum(rc, 1e-300), np.average(v, weights=pw))
            present = np.bincount(keys, minlength=self.nc) > 0
            eff = np.where(present, (s + lam_c * rm[np.maximum(cityreg, 0)]) / (cnt + lam_c), np.nan); eo, ed = eff[po], eff[dd]
        lane = po.astype(np.int64) * self.nc + dd; res = r - eo - ed; u, inv = np.unique(lane, return_inverse=True)
        el = dict(zip(u, np.bincount(inv, weights=w * res) / (np.bincount(inv, weights=w) + lam_l)))
        kn = d[["pickup", "pickup_lat", "pickup_lon", "po"]].set_axis(["c", "lat", "lon", "id"], axis=1)
        kn = pd.concat([kn, d[["delivery", "delivery_lat", "delivery_lon", "do"]].set_axis(["c", "lat", "lon", "id"], axis=1)]).drop_duplicates("id")
        return dict(eff=eff, rm=rm, el=el, kn=kn)


def fit_member(tr, o, km, ncity, rd, design_kw):
    """one bagged member: weights from the first-pass structural L2 fit, weighted structure, weighted shrunk city + lane effects."""
    y = tr.y.values; dz = I.Design(**design_kw).fit(tr); X = dz.X(tr)
    b0, b = I.ridge(X, y); r1 = y - b0 - X @ b; w = huber_weights(r1, rd["c"], rd["centre"]) if rd["c"] is not None else np.ones(len(y))
    ws = w if rd["w_struct"] else np.ones(len(y)); wc = w if rd["w_city"] else np.ones(len(y))
    b0, b = wridge(X, y, ws); bp = b0 + X @ b; r = y - bp
    S = WShrink(km, ncity); a, v = I.split_cut(tr, o); da, dv = tr[a], tr[v]; yv = np.exp(y[v]); ok = yv / tr.distance.values[v] <= 4.0
    wa = wc[a] if rd["cv_w"] else np.ones(a.sum())
    def score(lc, ll):
        E = S.effects_w(da, r[a], lc, ll, wa, rd["prior_w"], rd["rcentre_w"]); return np.abs(np.exp(bp[v] + S.apply(dv, E)) - yv)[ok].mean()
    lc = min(I.GRID, key=lambda g: score(g, 1e9)); ll = min(I.GRID, key=lambda g: score(lc, g))
    S.E = S.effects_w(tr, r, lc, ll, wc, rd["prior_w"], rd["rcentre_w"]); S.lc, S.ll = lc, ll
    return dz, b0, b, S, w


def fit_predict_c3b(tr, te, o, ncity, readings=None, n_bag=20, design_kw=None):
    rd = {**BASE, **(readings or {})}; design_kw = design_kw or dict(dow=True, dist_terms=True)
    preds = []
    for i in range(n_bag):
        km, _ = I.partition(tr, 6, "random", order_seed=i, seed=i)
        dz, b0, b, S, w = fit_member(tr, o, km, ncity, rd, design_kw)
        preds.append(np.exp(b0 + dz.X(te) @ b + S.apply(te, S.E)))
    return np.mean(preds, axis=0)


def run_c3b(d, ncity, readings=None, origins=None, holdout=True, n_bag=20, design_kw=None):
    res = dict(roll={}, hold={})
    for key in (origins or I.ORIG):
        o = I.ORIG[key]; _, end = I.test_range(o); tr = d[d.date < o]; te = d[(d.date >= o) & (d.date <= end)]
        res["roll"][key] = (te.rid.values, fit_predict_c3b(tr, te, o, ncity, readings, n_bag, design_kw))
        if holdout and key in I.COMMON:
            for rep, new in enumerate(I.city_plan(d, key)):
                m_tr = ~(tr.pickup.isin(new) | tr.delivery.isin(new)).values; m_te = (te.pickup.isin(new) | te.delivery.isin(new)).values
                res["hold"][(key, rep)] = (te.rid.values[m_te], fit_predict_c3b(tr[m_tr], te[m_te], o, ncity, readings, n_bag, design_kw))
    return res
