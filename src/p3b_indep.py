"""A5: INDEPENDENT re-implementation of the evaluation and of the Phase 2A / 2C models, written from the specification in docs/p3b_preregistration.md
(section 2, A5) and the experiment descriptions, WITHOUT importing anything from src/ (only numpy / pandas / scipy / scikit-learn KMeans as libraries).
Reads data/train_test.csv itself. Used by scripts/p3b_a5_reproduce.py, which compares its numbers with the original tables cell by cell."""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.sparse.linalg import spsolve
from sklearn.cluster import KMeans

SEED = 42; CAP = 47500; GRID = (2, 5, 10, 20, 50, 100, 300, 1000); HGRID = (1.1, 1.35, 2.0, 3.0)
ORIG = {f"R{i + 1}": pd.Timestamp(f"2025-{m:02d}-01") for i, m in enumerate(range(4, 10))}
LAST = pd.Timestamp("2025-10-31"); COMMON = ["R4", "R5", "R6"]; SEEN_SHARE, NEW_SHARE = 0.8794, 0.1206
BINS = [0, 150, 300, 500, 800, 1200, 2000, 4000]


# ------------------------------------------------------------------------------------------------ data
def load(path):
    d = pd.read_csv(path, parse_dates=["date"]).reset_index(drop=True)
    d["wabs"] = d.weight.abs(); d["wneg"] = (d.weight < 0).astype(float); d["wcap"] = (d.wabs == CAP).astype(float); d["wmiss"] = d.weight.isna().astype(float)
    d["rid"] = np.arange(len(d)); d["y"] = np.log(d.posted_rate); d["out"] = d.posted_rate / d.distance > 4.0
    mon = d.date - pd.to_timedelta(d.date.dt.dayofweek, unit="D"); d["week"] = ((mon - pd.Timestamp("2024-12-30")).dt.days // 7).astype(int)
    cities = sorted(set(d.pickup) | set(d.delivery)); cid = {c: i for i, c in enumerate(cities)}
    d["po"] = d.pickup.map(cid).astype(int); d["do"] = d.delivery.map(cid).astype(int)
    d["bucket"] = pd.cut(d.distance, BINS, include_lowest=True).astype(str)
    return d, cities


def test_range(o):
    return o, min(o + pd.DateOffset(months=2) - pd.Timedelta(days=1), LAST)


def city_plan(d, key):
    o = ORIG[key]; pool = sorted(set(d[d.date < o].pickup) | set(d[d.date < o].delivery)); out = []
    for rep in range(10):
        rng = np.random.default_rng([SEED, o.month, rep]); out.append(set(rng.choice(pool, size=4, replace=False)))
    return out


# ------------------------------------------------------------------------------------------------ regions
def partition(tr, k, mode, order_seed=None, seed=SEED, n_init=10):
    c = pd.concat([tr[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["c", "lat", "lon"], axis=1), tr[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["c", "lat", "lon"], axis=1)]).drop_duplicates("c")
    if mode == "sorted": c = c.sort_values("c", kind="stable")
    if mode == "random": c = c.sort_values("c", kind="stable").sample(frac=1.0, random_state=order_seed)
    return KMeans(k, n_init=n_init, random_state=seed).fit(c[["lat", "lon"]].values), c


# ------------------------------------------------------------------------------------------------ design matrix
def ns_cols(x, t):
    K = len(t); dk = lambda j: (np.clip(x - t[j], 0, None) ** 3 - np.clip(x - t[K - 1], 0, None) ** 3) / (t[K - 1] - t[j])
    return np.column_stack([dk(j) - dk(K - 2) for j in range(K - 2)]) / (t[K - 1] - t[0]) ** 2


class Design:
    def __init__(self, dow=True, dist_terms=False, spline=None, reg_equip=None, dow_equip=False, w_equip=False): self.o = dict(dow=dow, dt=dist_terms, sp=spline, re=reg_equip, de=dow_equip, we=w_equip)

    def fit(self, tr, km_eq=None):
        self.eq = sorted(tr.equipment.unique())[1:]; self.wmed = tr.wabs.median(); wf = tr.wabs.fillna(self.wmed); self.wm, self.ws = wf.mean(), wf.std()
        self.ldm = np.log(tr.distance).mean(); self.knots = np.quantile(np.log(tr.distance), (0.1, 0.3, 0.5, 0.7, 0.9)); self.km_eq = km_eq
        return self

    def X(self, d):
        o = self.o; ld = np.log(d.distance.values); E = {e: (d.equipment.values == e).astype(float) for e in self.eq}; cols = [ld] + list(E.values())
        c = ld - self.ldm
        if o["dt"]: cols += [c ** 2] + [E[e] * c for e in self.eq]
        if o["sp"]:
            cols += list(ns_cols(ld, self.knots).T)
            if o["sp"] == "S1b": cols += [E[e] * c for e in self.eq]
        w = (d.wabs.fillna(self.wmed).values - self.wm) / self.ws; cols.append(w)
        if o["we"]: cols += [w * E[e] for e in self.eq]
        cols += [d.wneg.values, d.wcap.values, d.wmiss.values]
        dw = d.date.dt.dayofweek.values
        if o["dow"]: cols += [(dw == j).astype(float) for j in range(1, 7)]
        if o["de"]: cols += [(dw == j).astype(float) * E[e] for j in range(1, 7) for e in self.eq]
        if o["re"]:
            r0 = self.km_eq.predict(np.c_[d.pickup_lat.values, d.pickup_lon.values]); cols += [(r0 == r).astype(float) * E[e] for r in range(self.km_eq.n_clusters) for e in self.eq]
        return np.column_stack(cols)


# ------------------------------------------------------------------------------------------------ losses
def ridge(X, y, alpha=1.0):
    xm = X.mean(0); ym = y.mean(); Xc = X - xm; b = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - ym)); return ym - xm @ b, b


def lad(X, y):
    n = len(y); X1 = np.c_[np.ones(n), X]; b = np.linalg.lstsq(X1, y, rcond=None)[0]
    for _ in range(100):
        w = 1.0 / np.maximum(np.abs(y - X1 @ b), 1e-6); A = X1.T @ (X1 * w[:, None]) + 1e-10 * np.eye(X1.shape[1]); nb = np.linalg.solve(A, X1.T @ (w * y))
        if np.max(np.abs(nb - b)) < 1e-9: b = nb; break
        b = nb
    return b[0], b[1:]


def huber(X, y, eps):
    """Owen's concomitant-scale Huber objective (the one scikit-learn's HuberRegressor minimises, alpha = 0): sum (s + H_eps(r/s) s), s > 0, then L-BFGS-B."""
    n, p = X.shape; X1 = np.c_[X, np.ones(n)]
    def f(t):
        w, s = t[:-1], t[-1]; r = y - X1 @ w; z = np.abs(r) > eps * s; lin = np.abs(r[z])
        val = n * s + (r[~z] ** 2).sum() / s + (2 * eps * lin - s * eps ** 2).sum()
        g = np.empty(p + 2); g[-1] = n - ((r[~z] / s) ** 2).sum() - eps ** 2 * z.sum()
        g[:-1] = -2 * (X1[~z].T @ r[~z]) / s - 2 * eps * (X1[z].T @ np.sign(r[z]))
        return val, g
    t0 = np.r_[np.zeros(p + 1), 1.0]; lo = np.r_[[None] * (p + 1), np.finfo(float).eps * 10]
    res = minimize(f, t0, jac=True, method="L-BFGS-B", bounds=[(None, None)] * (p + 1) + [(np.finfo(float).eps * 10, None)], options=dict(maxiter=500, gtol=1e-7))
    w = res.x[:-1]; return w[-1], w[:-1]


def fit_loss(loss, X, y, eps=1.35):
    return ridge(X, y) if loss == "l2" else lad(X, y) if loss == "l1" else huber(X, y, eps)


def inner_blocks(dates, o):
    out = []
    for b in (1, 2):
        v0, v1 = o - pd.Timedelta(days=28 * b), o - pd.Timedelta(days=28 * (b - 1)); tr, va = (dates < v0).values, ((dates >= v0) & (dates < v1)).values
        if tr.sum() > 500 and va.sum() > 100: out.append((tr, va))
    return out


# ------------------------------------------------------------------------------------------------ base model
class Base:
    def __init__(self, loss, design): self.loss, self.dz = loss, design

    def fit(self, tr, o, km_eq=None):
        self.dz.fit(tr, km_eq); X = self.dz.X(tr); y = tr.y.values; eps = 1.35
        if self.loss == "huber":
            best = None
            for e in HGRID:
                errs = []
                for a, v in inner_blocks(tr.date, o):
                    b0, b = fit_loss("huber", X[a], y[a], e); errs.append(np.abs(np.exp(b0 + X[v] @ b) - np.exp(y[v])).mean())
                s = np.mean(errs) if errs else 0
                if best is None or s < best[0]: best = (s, e)
            eps = best[1]
        self.b0, self.b = fit_loss(self.loss, X, y, eps); return self

    def pred(self, d): return self.b0 + self.dz.X(d) @ self.b


def b1_ratio_keep(tr):
    """T3/T4 filter: keep rows with label / B1 <= 1.6, B1 = median rate-per-mile by (equipment x distance bucket), refit on the window."""
    rpm = tr.posted_rate / tr.distance; g = rpm.groupby([tr.equipment, tr.bucket]).median(); glob = rpm.median()
    fit = pd.Series(list(zip(tr.equipment, tr.bucket))).map(g).fillna(glob).values * tr.distance.values
    return (tr.posted_rate.values / fit) <= 1.6


# ------------------------------------------------------------------------------------------------ city effects (shared, shrunk, region fallback) + lane
def haversine(la, lo, las, los):
    p1, p2 = np.deg2rad(la), np.deg2rad(las); dl = np.deg2rad(los - lo); h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2; return 2 * 6371.0 * np.arcsin(np.sqrt(h))


class Shrink:
    def __init__(self, km, ncity, nn_km=None): self.km, self.nc, self.nn = km, ncity, nn_km

    def reg(self, d, side): return self.km.predict(np.c_[d[f"{side}_lat"].values, d[f"{side}_lon"].values])

    def effects(self, d, r, lam_c, lam_l):
        r = r - r.mean(); po, dd = d.po.values, d.do.values; ro, rd = self.reg(d, "pickup"), self.reg(d, "delivery"); k = self.km.n_clusters
        eo = np.zeros(len(r)); ed = np.zeros(len(r)); keys = np.r_[po, dd]; reg = np.r_[ro, rd]
        cityreg = np.full(self.nc, -1); cityreg[keys[::-1]] = reg[::-1]                          # region of the city = region of its (first) occurrence
        for _ in range(3):
            v = np.r_[r - ed, r - eo]; cnt = np.bincount(keys, minlength=self.nc).astype(float); s = np.bincount(keys, weights=v, minlength=self.nc)
            rc = np.bincount(reg, minlength=k).astype(float); rs = np.bincount(reg, weights=v, minlength=k); rm = np.where(rc > 0, rs / np.maximum(rc, 1), v.mean())
            eff = np.where(cnt > 0, (s + lam_c * rm[np.maximum(cityreg, 0)]) / (cnt + lam_c), np.nan); eo, ed = eff[po], eff[dd]
        lane = po.astype(np.int64) * self.nc + dd; res = r - eo - ed; u, inv = np.unique(lane, return_inverse=True)
        el = dict(zip(u, np.bincount(inv, weights=res) / (np.bincount(inv) + lam_l)))
        kn = d[["pickup", "pickup_lat", "pickup_lon", "po"]].set_axis(["c", "lat", "lon", "id"], axis=1)
        kn = pd.concat([kn, d[["delivery", "delivery_lat", "delivery_lon", "do"]].set_axis(["c", "lat", "lon", "id"], axis=1)]).drop_duplicates("id")
        return dict(eff=eff, rm=rm, el=el, kn=kn)

    def apply(self, d, E):
        out = np.zeros(len(d))
        for side, col in (("pickup", "po"), ("delivery", "do")):
            c = d[col].values; e = E["eff"][c].copy(); miss = np.isnan(e)
            if miss.any():
                e[miss] = E["rm"][self.reg(d, side)[miss]]
                if self.nn is not None:
                    kn = E["kn"]
                    for cid in np.unique(c[miss]):
                        row = d[d[col] == cid].iloc[0]; dist = haversine(row[f"{side}_lat"], row[f"{side}_lon"], kn.lat.values, kn.lon.values); j = int(np.argmin(dist))
                        if dist[j] <= self.nn: e[(c == cid)] = E["eff"][kn.id.values[j]]
            out += e
        lane = d.po.values.astype(np.int64) * self.nc + d.do.values
        return out + np.array([E["el"].get(x, 0.0) for x in lane])


def split_cut(tr, o):
    cut = o - pd.Timedelta(days=61)
    if tr.date.min() > cut - pd.Timedelta(days=30): cut = tr.date.min() + (o - tr.date.min()) / 2
    return (tr.date < cut).values, (tr.date >= cut).values


def fit_shrink(tr, base_pred, o, km, ncity, nn_km=None):
    S = Shrink(km, ncity, nn_km); r = tr.y.values - base_pred; a, v = split_cut(tr, o); da, dv = tr[a], tr[v]; yv = np.exp(tr.y.values[v]); ok = yv / tr.distance.values[v] <= 4.0
    def score(lc, ll): E = S.effects(da, r[a], lc, ll); return np.abs(np.exp(base_pred[v] + S.apply(dv, E)) - yv)[ok].mean()
    lc = min(GRID, key=lambda g: score(g, 1e9)); ll = min(GRID, key=lambda g: score(lc, g))
    S.E = S.effects(tr, r, lc, ll); S.lc, S.ll = lc, ll; return S


# ------------------------------------------------------------------------------------------------ joint ridge (J)
def fit_joint(tr, X, o, km, ncity, dz_names):
    n = len(tr); po, dd = tr.po.values, tr.do.values; lane = po.astype(np.int64) * ncity + dd; u, li = np.unique(lane, return_inverse=True); nb = X.shape[1] + 1
    base = sparse.csr_matrix(np.c_[np.ones(n), X]); rows = np.r_[np.arange(n), np.arange(n)]
    C = sparse.csr_matrix((np.ones(2 * n), (rows, np.r_[po, dd])), shape=(n, ncity)); L = sparse.csr_matrix((np.ones(n), (np.arange(n), li)), shape=(n, len(u)))
    A = sparse.hstack([base, C, L]).tocsr(); y = tr.y.values; a, v = split_cut(tr, o); yv = np.exp(y[v]); ok = yv / tr.distance.values[v] <= 4.0
    def solve(Am, ym, lc, ll):
        G = (Am.T @ Am).tocsc(); pen = np.r_[0.0, np.full(nb - 1, 1.0), np.full(ncity, lc), np.full(len(u), ll)]; return spsolve((G + sparse.diags(pen + 1e-9)).tocsc(), Am.T @ ym)
    sc = lambda lc, ll: np.abs(np.exp(A[v] @ solve(A[a], y[a], lc, ll)) - yv)[ok].mean()
    lc = min(GRID, key=lambda g: sc(g, 1e9)); ll = min(GRID, key=lambda g: sc(lc, g)); th = solve(A, y, lc, ll)
    cc = th[nb:nb + ncity]; present = np.bincount(np.r_[po, dd], minlength=ncity) > 0
    keys = np.r_[po, dd]; reg = np.r_[km.predict(np.c_[tr.pickup_lat.values, tr.pickup_lon.values]), km.predict(np.c_[tr.delivery_lat.values, tr.delivery_lon.values])]
    e = cc[keys]; rmean = np.array([e[reg == g].mean() if (reg == g).any() else e.mean() for g in range(km.n_clusters)])
    return dict(beta=th[:nb], city=cc, present=present, lane=dict(zip(u, th[nb + ncity:])), rmean=rmean, km=km, ncity=ncity)


def pred_joint(J, X, d):
    out = J["beta"][0] + X @ J["beta"][1:]
    for side, col in (("pickup", "po"), ("delivery", "do")):
        c = d[col].values; reg = J["km"].predict(np.c_[d[f"{side}_lat"].values, d[f"{side}_lon"].values]); out = out + np.where(J["present"][c], J["city"][c], J["rmean"][reg])
    lane = d.po.values.astype(np.int64) * J["ncity"] + d.do.values; return out + np.array([J["lane"].get(x, 0.0) for x in lane])


# ------------------------------------------------------------------------------------------------ one fit: train frame -> predictions on test frame
def fit_predict(cfg, tr, te, o, ncity):
    """cfg: loss in l2|l1|huber, filt in none|ratio, feats dict, city in none|shrink|J, nn_km, bag in None|n_members, level_hl (weeks) or None."""
    if cfg.get("filt") == "ratio": tr = tr[b1_ratio_keep(tr)]
    members = [("appearance", None, SEED)] if not cfg.get("bag") else [("random", i, i) for i in range(cfg["bag"])]
    preds = []
    for mode, oseed, kseed in members:
        km, _ = partition(tr, 6, mode, order_seed=oseed, seed=kseed); fe = dict(cfg.get("feats", {}))
        km_eq = km if fe.get("reg_equip") else None
        base = Base(cfg.get("loss", "l2"), Design(**fe)).fit(tr, o, km_eq); bp = base.pred(tr)
        if cfg.get("city") == "J":
            X = base.dz.X(tr); J = fit_joint(tr, X, o, km, ncity, None); lp = pred_joint(J, base.dz.X(te), te); ip = pred_joint(J, X, tr)
        elif cfg.get("city") == "shrink":
            S = fit_shrink(tr, bp, o, km, ncity, cfg.get("nn_km")); lp = base.pred(te) + S.apply(te, S.E); ip = bp + S.apply(tr, S.E)
        else: lp = base.pred(te); ip = bp
        if cfg.get("level_hl"):
            age = (o - tr.date).dt.days.values.astype(float); w = 0.5 ** (age / (7 * cfg["level_hl"])); lp = lp + float((w * (tr.y.values - ip)).sum() / w.sum())
        preds.append(np.exp(lp))
    return np.mean(preds, axis=0)


def run(cfg, d, ncity, origins=None, holdout=True):
    """-> dict with 'roll': {key: (rid, pred)}, 'hold': {(key, rep): (rid, pred)} (same protocol as the repo harness: expanding window, test = next two months)."""
    res = dict(roll={}, hold={})
    for key in (origins or ORIG):
        o = ORIG[key]; _, end = test_range(o); tr = d[d.date < o]; te = d[(d.date >= o) & (d.date <= end)]
        res["roll"][key] = (te.rid.values, fit_predict(cfg, tr, te, o, ncity))
        if holdout and key in COMMON:
            for rep, new in enumerate(city_plan(d, key)):
                m_tr = ~(tr.pickup.isin(new) | tr.delivery.isin(new)).values; m_te = (te.pickup.isin(new) | te.delivery.isin(new)).values
                res["hold"][(key, rep)] = (te.rid.values[m_te], fit_predict(cfg, tr[m_tr], te[m_te], o, ncity))
    return res


# ------------------------------------------------------------------------------------------------ evaluation
def point(y, p):
    e = p - y; ape = np.abs(e) / y; return dict(MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()), MedAPE=100 * np.median(ape), MAPE=100 * ape.mean())


class G:
    def __init__(self, y, week, out, preds, coef): self.y, self.week, self.out, self.preds, self.coef = y, week, out, preds, coef


def groups(scope, d, results):
    names = list(results); y, wk, out = d.posted_rate.values, d.week.values, d.out.values
    def mk(rids, preds, coef): return G(y[rids], wk[rids], out[rids], preds, coef)
    if scope in ORIG or scope in ("pooled", "common"):
        keys = [scope] if scope in ORIG else COMMON if scope == "common" else list(ORIG)
        rids = np.concatenate([results[names[0]]["roll"][k][0] for k in keys]); return [mk(rids, {n: np.concatenate([results[n]["roll"][k][1] for k in keys]) for n in names}, 1.0)]
    gs = []; reps = range(10)
    for rep in reps:
        if scope in ("new", "mix"):
            ks = [(k, rep) for k in COMMON]; rids = np.concatenate([results[names[0]]["hold"][x][0] for x in ks])
            gs.append(mk(rids, {n: np.concatenate([results[n]["hold"][x][1] for x in ks]) for n in names}, (NEW_SHARE if scope == "mix" else 1.0) / 10))
        if scope in ("seen", "mix"):
            R, P = [], {n: [] for n in names}
            for k in COMMON:
                new = city_plan(d, k)[rep]; rid = results[names[0]]["roll"][k][0]; m = ~(d.pickup.iloc[rid].isin(new).values | d.delivery.iloc[rid].isin(new).values)
                R.append(rid[m]); [P[n].append(results[n]["roll"][k][1][m]) for n in names]
            gs.append(mk(np.concatenate(R), {n: np.concatenate(v) for n, v in P.items()}, (SEEN_SHARE if scope == "mix" else 1.0) / 10))
    return gs


def scores(scope, d, res):
    gs = groups(scope, d, {"m": res}); out = {}
    for sub, suf in (("all", ""), ("excl", "_excl")):
        tot = {}
        for g in gs:
            m = np.ones(len(g.y), bool) if sub == "all" else ~g.out
            for k, v in point(g.y[m], g.preds["m"][m]).items(): tot[k] = tot.get(k, 0) + g.coef * v
        out.update({k + suf: v for k, v in tot.items()})
    return out


def paired(scope, d, ra, rb, metrics=("MAE", "MedAPE", "RMSE"), B=1000, ci=95.0):
    return paired_groups(groups(scope, d, {"a": ra, "b": rb}), metrics, B, ci)


def paired_groups(gs, metrics=("MAE", "MedAPE", "RMSE"), B=1000, ci=95.0):
    weeks = np.unique(np.concatenate([g.week for g in gs]))
    rng = np.random.default_rng(42); idx = rng.integers(0, len(weeks), size=(B, len(weeks))); C = np.zeros((B, 64))
    for b in range(B): C[b, weeks] = np.bincount(idx[b], minlength=len(weeks))
    res = {}
    for mname in metrics:
        pt = 0; bt = np.zeros(B)
        for g in gs:
            M = {}
            for nm in ("a", "b"):
                p = g.preds[nm]; e = p - g.y; cw = C[:, g.week]                                  # (B, n_rows) multiplicities of the row's week
                n = cw.sum(1)
                if mname == "MAE": v = (cw * np.abs(e)).sum(1) / n
                elif mname == "RMSE": v = np.sqrt((cw * e ** 2).sum(1) / n)
                else:
                    ape = np.abs(e) / g.y; o = np.argsort(ape, kind="stable"); cs = np.cumsum(cw[:, o], axis=1); j = (cs < 0.5 * cs[:, -1:]).sum(1); v = 100 * ape[o][np.minimum(j, len(ape) - 1)]
                M[nm] = v
            pt += g.coef * (point(g.y, g.preds["a"])[mname] - point(g.y, g.preds["b"])[mname]); bt += g.coef * (M["a"] - M["b"])
        lo, hi = np.percentile(bt, [(100 - ci) / 2, 100 - (100 - ci) / 2]); res[mname] = (pt, lo, hi)
    return res


# ------------------------------------------------------------------------------------------------ E2 quarter-end (leave-one-quarter-end-out)
def qe_premium(d, month):
    x = d[(d.date.dt.month == month) & ~d.out]; w = x.wabs.fillna(x.wabs.median()); w = (w - w.mean()) / w.std()
    X = np.c_[np.ones(len(x)), np.log(x.distance), w, (x.equipment == "Flatbed"), (x.equipment == "Reefer")].astype(float); b = np.linalg.lstsq(X, x.y.values, rcond=None)[0]; return b[3], b[4]
