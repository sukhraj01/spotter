"""Paired week-block bootstrap. Blocks = ISO weeks of the test rows. For a comparison of models on IDENTICAL rows the
same resampled weeks are used for both models, and the statistic is the difference of the metric (A - B).

A scope is a list of Groups with coefficients: pooled scopes have one group (coef 1); the validation-mix scope has
10 'seen' groups (coef 0.8794/10) and 10 'new-city' groups (coef 0.1206/10). Metrics are computed per group, then combined."""
import numpy as np
import pandas as pd

SEED = 42
N_BOOT = 1000
METRIC_NAMES = ["MAE", "RMSE", "MAPE", "MedAPE", "R2", "RMSLE"]
_OUT = 4.0


def week_code(dates) -> np.ndarray:
    """Integer ISO-week index (Monday-anchored, 0 = week of 2024-12-30)."""
    d = pd.to_datetime(pd.Series(np.asarray(dates)))
    monday = d - pd.to_timedelta(d.dt.dayofweek, unit="D")
    return ((monday - pd.Timestamp("2024-12-30")).dt.days // 7).values.astype(int)


class Group:
    """Rows of one evaluation group with the predictions of one or more models. `out` = rate-per-mile > 4 (label-defined,
    evaluation only)."""
    def __init__(self, y, week, out, preds: dict, coef=1.0):
        self.y, self.week, self.out, self.preds, self.coef = np.asarray(y, float), np.asarray(week), np.asarray(out, bool), preds, coef
        self.nw = 64  # week universe size (2025 weeks + margin)

    # ---- point metrics (same definitions as src/metrics.point_metrics)
    def point(self, model, subset="all"):
        from .metrics import point_metrics
        m = np.ones(len(self.y), bool) if subset == "all" else ~self.out
        return point_metrics(self.y[m], self.preds[model][m])

    # ---- weekly sufficient statistics for weighted (bootstrap) metrics
    def _agg(self, model, subset):
        key = (model, subset)
        if not hasattr(self, "_c"): self._c = {}
        if key in self._c: return self._c[key]
        m = np.ones(len(self.y), bool) if subset == "all" else ~self.out
        y, p, wk = self.y[m], self.preds[model][m], self.week[m]
        e = p - y; ape = np.abs(e) / np.abs(y)
        bc = lambda v: np.bincount(wk, weights=v, minlength=self.nw)
        S = dict(n=bc(np.ones(len(y))), abs=bc(np.abs(e)), se2=bc(e ** 2), sy=bc(y), sy2=bc(y ** 2), ape=bc(ape),
                 l2=bc((np.log1p(np.clip(p, 0, None)) - np.log1p(y)) ** 2))
        order = np.argsort(ape, kind="stable")
        S["ape_sorted"], S["wk_sorted"] = ape[order], wk[order]
        self._c[key] = S
        return S

    def boot(self, model, subset, C):
        """-> dict metric -> array (B,) under week-count matrix C (B x nw)."""
        S = self._agg(model, subset)
        n = C @ S["n"]; n = np.where(n == 0, np.nan, n)
        se2 = C @ S["se2"]; sy = C @ S["sy"]; sy2 = C @ S["sy2"]
        out = dict(MAE=(C @ S["abs"]) / n, RMSE=np.sqrt(se2 / n), MAPE=100 * (C @ S["ape"]) / n,
                   R2=1 - se2 / (sy2 - sy ** 2 / n), RMSLE=np.sqrt((C @ S["l2"]) / n))
        med = np.empty(len(C))
        a, wk = S["ape_sorted"], S["wk_sorted"]
        for b in range(len(C)):
            cs = np.cumsum(C[b][wk]); med[b] = a[min(np.searchsorted(cs, 0.5 * cs[-1]), len(a) - 1)] if cs[-1] > 0 else np.nan
        out["MedAPE"] = 100 * med
        return out


def draw_counts(weeks_present, n_boot=N_BOOT, seed=SEED, nw=64):
    """Week-multiplicity matrix C (B x nw): weeks resampled with replacement among the weeks present."""
    rng = np.random.default_rng(seed)
    P = np.unique(weeks_present)
    idx = rng.integers(0, len(P), size=(n_boot, len(P)))
    C = np.zeros((n_boot, nw))
    for b in range(n_boot):
        C[b, P] = np.bincount(idx[b], minlength=len(P))
    return C


def _combine_point(groups, model, subset):
    tot = {}
    for g in groups:
        for k, v in g.point(model, subset).items():
            if k == "n": continue
            tot[k] = tot.get(k, 0.0) + g.coef * v
    return tot


def _combine_boot(groups, model, subset, C):
    tot = {}
    for g in groups:
        for k, v in g.boot(model, subset, C).items():
            tot[k] = tot.get(k, 0) + g.coef * v
    return tot


def paired_diff(groups, a, b, subsets=("all", "excl"), n_boot=N_BOOT, seed=SEED, metrics=("MAE", "MedAPE", "RMSE", "R2", "MAPE"), ci=95.0):
    """Paired week-block bootstrap of metric(a) - metric(b) on identical rows. Returns a DataFrame with the point
    difference, `ci`% percentile CI (default 95; Phase 2C E7 uses 98.75 = Bonferroni over 4 families), and whether the CI excludes zero."""
    weeks = np.concatenate([g.week for g in groups])
    C = draw_counts(weeks, n_boot, seed)
    rows = []
    for s in subsets:
        pa, pb = _combine_point(groups, a, s), _combine_point(groups, b, s)
        ba, bb = _combine_boot(groups, a, s, C), _combine_boot(groups, b, s, C)
        for m in metrics:
            d = ba[m] - bb[m]; d = d[np.isfinite(d)]
            lo, hi = np.percentile(d, [(100 - ci) / 2, 100 - (100 - ci) / 2])
            rows.append(dict(subset=s, metric=m, A=pa[m], B=pb[m], diff=pa[m] - pb[m], lo=lo, hi=hi,
                             excludes_zero=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(rows)
