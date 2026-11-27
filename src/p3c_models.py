"""Phase 3C model components (pre-registered family K1, K2, K3, K5; docs/p3c_preregistration.md section 2). New code only: Phase 3B modules are imported, never edited.

PreparedW  = Phase 3B `Prepared` on the C3b (Huber-style weighted) structure: weights from the first-pass unweighted L2 structural fit of the window it is built on
             (recomputed inside every inner block), weighted structure + weighted shrunk city/lane effects, 5-fold out-of-fold weighted effects.
GBMSuiteW  = Phase 3B `GBMSuite` protocol on PreparedW with the variants
             B1  : L2 LightGBM on log rate                      (input of K2's blend)
             B2  : L2 LightGBM on the OOF residual of the stack (K1; composed with the C3b bagged stack outside)
             B4d : Huber-objective LightGBM on log rate         (K3)
             B2h : Huber-objective LightGBM on the OOF residual (K5)
             and the inner-fold blend choice of K2 (G in {B1, F + B2}, w in 0, 0.1, ..., 1)."""
import copy

import numpy as np
import pandas as pd

from .models import CityShrink, LogLinear, _inner_blocks
from .io import SEED
from .p3b_models import (CityShrinkW, FINAL_FK, LGB_SPACE, HUBER_ALPHAS, MAX_TREES, N_CFG_LGB, N_FOLDS_OOF, PATIENCE, SINGLE, Prepared, _lgb, draw_configs)

VARIANT_ID = {"B1": 1, "B2": 3, "B4d": 4, "B2h": 6}          # seed parts of the configuration search (B1/B2/B4d as in Phase 3B; B2h new)
RESIDUAL = ("B2", "B2h")
HUBER = ("B4d", "B2h")
C = 1.345


def huber_weights(feat, frame, y_log, origin, c=C):
    """C3b weights of a window: first-pass L2 structural fit (no city effects), s = 1.4826 MAD, w = min(1, c s / |r - median r|). Training labels only."""
    first = LogLinear(copy.copy(feat), loss="l2").fit(frame, y_log, None, origin)
    r = y_log - first.predict_log(frame); s = 1.4826 * np.median(np.abs(r - np.median(r)))
    return np.minimum(1.0, c * s / np.maximum(np.abs(r - np.median(r)), 1e-12))


class PreparedW(Prepared):
    """Same interface and attributes as Phase 3B `Prepared` (cs, wmed, base_tr, oof, struct_oof, X_tr, X(frame)); the structure is the weighted one."""
    def __init__(self, feat, frame, y_log, origin, rec=SINGLE, k=6, c=C):
        self.w = huber_weights(feat, frame, y_log, origin, c)
        self.cs = CityShrinkW(LogLinear(copy.copy(feat), loss="l2"), use_lane=True, region_k=k, symmetric=True, regions=dict(rec))
        self.cs.fit(frame, y_log, self.w, origin)
        self.wmed = frame.weight_abs.median()
        base = self.cs.base.predict_log(frame); r = y_log - base
        n = len(frame); rng = np.random.default_rng(SEED); fold = rng.integers(0, N_FOLDS_OOF, n)
        co, cd, cl = np.zeros(n), np.zeros(n), np.zeros(n)
        for j in range(N_FOLDS_OOF):
            m = fold == j; E = self.cs._fit_effects(frame[~m], r[~m], self.cs.lam_c, self.cs.lam_l)
            co[m], cd[m], cl[m] = self.cs.components(frame[m], E)
        self.base_tr, self.oof = base, (co, cd, cl)
        self.struct_oof = base + co + cd + cl
        self.X_tr = self._X(frame, base, co, cd, cl)


class GBMSuiteW:
    """predict_multi(frame) -> {'B1': log-pred, 'B2': correction, 'B4d': log-pred, 'B2h': correction, 'struct': weighted single-partition stack log-pred};
    self.info[variant] = dict(score, n_trees, cfg, zero_score); self.info['K2'] = dict(which, w, score)."""
    def __init__(self, feat, which=("B1", "B2", "B4d", "B2h")):
        self.feat, self.which = feat, tuple(which); self.info = {}

    def _mk(self, v, cfg, n, alpha=None):
        return _lgb(cfg, n, "huber" if v in HUBER else "regression", alpha, None)

    @staticmethod
    def _target(v, P, y): return y - P.struct_oof if v in RESIDUAL else y

    def _tune(self, v, blocks_prep, seed_parts):
        import lightgbm as lgb
        extra = dict(alpha=HUBER_ALPHAS) if v in HUBER else None
        cfgs = draw_configs(LGB_SPACE, N_CFG_LGB, seed_parts + (VARIANT_ID[v],), extra)
        pre = []
        for P, ftr, ytr, fva, yva in blocks_prep:
            Xva, struct_va = P.X(fva); yv = np.exp(yva); ok = yv / fva.distance.values <= 4.0
            pre.append((P, self._target(v, P, ytr), Xva, struct_va, (yva - struct_va) if v in RESIDUAL else yva, ok, yv))
        out = []
        for cfg in cfgs:
            sc, its = [], []
            for P, tgt_tr, Xva, struct_va, tgt_va, ok, yv in pre:
                m = self._mk(v, cfg, MAX_TREES, cfg.get("alpha"))
                m.fit(P.X_tr, tgt_tr, eval_set=[(Xva[ok], tgt_va[ok])], eval_metric="l2", callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
                it = int(m.best_iteration_ or MAX_TREES); pred = m.predict(Xva, num_iteration=it)
                tot = pred + (struct_va if v in RESIDUAL else 0.0)
                sc.append(np.abs(np.exp(tot) - yv)[ok].mean()); its.append(it)
            out.append((float(np.mean(sc)), cfg, int(round(np.mean(its)))))
        return min(out, key=lambda t: t[0])

    def fit(self, frame, y_log, w=None, origin=None):
        o = pd.Timestamp(origin); seed_parts = (SEED, o.month)
        self.wmed = frame.weight_abs.median()
        bp, F_inner = [], []
        for tr, va in _inner_blocks(frame.date, origin):
            v0 = pd.Timestamp(frame.date[va].min().normalize())
            Pi = PreparedW(self.feat, frame[tr], y_log[tr], v0)
            bp.append((Pi, frame[tr], y_log[tr], frame[va], y_log[va]))
            _, sva = Pi.X(frame[va]); F_inner.append(sva)
        self.P = PreparedW(self.feat, frame, y_log, origin)
        yv_all = [np.exp(b[4]) for b in bp]; ok_all = [yv / b[3].distance.values <= 4.0 for yv, b in zip(yv_all, bp)]
        self.models, self.info, self.G_inner = {}, {}, {}
        base_score = float(np.mean([np.abs(np.exp(s) - yv)[ok].mean() for s, yv, ok in zip(F_inner, yv_all, ok_all)])) if bp else None
        for v in self.which:
            if not bp: self.models[v] = None; continue
            score, cfg, n = self._tune(v, bp, seed_parts)
            self.info[v] = dict(score=score, n_trees=n, cfg={k: (float(x) if not isinstance(x, (int, float)) else x) for k, x in cfg.items()}, zero_score=base_score)
            if v in RESIDUAL and score >= base_score:
                self.models[v] = None; self.info[v]["n_trees"] = 0; continue
            n = max(n, 1)
            m = self._mk(v, cfg, n, cfg.get("alpha")); m.fit(self.P.X_tr, self._target(v, self.P, y_log)); self.models[v] = m
            gi = []
            for (Pi, ftr, ytr, fva, yva), s in zip(bp, F_inner):
                mm = self._mk(v, cfg, n, cfg.get("alpha")); mm.fit(Pi.X_tr, self._target(v, Pi, ytr)); Xv, sv = Pi.X(fva)
                gi.append(mm.predict(Xv) + (sv if v in RESIDUAL else 0.0))
            self.G_inner[v] = gi
        # K2: choose G in {B1, F + B2} and the weight w on the inner blocks (w = 0 means "no blend")
        self.info["K2"] = dict(which="none", w=0.0, score=base_score)
        if bp:
            best = (base_score, "none", 0.0)
            for v in ("B1", "B2"):
                if v not in self.G_inner: continue
                for wt in np.round(np.arange(0.1, 1.01, 0.1), 1):
                    sc = np.mean([np.abs(np.exp((1 - wt) * s + wt * g) - yv)[ok].mean() for s, g, yv, ok in zip(F_inner, self.G_inner[v], yv_all, ok_all)])
                    if sc < best[0]: best = (float(sc), v, float(wt))
            self.info["K2"] = dict(which=best[1], w=best[2], score=best[0])
        self.chosen_eps = None; self.coef_ = pd.Series(dtype=float)
        return self

    def predict_multi(self, frame):
        X, struct = self.P.X(frame); out = {}
        for v, m in self.models.items():
            if m is None: out[v] = np.zeros(len(frame)) if v in RESIDUAL else struct; continue
            out[v] = m.predict(X)
        out["struct"] = struct
        return out
