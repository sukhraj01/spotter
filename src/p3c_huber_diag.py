"""Phase 3C Part A diagnostics for the Huber treatment. New code only; imports the frozen modules and the independent A5 module, edits neither.

Owen's concomitant-scale Huber objective (what scikit-learn's HuberRegressor minimises with alpha = 0):
    F(b, s) = sum_i w_i [ s + H_eps(r_i / s) s ],   H_eps(z) = z^2 (|z| <= eps),  2 eps |z| - eps^2 (|z| > eps),   r = y - X b.
The effective Huber threshold ('delta') is eps * s_hat, in log-rate units; eps is the registered grid value (HUBER_GRID), s_hat is part of the optimum.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import HuberRegressor

from . import p3b_indep as I


def owen_obj(r, s, eps, w=None):
    """F at residuals r and scale s."""
    w = np.ones(len(r)) if w is None else w
    z = np.abs(r) / s; lin = z > eps
    return float((w * (s + np.where(lin, 2 * eps * np.abs(r) - s * eps ** 2, r ** 2 / s))).sum())


def profile_obj(r, eps, w=None):
    """min over s > 0 of F(r, s): the objective of a coefficient vector with its best scale (comparable across solvers). -> (value, s)."""
    s0 = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
    f = lambda ls: owen_obj(r, float(np.exp(ls)), eps, w)
    res = minimize_scalar(f, bounds=(np.log(s0) - 6, np.log(s0) + 6), method="bounded", options=dict(xatol=1e-12))
    return float(res.fun), float(np.exp(res.x))


def fit_sklearn(X, y, eps, w=None, max_iter=500, tol=1e-7):
    """The ORIGINAL optimiser (src.models._fit_lin): HuberRegressor(alpha=0, max_iter=500, tol=1e-7) on the raw (unscaled) design."""
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        m = HuberRegressor(epsilon=eps, alpha=0.0, max_iter=max_iter, tol=tol).fit(X, y, sample_weight=w)
    return dict(b0=float(m.intercept_), b=np.asarray(m.coef_), s=float(m.scale_), n_iter=int(m.n_iter_), hit_max=bool(m.n_iter_ >= max_iter),
                warned=any("onverge" in str(x.message) for x in ws))


def fit_independent(X, y, eps):
    """The INDEPENDENT optimiser (src.p3b_indep.huber): own objective + gradient, L-BFGS-B from zeros, maxiter 500, gtol 1e-7."""
    b0, b = I.huber(X, y, eps)
    return dict(b0=float(b0), b=np.asarray(b))


def fit_reference(X, y, eps, w=None):
    """Tightly converged reference: standardised design, warm start from the weighted ridge/OLS fit, L-BFGS-B to ftol ~ 1e-15, up to 20000 iterations.
    The problem is jointly convex in (b, s) (Owen 2007), so this is the global optimum up to numerical precision."""
    mu, sd = X.mean(0), X.std(0); sd = np.where(sd > 0, sd, 1.0); Z = (X - mu) / sd
    n, p = Z.shape; Z1 = np.c_[Z, np.ones(n)]; w = np.ones(n) if w is None else np.asarray(w, float)

    def f(t):
        c, s = t[:-1], t[-1]; r = y - Z1 @ c; lin = np.abs(r) > eps * s
        val = (w * (s + np.where(lin, 2 * eps * np.abs(r) - s * eps ** 2, r ** 2 / s))).sum()
        gs = (w * (1 - np.where(lin, eps ** 2, (r / s) ** 2))).sum()
        gc = -(Z1.T @ (w * np.where(lin, 2 * eps * np.sign(r), 2 * r / s)))
        return val, np.r_[gc, gs]
    c0 = np.linalg.lstsq(Z1, y, rcond=None)[0]; r0 = y - Z1 @ c0
    t0 = np.r_[c0, 1.4826 * np.median(np.abs(r0 - np.median(r0)))]
    res = minimize(f, t0, jac=True, method="L-BFGS-B", bounds=[(None, None)] * (p + 1) + [(1e-9, None)],
                   options=dict(maxiter=20000, maxfun=40000, ftol=1e-15, gtol=1e-10, maxcor=30))
    c, s = res.x[:-1], res.x[-1]; b = c[:-1] / sd; b0 = c[-1] - float((c[:-1] * mu / sd).sum())
    return dict(b0=float(b0), b=b, s=float(s), n_iter=int(res.nit), converged=bool(res.success))


def residuals(X, y, sol): return y - sol["b0"] - X @ sol["b"]


def mae_rate(yl, pl): return float(np.abs(np.exp(pl) - np.exp(yl)).mean())
