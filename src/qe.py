"""Quarter-end premium utilities (E2). Premium = log-linear coefficient of equipment vs Dry Van, controlling log-distance and
weight_abs, per month, non-outlier rows. `apply_quarter_end` is the ONLY place a premium may touch a prediction."""
import numpy as np
import pandas as pd

QE_MONTHS = (3, 6, 9)
EQUIP = ("Flatbed", "Reefer")
APPLY_MONTHS = (12,)          # December only; never November (not a quarter-end), never Dry Van


def prep(M: pd.DataFrame) -> pd.DataFrame:
    """Non-outlier rows with the regression columns. M = harness master frame."""
    D = M[~M.out].copy(); D["month"] = D.date.dt.month; D["y"] = np.log(D.posted_rate)
    wf = D.weight_abs.fillna(D.weight_abs.median())
    D["w"] = (wf - wf.mean()) / wf.std(); D["logd"] = np.log(D.distance)
    D["fl"] = (D.equipment == "Flatbed").astype(float); D["rf"] = (D.equipment == "Reefer").astype(float)
    D["dom"] = D.date.dt.day
    return D


def premium(d) -> tuple:
    X = np.c_[np.ones(len(d)), d.logd, d.w, d.fl, d.rf]
    b = np.linalg.lstsq(X, d.y.values, rcond=None)[0]
    return float(b[3]), float(b[4])


def boot_se(d, B=1000, seed=42):
    rng = np.random.default_rng(seed); n = len(d); a = np.empty((B, 2))
    for i in range(B): a[i] = premium(d.iloc[rng.integers(0, n, n)])
    return a.std(0, ddof=1)


def apply_quarter_end(pred, frame: pd.DataFrame, premiums: dict, lam: float, months=APPLY_MONTHS):
    """pred * exp(lam * premium[equipment]) on rows of `months` whose equipment is in `premiums` (Flatbed/Reefer only).
    Dry Van and every other month are returned untouched; lam = 0 is the identity."""
    pred = np.asarray(pred, float).copy()
    if lam == 0: return pred
    m = frame.date.dt.month.values; eq = frame.equipment.values
    for e, pr in premiums.items():
        assert e in EQUIP, e
        sel = np.isin(m, months) & (eq == e)
        pred[sel] = pred[sel] * np.exp(lam * pr)
    return pred
