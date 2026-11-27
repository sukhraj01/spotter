"""Window / recency strategies and the training-row filter (outlier treatment)."""
import numpy as np
import pandas as pd

from .baselines import B1
from .features import LABEL

RATIO_THRESHOLD = 1.6


class Expanding:
    name = "S0_expanding"
    def feasible(self, origin): return True
    def select(self, tr, origin): return tr, None


class Sliding:
    def __init__(self, k_months):
        self.k = k_months; self.name = f"S1_last{k_months}m"
    def feasible(self, origin):
        # needs k full months of history before the origin (data start 2025-01-01)
        return pd.Timestamp(origin) - pd.DateOffset(months=self.k) >= pd.Timestamp("2025-01-01")
    def select(self, tr, origin):
        return tr[tr.date >= pd.Timestamp(origin) - pd.DateOffset(months=self.k)], None


class ExpWeighted:
    """Weights 0.5 ** (age / half_life), age in months (30.4375 d) relative to the origin."""
    def __init__(self, half_life_months):
        self.h = half_life_months; self.name = f"S2_hl{half_life_months}m"
    def feasible(self, origin): return True
    def select(self, tr, origin):
        age = (pd.Timestamp(origin) - tr.date).dt.days.values / 30.4375
        return tr, 0.5 ** (age / self.h)


# ---- train filters: (labelled training frame) -> boolean keep-mask. Labels of TRAINING rows only.
def keep_all(tr):
    return np.ones(len(tr), bool)


def ratio_rule(tr, thr=RATIO_THRESHOLD):
    """Drop rows with label / B1 > thr; B1 is fit on the given (training-window) rows only."""
    b1 = B1().fit(tr)
    return (tr[LABEL].values / b1.predict(tr)) <= thr
