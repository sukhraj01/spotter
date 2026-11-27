"""Region partition (KMeans on city coordinates). Phase 2C (E6): the incumbent fed cities to KMeans in row-appearance order,
so the partition depended on an arbitrary ordering (audit note D5). This module makes the ordering explicit.

mode 'appearance' : cities in order of first appearance in the training frame (the Phase 1 / 2A behaviour, KEPT only to reproduce it)
mode 'sorted'     : cities sorted alphabetically (order-independent by construction)  -> F1 uses this with n_init=50, seed 42
mode 'random'     : cities sorted, then permuted with a seeded RNG (order_seed) -> used for the sensitivity study and for the bagged members"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .io import SEED

LEGACY = dict(mode="appearance", n_init=10, seed=SEED)
CANONICAL = dict(mode="sorted", n_init=50, seed=SEED)          # F1


def city_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per city (c, lat, lon), in order of first appearance (pickup then delivery stacked, as in Phase 1)."""
    return pd.concat([df[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["c", "lat", "lon"], axis=1),
                      df[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["c", "lat", "lon"], axis=1)]).drop_duplicates("c")


def fit_regions(df: pd.DataFrame, k: int, mode="appearance", n_init=10, seed=SEED, order_seed=None) -> KMeans:
    c = city_table(df)
    if mode == "sorted":
        c = c.sort_values("c", kind="stable")
    elif mode == "random":                      # sort first, THEN permute: the result depends on order_seed only, never on the row order of df
        c = c.sort_values("c", kind="stable").sample(frac=1.0, random_state=order_seed)
    elif mode != "appearance":
        raise ValueError(mode)
    return KMeans(k, n_init=n_init, random_state=seed).fit(c[["lat", "lon"]].values)
