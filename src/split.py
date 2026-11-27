"""Time-based expanding-window folds, plus a random K-fold used only to show leakage contrast."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .io import SEED

# (name, train_start, train_end, test_start, test_end) -- inclusive dates
TIME_FOLDS = {
    "A": ("2025-01-01", "2025-04-30", "2025-05-01", "2025-06-30"),
    "B": ("2025-01-01", "2025-06-30", "2025-07-01", "2025-08-31"),
    "C": ("2025-01-01", "2025-08-31", "2025-09-01", "2025-10-31"),
}


def time_fold(df: pd.DataFrame, name: str):
    tr0, tr1, te0, te1 = TIME_FOLDS[name]
    tr = df[(df.date >= tr0) & (df.date <= tr1)]
    te = df[(df.date >= te0) & (df.date <= te1)]
    return tr, te


def time_folds(df):
    return {k: time_fold(df, k) for k in TIME_FOLDS}


def random_folds(df: pd.DataFrame, n_splits=5, seed=SEED):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return {f"R{i+1}": (df.iloc[a], df.iloc[b]) for i, (a, b) in enumerate(kf.split(df))}


def lane(df):
    return df["pickup"] + "->" + df["delivery"]


def unseen_lane_share(train: pd.DataFrame, test: pd.DataFrame) -> float:
    seen = set(lane(train))
    return float((~lane(test).isin(seen)).mean())


def unseen_lane_report(df, validation=None) -> pd.DataFrame:
    rows = []
    for k, (tr, te) in time_folds(df).items():
        rows.append(dict(fold=k, n_train=len(tr), n_test=len(te), unseen_lane_share=unseen_lane_share(tr, te)))
    for k, (tr, te) in random_folds(df).items():
        rows.append(dict(fold=k, n_train=len(tr), n_test=len(te), unseen_lane_share=unseen_lane_share(tr, te)))
    if validation is not None:
        rows.append(dict(fold="validation_vs_all_train", n_train=len(df), n_test=len(validation),
                         unseen_lane_share=unseen_lane_share(df, validation)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Phase 1: rolling origins + city holdout
LAST_LABEL_DATE = pd.Timestamp("2025-10-31")
ORIGINS = {f"R{i+1}": pd.Timestamp(f"2025-{m:02d}-01") for i, m in enumerate([4, 5, 6, 7, 8, 9])}
COMMON_ORIGINS = ["R4", "R5", "R6"]          # Jul, Aug, Sep: feasible for every strategy
HOLDOUT_ORIGINS = ["R4", "R5", "R6"]
N_HOLDOUT_REPEATS = 10
N_NEW_CITIES = 4
VAL_NEW_SHARE = 0.1206                        # share of validation rows touching a city unseen in train
VAL_SEEN_SHARE = 0.8794


def fold_test_range(origin):
    """Test = the next two calendar months after the origin, capped at the last labelled day."""
    origin = pd.Timestamp(origin)
    end = min(origin + pd.DateOffset(months=2) - pd.Timedelta(days=1), LAST_LABEL_DATE)
    return origin, end


def rolling_split(df: pd.DataFrame, origin):
    """train = ALL rows strictly before origin (a window strategy narrows it later); test = next two months."""
    o, end = fold_test_range(origin)
    return df[df.date < o], df[(df.date >= o) & (df.date <= end)]


def cities_of(df):
    return sorted(set(df.pickup) | set(df.delivery))


def touches(df, cities):
    c = set(cities)
    return (df.pickup.isin(c) | df.delivery.isin(c)).values


def city_plan(df: pd.DataFrame, origin_key: str, seed: int = SEED, n_rep: int = N_HOLDOUT_REPEATS, k: int = N_NEW_CITIES):
    """Deterministic: list of n_rep sets of k 'new' cities drawn from the cities of all rows before the origin.
    Independent of the model/strategy, so every strategy is compared on identical holdouts."""
    tr = df[df.date < ORIGINS[origin_key]]
    pool = cities_of(tr)
    out = []
    for rep in range(n_rep):
        rng = np.random.default_rng([seed, ORIGINS[origin_key].month, rep])
        out.append(tuple(sorted(rng.choice(pool, size=k, replace=False))))
    return out
