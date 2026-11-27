"""One cleaning function, applied identically to any frame. Flag-based and reversible:
never drops or overwrites; original `weight` and `market_index` are left untouched.
No fitted statistics here (imputation, if any, happens inside models, fit on train fold only)."""
import numpy as np
import pandas as pd

WEIGHT_CAP = 47500


def clean(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    w = out["weight"]
    out["weight_abs"] = w.abs()
    out["weight_was_negative"] = (w < 0).astype(int)
    out["weight_at_cap"] = (w.abs() == WEIGHT_CAP).astype(int)
    out["weight_missing"] = w.isna().astype(int)
    out["market_index_missing"] = out["market_index"].isna().astype(int)
    assert len(out) == len(df)
    return out


FLAGS = ["weight_was_negative", "weight_at_cap", "weight_missing", "market_index_missing"]


def flag_counts(df_clean: pd.DataFrame, label: str) -> dict:
    d = {"frame": label, "rows": len(df_clean)}
    d.update({f: int(df_clean[f].sum()) for f in FLAGS})
    return d
