"""Part B: what the GBMs did inside each fit (tree counts, zero-tree outcomes of the residual correction, K2's blend choice) from the cached raw fits -> reports/tables/p3c_b_fit_info.csv (long) and p3c_b_fit_info_summary.csv."""
import pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _p3bcommon import *
from src.harness import CACHE
f = pickle.load(open(CACHE / "P3C_GBMW__raw.pkl", "rb"))["fits"]
rows = [dict(origin=k, rep=("rolling" if r is None else r), kind="rolling" if r is None else "holdout", **{f"trees_{v}": i[v]["n_trees"] for v in ("B1", "B2", "B4d", "B2h")}, K2_choice=i["K2"]["which"], K2_weight=i["K2"]["w"]) for (k, r), i in f.items()]
T = pd.DataFrame(rows); save(T, "p3c_b_fit_info")
S = pd.DataFrame([dict(model=m, fits=len(T), fits_with_zero_trees=int((T[f"trees_{c}"] == 0).sum()), rolling_fits_with_zero_trees=int(((T[f"trees_{c}"] == 0) & (T.kind == "rolling")).sum()), mean_trees_when_nonzero=float(T[T[f"trees_{c}"] > 0][f"trees_{c}"].mean()))
                  for m, c in (("K1 residual L2 GBM (B2)", "B2"), ("K5 residual Huber GBM (B2h)", "B2h"), ("K3 Huber GBM (B4d)", "B4d"), ("B1' L2 GBM", "B1")) ])
save(S.round(1), "p3c_b_fit_info_summary")
