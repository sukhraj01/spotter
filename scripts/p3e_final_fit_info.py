"""Phase 3E: the values the SHIPPED candidate-v3 fit selected on its own (read from the fitted model object): K5 configuration and trees, zero-tree comparator, inner-CV shrinkage strengths of the
bag and of the single partition, share of down-weighted rows. Writes reports/tables/p3e_final_fit_info.csv/.md (used by docs/model_spec.md). Needs ~30 s."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[_v] = "1"
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *
from src.final_model import load_config
from src.p3c_final_v3 import train_and_predict_v3

r = train_and_predict_v3(load_config()); m = r["model"]; info = m.suite.info["B2h"]; st = m.stack; P = m.suite.P
bag = st.m.members
rows = [("K5 selected configuration", {k: v for k, v in info["cfg"].items()}), ("K5 trees at refit", info["n_trees"]), ("K5 inner-CV score (mean rate-space MAE, 2 blocks)", info["score"]),
        ("zero-correction comparator score (same blocks)", info["zero_score"]), ("share of window rows with weight < 0.999", st.frac_down),
        ("bag: lambda_city per member (min / max)", f"{min(b.lam_c for b in bag)} / {max(b.lam_c for b in bag)}"), ("bag: lambda_lane per member (min / max)", f"{min(b.lam_l for b in bag)} / {max(b.lam_l for b in bag)}"),
        ("single partition: lambda_city, lambda_lane", f"{P.cs.lam_c}, {P.cs.lam_l}"), ("single partition: training rows / weights < 0.999", f"{len(P.w)} / {int((P.w < 0.999).sum())}"),
        ("quarter-end premiums (Flatbed, Reefer; log points)", f"{r['qe']['Flatbed']:.4f}, {r['qe']['Reefer']:.4f}"), ("quarter-end lambda", r["lam"])]
save(pd.DataFrame([dict(item=a, value=str(b)) for a, b in rows]), "p3e_final_fit_info")
