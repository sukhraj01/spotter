"""Phase 2C headline: FROZEN candidate vs the Phase 1 incumbent, Phase 0 B3 and the Phase 2A candidate (paired CIs)."""
import json
from _p2common import *
cfg = json.load(open(TAB / "adopted_config.json"))
R = {"B3 (Phase 0)": load_result("B3_ref"), "INCUMBENT (Phase 1 best)": load_result("P2A_C0"), "Phase 2A candidate (E4b, legacy partition)": load_result("P2A_E4b_disterms"),
     "FINAL (frozen)": load_result(cfg["rolling_result_name"])}
save(score_table(R).round(3), "p2c_headline_scores")
rows = []
for n, ref in (("FINAL (frozen)", "INCUMBENT (Phase 1 best)"), ("FINAL (frozen)", "B3 (Phase 0)"), ("FINAL (frozen)", "Phase 2A candidate (E4b, legacy partition)"), ("INCUMBENT (Phase 1 best)", "B3 (Phase 0)")):
    for sc in ("pooled", "common", "mix", "new"):
        d = compare(R[n], R[ref], sc, metrics=("MAE", "MedAPE", "RMSE")); d.insert(0, "scope", sc); d.insert(0, "ref", ref); d.insert(0, "model", n); rows.append(d)
H = pd.concat(rows); save(H[H.subset == "all"].round(3), "p2c_headline_paired")
print(cfg["rolling_result_name"])
