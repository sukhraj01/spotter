"""Collect the E1-E4 verdicts into reports/tables/adopted_config.json (every component with its evidence file). CANDIDATE until the blind-rebuild check."""
import json
from _p2common import *
e1 = json.load(open(TAB / "p2a_adopted.json")); qe = json.load(open(TAB / "p2a_qe_adopted.json")); e3 = json.load(open(TAB / "p2a_e3_adopted.json"))
ab = pd.read_csv(TAB / "p2a_e4ab_decision.csv").set_index("label")
gbm = bool(ab.loc["E4a residual GBM", "ADOPT"]); dist = bool(ab.loc["E4b distance terms", "ADOPT"])
city = "J" if e3["J"] else ("N" if e3["N"] else "incumbent")
deviations = [x for x in (e1["chosen"] != "C0", city != "incumbent", gbm, dist) if x]
assert len(deviations) <= 1, "several challengers adopted: their combination was never evaluated; stop and ask"
res = "P2A_C0"
if e1["chosen"] != "C0": res = {"C1": "P2A_C1", "C2": "P2A_C2_h8", "C3": "P2A_C3_h8"}[e1["chosen"]]
elif city == "J": res = "P2A_E3_J"
elif city == "N": res = "P2A_E3_N"
elif gbm: res = "P2A_E4a_resgbm"
elif dist: res = "P2A_E4b_disterms"
cfg = {
 "status": "CANDIDATE - not final until the blind-rebuild check passes",
 "rolling_result_name": res,
 "features": {"dow": True, "dist_terms": dist, "market_index": "not used (Phase 1)", "evidence": "reports/tables/p1_adopted.json; reports/tables/p2a_e4ab_decision.csv"},
 "outlier_treatment": {"choice": e1["treatment"], "evidence": "reports/tables/p2a_e1a_rule_check.csv; reports/tables/p2a_e1b_decision_rule.csv"},
 "level_adaptation": e1["level_adaptation"] and {**e1["level_adaptation"], "evidence": "reports/tables/p2a_e1b_decision_rule.csv"},
 "window": {"choice": "S0 expanding", "evidence": "reports/tables/p1_adopted.json"},
 "family": {"choice": "log-linear (L2)", "evidence": "reports/phase1_findings.md (P3 LightGBM comparison); reports/tables/p2a_e4ab_decision.csv"},
 "city": {"choice": city, "nn_km": e3["N_threshold_km"] if city == "N" else None, "base": "shared shrunk city effect (region-mean fallback k=6) + shrunk lane effect, lambda by nested time CV",
          "evidence": "reports/tables/p2a_e3_decision.csv"},
 "residual_gbm": {"adopted": gbm, "evidence": "reports/tables/p2a_e4ab_decision.csv"},
 "quarter_end": {"lambda": qe["lambda"], "applies_to": qe["applies_to"], "evidence": "reports/tables/p2a_qe_adopted.json"},
 "december": "day-of-week calendar effect only; level = persistence of the training level; holiday effects cannot be learned from Jan-Oct",
}
json.dump(cfg, open(TAB / "adopted_config.json", "w"), indent=1, default=float); print(json.dumps(cfg, indent=1, default=float))
