"""Phase 2C: extend adopted_config.json (written by p2a_adopt.py, the Phase 2A candidate) with the E6 region partition and the E7 structure
families, each with its evidence file. Run AFTER p2a_adopt.py / p2a_headline.py (those describe the Phase 2A candidate)."""
import json
from _p2common import *
cfg = json.load(open(TAB / "adopted_config.json")); r6 = json.load(open(TAB / "p2c_regions_adopted.json")); e7 = json.load(open(TAB / "p2c_e7_adopted.json"))
cfg["status"] = "FROZEN CANDIDATE (tag candidate-final): Phase 2C adopted; blind-rebuild check of Phase 1 passed with notes (D1-D7), see docs/assumptions.md A48-A60"
cfg["regions"] = {**r6["regions_config"], "adopted": r6["adopted"], "evidence": "reports/tables/p2c_regions_adopted.json; reports/tables/p2c_e6_paired.csv; reports/tables/p2c_e6_spread_comparison.csv"}
over = e7.get("final_feature_overrides") or {}
cfg["features"].update({k: v for k, v in over.items()})
cfg["features"].setdefault("spline", None)
for k in ("reg_equip", "dow_equip", "w_equip"): cfg["features"].setdefault(k, False)
cfg["features"]["structure_evidence"] = "reports/tables/p2c_e7_adopted.json; reports/tables/p2c_e7_decision.csv"
if e7.get("combination"): cfg["features"]["structure_evidence"] += "; reports/tables/p2c_e7_combination_decision.csv"
fam = e7["adopted_families"]
res = "P2C_BASE"
if len(fam) == 1 and not e7.get("combination"): res = "P2C_" + fam[0]
elif e7.get("combination") and e7["combination"]["ADOPT"]: res = "P2C_COMBO"
cfg["rolling_result_name"] = res
cfg["quarter_end"]["lambda"] = cfg["quarter_end"]["lambda"]      # E2 lambda kept (0.5), evidence p2a_qe_adopted.json
cfg["level_band"] = {"kind": "symmetric +-1/+-2 x RMS of the six rolling-origin level errors (E1c); 'historical 2-month persistence error, not a forecast interval'", "evidence": "reports/tables/p2c_level_band.json; reports/figures/december_with_band.png"}
json.dump(cfg, open(TAB / "adopted_config.json", "w"), indent=1, default=float); print(json.dumps(cfg, indent=1, default=float))
