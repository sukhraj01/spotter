"""Phase 3H: full-precision values for table cells whose stored 3-decimal value hides a half-way case.
A table cell stored as 3 decimals that ends in 5 (for example 116.595) cannot be rounded to 2 decimals correctly: the unrounded value may lie on either side of the half
(116.5947 -> 116.59, 116.5953 -> 116.60). Rounding the stored string would be a second rounding. This script recomputes, from the cached predictions only
(no model is fitted, nothing shipped changes), the unrounded value of every such cell that a document prints at 2 decimals AND that feeds a figure quoted in more than one document
(the random-split MAE, the boosted-tree-alone difference, the K5 alternative reading), and writes them to reports/tables/p3h_precise_cells.json.
scripts/_p3fcommon.table() overlays them on the CSV rows when the tables are read, so scripts/build_report.py rounds ONCE, half-up, from the unrounded value.
The headline scores / paired differences are written at 6 decimals by scripts/p3f_headline.py itself."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))
from src.harness import compare, load_result
from src.p3b_common import scope_table
cells = []
def add(table, where, col, value, note): cells.append(dict(table=table, where=where, col=col, value=float(value), note=note))
# E16: boosted trees alone vs the log-linear structure (T0, common scope, all rows, MAE)
d = compare(load_result("P3_lgbm_T0"), load_result("P3_loglin_T0"), "common", metrics=("MAE",), subsets=("all",)).iloc[0]
add("p3_lgbm_vs_loglin", dict(treatment="T0", scope="common", subset="all", metric="MAE"), "diff", d["diff"], "P3_lgbm_T0 vs P3_loglin_T0, harness compare (B=1000, seed 42)")
for c in ("lo", "hi"): add("p3_lgbm_vs_loglin", dict(treatment="T0", scope="common", subset="all", metric="MAE"), c, d[c], "same call")
# E21: K5 minus C3b, validation mix, under each reading
for tag in ("shipped", "rcentre_unweighted"):
    sg = scope_table(load_result(f"P3E_K5_{tag}"), load_result(f"P3E_C3b_{tag}"), ("mix",))
    for col, key in (("K5_minus_C3b_mix", "mix_MAE_diff"), ("mix_ci_lo", "mix_MAE_lo"), ("mix_ci_hi", "mix_MAE_hi")):
        add("p3e_a2_k5_readings", dict(reading=tag), col, sg[key], f"P3E_K5_{tag} vs P3E_C3b_{tag}, scope_table mix")
# B1: random 5-fold MAE of the candidate-final stack on the pooled identical rows (cached random predictions + cached forward result)
from src.harness import master
M = master(); fw = load_result("P2C_BASE").rolling; z = np.load(ROOT / "reports" / "cache" / "p3f_b1_random_preds.npz")
rid = fw.rid.values; y = M.posted_rate.values[rid]
add("p3f_b1_random_vs_forward", dict(scope="pooled", contrast="MAE final_random"), "estimate", np.abs(z["final"][rid] - y).mean(), "mean |random 5-fold prediction - label| over the pooled forward rows")
add("p3f_b1_random_vs_forward", dict(scope="pooled", contrast="MAE final_forward"), "estimate", np.abs(fw.pred.values - y).mean(), "mean |forward prediction - label| over the pooled forward rows")
json.dump(cells, open(ROOT / "reports" / "tables" / "p3h_precise_cells.json", "w"), indent=1)
for c in cells: print(c["table"], c["where"], c["col"], repr(c["value"]))
