"""Phase 3B evaluation helpers: paired comparisons against FINAL, the Holm-adjusted family test, the adoption conditions (a)-(d).
Condition (e) (December sanity) needs full-fit outputs and lives in scripts/p3b_adjudicate.py."""
import numpy as np
import pandas as pd

from .harness import compare, load_result, scope_groups
from .stats import _combine_boot, draw_counts

B_HOLM = 20000
M_FAMILY = 22
ALPHA = 0.05


def mix_diff_boot(res, ref, scope="mix", subset="all", B=B_HOLM, seed=42):
    """Paired week-block bootstrap of MAE(res) - MAE(ref) on identical rows of `scope`, MAE only (fast path). -> (point, boot array)."""
    g = scope_groups(scope, {"A": res, "B": ref})
    weeks = np.concatenate([x.week for x in g]); C = draw_counts(weeks, B, seed)
    def mae_boot(m):
        tot = 0; pt = 0
        for x in g:
            S = x._agg(m, subset); n = C @ S["n"]; n = np.where(n == 0, np.nan, n)
            tot = tot + x.coef * (C @ S["abs"]) / n; pt = pt + x.coef * x.point(m, subset)["MAE"]
        return pt, tot
    pa, ba = mae_boot("A"); pb, bb = mae_boot("B")
    return pa - pb, ba - bb


def boot_p(d):
    """two-sided percentile-bootstrap p-value of H0: diff = 0, +1 smoothing."""
    d = d[np.isfinite(d)]; B = len(d)
    return float(min(1.0, 2 * min((np.sum(d >= 0) + 1) / (B + 1), (np.sum(d <= 0) + 1) / (B + 1))))


def holm_adjust(pvals: dict) -> dict:
    """Holm step-down adjusted p-values (monotone), over the whole registered family: m = len(pvals) must be the family size."""
    items = sorted(pvals.items(), key=lambda kv: kv[1]); m = len(items); out = {}; run = 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p)); out[k] = run
    return out


def ci_level(d, level):
    lo, hi = np.percentile(d[np.isfinite(d)], [(100 - level) / 2, 100 - (100 - level) / 2]); return float(lo), float(hi)


def scope_table(res, ref, scopes=("mix", "common", "pooled", "new")):
    """flat dict of paired MAE/MedAPE/RMSE differences (+95% CI) vs ref for each scope, all-row metrics (B = 1000, seed 42)."""
    out = {}
    for sc in scopes:
        d = compare(res, ref, sc, subsets=("all",), metrics=("MAE", "MedAPE", "RMSE")).set_index("metric")
        for m in ("MAE", "MedAPE", "RMSE"):
            out[f"{sc}_{m}_diff"] = d.loc[m, "diff"]; out[f"{sc}_{m}_lo"] = d.loc[m, "lo"]; out[f"{sc}_{m}_hi"] = d.loc[m, "hi"]
        out[f"{sc}_MAE"] = d.loc["MAE", "A"]
    return out


def origin_diffs(res, ref, origins=("R1", "R2", "R3", "R4", "R5", "R6")):
    out = {}
    for k in origins:
        if k not in set(res.rolling.origin) or k not in set(ref.rolling.origin): continue
        g = scope_groups(k, {"A": res, "B": ref})[0]
        out[f"{k}_diff"] = g.point("A")["MAE"] - g.point("B")["MAE"]
    return out


def conditions_abcd(row, p_adj, gain_min=0.5):
    """(a) rule on mix AND common, (b) Holm-adjusted p < 0.05 and point gain >= gain_min on mix, (c) LOO origin stability, (d) new-city CI not above zero."""
    a = all(row[f"{s}_MAE_diff"] < 0 and row[f"{s}_MedAPE_diff"] < 0 and not (row[f"{s}_RMSE_lo"] > 0) for s in ("mix", "common"))
    b = bool(p_adj < ALPHA and -row["mix_MAE_diff"] >= gain_min)
    d3 = [row["R4_diff"], row["R5_diff"], row["R6_diff"]]
    c = bool(sum(x < 0 for x in d3) >= 2 and max(d3) <= 1.0)
    d = bool(row["new_MAE_lo"] <= 0)
    return dict(cond_a=a, cond_b=b, cond_c=c, cond_d=d)
