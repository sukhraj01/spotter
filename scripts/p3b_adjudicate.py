"""Adjudication of the registered family (m = 22) against FINAL, from cached results and tables only. Writes the single results table."""
from _p3bcommon import *
from src.level import level_bias_pct, level_error_rms
FAMILY = [("B1", "LightGBM, structure + OOF city/lane"), ("B1c", "CatBoost, same inputs"), ("B2", "residual LightGBM on FINAL"), ("B3", "inner-fold blend FINAL + best GBM"),
          ("B4a", "L1 base loss (T1)"), ("B4b", "Huber base loss (T2)"), ("B4c", "quantile base loss, tau inner"), ("B4d", "GBM with Huber objective"), ("B5", "empirical-Bayes city/lane"),
          ("B6", "monotone GBM"), ("C1a", "hinge distance tails"), ("C1b", "distance x region"), ("C1c", "weight hinge"), ("C2a", "recency-weighted city effects"), ("C2b", "city x day-of-week"),
          ("C3a", "recency sample weights (S2)"), ("C3b", "Huber-style outlier weights"), ("C5", "quote_signal lagged city aggregate"),
          ("C6a", "level offset: EWMA"), ("C6b", "level offset: damped trend"), ("C6c", "level offset: median of last k weeks"), ("C6d", "level multiplier by nested CV (UI12)")]
assert len(FAMILY) == M_FAMILY
F = final(); M = master(); INFEASIBLE = {}                         # id -> reason, filled in by hand from the run logs if any
def level_rms(res):
    e = []
    for k in ORIGINS:
        x = res.rolling[res.rolling.origin == k]; m = M.loc[x.rid.values]; e.append(level_bias_pct(m.posted_rate.values, x.pred.values, m.out.values))
    return level_error_rms(e)
rms_F = level_rms(F); dec = pd.read_csv(TAB / "p3b_full_fit_december.csv").set_index("id")
c6 = pd.read_csv(TAB / "p3b_c6_level_errors.csv").set_index("model")
rows, boots = [], {}
for i, desc in FAMILY:
    if i in INFEASIBLE: rows.append(dict(id=i, desc=desc, verdict="infeasible", reason=INFEASIBLE[i])); continue
    r = load_result("P3B_" + i); row = dict(id=i, desc=desc, **scope_table(r, F), **origin_diffs(r, F))
    pt, d = mix_diff_boot(r, F); boots[i] = d; row["mix_MAE_diff_20k"] = pt; row["p_raw"] = boot_p(d)
    lo, hi = ci_level(d, 100 * (1 - ALPHA / M_FAMILY)); row["mix_MAE_ci_bonf_lo"], row["mix_MAE_ci_bonf_hi"] = lo, hi
    row["level_rms_pct"] = level_rms(r); rows.append(row)
T = pd.DataFrame(rows); ok = T.p_raw.notna(); adj = holm_adjust({i: p for i, p in zip(T.id[ok], T.p_raw[ok])})
# infeasible members stay in m: pad with p = 1 so that the Holm family size is 22 regardless
pad = {f"_pad{j}": 1.0 for j in range(M_FAMILY - int(ok.sum()))}; adj = {k: v for k, v in holm_adjust({**{i: p for i, p in zip(T.id[ok], T.p_raw[ok])}, **pad}).items() if not k.startswith("_pad")}
T["p_holm"] = T.id.map(adj)
cond = [conditions_abcd(r, r.p_holm) if r.p_raw == r.p_raw else {} for r in T.itertuples(index=False) for r in [pd.Series(r._asdict())]]
T = pd.concat([T, pd.DataFrame(cond)], axis=1)
T["cond_e_level"] = [bool(abs(dec.loc[i, "dec_level_ratio_pct"]) <= 1.0) if i in dec.index else False for i in T.id]
T["cond_e_weekday"] = [bool(dec.loc[i, "weekday_sign_flips"] == 0) if i in dec.index else False for i in T.id]
T["cond_e_band"] = [bool(r <= rms_F + 0.5) if r == r else False for r in T.level_rms_pct]
T["cond_e"] = T.cond_e_level & T.cond_e_weekday & T.cond_e_band
T["own_rule_C6"] = [bool(c6.loc[i, "own_rule_pass"]) if i in c6.index else None for i in T.id]
allc = T[["cond_a", "cond_b", "cond_c", "cond_d", "cond_e"]].all(axis=1) & T.apply(lambda r: r.own_rule_C6 in (None, True) or (r.own_rule_C6 != r.own_rule_C6), axis=1)
T["ALL_CONDITIONS"] = allc
def verdict(r):
    if r.get("verdict") == "infeasible": return "infeasible"
    if r.ALL_CONDITIONS: return "adopted"
    if r.cond_a and r.cond_c and r.cond_d and r.cond_e and not r.cond_b: return "inconclusive"
    return "rejected"
T["verdict"] = [verdict(r) for _, r in T.iterrows()]
T["holm_level_strictest"] = ALPHA / M_FAMILY
save(T.round(4), "p3b_family_results")
show = T[["id", "mix_MAE_diff", "mix_MAE_lo", "mix_MAE_hi", "common_MAE_diff", "new_MAE_diff", "p_raw", "p_holm", "R4_diff", "R5_diff", "R6_diff", "cond_a", "cond_b", "cond_c", "cond_d", "cond_e", "verdict"]]
print(show.round(3).to_string(index=False))
