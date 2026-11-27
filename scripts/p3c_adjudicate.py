"""Part B adjudication (docs/p3c_preregistration.md sections 2-4), from cached results and tables only.
vs R (= C3b): family m = 4 {K1, K2, K3, K5}, Holm within each of the mix and common scopes; conditions (a)-(g).
vs candidate-final: family m = 5 {R, K1, K2, K3, K5} (the gate); same ruler. Then the tie-break procedure.
Writes reports/tables/p3c_family_vs_R.csv, p3c_family_vs_final.csv, p3c_decision.csv."""
import pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _p3bcommon import *
from src.harness import CACHE
from src.level import level_bias_pct, level_error_rms

KS = ["K1", "K2", "K3", "K5"]; ORDER = ["R", "K1", "K5", "K3", "K2"]            # complexity order, ascending (section 4)
DESC = {"R": "C3b alone (reference)", "K1": "C3b + residual GBM (L2)", "K2": "C3b + inner-fold blend with GBM", "K3": "Huber GBM on the weighted stack", "K5": "C3b + Huber residual GBM"}
M = master(); FIN = load_result("P2C_BASE"); R = load_result("P3B_C3b")
RES = {"R": R, **{k: load_result("P3C_" + k) for k in KS}}
dec = pd.read_csv(TAB / "p3c_full_fit_december.csv")

def level_rms(res):
    e = []
    for k in ORIGINS:
        x = res.rolling[res.rolling.origin == k]; m = M.loc[x.rid.values]; e.append(level_bias_pct(m.posted_rate.values, x.pred.values, m.out.values))
    return level_error_rms(e)

def family(ref, ref_name, ids, scopes, fam_m):
    rows, boots = [], {}
    for i in ids:
        r = RES[i]; row = dict(id=i, desc=DESC[i], ref=ref_name, **scope_table(r, ref), **origin_diffs(r, ref)); row["level_rms_pct"] = level_rms(r)
        for sc in scopes:
            pt, d = mix_diff_boot(r, ref, scope=sc); boots[(i, sc)] = d; row[f"{sc}_MAE_diff_20k"] = pt; row[f"p_raw_{sc}"] = boot_p(d)
            lo, hi = ci_level(d, 100 * (1 - ALPHA / fam_m)); row[f"{sc}_MAE_ci_bonf_lo"], row[f"{sc}_MAE_ci_bonf_hi"] = lo, hi
        rows.append(row)
    T = pd.DataFrame(rows)
    for sc in scopes: T[f"p_holm_{sc}"] = T.id.map(holm_adjust({i: p for i, p in zip(T.id, T[f"p_raw_{sc}"])}))
    return T

def sanity(i, ref_name, rms_ref):
    d = dec[(dec.id == i) & (dec.ref == ref_name)].iloc[0]
    return dict(g_level=bool(abs(d.dec_level_ratio_pct) <= 1.0), g_weekday=bool(d.weekday_sign_flips == 0), g_band=bool(level_rms(RES[i]) <= rms_ref + 0.5))

# ---------------- vs R (family m = 4)
T = family(R, "R", KS, ("mix", "common"), 4); rmsR = level_rms(R)
c = []
for _, r in T.iterrows():
    d3 = [r.R4_diff, r.R5_diff, r.R6_diff]; s = sanity(r.id, "R", rmsR)
    c.append(dict(cond_a=bool(r.mix_MAE_diff < 0 and r.common_MAE_diff < 0 and r.p_holm_mix < 0.05 and r.p_holm_common < 0.05), cond_b=bool(-r.mix_MAE_diff >= 1.0),
                  cond_c=all(r[f"{s_}_MedAPE_diff"] < 0 and not (r[f"{s_}_RMSE_lo"] > 0) for s_ in ("mix", "common")),
                  cond_d=bool(sum(x < 0 for x in d3) >= 2 and max(d3) <= 1.0), cond_e=bool(r.new_MAE_lo <= 0), cond_f=bool(max(r.R1_diff, r.R2_diff, r.R3_diff) <= 1.5), cond_g=all(s.values()), **{k: v for k, v in s.items()}))
T = pd.concat([T, pd.DataFrame(c)], axis=1); T["CLEARS_VS_R"] = T[[f"cond_{x}" for x in "abcdefg"]].all(axis=1)
save(T.round(4), "p3c_family_vs_R")
# ---------------- vs candidate-final (family m = 5; the gate)
G = family(FIN, "candidate-final", ORDER, ("mix",), 5); rmsF = level_rms(FIN)
c = []
for _, r in G.iterrows():
    d3 = [r.R4_diff, r.R5_diff, r.R6_diff]; s = sanity(r.id, "FINAL", rmsF) if r.id != "R" else None
    if r.id == "R":   # R's December sanity vs FINAL comes from the 3B table (same quantities): recompute from the full-fit pickles
        pf = pickle.load(open(CACHE / "full3c__FINAL.pkl", "rb")); pr = pickle.load(open(CACHE / "full3c__R.pkl", "rb")); wd = pd.to_datetime(load_december().date).dt.dayofweek.values
        dev = lambda lg: np.array([lg[wd == k].mean() for k in range(7)]) - lg.mean(); dF, dR = dev(pf["dec_log"]), dev(pr["dec_log"]); chk = np.abs(dF) > 0.001
        s = dict(g_level=bool(abs(100 * (np.exp(pr["dec_log"]).mean() / np.exp(pf["dec_log"]).mean() - 1)) <= 1.0), g_weekday=bool((np.sign(dR[chk]) != np.sign(dF[chk])).sum() == 0), g_band=bool(level_rms(R) <= rmsF + 0.5))
    c.append(dict(gate_a=bool(all(r[f"{x}_MAE_diff"] < 0 and r[f"{x}_MedAPE_diff"] < 0 and not (r[f"{x}_RMSE_lo"] > 0) for x in ("mix", "common"))), gate_b=bool(r.p_holm_mix < 0.05 and -r.mix_MAE_diff >= 0.5),
                  gate_c=bool(sum(x < 0 for x in d3) >= 2 and max(d3) <= 1.0), gate_d=bool(r.new_MAE_lo <= 0), gate_e=all(s.values()), gate_f=bool(max(r.R1_diff, r.R2_diff, r.R3_diff) <= 1.5), **s))
G = pd.concat([G, pd.DataFrame(c)], axis=1); G["CLEARS_GATE"] = G[[f"gate_{x}" for x in "abcdef"]].all(axis=1)
save(G.round(4), "p3c_family_vs_final")
# ---------------- tie-break procedure
rows = []; gate = G.set_index("id").CLEARS_GATE.to_dict(); clr = T.set_index("id").CLEARS_VS_R.to_dict()
if not gate["R"]:
    inc = "candidate-final"; rows.append(dict(step="R fails the gate", incumbent=inc))
else:
    inc = "R"; rows.append(dict(step="start", incumbent="R", note="R clears the gate vs candidate-final"))
    for x in ORDER[1:]:
        ok = bool(clr[x] and gate[x])
        if not ok: rows.append(dict(step=f"{x} not eligible", incumbent=inc, note=f"clears vs R: {clr[x]}, clears gate: {gate[x]}")); continue
        t = scope_table(RES[x], RES[inc], scopes=("mix",)); gain = -t["mix_MAE_diff"]; excl = bool(t["mix_MAE_hi"] < 0)
        rep = bool(gain >= 1.0 and excl)
        rows.append(dict(step=f"{x} vs incumbent {inc}", incumbent=inc, mix_gain_over_incumbent=gain, ci_lo=t["mix_MAE_lo"], ci_hi=t["mix_MAE_hi"], replaces=rep))
        if rep: inc = x
rows.append(dict(step="FINAL CANDIDATE", incumbent=inc))
D = pd.DataFrame(rows); save(D.round(4), "p3c_decision")
