"""A6: quarter-end sensitivity on the FINAL stack (no adoption decision). (i) validation December Flatbed/Reefer rows affected per lambda;
(ii) leave-one-quarter-end-out MAE on Mar/Jun/Sep with the FINAL stack for lambda in {0,.25,.5,.75,1}; (iii) selection-adjusted p readings from E2a."""
import sys
from _p3bcommon import *
from src.final_model import quarter_end_premiums
from src.qe import *
from src.clean import clean
from src.io import load_validation
from src.stats import Group, paired_diff, week_code
M = master(); va = clean(load_validation()); LAMS = (0.0, 0.25, 0.5, 0.75, 1.0)
r0 = train_and_predict(CFG, qe_lambda=0.0); pv0 = r0["validation"]; prem = quarter_end_premiums(M)
dec = (va.date.dt.month == 12).values; rows = []
for lam in LAMS:
    pv = apply_quarter_end(pv0, va, prem, lam)
    for eq in ("Flatbed", "Reefer", "both"):
        sel = dec & (va.equipment.values == eq if eq != "both" else np.isin(va.equipment.values, EQUIP))
        rows.append(dict(lam=lam, equipment=eq, validation_rows_total=len(va), december_rows=int(dec.sum()), rows_affected=int(sel.sum()) if lam > 0 else 0,
                         mean_change_pct=float(100 * (pv[sel] / pv0[sel] - 1).mean()) if sel.any() else 0.0, total_change_usd=float((pv[sel] - pv0[sel]).sum()),
                         share_of_all_validation_rows_pct=100 * float(sel.mean()) if lam > 0 else 0.0, premium_flatbed=prem["Flatbed"], premium_reefer=prem["Reefer"]))
save(pd.DataFrame(rows).round(4), "p3b_a6_validation_rows_affected")
# (ii) leave-one-quarter-end-out MAE: the FINAL stack (A6) and, for C4 (T0 end-to-end), the same stack under T1 (L1) and T2 (Huber) base losses
D = prep(M); P = {m: premium(D[D.month == m]) for m in range(1, 11)}; NONQE = [m for m in range(1, 11) if m not in QE_MONTHS]; MN = {3: "Mar", 6: "Jun", 9: "Sep"}
def loo(spec, tag):
    G = {}
    for q in QE_MONTHS:
        o = pd.Timestamp(f"2025-{q:02d}-01"); end = o + pd.offsets.MonthEnd(0); tr = M[M.date < o]; te = M[(M.date >= o) & (M.date <= end)]
        ctx = build_ctx([label_free(M[M.date <= end])]); base, _ = fit_predict(spec, tr, te, o, ctx)
        others = [x for x in QE_MONTHS if x != q]
        pm = {e: float(np.mean([P[x][j] for x in others]) - np.mean([P[x][j] for x in NONQE])) for j, e in enumerate(EQUIP)}
        G[q] = Group(te.posted_rate.values, week_code(te.date.values), te.out.values, {f"lam{l}": apply_quarter_end(base, te, pm, l, months=(q,)) for l in LAMS})
    allg = Group(*[np.concatenate([G[q].__dict__[a] for q in QE_MONTHS]) for a in ("y", "week", "out")], {k: np.concatenate([G[q].preds[k] for q in QE_MONTHS]) for k in G[3].preds})
    out = []
    for nm, g in [("pooled (Mar+Jun+Sep)", allg)] + [(MN[q], G[q]) for q in QE_MONTHS]:
        for l in LAMS:
            d = paired_diff([g], f"lam{l}", "lam0.0", metrics=("MAE", "MedAPE"), subsets=("all",)); m_ = d.set_index("metric")
            out.append(dict(base=tag, held_out=nm, lam=l, MAE=m_.loc["MAE", "A"], MAE_diff_vs_lam0=m_.loc["MAE", "diff"], lo=m_.loc["MAE", "lo"], hi=m_.loc["MAE", "hi"], MedAPE_diff=m_.loc["MedAPE", "diff"]))
    return pd.DataFrame(out)
from p3b_stack_runs import REG
T0 = loo(build_spec(CFG), "T0 (FINAL)"); save(T0.round(3), "p3b_a6_loo_mae_final_stack")
if "--c4" in sys.argv:
    C4 = pd.concat([T0] + [loo(REG[i][1]("loo_" + i), t) for i, t in (("B4a", "T1 (L1)"), ("B4b", "T2 (Huber)"))]); save(C4.round(3), "p3b_c4_qe_loo_by_treatment")
# (iii) selection-adjusted p readings (permutation test of E2a: observed triple Mar/Jun/Sep ranks 1 of 120)
pe = pd.read_csv(TAB / "p2a_e2a_permutation.csv"); p_obs = float(pe.iloc[0].p_value)
save(pd.DataFrame([dict(reading="observed (triple fixed in advance): rank 1 of 120", p=p_obs), dict(reading="selected among the 4 equal-3-month-spacing triples: 4/120", p=4 * p_obs),
                   dict(reading="selected among the 20 equally spaced triples: 20/120", p=20 * p_obs)]).round(4), "p3b_a6_selection_adjusted_p")
