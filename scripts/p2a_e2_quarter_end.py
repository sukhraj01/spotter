"""E2: quarter-end premium. (a) permutation test (b) consistency (c) leave-one-quarter-end-out (d) decision."""
import itertools
from _p2common import *
from src.qe import *
from src.stats import Group, week_code, paired_diff
from scipy import stats as sps
M = master(); D = prep(M); MN = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct"}
# ---------------------------------------------------------------- monthly premiums with bootstrap SE
P = np.zeros((11, 2)); SE = np.zeros((11, 2)); rows = []
for m in range(1, 11):
    d = D[D.month == m]; P[m] = premium(d); SE[m] = boot_se(d)
    rows.append(dict(month=MN[m], quarter_end=m in QE_MONTHS, n=len(d), flatbed=P[m, 0], se_f=SE[m, 0], reefer=P[m, 1], se_r=SE[m, 1]))
save(pd.DataFrame(rows).round(4), "p2a_e2_monthly_premiums")
months = list(range(1, 11)); NONQE = [m for m in months if m not in QE_MONTHS]

# ---------------------------------------------------------------- (a) permutation test over all C(10,3)=120 triples
def S(T):
    oth = [m for m in months if m not in T]
    return float(np.mean([P[list(T), j].mean() - P[oth, j].mean() for j in (0, 1)]))
trip = list(itertools.combinations(months, 3)); Sv = np.array([S(T) for T in trip]); obs = S(QE_MONTHS)
rank = int((Sv > obs).sum()) + 1; p = float((Sv >= obs - 1e-12).mean())
eqsp = [T for T in trip if T[1] - T[0] == T[2] - T[1]]
sp3 = [T for T in eqsp if T[1] - T[0] == 3]
def sub(Ts): v = np.array([S(T) for T in Ts]); return rank_p(v)
def rank_p(v): return int((v > obs).sum()) + 1, float((v >= obs - 1e-12).mean()), len(v)
r3 = rank_p(np.array([S(T) for T in sp3])); rall = rank_p(np.array([S(T) for T in eqsp]))
perm = pd.DataFrame([dict(set="all 120 triples", observed_S=obs, rank=rank, n=len(trip), p_value=p, second_best_S=float(np.sort(Sv)[-2]), median_S=float(np.median(Sv))),
                     dict(set="equal 3-month spacing (4 triples, informational)", observed_S=obs, rank=r3[0], n=r3[2], p_value=r3[1], second_best_S=np.nan, median_S=np.nan),
                     dict(set=f"any equal spacing ({len(eqsp)} triples, informational)", observed_S=obs, rank=rall[0], n=rall[2], p_value=rall[1], second_best_S=np.nan, median_S=np.nan)])
save(perm.round(4), "p2a_e2a_permutation")
top = sorted(zip(Sv, trip), reverse=True)[:6]; save(pd.DataFrame([dict(triple="-".join(MN[m] for m in T), S=s) for s, T in top]).round(4), "p2a_e2a_top_triples")
fig, ax = plt.subplots(figsize=(6, 3.5)); ax.hist(Sv, bins=30, color="C0"); ax.axvline(obs, color="C3"); ax.set_title(f"E2a: S(T) over 120 triples; Mar/Jun/Sep = red (p={p:.4f})"); plt.tight_layout(); plt.savefig(FIG / "p2a_e2a_permutation.png", dpi=120); plt.close()

# ---------------------------------------------------------------- (b) consistency
rows = []
for j, eq in ((0, "Flatbed"), (1, "Reefer")):
    base = P[NONQE, j].mean(); sb = np.sqrt((SE[NONQE, j] ** 2).sum()) / len(NONQE)
    for m in QE_MONTHS:
        ex = P[m, j] - base; se = np.sqrt(SE[m, j] ** 2 + sb ** 2)
        rows.append(dict(equipment=eq, quarter_end=MN[m], premium=P[m, j], nonQE_mean_premium=base, excess=ex, se=se, z=ex / se, positive=ex > 0))
CON = pd.DataFrame(rows); save(CON.round(4), "p2a_e2b_consistency"); allpos = bool(CON.positive.all())
BINS = [(1, 7), (8, 14), (15, 21), (22, 31)]
rows = []
for label, mm in [(MN[m], [m]) for m in QE_MONTHS] + [("non-QE (7 months)", NONQE)]:
    for k, (a, b) in enumerate(BINS):
        d = D[D.month.isin(mm) & (D.dom >= a) & (D.dom <= b)]
        pr, se = premium(d), boot_se(d, B=500)
        rows.append(dict(months=label, dom_bin=f"{a}-{b}", n=len(d), flatbed=pr[0], se_f=se[0], reefer=pr[1], se_r=se[1]))
PR = pd.DataFrame(rows); save(PR.round(4), "p2a_e2b_in_month_profile")
rr = []
for label in [MN[m] for m in QE_MONTHS] + ["non-QE (7 months)"]:
    g = PR[PR.months == label].set_index("dom_bin")
    for eq, c, s in (("Flatbed", "flatbed", "se_f"), ("Reefer", "reefer", "se_r")):
        ramp = g.loc["22-31", c] - g.loc["1-7", c]; se = np.sqrt(g.loc["22-31", s] ** 2 + g.loc["1-7", s] ** 2)
        mono = bool(g[c].is_monotonic_increasing)
        rr.append(dict(months=label, equipment=eq, ramp_22_31_minus_1_7=ramp, se=se, z=ramp / se, monotone_increasing=mono))
RAMP = pd.DataFrame(rr); save(RAMP.round(4), "p2a_e2b_ramp")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for a, (c, s, eq) in zip(ax, (("flatbed", "se_f", "Flatbed"), ("reefer", "se_r", "Reefer"))):
    for label in PR.months.unique():
        g = PR[PR.months == label]; a.errorbar(range(4), g[c], yerr=1.96 * g[s], marker="o", label=label, capsize=2)
    a.set_xticks(range(4)); a.set_xticklabels([f"{x}-{y}" for x, y in BINS]); a.set_title(f"{eq} premium by day of month"); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIG / "p2a_e2b_in_month_profile.png", dpi=120); plt.close()

# ---------------------------------------------------------------- (c) leave-one-quarter-end-out, vs the incumbent
LAMS = (0.0, 0.25, 0.5, 0.75, 1.0)
spec = Spec("loo", inc_factory(), lambda c: Featurizer(ctx=c, **INC_FK), Expanding(), keep_all)
G, rows, premrows = {}, [], []
for q in QE_MONTHS:
    o = pd.Timestamp(f"2025-{q:02d}-01"); end = o + pd.offsets.MonthEnd(0)
    tr = M[M.date < o]; te = M[(M.date >= o) & (M.date <= end)]
    ctx = build_ctx([label_free(M[M.date <= end])])
    base, _ = fit_predict(spec, tr, te, o, ctx)                    # incumbent, trained strictly before month q
    others = [x for x in QE_MONTHS if x != q]
    prem = {eq: float(P[others, j].mean() - P[NONQE, j].mean()) for j, eq in enumerate(EQUIP)}
    premrows.append(dict(held_out=MN[q], flatbed_prem=prem["Flatbed"], reefer_prem=prem["Reefer"],
                         observed_excess_flat=float(P[q, 0] - P[NONQE, 0].mean()), observed_excess_reef=float(P[q, 1] - P[NONQE, 1].mean())))
    preds = {f"lam{l}": apply_quarter_end(base, te, prem, l, months=(q,)) for l in LAMS}
    G[q] = Group(te.posted_rate.values, week_code(te.date.values), te.out.values, preds)
save(pd.DataFrame(premrows).round(4), "p2a_e2c_loo_premiums")
allg = Group(np.concatenate([G[q].y for q in QE_MONTHS]), np.concatenate([G[q].week for q in QE_MONTHS]), np.concatenate([G[q].out for q in QE_MONTHS]),
             {k: np.concatenate([G[q].preds[k] for q in QE_MONTHS]) for k in G[3].preds})
out = []
for name, g in [("pooled(Mar+Jun+Sep)", allg)] + [(MN[q], G[q]) for q in QE_MONTHS]:
    for l in LAMS:
        if l == 0: continue
        d = paired_diff([g], f"lam{l}", "lam0.0", metrics=("MAE", "MedAPE", "RMSE")); d = d[d.subset == "all"]
        for _, r in d.iterrows(): out.append(dict(held_out=name, lam=l, metric=r.metric, lam_value=r.A, incumbent=r.B, diff=r["diff"], lo=r.lo, hi=r.hi, excludes_zero=r.excludes_zero))
LOO = pd.DataFrame(out); save(LOO.round(3), "p2a_e2c_loo_paired")
pt = LOO[(LOO.metric == "MAE")].pivot(index="lam", columns="held_out", values="diff").round(2).reset_index(); save(pt, "p2a_e2c_loo_mae_diff_by_lambda")
# ---------------------------------------------------------------- (d) decision
mae = LOO[(LOO.held_out == "pooled(Mar+Jun+Sep)") & (LOO.metric == "MAE")].set_index("lam")
c1 = p <= 0.05
c2a = bool((CON[CON.equipment == "Flatbed"].excess > 0).all() and (CON[CON.equipment == "Reefer"].excess > 0).all())     # same (positive) sign, both equipment, all 3 QEs
c3 = bool(mae.loc[0.5, "diff"] < 0 and mae.loc[0.5, "excludes_zero"])
cand = {l: mae.loc[l, "lam_value"] for l in (0.25, 0.5)}; lam = min(cand, key=cand.get) if (c1 and c2a and c3) else 0.0; lam = min(lam, 0.5)
final_prem = {eq: float(P[list(QE_MONTHS), j].mean() - P[NONQE, j].mean()) for j, eq in enumerate(EQUIP)}
adopted = dict(lambda_=lam, adopt=bool(lam > 0), applies_to="December rows only, Flatbed and Reefer only, uniform across the month, no ramp; never November, never Dry Van, never the December chart (Dry Van)",
               premium_flatbed=final_prem["Flatbed"], premium_reefer=final_prem["Reefer"],
               conditions=dict(permutation_p_le_0_05=bool(c1), p_value=p, same_sign_all_equipment_and_quarter_ends=c2a, loo_lambda_0_5_pooled_MAE_ci_excludes_zero_and_improves=c3,
                               loo_pooled_mae_diff_lam0_5=[float(mae.loc[0.5, "diff"]), float(mae.loc[0.5, "lo"]), float(mae.loc[0.5, "hi"])],
                               loo_minimizer_among_0_25_0_5=min(cand, key=cand.get)),
               evidence=["reports/tables/p2a_e2a_permutation.csv", "reports/tables/p2a_e2b_consistency.csv", "reports/tables/p2a_e2c_loo_paired.csv"])
adopted["lambda"] = adopted.pop("lambda_")
json.dump(adopted, open(TAB / "p2a_qe_adopted.json", "w"), indent=1, default=float); print("E2 verdict:", adopted)
