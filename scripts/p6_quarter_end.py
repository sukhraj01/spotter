"""STEP 6 side test (report only): are flatbed / reefer premiums vs Dry Van larger in quarter-end months? Not used in any prediction."""
from _p1common import *
from scipy import stats
from src.stats import Group, week_code
M = master(); D = M[~M.out].copy(); D["month"] = D.date.dt.month; D["y"] = np.log(D.posted_rate)
wm, ws = D.weight_abs.median(), D.weight_abs.fillna(D.weight_abs.median()).std()
D["w"] = (D.weight_abs.fillna(wm) - D.weight_abs.fillna(wm).mean()) / ws; D["logd"] = np.log(D.distance)
D["fl"] = (D.equipment == "Flatbed").astype(float); D["rf"] = (D.equipment == "Reefer").astype(float)
D["qe"] = D.month.isin([3, 6, 9]).astype(float); D["wom"] = np.minimum((D.date.dt.day - 1) // 7, 3)   # week of month 0..3 (days 22+ = 3)
def prem(d, extra=()):
    X = np.c_[np.ones(len(d)), d.logd, d.w, d.fl, d.rf]; b = np.linalg.lstsq(X, d.y.values, rcond=None)[0]; return b[3], b[4]
def boot_se(d, B=1000, seed=42):
    rng = np.random.default_rng(seed); n = len(d); a = np.empty((B, 2))
    for i in range(B): a[i] = prem(d.iloc[rng.integers(0, n, n)])
    return a.std(0, ddof=1), a
MN = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct"}
# (1) monthly premiums with bootstrap SE
rows = []; BS = {}
for m in range(1, 11):
    d = D[D.month == m]; (pf, pr), (sf, sr) = prem(d), boot_se(d)[0]; BS[m] = (pf, pr, sf, sr)
    rows.append(dict(month=MN[m], quarter_end=m in (3, 6, 9), n=len(d), flatbed_prem=pf, se_f=sf, reefer_prem=pr, se_r=sr))
T1 = pd.DataFrame(rows); save(T1.round(4), "p6_monthly_premiums")
non = [m for m in range(1, 11) if m not in (3, 6, 9)]
out = []
for j, nm in ((0, "flatbed"), (1, "reefer")):
    p = np.array([BS[m][j] for m in non]); s = np.array([BS[m][j + 2] for m in non]); wgt = 1 / s ** 2; pb = (wgt * p).sum() / wgt.sum()
    Q = (wgt * (p - pb) ** 2).sum(); out.append(dict(equipment=nm, group="non-quarter-end months (7)", pooled_prem=pb, Q=Q, df=len(p) - 1, p_heterogeneity=1 - stats.chi2.cdf(Q, len(p) - 1), sd_across_months=p.std(ddof=1), mean_se=s.mean()))
    for m in (3, 6, 9):
        z = (BS[m][j] - pb) / np.sqrt(BS[m][j + 2] ** 2 + 1 / wgt.sum()); out.append(dict(equipment=nm, group=f"{MN[m]} vs pooled non-QE", pooled_prem=BS[m][j], Q=np.nan, df=np.nan, p_heterogeneity=2 * (1 - stats.norm.cdf(abs(z))), sd_across_months=z, mean_se=BS[m][j + 2]))
save(pd.DataFrame(out).round(4), "p6_noise_check")   # for QE rows: pooled_prem = month premium, sd_across_months column = z-score vs non-QE pool
# (4) consistency across the three quarter ends: premium minus mean of the two adjacent non-QE months
rows = []
for m in (3, 6, 9):
    for j, nm in ((0, "flatbed"), (1, "reefer")):
        adj = [x for x in (m - 1, m + 1) if x in BS]; ex = BS[m][j] - np.mean([BS[a][j] for a in adj]); se = np.sqrt(BS[m][j + 2] ** 2 + np.sum([BS[a][j + 2] ** 2 for a in adj]) / len(adj) ** 2)
        rows.append(dict(quarter_end=MN[m], equipment=nm, premium=BS[m][j], adjacent_mean=np.mean([BS[a][j] for a in adj]), excess=ex, se=se, z=ex / se))
T4 = pd.DataFrame(rows); save(T4.round(4), "p6_consistency_excess")
# (3) within-month timing: premium by week of month, QE vs other months
rows = []
for qe in (1.0, 0.0):
    for k in range(4):
        d = D[(D.qe == qe) & (D.wom == k)]; (pf, pr), (sf, sr) = prem(d), boot_se(d, B=500)[0]
        rows.append(dict(months="quarter-end (Mar,Jun,Sep)" if qe else "other (7 months)", week_of_month=["d1-7", "d8-14", "d15-21", "d22+"][k], n=len(d), flatbed=pf, se_f=sf, reefer=pr, se_r=sr))
T3 = pd.DataFrame(rows); save(T3.round(4), "p6_week_of_month")
# (2) held-out: fit with/without quarter-end interaction on earlier months, predict the next quarter-end out of sample
def fitpred(train, test, with_qe):
    def X(d):
        c = [np.ones(len(d)), d.logd, d.w, d.fl, d.rf]
        # month fixed effects for LEVEL in training (so premium indicators are not confounded with level); test month gets the last training level
        if with_qe: c += [d.fl * d.qe, d.rf * d.qe]
        return np.c_[tuple(c)]
    lev = pd.get_dummies(train.month).astype(float).iloc[:, 1:]
    Xtr = np.c_[X(train), lev.values]; b = np.linalg.lstsq(Xtr, train.y.values, rcond=None)[0]
    last = pd.get_dummies(train.month).astype(float).columns[1:]; lastm = train.month.max()
    lv = np.array([1.0 if c == lastm else 0.0 for c in last])
    return np.exp(np.c_[X(test), np.tile(lv, (len(test), 1))] @ b)
rows, gs = [], {}
for name, last_train, test_m in (("Sep (fit Jan-Aug: QE months Mar, Jun)", 8, 9), ("Jun (fit Jan-May: QE month Mar only)", 5, 6)):
    tr, te = D[D.month <= last_train], D[D.month == test_m]
    pa, pb = fitpred(tr, te, True), fitpred(tr, te, False)
    g = Group(np.exp(te.y.values), week_code(te.date.values), np.zeros(len(te), bool), {"with_qe": pa, "no_qe": pb})
    d = paired_diff([g], "with_qe", "no_qe", subsets=("all",), metrics=("MAE", "MedAPE", "RMSE"))
    d.insert(0, "test", name); rows.append(d)
    # premium error: predicted test-month premium vs observed
    (of, orf) = prem(te); (sf, sr), bt = boot_se(te)
    ptr = prem(tr[tr.qe == 1]); pall = prem(tr)
    rows2 = dict(test=name, observed_flat=of, se_f=sf, observed_reef=orf, se_r=sr, pred_with_qe_flat=ptr[0], pred_with_qe_reef=ptr[1], pred_no_qe_flat=pall[0], pred_no_qe_reef=pall[1])
    gs[name] = rows2
T2 = pd.concat(rows, ignore_index=True); save(T2.round(4), "p6_heldout_rowlevel")
save(pd.DataFrame(gs.values()).round(4), "p6_heldout_premium")
# figure
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for a, (c, nm) in zip(ax, (("flatbed_prem", "Flatbed"), ("reefer_prem", "Reefer"))):
    se = T1[c.replace("prem", "prem")] * 0 + T1["se_f" if nm == "Flatbed" else "se_r"]
    a.errorbar(range(10), T1[c], yerr=1.96 * se, fmt="o", color="C0")
    for i in (2, 5, 8): a.axvspan(i - .4, i + .4, color="C1", alpha=.2)
    a.set_xticks(range(10)); a.set_xticklabels(T1.month); a.set_title(f"{nm} premium vs Dry Van (log pts, +-1.96 SE); orange = quarter-end")
plt.tight_layout(); plt.savefig(FIG / "p6_quarter_end_premiums.png", dpi=120)
