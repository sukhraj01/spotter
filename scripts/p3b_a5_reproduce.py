"""A5 driver: runs the INDEPENDENT implementation (src/p3b_indep.py, no repo model/harness code) on Phase 2A E1-E3 and Phase 2C E7 and compares every number
with the original tables. Writes reports/tables/p3b_a5_*.csv. Imports nothing from the repo except the independent module itself."""
import sys, time, pickle
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from src import p3b_indep as I
TAB = ROOT / "reports" / "tables"; CACHE = ROOT / "reports" / "cache"
D, CITIES = I.load(ROOT / "data" / "train_test.csv"); NC = len(CITIES)
DOW = dict(dow=True); DT = dict(dow=True, dist_terms=True)
SH = dict(city="shrink")
JOBS = {
 "E1a_T0": dict(loss="l2", filt="none", feats=DOW, **SH), "E1a_T1": dict(loss="l1", filt="none", feats=DOW, **SH), "E1a_T2": dict(loss="huber", filt="none", feats=DOW, **SH),
 "E1a_T3": dict(loss="l2", filt="ratio", feats=DOW, **SH), "E1a_T4": dict(loss="l1", filt="ratio", feats=DOW, **SH),
 "E1b_C1": dict(loss="l2", filt="ratio", feats=DOW, **SH),
 **{f"E1b_C2_h{h}": dict(loss="l2", filt="ratio", feats=DOW, level_hl=h, **SH) for h in (4, 8, 12, 16)}, **{f"E1b_C3_h{h}": dict(loss="l2", filt="none", feats=DOW, level_hl=h, **SH) for h in (4, 8, 12, 16)},
 "E3_J": dict(loss="l2", filt="none", feats=DOW, city="J"), "E3_N": dict(loss="l2", filt="none", feats=DOW, nn_km=150, **SH),
 "E7_BASE": dict(loss="l2", filt="none", feats=DT, bag=20, **SH), "E7_S1a": dict(loss="l2", filt="none", feats=dict(dow=True, spline="S1a"), bag=20, **SH),
 "E7_S1b": dict(loss="l2", filt="none", feats=dict(dow=True, spline="S1b"), bag=20, **SH), "E7_S2": dict(loss="l2", filt="none", feats=dict(DT, reg_equip=True), bag=20, **SH),
 "E7_S3": dict(loss="l2", filt="none", feats=dict(DT, dow_equip=True), bag=20, **SH), "E7_S4": dict(loss="l2", filt="none", feats=dict(DT, w_equip=True), bag=20, **SH),
}
def task(name, key, rep):
    cfg = JOBS[name]; o = I.ORIG[key]; _, end = I.test_range(o); tr = D[D.date < o]; te = D[(D.date >= o) & (D.date <= end)]
    if rep is None: return name, key, rep, te.rid.values, I.fit_predict(cfg, tr, te, o, NC)
    new = I.city_plan(D, key)[rep]; mtr = ~(tr.pickup.isin(new) | tr.delivery.isin(new)).values; mte = (te.pickup.isin(new) | te.delivery.isin(new)).values
    return name, key, rep, te.rid.values[mte], I.fit_predict(cfg, tr[mtr], te[mte], o, NC)

def collect():
    f = CACHE / "p3b_a5_results.pkl"
    if f.exists(): return pickle.load(open(f, "rb"))
    tasks = [(n, k, None) for n in JOBS for k in I.ORIG] + [(n, k, r) for n in JOBS for k in I.COMMON for r in range(10)]
    t0 = time.time(); out = Parallel(n_jobs=3)(delayed(task)(*t) for t in tasks); print(f"independent runs: {time.time() - t0:.0f}s", flush=True)
    R = {n: dict(roll={}, hold={}) for n in JOBS}
    for n, k, r, rid, p in out:
        if r is None: R[n]["roll"][k] = (rid, p)
        else: R[n]["hold"][(k, r)] = (rid, p)
    pickle.dump(R, open(f, "wb")); return R

def score_row(name, R):
    row = {}
    for sc in ["common", "pooled", "mix", "new", "seen"]:
        s = I.scores(sc, D, R[name])
        for m in ("MAE", "MedAPE", "RMSE", "MAE_excl"): row[f"{sc}_{m}"] = s[m]
    for k in I.ORIG: row[f"{k}_MAE"] = I.scores(k, D, R[name])["MAE"]
    return row

def cmp_table(label, mine: pd.DataFrame, orig: pd.DataFrame, keys, tol_rel=1e-6, tol_abs=0.0):
    """cell-by-cell: merge on keys, compare every shared numeric column."""
    m = mine.merge(orig, on=keys, suffixes=("_ind", "_orig")); rows = []
    for c in [c for c in orig.columns if c not in keys and orig[c].dtype.kind in "fi"]:
        if f"{c}_ind" not in m: continue
        a, b = m[f"{c}_ind"].values.astype(float), m[f"{c}_orig"].values.astype(float)
        for i in range(len(m)):
            d = abs(a[i] - b[i]); rel = d / max(abs(b[i]), 1e-12)
            rows.append(dict(table=label, key="|".join(str(m.iloc[i][k]) for k in keys), column=c, independent=a[i], original=b[i], abs_diff=d, rel_diff=rel, within_tol=bool(d <= max(tol_abs, 5e-4 * 0 + 0) or rel <= tol_rel or d <= 0.0005)))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    R = collect(); allrows = []
    # ---- score tables
    for tag, orig_file, mapping in (("E1a", "p2a_e1a_scores.csv", {f"E1a_T{i}": f"T{i}" for i in range(1, 5)}), ("E1b", "p2a_e1b_scores.csv", {"E1b_C1": "C1", **{f"E1b_C2_h{h}": f"C2_h{h}" for h in (4, 8, 12, 16)}, **{f"E1b_C3_h{h}": f"C3_h{h}" for h in (4, 8, 12, 16)}}),
                                    ("E3", "p2a_e3_scores.csv", {"E3_J": "J", "E3_N": "N"})):
        rows = [dict(model=lab, **score_row(n, R)) for n, lab in mapping.items()]
        if tag == "E1a": rows.insert(0, dict(model="T0", **score_row("E1a_T0", R)))
        if tag == "E1b": rows.insert(0, dict(model="C0", **score_row("E1a_T0", R)))
        if tag == "E3": rows.insert(0, dict(model="C0", **score_row("E1a_T0", R)))
        if tag == "E1b":
            # C2 / C3 are the h = 8 rows
            rows += [dict(model="C2", **score_row("E1b_C2_h8", R)), dict(model="C3", **score_row("E1b_C3_h8", R))]
        mine = pd.DataFrame(rows); mine.to_csv(TAB / f"p3b_a5_{tag}_scores_independent.csv", index=False); allrows.append(cmp_table(f"{tag} scores", mine, pd.read_csv(TAB / orig_file), ["model"]))
    # ---- level bias (E1b/E1a)
    def bias(name):
        out = {}
        for k in I.ORIG:
            rid, p = R[name]["roll"][k]; x = D.iloc[rid]; ok = ~x.out.values; out[k] = round(100 * float(np.mean(np.log(p[ok]) - np.log(x.posted_rate.values[ok]))), 2)
        return out
    lb = pd.DataFrame([dict(model=lab, **bias(n)) for n, lab in [("E1a_T0", "C0"), ("E1b_C1", "C1"), ("E1b_C2_h8", "C2"), ("E1b_C3_h8", "C3")] + [(f"E1b_C{i}_h{h}", f"C{i}_h{h}") for h in (4, 8, 12, 16) for i in (2, 3)]])
    allrows.append(cmp_table("E1b level bias (pct, 2 dp)", lb, pd.read_csv(TAB / "p2a_e1b_level_bias_pct.csv"), ["model"], tol_abs=0.0051))
    # ---- paired CIs: E1a vs T0
    po = pd.read_csv(TAB / "p2a_e1a_paired_vs_T0.csv"); rows = []
    for t in range(1, 5):
        for sc in ("pooled", "common", "mix", "new"):
            res = I.paired(sc, D, R[f"E1a_T{t}"], R["E1a_T0"])
            for m, (pt, lo, hi) in res.items(): rows.append(dict(model=f"T{t}", scope=sc, metric=m, diff=pt, lo=lo, hi=hi))
    allrows.append(cmp_table("E1a paired vs T0 (95% CI)", pd.DataFrame(rows), po[po.subset == "all"], ["model", "scope", "metric"], tol_abs=0.0051))
    # ---- E3 paired vs incumbent
    pe = pd.read_csv(TAB / "p2a_e3_paired_vs_incumbent.csv"); rows = []
    for lab in ("J", "N"):
        for sc in ("pooled", "common", "mix", "new"):
            for m, (pt, lo, hi) in I.paired(sc, D, R[f"E3_{lab}"], R["E1a_T0"]).items(): rows.append(dict(model=lab, scope=sc, metric=m, diff=pt, lo=lo, hi=hi))
    pe = pe[(pe.subset == "all")].rename(columns={"challenger": "model"})
    allrows.append(cmp_table("E3 paired vs incumbent (95% CI)", pd.DataFrame(rows), pe, ["model", "scope", "metric"], tol_abs=0.0051))
    # ---- E7 (98.75% CIs vs the candidate)
    dec = pd.read_csv(TAB / "p2c_e7_decision.csv"); rows = []
    for fam in ("S1a", "S1b", "S2", "S3", "S4"):
        v = dict(family=fam)
        for sc in ("pooled", "common", "mix", "new"):
            r = I.paired(sc, D, R[f"E7_{fam}"], R["E7_BASE"], metrics=("MAE",), ci=98.75)["MAE"]; v[f"{sc}_diff"] = r[0]
            if sc in ("pooled", "common", "new"): v[f"{sc}_lo"], v[f"{sc}_hi"] = r[1], r[2]
            if sc == "mix": v["mix_hi"] = r[2]
        v["origins_better"] = float(sum(I.scores(k, D, R[f"E7_{fam}"])["MAE"] < I.scores(k, D, R["E7_BASE"])["MAE"] for k in I.ORIG)); rows.append(v)
    allrows.append(cmp_table("E7 decision (98.75% CI vs candidate)", pd.DataFrame(rows), dec[["family", "pooled_diff", "pooled_lo", "pooled_hi", "common_diff", "common_lo", "common_hi", "mix_diff", "mix_hi", "new_diff", "new_lo", "new_hi", "origins_better"]], ["family"], tol_abs=0.0051))
    # ---- E2 leave-one-quarter-end-out (incumbent base, premiums from the other quarter ends)
    P = {m: I.qe_premium(D, m) for m in range(1, 11)}; NON = [m for m in range(1, 11) if m not in (3, 6, 9)]; LAMS = (0.0, 0.25, 0.5, 0.75, 1.0); gs = []
    for q in (3, 6, 9):
        o = pd.Timestamp(f"2025-{q:02d}-01"); end = o + pd.offsets.MonthEnd(0); tr = D[D.date < o]; te = D[(D.date >= o) & (D.date <= end)]
        base = I.fit_predict(dict(loss="l2", filt="none", feats=DOW, **SH), tr, te, o, NC); oth = [x for x in (3, 6, 9) if x != q]
        pm = {e: float(np.mean([P[x][j] for x in oth]) - np.mean([P[x][j] for x in NON])) for j, e in enumerate(("Flatbed", "Reefer"))}
        preds = {}
        for l in LAMS:
            p = base.copy()
            for e, pr in pm.items(): p[(te.equipment.values == e)] *= np.exp(l * pr)
            preds[l] = p
        gs.append((te, preds))
    y = np.concatenate([t.posted_rate.values for t, _ in gs]); wk = np.concatenate([t.week.values for t, _ in gs]); out = np.concatenate([t.out.values for t, _ in gs])
    G = I.G(y, wk, out, {l: np.concatenate([p[l] for _, p in gs]) for l in LAMS}, 1.0); rows = []
    for l in LAMS[1:]:
        gg = I.G(y, wk, out, {"a": G.preds[l], "b": G.preds[0.0]}, 1.0); r = I.paired_groups([gg], metrics=("MAE",))["MAE"]
        rows.append(dict(lam=l, diff=r[0], lo=r[1], hi=r[2], lam_value=I.point(y, G.preds[l])["MAE"], incumbent=I.point(y, G.preds[0.0])["MAE"]))
    q = pd.read_csv(TAB / "p2a_e2c_loo_paired.csv"); q = q[(q.held_out == "pooled(Mar+Jun+Sep)") & (q.metric == "MAE")][["lam", "lam_value", "incumbent", "diff", "lo", "hi"]]
    allrows.append(cmp_table("E2c LOO pooled MAE by lambda", pd.DataFrame(rows), q, ["lam"], tol_abs=0.0051))
    A = pd.concat(allrows, ignore_index=True); A.to_csv(TAB / "p3b_a5_cell_by_cell.csv", index=False)
    S = A.groupby("table").agg(cells=("column", "size"), exact_within_tol=("within_tol", "sum"), max_abs_diff=("abs_diff", "max"), max_rel_diff=("rel_diff", "max")).reset_index(); S["discrepant_cells"] = S.cells - S.exact_within_tol
    S.to_csv(TAB / "p3b_a5_summary.csv", index=False); print(S.round(6).to_string(index=False))
    A[~A.within_tol].sort_values("abs_diff", ascending=False).to_csv(TAB / "p3b_a5_discrepancies.csv", index=False)
