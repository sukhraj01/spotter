"""Phase 3F B1: what a random split would have told us, versus the time-forward evaluation, for the SAME models.

Models: candidate-final's log-linear stack (src.final_model.build_spec on reports/tables/adopted_config.json: ridge structure + shrunk city/lane
effects + bag of 20 region partitions; no quarter-end term, which touches December only) and the Phase 0 baseline B3 (baselines.B3, ridge on
log distance + equipment + weight). Both are scored two ways on IDENTICAL rows (the rows of the forward 'common' scope: the test rows of origins R4-R6,
with the multiplicities of that scope):
  forward : the rolling-origin predictions already cached (P2C_BASE, B3_ref): trained only on rows before each origin;
  random  : 5-fold random K-fold (KFold(shuffle, seed 42)) over all 48,000 labelled rows; each row is predicted by a model trained on the other four folds,
            i.e. on rows from before AND after it, same week included. The inner tuning of the stack uses origin 2025-11-01 (as the shipped fit).
Paired week-block bootstrap (src/stats.py, 1000 draws, 95% percentile CI), same weeks resampled for every model/protocol.
Also reported: random-CV MAE over all 48,000 rows (what a random split would have reported as the headline).
Nothing here changes a shipped model or output."""
import json, sys, time
from _p1common import *
from src.baselines import B3
from src.final_model import build_spec, load_config, ORIGIN
from src.harness import fit_predict, master, Result, load_result
from src.features import build_ctx, label_free
from src.stats import draw_counts, week_code
from sklearn.model_selection import KFold

TAB_ = ROOT / "reports" / "tables"; M = master(); cfg = load_config()
t0 = time.time()

# ---------------- random 5-fold predictions for every labelled row
kf = KFold(5, shuffle=True, random_state=SEED); ctx = build_ctx([label_free(M)]); spec = build_spec(cfg)
pred_final = np.full(len(M), np.nan); pred_b3 = np.full(len(M), np.nan); fold_id = np.full(len(M), -1)
for k, (a, b) in enumerate(kf.split(M)):
    tr, te = M.iloc[a], M.iloc[b]
    p, _ = fit_predict(spec, tr, te, ORIGIN, ctx); pred_final[b] = p
    pred_b3[b] = B3().fit(tr).predict(te); fold_id[b] = k
    print(f"fold {k} done {time.time()-t0:.0f}s", flush=True)
assert np.isfinite(pred_final).all() and np.isfinite(pred_b3).all()
np.savez(CACHE / "p3f_b1_random_preds.npz", final=pred_final, b3=pred_b3, fold=fold_id)

# ---------------- sanity: our B3 refit reproduces the cached forward B3_ref on one origin (same model definition)
fw_final, fw_b3 = load_result(cfg["rolling_result_name"]), load_result("B3_ref")
o = ORIGINS["R4"]; tr_all, te = rolling_split(M, o)
chk = B3().fit(tr_all).predict(te); ref = fw_b3.rolling[fw_b3.rolling.origin == "R4"].set_index("rid").pred.reindex(te.rid.values).values
assert np.allclose(chk, ref, rtol=1e-9, atol=1e-9), "B3 refit differs from the cached B3_ref"

# ---------------- identical-row groups, for the 'common' scope (R4-R6, the primary comparison) and the 'pooled' scope (R1-R6)
def rolling_rows(res, origins):
    return res.rolling[res.rolling.origin.isin(origins)].set_index(["origin", "rid"]).pred
rows, per = [], []
for scope, origins in (("common", COMMON_ORIGINS), ("pooled", list(ORIGINS))):
    sf, sb = rolling_rows(fw_final, origins), rolling_rows(fw_b3, origins); idx = sf.index.intersection(sb.index)
    rid = idx.get_level_values("rid").values; origin_of = idx.get_level_values("origin").values
    y = M.posted_rate.values[rid]; wk = M.week.values[rid]
    P = {"final_forward": sf.reindex(idx).values, "b3_forward": sb.reindex(idx).values, "final_random": pred_final[rid], "b3_random": pred_b3[rid]}
    E = {k: np.abs(v - y) for k, v in P.items()}
    C = draw_counts(wk, 1000, SEED); nw = C.shape[1]
    bc = lambda v: np.bincount(wk, weights=v, minlength=nw); n_w = bc(np.ones(len(y))); A = {k: bc(v) for k, v in E.items()}
    def mae_of(combo, Cm=None):
        num = sum(c * A[k] for k, c in combo.items())
        return num.sum() / n_w.sum() if Cm is None else (Cm @ num) / (Cm @ n_w)
    def contrast(label, combo):
        pt = mae_of(combo); bt = mae_of(combo, C); lo, hi = np.percentile(bt[np.isfinite(bt)], [2.5, 97.5])
        rows.append(dict(scope=scope, contrast=label, estimate=pt, lo=lo, hi=hi, excludes_zero=bool(lo > 0 or hi < 0), n_rows=len(y), n_weeks=int(len(np.unique(wk)))))
    for k in P: contrast(f"MAE {k}", {k: 1})
    contrast("gap, candidate-final: random - forward", {"final_random": 1, "final_forward": -1})
    contrast("gap, B3: random - forward", {"b3_random": 1, "b3_forward": -1})
    contrast("gain of candidate-final over B3 under forward evaluation (final - B3)", {"final_forward": 1, "b3_forward": -1})
    contrast("gain of candidate-final over B3 under random CV (final - B3)", {"final_random": 1, "b3_random": -1})
    contrast("random CV vs forward gain (random gain - forward gain; positive = random shows a smaller gain)", {"final_random": 1, "b3_random": -1, "final_forward": -1, "b3_forward": 1})
    if scope == "pooled":
        for k in ORIGINS:
            m = origin_of == k
            for mdl in ("final", "b3"):
                e_f, e_r = E[f"{mdl}_forward"][m], E[f"{mdl}_random"][m]
                # per-origin paired CI of the gap (random - forward)
                wk_m = wk[m]; Cm_ = draw_counts(wk_m, 1000, SEED); a_ = np.bincount(wk_m, weights=e_r - e_f, minlength=nw); n_ = np.bincount(wk_m, minlength=nw).astype(float)
                bt = (Cm_ @ a_) / (Cm_ @ n_); lo, hi = np.percentile(bt[np.isfinite(bt)], [2.5, 97.5])
                per.append(dict(origin=k, model=mdl, forward_MAE=e_f.mean(), random_MAE=e_r.mean(), gap=e_r.mean() - e_f.mean(), lo=lo, hi=hi, n_rows=int(m.sum())))
R1 = pd.DataFrame(rows); save(R1.round(3), "p3f_b1_random_vs_forward")
PO = pd.DataFrame(per); save(PO.round(3), "p3f_b1_per_origin")

# ---------------- headline a random split would have reported: random-CV MAE over ALL labelled rows (and over clean rows), with a week-block bootstrap CI
y_all = M.posted_rate.values; w_all = M.week.values; C2 = draw_counts(w_all, 1000, SEED); nw2 = C2.shape[1]
ba = lambda v: np.bincount(w_all, weights=v, minlength=nw2); nn = ba(np.ones(len(y_all)))
H = []
for mdl, p in (("candidate-final", pred_final), ("B3", pred_b3)):
    for sub, mk in (("all rows", np.ones(len(y_all), bool)), ("rpm <= 4 rows", ~M.out.values)):
        a_ = np.bincount(w_all[mk], weights=np.abs(p - y_all)[mk], minlength=nw2); n_ = np.bincount(w_all[mk], minlength=nw2).astype(float)
        b = (C2 @ a_) / (C2 @ n_); lo, hi = np.percentile(b, [2.5, 97.5])
        H.append(dict(model=mdl, rows=sub, random_5fold_MAE=a_.sum() / n_.sum(), lo=lo, hi=hi, n_rows=int(mk.sum())))
save(pd.DataFrame(H).round(3), "p3f_b1_random_cv_headline")

# ---------------- figure
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7), gridspec_kw=dict(width_ratios=[1, 1.15]))
r = R1[R1.scope == "common"].set_index("contrast")
names = [("b3", "B3 baseline"), ("final", "candidate-final stack")]; xs = np.arange(2); wd = 0.36
for j, (proto, col, lab) in enumerate((("random", "#9aa5b1", "random 5-fold"), ("forward", "#1f6f8b", "forward (time-based)"))):
    vals = np.array([r.loc[f"MAE {m}_{proto}", "estimate"] for m, _ in names]); lo = np.array([r.loc[f"MAE {m}_{proto}", "lo"] for m, _ in names]); hi = np.array([r.loc[f"MAE {m}_{proto}", "hi"] for m, _ in names])
    ax[0].bar(xs + (j - .5) * wd, vals, wd, color=col, label=lab, yerr=[vals - lo, hi - vals], capsize=3, ecolor="#333")
    for x_, v_ in zip(xs + (j - .5) * wd, vals): ax[0].text(x_, 3, f"{v_:.1f}", ha="center", fontsize=8, color="white")
ax[0].set_xticks(xs); ax[0].set_xticklabels([l for _, l in names]); ax[0].set_ylabel("MAE ($), identical Jul-Oct rows (R4-R6)"); ax[0].legend(frameon=False, fontsize=8, loc="upper right"); ax[0].set_title("Seen cities, late origins: nearly the same", fontsize=9.5)
for mdl, col, lab in (("final", "#1f6f8b", "candidate-final"), ("b3", "#9aa5b1", "B3")):
    q = PO[PO.model == mdl]; ax[1].errorbar(np.arange(6) + (0.08 if mdl == "b3" else -0.08), q.gap, yerr=[q.gap - q.lo, q.hi - q.gap], fmt="o-", color=col, label=lab, capsize=2, lw=1)
ax[1].axhline(0, color="#333", lw=.8); ax[1].set_xticks(range(6)); ax[1].set_xticklabels(list(ORIGINS)); ax[1].set_ylabel("random minus forward MAE ($), paired 95% CI"); ax[1].legend(frameon=False, fontsize=8)
ax[1].set_title("Early origins: the forward test is much harder", fontsize=9.5)
for a in ax: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / "p3f_b1_random_vs_forward.png", dpi=160); plt.close()
print(f"done {time.time()-t0:.0f}s")
