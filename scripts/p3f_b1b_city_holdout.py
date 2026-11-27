"""Phase 3F B1b: the same two protocols for the new-city question. The forward city holdout (src.harness: origins R4-R6 x 10 repeats, 4 cities
withheld from training, test = rows of the next two months touching them) is compared with a RANDOM-TIME city holdout on the SAME test rows and the
SAME withheld city sets: the model is trained on every labelled row not touching the withheld cities, from any date (before and after the test rows).
Models: candidate-final stack and B3 (as in B1). Scope 'new' of the harness: per repeat the three origins are pooled, MAE averaged over the 10 repeats.
Also compared on the seen-city rows of those windows is B1 itself, so this script adds the unseen-city side: how much worse unseen cities are than seen ones,
and what a random split (which never withholds a city) cannot show."""
import time
from _p1common import *
from src.baselines import B3
from src.final_model import build_spec, load_config, ORIGIN
from src.harness import fit_predict, master, load_result
from src.features import build_ctx, label_free
from src.split import city_plan, touches
from src.stats import draw_counts

M = master(); cfg = load_config(); spec = build_spec(cfg); ctx = build_ctx([label_free(M)]); t0 = time.time()
fw_final, fw_b3 = load_result(cfg["rolling_result_name"]), load_result("B3_ref")
rec = []   # one record per (origin, rep, rid)
for key in HOLDOUT_ORIGINS:
    o, end = fold_test_range(ORIGINS[key]); win = M[(M.date >= o) & (M.date <= end)]
    for rep, new in enumerate(city_plan(M, key)):
        te = win[touches(win, new)]
        trn = M[~touches(M, new)]                     # all dates, no row touching a withheld city
        pf, _ = fit_predict(spec, trn, te, ORIGIN, ctx); pb = B3().fit(trn).predict(te)
        ff = fw_final.hold[(fw_final.hold.origin == key) & (fw_final.hold.rep == rep)].set_index("rid").pred.reindex(te.rid.values).values
        fb = fw_b3.hold[(fw_b3.hold.origin == key) & (fw_b3.hold.rep == rep)].set_index("rid").pred.reindex(te.rid.values).values
        assert np.isfinite(ff).all() and np.isfinite(fb).all()
        rec.append(pd.DataFrame(dict(origin=key, rep=rep, rid=te.rid.values, final_random=pf, b3_random=pb, final_forward=ff, b3_forward=fb)))
    print(key, f"{time.time()-t0:.0f}s", flush=True)
D = pd.concat(rec, ignore_index=True); D.to_csv(CACHE / "p3f_b1b_preds.csv", index=False)
y = M.posted_rate.values[D.rid.values]; wk = M.week.values[D.rid.values]
nrep = int(D.rep.max()) + 1; C = draw_counts(wk, 1000, SEED); nw = C.shape[1]
per_rep = {}
for rep in range(nrep):
    m = (D.rep == rep).values
    per_rep[rep] = dict(n=np.bincount(wk[m], minlength=nw).astype(float), **{k: np.bincount(wk[m], weights=np.abs(D[k].values[m] - y[m]), minlength=nw) for k in ("final_random", "b3_random", "final_forward", "b3_forward")})
def stat(combo, Cm=None):
    tot = 0
    for rep in range(nrep):
        num = sum(c * per_rep[rep][k] for k, c in combo.items()); n = per_rep[rep]["n"]
        tot = tot + (num.sum() / n.sum() if Cm is None else (Cm @ num) / (Cm @ n)) / nrep
    return tot
rows = []
def contrast(label, combo):
    pt = stat(combo); bt = stat(combo, C); lo, hi = np.percentile(bt, [2.5, 97.5])
    rows.append(dict(contrast=label, estimate=pt, lo=lo, hi=hi, excludes_zero=bool(lo > 0 or hi < 0), n_rows=len(D) // nrep, n_repeats=nrep))
for k in ("final_forward", "final_random", "b3_forward", "b3_random"): contrast(f"new-city MAE {k}", {k: 1})
contrast("gap, candidate-final, new cities: random - forward", {"final_random": 1, "final_forward": -1})
contrast("gap, B3, new cities: random - forward", {"b3_random": 1, "b3_forward": -1})
contrast("gain of candidate-final over B3, new cities, forward (final - B3)", {"final_forward": 1, "b3_forward": -1})
contrast("gain of candidate-final over B3, new cities, random-time (final - B3)", {"final_random": 1, "b3_random": -1})
R = pd.DataFrame(rows); save(R.round(3), "p3f_b1b_city_holdout")
# seen-city rows of the same scope for context: forward MAE of the seen scope (from the harness) vs new-city forward MAE
from src.harness import summarize
sf = summarize(fw_final); sb = summarize(fw_b3)
save(pd.DataFrame([dict(model="candidate-final", seen_MAE=sf["seen_MAE"], new_MAE=sf["new_MAE"], mix_MAE=sf["mix_MAE"]), dict(model="B3", seen_MAE=sb["seen_MAE"], new_MAE=sb["new_MAE"], mix_MAE=sb["mix_MAE"])]).round(3), "p3f_b1b_seen_vs_new_forward")
print(f"done {time.time()-t0:.0f}s")
