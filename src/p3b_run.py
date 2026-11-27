"""Phase 3B runner: the existing harness protocol (rolling origins R1-R6, city holdout R4-R6 x 10 repeats, same contexts and filters), but each
(origin, repeat) fit is an independent task so it runs in parallel worker processes. Results are ordinary harness `Result` objects (cached under
reports/cache with P3B_ names), so src.harness.compare / scope_groups work on them unchanged."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(_v, "1")
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .features import LABEL, build_ctx, label_free
from .harness import Result, master
from .split import HOLDOUT_ORIGINS, ORIGINS, city_plan, fold_test_range, rolling_split, touches

N_JOBS = 7


def _task(spec, key, rep, multi):
    M = master(); o = ORIGINS[key]; tr_all, te = rolling_split(M, o); _, end = fold_test_range(o)
    ctx = build_ctx([label_free(M[M.date <= end])])
    if rep is not None:
        new = city_plan(M, key)[rep]; tr_all = tr_all[~touches(tr_all, new)]; te = te[touches(te, new)]
    tr, w = spec.window.select(tr_all, o)
    keep = np.asarray(spec.train_filter(tr), bool); tr = tr[keep]; w = None if w is None else np.asarray(w)[keep]
    model = spec.model_factory(spec.feature_fn(ctx))
    t0 = time.time()
    model.fit(label_free(tr), np.log(tr[LABEL].values), w, o)
    out = model.predict_multi(label_free(te)) if multi else {"": model.predict_log(label_free(te))}
    info = dict(getattr(model, "info", {}) or {}); info["chosen"] = getattr(model, "chosen_eps", None); info["secs"] = time.time() - t0
    for a in ("lam_c", "lam_l", "hl", "lam_cd"):
        for m in ([model] + list(getattr(model, "members", []) or []) + ([model.m] if hasattr(model, "m") else [])):
            if hasattr(m, a): info[a] = getattr(m, a); break
    return key, rep, te.rid.values, {k: np.asarray(v, float) for k, v in out.items()}, info


def run(spec, name, multi=False, desc="", holdout=True, origins=None, save=True, verbose=True, n_jobs=N_JOBS):
    """-> {label: Result} (label '' = the single output; multi models return several). `info` per (origin, rep) in res.meta['fits']."""
    t0 = time.time(); M = master()
    tasks = [(k, None) for k in (origins or ORIGINS)]
    if holdout: tasks += [(k, r) for k in HOLDOUT_ORIGINS for r in range(len(city_plan(M, k)))]
    res = Parallel(n_jobs=n_jobs)(delayed(_task)(spec, k, r, multi) for k, r in tasks)
    labels = list(res[0][3]); outs = {}
    fits = {(k, r): info for k, r, _, _, info in res}
    for lb in labels:
        roll = pd.concat([pd.DataFrame({"origin": k, "rid": rid, "pred": np.exp(p[lb])}) for k, r, rid, p, _ in res if r is None], ignore_index=True)
        hold = [pd.DataFrame({"origin": k, "rep": r, "rid": rid, "pred": np.exp(p[lb])}) for k, r, rid, p, _ in res if r is not None]
        hold = pd.concat(hold, ignore_index=True) if hold else pd.DataFrame(columns=["origin", "rep", "rid", "pred"])
        nm = name + (("_" + lb) if lb else "")
        r_ = Result(nm, roll, hold, pd.DataFrame(), {"fits": fits}, desc); outs[lb] = r_
        if save and not multi: r_.save()
    # the raw per-fit log-predictions (needed to compose B2/B3 with FINAL) are kept next to the results
    if multi and save:
        import pickle
        from .harness import CACHE
        raw = {(k, r): (rid, {lb: p[lb] for lb in labels}) for k, r, rid, p, _ in res}
        with open(CACHE / f"{name}__raw.pkl", "wb") as f: pickle.dump(dict(raw=raw, fits=fits), f)
    if verbose: print(f"[{name}] {time.time() - t0:.0f}s, {len(tasks)} fits", flush=True)
    return outs


def full_fit(spec, multi=False, origin=pd.Timestamp("2025-11-01")):
    """Fit on ALL training rows (the candidate protocol) and predict validation and the December chart rows (log scale, before quarter-end)."""
    from .clean import clean
    from .final_model import december_frame
    from .io import load_validation
    M = master(); va = clean(load_validation()); dc = december_frame(M)
    ctx = build_ctx([label_free(M), label_free(va)])
    tr, w = spec.window.select(M, origin); keep = np.asarray(spec.train_filter(tr), bool); tr = tr[keep]
    model = spec.model_factory(spec.feature_fn(ctx)); model.fit(label_free(tr), np.log(tr[LABEL].values), None, origin)
    if multi: return model.predict_multi(label_free(va)), model.predict_multi(label_free(dc)), model
    return {"": model.predict_log(label_free(va))}, {"": model.predict_log(label_free(dc))}, model
