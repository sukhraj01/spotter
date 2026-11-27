"""Phase 3C A1/A2 (diagnostic, decides nothing): why do the original (scikit-learn) and independent (own L-BFGS-B) Huber treatments T2 disagree at R2?
Structural-fit level (the incumbent E1a design: dow + flags, no distance terms), origins R1-R6, rolling train windows (expanding, rows < origin), T0 (keep all).
 Step (i): SAME eps (every HUBER_GRID value): coefficients, predictions, objective values of both solvers vs a tightly converged reference.
 Step (ii): each implementation chooses eps by the nested temporal CV (two inner 28-day blocks, rate-space all-row MAE): scores and the chosen eps.
 Writes reports/tables/p3c_a2_step1_same_eps.csv, p3c_a2_step2_inner_cv.csv."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, pandas as pd
from _common import save
from src.features import Featurizer, build_ctx, label_free, LABEL
from src.harness import master
from src.models import HUBER_GRID, _inner_blocks
from src.split import ORIGINS, rolling_split, fold_test_range
from src import p3b_indep as I
from src import p3c_huber_diag as H

M = master(); D, CITIES = I.load(ROOT / "data" / "train_test.csv")
assert (M.posted_rate.values == D.posted_rate.values).all()
rows1, rows2 = [], []
for key, o in ORIGINS.items():
    tr_all, te = rolling_split(M, o); _, end = fold_test_range(o)
    ctx = build_ctx([label_free(M[M.date <= end])])
    f = Featurizer(ctx=ctx, dow=True).fit(label_free(tr_all)); X = f.transform(label_free(tr_all)).values; Xte = f.transform(label_free(te)).values
    y = np.log(tr_all[LABEL].values); yte = np.log(te[LABEL].values)
    dtr = D[D.date < o]; dz = I.Design(dow=True).fit(dtr); Xi = dz.X(dtr); Xite = dz.X(D[(D.date >= o) & (D.date <= end)])
    assert np.allclose(y, dtr.y.values)
    # same column space? (OLS fitted values from both designs must agree)
    a = np.c_[np.ones(len(X)), X]; b = np.c_[np.ones(len(Xi)), Xi]
    fa = a @ np.linalg.lstsq(a, y, rcond=None)[0]; fb = b @ np.linalg.lstsq(b, y, rcond=None)[0]
    dsgn = float(np.abs(fa - fb).max())
    sols = {}
    for e in HUBER_GRID:
        sk = H.fit_sklearn(X, y, e); ind = H.fit_independent(Xi, y, e); ref = H.fit_reference(X, y, e)
        sk_p = sk["b0"] + Xte @ sk["b"]; ind_p = ind["b0"] + Xite @ ind["b"]; ref_p = ref["b0"] + Xte @ ref["b"]
        ov, os_ = H.profile_obj(H.residuals(X, y, sk), e); iv, is_ = H.profile_obj(H.residuals(Xi, y, ind), e); rv, rs_ = H.profile_obj(H.residuals(X, y, ref), e)
        rows1.append(dict(origin=key, eps=e, design_maxdiff_logfit=dsgn, n_train=len(y),
                          sk_iter=sk["n_iter"], sk_hit_max_iter=sk["hit_max"], sk_warned=sk["warned"], ref_iter=ref["n_iter"],
                          sk_scale=sk["s"], ind_scale=is_, ref_scale=rs_,
                          sk_delta=e * sk["s"], ind_delta=e * is_, ref_delta=e * rs_,
                          obj_sk=ov, obj_ind=iv, obj_ref=rv, gap_sk_vs_ref=ov - rv, gap_ind_vs_ref=iv - rv,
                          maxabs_pred_sk_ind=float(np.abs(sk_p - ind_p).max()), maxabs_pred_sk_ref=float(np.abs(sk_p - ref_p).max()), maxabs_pred_ind_ref=float(np.abs(ind_p - ref_p).max()),
                          test_MAE_sk=H.mae_rate(yte, sk_p), test_MAE_ind=H.mae_rate(yte, ind_p), test_MAE_ref=H.mae_rate(yte, ref_p),
                          max_coef_diff_sk_ind=float(max(abs(sk["b0"] - ind["b0"]), 0)),
                          ))
        sols[e] = (sk, ind, ref)
    # step (ii): nested CV, each implementation with its own optimiser (and the converged reference), same blocks
    blocks = _inner_blocks(tr_all.date, o)
    for name in ("sklearn", "independent", "reference"):
        scores = {}
        for e in HUBER_GRID:
            errs = []
            for a_, v_ in blocks:
                if name == "sklearn": s = H.fit_sklearn(X[a_], y[a_], e); p = s["b0"] + X[v_] @ s["b"]
                elif name == "independent": s = H.fit_independent(Xi[a_], y[a_], e); p = s["b0"] + Xi[v_] @ s["b"]
                else: s = H.fit_reference(X[a_], y[a_], e); p = s["b0"] + X[v_] @ s["b"]
                errs.append(H.mae_rate(y[v_], p))
            scores[e] = float(np.mean(errs))
        best = min(scores, key=lambda e: (scores[e], 0))   # first minimum in grid order, as the original (strict <)
        for e in HUBER_GRID: rows2.append(dict(origin=key, implementation=name, eps=e, inner_cv_mae=scores[e], chosen=bool(e == best), n_blocks=len(blocks)))
    print(key, "done", flush=True)
s1 = pd.DataFrame(rows1); s2 = pd.DataFrame(rows2)
save(s1.drop(columns=["max_coef_diff_sk_ind"]).round(6), "p3c_a2_step1_same_eps"); save(s2.round(5), "p3c_a2_step2_inner_cv")
