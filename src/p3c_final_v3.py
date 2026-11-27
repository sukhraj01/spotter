"""candidate-v3 (Phase 3C, branch phase3c): candidate-v2 (the C3b stack: candidate-final + Huber-style outlier down-weights) PLUS the pre-registered K5 correction:
a LightGBM with Huber objective fitted on the weighted stack's out-of-fold residuals (src.p3c_models.GBMSuiteW, variant B2h), added in log space.
Trains on ALL of train_test.csv, predicts validation.csv and the December chart rows, applies the same quarter-end term as candidate-final.

    python -m src.p3c_final_v3 [--out outputs/candidate_v3]

Reproducibility hardening (Part C): thread counts of every numerical library pinned to 1 before numpy is imported; every stochastic component seeded (KMeans random_state, LightGBM
random_state/deterministic/n_jobs=1, fold generator default_rng(42)); the rows of the training and validation frames are put in a CANONICAL order (sorted by load_id) before anything
is fitted, so row-position-dependent steps (out-of-fold folds, LightGBM row sampling, floating-point summation order) cannot depend on the order of the input files. The
validation predictions are mapped back to the template order by load_id."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[_v] = "1"
import argparse, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from .clean import clean
from .features import LABEL, Featurizer, build_ctx, label_free
from .final_model import ORIGIN, december_frame, load_config, quarter_end_premiums, region_recipes
from .harness import Spec, master
from .io import DATA, ROOT, load_december, load_template, load_validation
from .p3b_models import FINAL_FK, Featurizer3, HuberWeighted, build_stack_spec
from .p3c_models import GBMSuiteW
from .qe import apply_quarter_end
from .windows import Expanding, keep_all


class V3Model:
    """C3b stack (HuberWeighted over the 20-partition bag) + K5 residual correction. Protocol: fit(frame, y_log, w, origin); predict_log(frame).
    Rows are put in canonical order (load_id) inside fit, so the fitted model does not depend on the order of the input frame."""
    def __init__(self, feat, stack_factory, canonical=True):
        self.canonical = canonical          # False only for the mutation check of the order-independence test
        self.feat, self.stack = feat, stack_factory(feat); self.suite = GBMSuiteW(feat, which=("B2h",)); self.chosen_eps = None

    def fit(self, frame, y_log, w=None, origin=None):
        o = np.argsort(frame.load_id.values, kind="stable") if self.canonical else np.arange(len(frame)); frame = frame.iloc[o]; y_log = np.asarray(y_log)[o]; w = None if w is None else np.asarray(w)[o]
        self.stack.fit(frame, y_log, w, origin); self.suite.fit(frame, y_log, None, origin); self.coef_ = self.stack.coef_
        return self

    def correction(self, frame): return self.suite.predict_multi(frame)["B2h"]

    def predict_log(self, frame): return self.stack.predict_log(frame) + self.correction(frame)


def build_spec_v3(cfg, canonical=True) -> Spec:
    stack = build_stack_spec("v3", region_recipes(cfg), FINAL_FK, city="W", wrapper=lambda f, make_bag, make_single: HuberWeighted(f, make_bag))
    return Spec("v3", lambda f: V3Model(f, stack.model_factory, canonical), stack.feature_fn, Expanding(), keep_all)


def train_and_predict_v3(cfg, qe_lambda=None, train=None, validation=None, canonical=True):
    """-> dict(validation=array in the row order of `validation` (default: the file), december=array, model, qe, lam). train/validation overrides: row-order tests."""
    M = master() if train is None else train; va = clean(load_validation()) if validation is None else validation
    srt = (lambda d: d.iloc[np.argsort(d.load_id.values, kind="stable")]) if canonical else (lambda d: d)
    Mc, vac = srt(M), srt(va); dc = december_frame(Mc)
    ctx = build_ctx([label_free(Mc), label_free(vac)])
    spec = build_spec_v3(cfg, canonical); tr, w = spec.window.select(Mc, ORIGIN); tr = tr[np.asarray(spec.train_filter(tr), bool)]
    model = spec.model_factory(spec.feature_fn(ctx)); model.fit(label_free(tr), np.log(tr[LABEL].values), None, ORIGIN)
    pv = pd.Series(np.exp(model.predict_log(label_free(vac))), index=vac.load_id.values).reindex(va.load_id.values).values        # back to the caller's row order, by load_id
    pdc = np.exp(model.predict_log(label_free(dc)))
    lam = float(cfg["quarter_end"]["lambda"]) if qe_lambda is None else float(qe_lambda)
    prem = quarter_end_premiums(Mc) if lam > 0 else {}
    pv = apply_quarter_end(pv, va, prem, lam); pdc = apply_quarter_end(pdc, dc, prem, lam)
    assert np.isfinite(pv).all() and (pv > 0).all() and np.isfinite(pdc).all() and (pdc > 0).all()
    return dict(validation=pv, december=pdc, model=model, qe=prem, lam=lam)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(ROOT / "outputs" / "candidate_v3")); a = ap.parse_args()
    t0 = time.time(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); r = train_and_predict_v3(load_config())
    tpl = load_template(); va = load_validation(); assert list(tpl.load_id) == list(va.load_id)
    pd.DataFrame({"load_id": tpl.load_id, "predicted_rate": np.round(r["validation"], 2)}).to_csv(out / "validation_predictions.csv", index=False)
    d = pd.read_csv(DATA / "december_chart_inputs.csv"); d["predicted_rate"] = np.round(r["december"], 2); d.to_csv(out / "december_chart_inputs.csv", index=False)
    info = r["model"].suite.info.get("B2h", {})
    print(f"validation: n={len(tpl)} mean {r['validation'].mean():.1f}; december min {r['december'].min():.2f} max {r['december'].max():.2f}; K5 trees {info.get('n_trees')}")
    sc = subprocess.run([sys.executable, str(ROOT / "score.py"), "--predictions", str(out / "validation_predictions.csv"), "--december-predictions", str(out / "december_chart_inputs.csv"),
                         "--output-dir", str(out / "scorer_results")], capture_output=True, text=True, cwd=ROOT)
    print(sc.stdout, sc.stderr); print(f"candidate-v3 runtime {time.time() - t0:.1f}s"); return sc.returncode


if __name__ == "__main__":
    sys.exit(main())
