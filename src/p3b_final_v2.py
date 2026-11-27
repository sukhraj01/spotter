"""candidate-v2 (Phase 3B, branch phase3b): the frozen candidate-final stack plus Huber-style outlier down-weights (pre-registered challenger C3b).
Trains on ALL of train_test.csv, predicts validation.csv and the December chart rows, applies the same quarter-end term as candidate-final.

    python -m src.p3b_final_v2 [--out outputs/candidate_v2]

Everything except the sample weights is the candidate-final code path (src.final_model helpers are imported, not edited)."""
import argparse, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from .clean import clean
from .features import build_ctx, label_free
from .final_model import ORIGIN, december_frame, load_config, quarter_end_premiums, region_recipes
from .harness import fit_predict, master
from .io import DATA, ROOT, load_december, load_template, load_validation
from .p3b_models import FINAL_FK, HuberWeighted, build_stack_spec
from .qe import apply_quarter_end


def build_spec_v2(cfg):
    return build_stack_spec("v2", region_recipes(cfg), FINAL_FK, city="W", wrapper=lambda f, make_bag, make_single: HuberWeighted(f, make_bag))


def train_and_predict_v2(cfg, qe_lambda=None, train=None):
    M = master() if train is None else train; va = clean(load_validation()); dc = december_frame(M)
    ctx = build_ctx([label_free(M), label_free(va)])
    pv, model = fit_predict(build_spec_v2(cfg), M, va, ORIGIN, ctx); pdc = np.exp(model.predict_log(label_free(dc)))
    lam = float(cfg["quarter_end"]["lambda"]) if qe_lambda is None else float(qe_lambda)
    prem = quarter_end_premiums(M) if lam > 0 else {}
    pv = apply_quarter_end(pv, va, prem, lam); pdc = apply_quarter_end(pdc, dc, prem, lam)
    assert np.isfinite(pv).all() and (pv > 0).all() and np.isfinite(pdc).all() and (pdc > 0).all()
    return dict(validation=pv, december=pdc, model=model, qe=prem, lam=lam)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(ROOT / "outputs" / "candidate_v2")); a = ap.parse_args()
    t0 = time.time(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); r = train_and_predict_v2(load_config())
    tpl = load_template(); va = load_validation(); assert list(tpl.load_id) == list(va.load_id)
    pd.DataFrame({"load_id": tpl.load_id, "predicted_rate": np.round(r["validation"], 2)}).to_csv(out / "validation_predictions.csv", index=False)
    d = pd.read_csv(DATA / "december_chart_inputs.csv"); d["predicted_rate"] = np.round(r["december"], 2); d.to_csv(out / "december_chart_inputs.csv", index=False)
    print(f"validation: n={len(tpl)} mean {r['validation'].mean():.1f}; december min {r['december'].min():.2f} max {r['december'].max():.2f}; down-weighted share {r['model'].frac_down:.3f}")
    sc = subprocess.run([sys.executable, str(ROOT / "score.py"), "--predictions", str(out / "validation_predictions.csv"), "--december-predictions", str(out / "december_chart_inputs.csv"),
                         "--output-dir", str(out / "scorer_results")], capture_output=True, text=True, cwd=ROOT)
    print(sc.stdout, sc.stderr); print(f"candidate-v2 runtime {time.time() - t0:.1f}s"); return sc.returncode


if __name__ == "__main__":
    sys.exit(main())
