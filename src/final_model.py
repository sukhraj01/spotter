"""CANDIDATE final model (not final until the Phase-1/2A audit passes). Trains on ALL of train_test.csv with the decisions in
reports/tables/adopted_config.json and predicts validation.csv and the December chart rows.

    python -m src.final_model [--out outputs/candidate]

No experiments, no tuning beyond what the model does itself with nested time CV inside the training window."""
import argparse
import copy
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from .clean import clean
from .features import Featurizer, build_ctx, label_free, LABEL
from .harness import Spec, fit_predict, master
from .io import DATA, ROOT, SEED, load_december, load_template, load_validation
from .regions import CANONICAL, LEGACY
from .models import Bagged, CityShrink, JointRidgeCity, LogLinear, ResidualGBM, TwoStageLevel
from .qe import EQUIP, QE_MONTHS, apply_quarter_end, premium, prep
from .windows import Expanding, keep_all, ratio_rule

CONFIG = ROOT / "reports" / "tables" / "adopted_config.json"
ORIGIN = pd.Timestamp("2025-11-01")              # first day after the last labelled day: the level is frozen here
FILTERS = {"T0": (keep_all, "l2"), "T1": (keep_all, "l1"), "T2": (keep_all, "huber"), "T3": (ratio_rule, "l2"), "T4": (ratio_rule, "l1")}


def load_config(path=CONFIG) -> dict:
    return json.load(open(path))


def region_recipes(cfg: dict) -> list:
    """[(k, src.regions recipe)] for the region partition(s) the model uses: one for legacy/canonical, several for bagged (F2)."""
    r = cfg.get("regions", {"choice": "legacy"}); ch = r["choice"]
    if ch == "legacy": return [(6, dict(LEGACY))]
    if ch == "canonical": return [(6, dict(CANONICAL))]
    if ch == "random_order":           # sensitivity study only: ONE partition from a seeded random city ordering (E6a)
        return [(6, dict(mode="random", n_init=r.get("n_init", 10), seed=SEED, order_seed=r["order_seed"]))]
    if ch == "bagged":
        off = r.get("seed_offset", 0)
        return [(k, dict(mode="random", n_init=r.get("n_init", 10), seed=off + i, order_seed=off + i)) for k in r["ks"] for i in range(r["n_per_k"])]
    raise ValueError(ch)


FEATURE_KEYS = ("dist_terms", "spline", "reg_equip", "dow_equip", "w_equip")


def build_spec(cfg: dict) -> Spec:
    filt, loss = FILTERS[cfg["outlier_treatment"]["choice"]]
    ft = cfg["features"]; fk = dict(dow=True, dist_terms=bool(ft.get("dist_terms", False)), spline=ft.get("spline"),
                                    dow_equip=bool(ft.get("dow_equip", False)), w_equip=bool(ft.get("w_equip", False)))
    reg_eq = bool(ft.get("reg_equip", False))
    city = cfg["city"]["choice"]
    hl = (cfg.get("level_adaptation") or {}).get("half_life_weeks")
    gbm = bool(cfg.get("residual_gbm", {}).get("adopted", False))
    recipes = region_recipes(cfg); bagged = cfg.get("regions", {}).get("choice") == "bagged"

    def member(f, k, rec):
        f = copy.copy(f)
        if reg_eq: f.reg_equip = dict(k=k, **rec)
        if city == "J":
            m = JointRidgeCity(f)
        else:
            m = CityShrink(LogLinear(f, loss=loss), use_lane=True, region_k=k, symmetric=True, regions=rec,
                           nn_km=cfg["city"].get("nn_km") if city == "N" else None)
        return ResidualGBM(m) if gbm else m

    def mk(f):
        m = Bagged([member(f, k, rec) for k, rec in recipes]) if bagged else member(f, *recipes[0])
        return TwoStageLevel(m, half_life_weeks=hl) if hl else m
    return Spec("final", mk, lambda c: Featurizer(ctx=c, **fk), Expanding(), filt)


def quarter_end_premiums(M: pd.DataFrame) -> dict:
    """Uniform quarter-end premium per equipment: mean premium in Mar/Jun/Sep minus mean premium in the 7 other months (Jan-Oct)."""
    D = prep(M); P = {m: premium(D[D.month == m]) for m in range(1, 11)}
    non = [m for m in range(1, 11) if m not in QE_MONTHS]
    return {e: float(np.mean([P[m][j] for m in QE_MONTHS]) - np.mean([P[m][j] for m in non])) for j, e in enumerate(EQUIP)}


def december_frame(M: pd.DataFrame) -> pd.DataFrame:
    dec = load_december()
    dc = clean(dec.assign(market_index=np.nan, quote_signal=np.nan))
    lex = M[M.pickup == "Lexington"].iloc[0]; fw = M[M.delivery == "Fort Wayne"].iloc[0]
    dc["pickup_lat"], dc["pickup_lon"] = lex.pickup_lat, lex.pickup_lon
    dc["delivery_lat"], dc["delivery_lon"] = fw.delivery_lat, fw.delivery_lon
    return dc


def train_and_predict(cfg: dict, qe_lambda=None, train=None):
    """-> dict(validation=array, december=array, model=fitted model, qe=dict). qe_lambda overrides the config (tests);
    train overrides the training frame (tests: row-order invariance)."""
    M = master() if train is None else train; va = clean(load_validation()); dc = december_frame(M)
    ctx = build_ctx([label_free(M), label_free(va)])          # transductive, label-free date context (A15)
    spec = build_spec(cfg)
    pv, model = fit_predict(spec, M, va, ORIGIN, ctx)
    pdc = np.exp(model.predict_log(label_free(dc)))            # same fitted model
    lam = float(cfg["quarter_end"]["lambda"]) if qe_lambda is None else float(qe_lambda)
    prem = quarter_end_premiums(M) if lam > 0 else {}
    pv = apply_quarter_end(pv, va, prem, lam); pdc = apply_quarter_end(pdc, dc, prem, lam)   # December rows, Flatbed/Reefer only
    assert np.isfinite(pv).all() and (pv > 0).all() and np.isfinite(pdc).all() and (pdc > 0).all()
    return dict(validation=pv, december=pdc, model=model, qe=prem, lam=lam)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(ROOT / "outputs" / "candidate")); a = ap.parse_args()
    t0 = time.time(); out = __import__("pathlib").Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(); r = train_and_predict(cfg)
    tpl = load_template(); va = load_validation(); assert list(tpl.load_id) == list(va.load_id)
    pd.DataFrame({"load_id": tpl.load_id, "predicted_rate": np.round(r["validation"], 2)}).to_csv(out / "validation_predictions.csv", index=False)
    d = pd.read_csv(DATA / "december_chart_inputs.csv"); d["predicted_rate"] = np.round(r["december"], 2); d.to_csv(out / "december_chart_inputs.csv", index=False)
    print(f"validation: n={len(tpl)} mean {r['validation'].mean():.1f} min {r['validation'].min():.1f} max {r['validation'].max():.1f}")
    print(f"december:   min {r['december'].min():.2f} max {r['december'].max():.2f} (day-of-week calendar effect only: LEVELS ARE PERSISTENCE-BASED)")
    print(f"quarter-end lambda={r['lam']} premiums={r['qe']}")
    sc = subprocess.run([sys.executable, str(ROOT / "score.py"), "--predictions", str(out / "validation_predictions.csv"), "--december-predictions", str(out / "december_chart_inputs.csv"),
                         "--output-dir", str(out / "scorer_results")], capture_output=True, text=True, cwd=ROOT)
    print(sc.stdout, sc.stderr)
    print(f"final_model runtime {time.time() - t0:.1f}s")
    return sc.returncode


if __name__ == "__main__":
    sys.exit(main())
