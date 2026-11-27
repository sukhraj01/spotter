"""Evaluation harness: rolling origins R1..R6 + city holdout, per-row predictions kept so any two experiments can be
compared with a paired week-block bootstrap (src/stats.py)."""
import pickle
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .clean import clean
from .features import LABEL, build_ctx, label_free
from .io import ROOT, SEED, load_train
from .metrics import point_metrics
from .split import (COMMON_ORIGINS, HOLDOUT_ORIGINS, ORIGINS, VAL_NEW_SHARE, VAL_SEEN_SHARE, city_plan, rolling_split,
                    fold_test_range, touches)
from .stats import Group, paired_diff, week_code
from .windows import Expanding, keep_all

CACHE = ROOT / "reports" / "cache"
TABLES = ROOT / "reports" / "tables"
RESULTS_CSV = TABLES / "phase1_results.csv"


@lru_cache(maxsize=1)
def master() -> pd.DataFrame:
    df = clean(load_train()).reset_index(drop=True)
    df["rid"] = np.arange(len(df))
    df["week"] = week_code(df.date.values)
    df["out"] = (df.posted_rate / df.distance) > 4.0
    return df


@dataclass
class Spec:
    name: str
    model_factory: callable
    feature_fn: callable
    window: object = field(default_factory=Expanding)
    train_filter: callable = keep_all
    desc: str = ""


def fit_predict(spec: Spec, tr_all: pd.DataFrame, te: pd.DataFrame, origin, ctx):
    """tr_all: labelled rows strictly before origin (window strategy narrows them). te: any frame (labels ignored/absent).
    Feature builders and models only ever see label-free frames; the label of TRAINING rows enters as y_log only."""
    tr, w = spec.window.select(tr_all, origin)
    keep = np.asarray(spec.train_filter(tr), bool)
    tr = tr[keep]; w = None if w is None else np.asarray(w)[keep]
    model = spec.model_factory(spec.feature_fn(ctx))
    model.fit(label_free(tr), np.log(tr[LABEL].values), w, origin)
    return np.exp(model.predict_log(label_free(te))), model


@dataclass
class Result:
    name: str
    rolling: pd.DataFrame          # origin, rid, pred
    hold: pd.DataFrame             # origin, rep, rid, pred
    coefs: pd.DataFrame            # per normal fit
    meta: dict
    desc: str = ""

    def save(self):
        CACHE.mkdir(parents=True, exist_ok=True)
        with open(CACHE / f"{self.name}.pkl", "wb") as f: pickle.dump(self, f)


def load_result(name) -> Result:
    with open(CACHE / f"{name}.pkl", "rb") as f: return pickle.load(f)


def run_experiment(model_factory, feature_fn, window_strategy, train_filter, name, desc="", holdout=True, origins=None, save=True,
                   verbose=True) -> Result:
    """Evaluate on all feasible rolling origins and on the city holdout (Jul/Aug/Sep origins x 10 repeats)."""
    t0 = time.time()
    spec = Spec(name, model_factory, feature_fn, window_strategy, train_filter, desc)
    M = master(); roll, hold, coefs, meta = [], [], {}, {}
    for key in (origins or ORIGINS):
        o = ORIGINS[key]
        if not window_strategy.feasible(o): continue
        tr_all, te = rolling_split(M, o)
        _, end = fold_test_range(o)
        ctx = build_ctx([label_free(M[M.date <= end])])
        pred, model = fit_predict(spec, tr_all, te, o, ctx)
        roll.append(pd.DataFrame({"origin": key, "rid": te.rid.values, "pred": pred}))
        coefs[key] = model.coef_; meta[key] = getattr(model, "chosen_eps", None)
        if holdout and key in HOLDOUT_ORIGINS:
            for rep, new in enumerate(city_plan(M, key)):
                trh = tr_all[~touches(tr_all, new)]; teh = te[touches(te, new)]
                ph, _ = fit_predict(spec, trh, teh, o, ctx)
                hold.append(pd.DataFrame({"origin": key, "rep": rep, "rid": teh.rid.values, "pred": ph}))
    res = Result(name, pd.concat(roll, ignore_index=True), pd.concat(hold, ignore_index=True) if hold else pd.DataFrame(columns=["origin", "rep", "rid", "pred"]),
                 pd.DataFrame(coefs), meta, desc)
    if save: res.save()
    if verbose:
        s = summarize(res)
        print(f"[{name}] {time.time()-t0:.0f}s  common MAE {s.get('common_MAE', np.nan):.2f} MedAPE {s.get('common_MedAPE', np.nan):.3f}  "
              f"mix MAE {s.get('mix_MAE', np.nan):.2f}  new MAE {s.get('new_MAE', np.nan):.2f}", flush=True)
    return res


# ------------------------------------------------------------------ groups & scopes
def _pred_map(df, keys):
    return df.set_index(keys).pred


def scope_groups(scope: str, results: dict):
    """Build Group objects for `scope` with predictions of every Result in `results` (name -> Result) on IDENTICAL rows.
    scopes: 'R1'..'R6', 'pooled' (origins feasible for all models), 'common' (R4-R6), 'new', 'seen', 'mix'."""
    M = master(); names = list(results)
    def mk(rids, preds, coef, w=None):
        return Group(M.posted_rate.values[rids], M.week.values[rids], M.out.values[rids], preds, coef)

    if scope in ORIGINS or scope in ("pooled", "common"):
        if scope in ORIGINS: keys = [scope]
        elif scope == "common": keys = COMMON_ORIGINS
        else: keys = [k for k in ORIGINS if all(k in set(r.rolling.origin) for r in results.values())]
        ser = {n: _pred_map(r.rolling[r.rolling.origin.isin(keys)], ["origin", "rid"]) for n, r in results.items()}
        idx = ser[names[0]].index
        for n in names[1:]: idx = idx.intersection(ser[n].index)
        rids = idx.get_level_values("rid").values
        return [mk(rids, {n: ser[n].reindex(idx).values for n in names}, 1.0)]

    assert scope in ("new", "seen", "mix")
    groups = []
    nrep = max(int(r.hold.rep.max()) + 1 for r in results.values())
    for rep in range(nrep):
        if scope in ("new", "mix"):
            ser = {n: _pred_map(r.hold[r.hold.rep == rep], ["origin", "rid"]) for n, r in results.items()}
            idx = ser[names[0]].index
            for n in names[1:]: idx = idx.intersection(ser[n].index)
            coef = (VAL_NEW_SHARE if scope == "mix" else 1.0) / nrep
            groups.append(mk(idx.get_level_values("rid").values, {n: ser[n].reindex(idx).values for n in names}, coef))
        if scope in ("seen", "mix"):
            rr = {n: [] for n in names}; rid_all = []
            for key in HOLDOUT_ORIGINS:
                new = city_plan(M, key)[rep]
                ser = {n: _pred_map(r.rolling[r.rolling.origin == key], "rid") for n, r in results.items()}
                idx = ser[names[0]].index
                for n in names[1:]: idx = idx.intersection(ser[n].index)
                idx = idx[~touches(M.loc[idx], new)]
                rid_all.append(idx.values)
                for n in names: rr[n].append(ser[n].reindex(idx).values)
            coef = (VAL_SEEN_SHARE if scope == "mix" else 1.0) / nrep
            groups.append(mk(np.concatenate(rid_all), {n: np.concatenate(v) for n, v in rr.items()}, coef))
    return groups


SCOPES = ["pooled", "common", "new", "seen", "mix"]


def compare(res_a: Result, res_b: Result, scope: str, **kw):
    """Paired bootstrap of metric(A) - metric(B) on identical rows (negative = A better for error metrics)."""
    g = scope_groups(scope, {"A": res_a, "B": res_b})
    return paired_diff(g, "A", "B", **kw)


def _scope_point(scope, res):
    groups = scope_groups(scope, {"m": res}); out = {}
    for sub, suf in (("all", ""), ("excl", "_excl")):
        tot = {}
        for g in groups:
            for k, v in g.point("m", sub).items():
                if k != "n": tot[k] = tot.get(k, 0.0) + g.coef * v
        for k, v in tot.items(): out[k + suf] = v
    return out, groups


def summarize(res: Result) -> dict:
    """Flat dict of point scores for every scope (all rows and excl-outliers)."""
    s = {}
    for sc in ["pooled", "common"] + [k for k in ORIGINS if k in set(res.rolling.origin)]:
        v, _ = _scope_point(sc, res)
        for k, x in v.items(): s[f"{sc}_{k}"] = x
    if len(res.hold):
        for sc in ("new", "seen", "mix"):
            v, groups = _scope_point(sc, res)
            for k, x in v.items(): s[f"{sc}_{k}"] = x
        # spread across repeats of the new-city MAE
        gn = scope_groups("new", {"m": res})
        mae = [g.point("m", "all")["MAE"] for g in gn]
        s["new_MAE_sd"] = float(np.std(mae, ddof=1)); s["new_MAE_min"] = float(np.min(mae)); s["new_MAE_max"] = float(np.max(mae))
    return s


def record(res: Result):
    """Upsert one row per experiment into reports/tables/phase1_results.csv."""
    row = {"name": res.name, "desc": res.desc, **summarize(res)}
    TABLES.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RESULTS_CSV) if RESULTS_CSV.exists() else pd.DataFrame()
    df = pd.concat([df[df.name != res.name], pd.DataFrame([row])], ignore_index=True) if len(df) else pd.DataFrame([row])
    df.to_csv(RESULTS_CSV, index=False)
    return row
