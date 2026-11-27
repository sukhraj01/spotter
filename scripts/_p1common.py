from _common import *
from src.harness import *
from src.features import Featurizer
from src.models import LogLinear, LGBM, TwoStageLevel, CityShrink
from src.windows import Expanding, Sliding, ExpWeighted, keep_all, ratio_rule
from src.split import ORIGINS, COMMON_ORIGINS
from src.stats import paired_diff

def rule_ok(d):
    """Adoption rule on a compare() table (scope given): all-row MAE and MedAPE point-improve AND all-row RMSE not
    significantly worse (RMSE CI lower bound not > 0)."""
    g = d[d.subset == "all"].set_index("metric")
    return bool(g.loc["MAE", "diff"] < 0 and g.loc["MedAPE", "diff"] < 0 and not (g.loc["RMSE", "lo"] > 0))


def flat_compare(results, ref, scopes=("pooled", "common", "mix", "new"), **kw):
    """results: dict name->Result; ref: name. Paired CI of every model minus ref."""
    out = []
    for n, r in results.items():
        if n == ref: continue
        for sc in scopes:
            d = compare(r, results[ref], sc, **kw); d.insert(0, "scope", sc); d.insert(0, "model", n); d.insert(1, "ref", ref); out.append(d)
    return pd.concat(out, ignore_index=True)


def per_origin_mae_diff(results, ref):
    out = []
    for n, r in results.items():
        if n == ref: continue
        for k in ORIGINS:
            if k not in set(r.rolling.origin) or k not in set(results[ref].rolling.origin): continue
            d = compare(r, results[ref], k, subsets=("all",), metrics=("MAE",)).iloc[0]
            out.append(dict(model=n, origin=k, diff_MAE=d["diff"], lo=d.lo, hi=d.hi, excludes_zero=d.excludes_zero))
    return pd.DataFrame(out)


def score_table(results, ref_cols=("common", "pooled", "mix", "new", "seen")):
    rows = []
    for n, r in results.items():
        s = summarize(r); row = {"model": n}
        for sc in ref_cols:
            for m in ("MAE", "MedAPE", "RMSE", "MAE_excl"): row[f"{sc}_{m}"] = s.get(f"{sc}_{m}", np.nan)
        for k in ORIGINS: row[f"{k}_MAE"] = s.get(f"{k}_MAE", np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def strategy(code):
    """'S0', 'S1_k3m', 'S2_hl2m', 'S3_last8w', 'S3_ewhl4w' -> (window_strategy, model_wrapper)."""
    ident = lambda inner: inner
    if code == "S0": return Expanding(), ident
    if code.startswith("S1_k"): return Sliding(int(code[4:-1])), ident
    if code.startswith("S2_hl"): return ExpWeighted(float(code[5:-1])), ident
    if code.startswith("S3_last"): w = int(code[7:-1]); return Expanding(), (lambda inner: TwoStageLevel(inner, weeks=w))
    if code.startswith("S3_ewhl"): h = int(code[7:-1]); return Expanding(), (lambda inner: TwoStageLevel(inner, half_life_weeks=h))
    raise ValueError(code)


TREATMENTS = {  # name: (train_filter, loss)
    "T0": (keep_all, "l2"), "T1": (keep_all, "l1"), "T2": (keep_all, "huber"), "T3": (ratio_rule, "l2"), "T4": (ratio_rule, "l1")}


def run_cfg(name, feat_kw, strat, treat, family="loglin", desc=""):
    """One experiment: feature kwargs x window strategy code x outlier treatment x model family."""
    win, wrap = strategy(strat); filt, loss = TREATMENTS[treat]
    if family == "loglin": mk = lambda f: wrap(LogLinear(f, loss=loss))
    else: mk = lambda f: wrap(LGBM(f, loss=loss))
    r = run_experiment(mk, lambda c: Featurizer(ctx=c, **feat_kw), win, filt, name, desc=desc or name)
    record(r); return r


def scaled(res, s, name=None):
    import copy
    r = copy.copy(res); r.rolling = res.rolling.assign(pred=res.rolling.pred * s); r.hold = res.hold.assign(pred=res.hold.pred * s); r.name = name or f"{res.name}*{s}"
    return r
