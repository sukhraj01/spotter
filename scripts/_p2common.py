"""Phase 2A shared helpers (builds on _p1common)."""
import json
from _p1common import *
from src.models import CityShrink, JointRidgeCity, TwoStageLevel
from src.level import level_bias_pct

P2A_CSV = TAB / "phase2a_results.csv"
INC_FK = dict(dow=True)                     # incumbent features (flags on by default, as in P4X_sym_lane)


def inc_factory(loss="l2", level_hl=None, nn_km=None, region_k=6):
    """INCUMBENT = LogLinear(dow) + shared shrunk city effect (region fallback, k=6) + shrunk lane effect.
    level_hl: half-life in weeks of the level adaptation wrapper (S3 definition); None = off."""
    def mk(f):
        m = CityShrink(LogLinear(f, loss=loss), use_lane=True, region_k=region_k, symmetric=True, nn_km=nn_km)
        return TwoStageLevel(m, half_life_weeks=level_hl) if level_hl else m
    return mk


def record2(res):
    row = {"name": res.name, "desc": res.desc, **summarize(res)}
    df = pd.read_csv(P2A_CSV) if P2A_CSV.exists() else pd.DataFrame()
    df = pd.concat([df[df.name != res.name], pd.DataFrame([row])], ignore_index=True) if len(df) else pd.DataFrame([row])
    df.to_csv(P2A_CSV, index=False)
    return row


def run_p2(name, mk, filt=keep_all, feat_kw=None, desc="", window=None, **kw):
    r = run_experiment(mk, lambda c: Featurizer(ctx=c, **(feat_kw if feat_kw is not None else INC_FK)), window or Expanding(), filt, name, desc=desc or name, **kw)
    record2(r); return r


def bias_table(results):
    """Per-origin signed level bias (%), MAE, RMSE, MAE excl-outlier on the rolling test rows (clean-row bias)."""
    M = master(); rows = []
    for n, r in results.items():
        for k in ORIGINS:
            x = r.rolling[r.rolling.origin == k]
            if not len(x): continue
            m = M.loc[x.rid.values]; y = m.posted_rate.values; p = x.pred.values; ok = ~m.out.values
            rows.append(dict(model=n, origin=k, bias_pct=level_bias_pct(y, p, m.out.values), MAE=np.abs(p - y).mean(),
                             RMSE=np.sqrt(np.mean((p - y) ** 2)), MAE_excl=np.abs(p - y)[ok].mean()))
    return pd.DataFrame(rows)


def rule_A22(d):
    return rule_ok(d)
