"""C6: alternative Nov-Dec level models on the weekly residual series of FINAL (in-sample, clean rows rpm<=4, training window only), judged by the signed
2-month clean-row level error at R1-R6 (RMS, bias) against persistence, plus the shift they would cause on the validation level and the December chart."""
import pickle
from joblib import Parallel, delayed
from _p3bcommon import *
from src.stats import week_code
from src.level import level_bias_pct, level_error_rms
from src.harness import Result, CACHE
from src.windows import Expanding, keep_all
from p3b_stack_runs import record3
H = 8                                                                    # forecast horizon in weeks (2 months)

def weekly_series(origin_key):
    M = master(); o = ORIGINS[origin_key] if origin_key != "FINAL" else ORIGIN
    tr = M[M.date < o]; spec = build_spec(CFG)
    ctx = build_ctx([label_free(M[M.date <= (fold_test_range(o)[1] if origin_key != "FINAL" else tr.date.max())])])
    m = spec.model_factory(spec.feature_fn(ctx)); m.fit(label_free(tr), np.log(tr.posted_rate.values), None, o)
    res = np.log(tr.posted_rate.values) - m.predict_log(label_free(tr)); ok = ~tr.out.values
    d = pd.DataFrame({"w": tr.week.values[ok], "r": res[ok]}).groupby("w").r.agg(["mean", "size"]).reset_index()
    return origin_key, d.w.values, d["mean"].values, d["size"].values

# ---- forecasters: weekly means x (oldest -> newest), counts n -> level forecast for the next H weeks
def f_ewma(x, n, hl):
    age = np.arange(len(x))[::-1]; w = n * 0.5 ** (age / hl); return float((w * x).sum() / w.sum())
def f_median(x, n, k): return float(np.median(x[-k:]))
def f_holt(x, n, alpha, beta, phi):
    l, b = x[0], 0.0
    for v in x[1:]:
        l_new = alpha * v + (1 - alpha) * (l + phi * b); b = beta * (l_new - l) + (1 - beta) * phi * b; l = l_new
    return float(l + b * np.mean([sum(phi ** j for j in range(1, h + 1)) for h in range(1, H + 1)]))
FAMS = {"C6a": (f_ewma, [dict(hl=h) for h in (2, 4, 8, 16)]), "C6b": (f_holt, [dict(alpha=a, beta=b, phi=p) for a in (0.2, 0.4) for b in (0.05, 0.1) for p in (0.8, 0.9, 0.95)]),
        "C6c": (f_median, [dict(k=k) for k in (4, 8, 12, 26)])}

def choose_and_forecast(fam, w, x, n):
    """pseudo-origins: every 4th week with >=12 weeks of history and H weeks of 'future' inside the window. -> offset (log) relative to persistence (= weighted mean = 0 in-sample)."""
    f, grid = FAMS[fam]; idx = [t for t in range(12, len(x) - H + 1, 4)]
    if len(idx) < 2: return 0.0, None, 0
    errs = []
    for kw in grid:
        e = [(f(x[:t], n[:t], **kw) - np.average(x[t:t + H], weights=n[t:t + H])) ** 2 for t in idx]; errs.append(np.mean(e))
    j = int(np.argmin(errs)); kw = grid[j]
    return f(x, n, **kw) - float(np.average(x, weights=n)), kw, len(idx)

if __name__ == "__main__":
    keys = list(ORIGINS) + ["FINAL"]
    SER = {k: (w, x, n) for k, w, x, n in Parallel(n_jobs=7)(delayed(weekly_series)(k) for k in keys)}
    F = final(); M = master(); rows, delta = [], {}
    # C6d inputs: FINAL's cached out-of-sample predictions of earlier origins, restricted to rows dated before the current origin
    def s_star(k_origin):
        parts = []
        for j in ORIGINS:
            if ORIGINS[j] >= k_origin: continue
            x = F.rolling[F.rolling.origin == j]; m = M.loc[x.rid.values]; keep = (m.date < k_origin).values
            parts.append((m.posted_rate.values[keep], x.pred.values[keep]))
        if len(parts) < 2: return 1.0
        y = np.concatenate([p[0] for p in parts]); p = np.concatenate([p[1] for p in parts]); grid = np.round(np.arange(0.95, 1.0501, 0.005), 4)
        return float(grid[int(np.argmin([np.abs(s * p - y).mean() for s in grid]))])
    for k in keys:
        o = ORIGINS[k] if k != "FINAL" else ORIGIN; w, x, n = SER[k]
        for fam in FAMS:
            d, kw, npseudo = choose_and_forecast(fam, w, x, n); delta[(fam, k)] = d
            rows.append(dict(origin=k, family=fam, offset_log_pct=100 * d, chosen=str(kw), n_pseudo_origins=npseudo))
        s = s_star(o); delta[("C6d", k)] = float(np.log(s)); rows.append(dict(origin=k, family="C6d", offset_log_pct=100 * np.log(s), chosen=f"s={s}", n_pseudo_origins=-1))
    OFF = pd.DataFrame(rows); save(OFF.round(4), "p3b_c6_offsets")
    # level errors at R1-R6 (clean-row signed bias of the 2-month test rows) for persistence and each alternative
    lev = {}
    for fam in ["persistence"] + list(FAMS) + ["C6d"]:
        e = []
        for k in ORIGINS:
            x = F.rolling[F.rolling.origin == k]; m = M.loc[x.rid.values]
            sh = 0.0 if fam == "persistence" else delta[(fam, k)]
            e.append(level_bias_pct(m.posted_rate.values, x.pred.values * np.exp(sh), m.out.values))
        lev[fam] = np.array(e)
    rng = np.random.default_rng(42); bs = rng.integers(0, 6, size=(10000, 6)); out = []
    for fam, e in lev.items():
        rm = np.sqrt(np.mean(e ** 2)); br = np.sqrt(np.mean(e[bs] ** 2, axis=1)); lo, hi = np.percentile(br, [2.5, 97.5])
        out.append(dict(model=fam, mean_error_pct=e.mean(), rms_pct=rm, rms_lo=lo, rms_hi=hi, **{f"{o}_err": v for o, v in zip(ORIGINS, e)}))
    L = pd.DataFrame(out); p = L[L.model == "persistence"].iloc[0]
    L["rms_below_persistence"] = L.rms_pct < p.rms_pct
    L["ci_non_overlapping"] = [bool(r.rms_hi < p.rms_lo) if r.model != "persistence" else False for r in L.itertuples()]
    L["own_rule_pass"] = L.rms_below_persistence & L.ci_non_overlapping & (L.model != "persistence")
    save(L.round(3), "p3b_c6_level_errors")
    # December/validation shift at the 2025-11-01 origin
    sh = pd.DataFrame([dict(family=fam, offset_pct=100 * (np.exp(delta[(fam, "FINAL")]) - 1)) for fam in list(FAMS) + ["C6d"]]); save(sh.round(3), "p3b_c6_december_shift")
    # Results for the MAE family (offset of the origin applied to rolling and holdout rows of that origin)
    for fam in list(FAMS) + ["C6d"]:
        f = lambda d: d.assign(pred=d.pred.values * np.exp([delta[(fam, k)] for k in d.origin.values]))
        r = Result("P3B_" + fam, f(F.rolling), f(F.hold), pd.DataFrame(), {}, f"{fam} level offset applied to FINAL"); r.save(); record3(r, r.desc)
        pickle.dump({k: delta[(fam, k)] for k in keys}, open(CACHE / f"P3B_{fam}__delta.pkl", "wb"))
    print(L[["model", "mean_error_pct", "rms_pct", "rms_lo", "rms_hi", "own_rule_pass"]].round(3).to_string())
