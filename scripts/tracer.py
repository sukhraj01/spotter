"""Tracer refresh (safety net, NOT the final model): best configuration under the adopted Phase-1 decisions
-> validation predictions + December file -> score.py. usage: tracer.py <window> <treatment> <family> <feature> <city>"""
import subprocess, sys, json
from _p1common import *
win, treat, family, feat, city = (sys.argv[1:] + [None] * 5)[:5]
cfg = json.load(open(ROOT / "reports/tables/p1_adopted.json")) if win is None else dict(window=win, treatment=treat, family=family, feature=feat, city=city)
FEATS = {"dow": dict(dow=True), "none": dict(), "fast": dict(market=("fast",)), "dow_fast": dict(dow=True, market=("fast",))}
fk = dict(FEATS[cfg["feature"]]); wl, wrap = strategy(cfg["window"]); filt, loss = TREATMENTS[cfg["treatment"]]
city = cfg["city"]
if city.startswith("region"): fk["region_k"] = int(city[6:])
if city == "geo": fk["geo"] = True
base = (lambda f: wrap(LogLinear(f, loss=loss))) if cfg["family"] == "loglin" else (lambda f: wrap(LGBM(f, loss=loss)))
if city.startswith("shrunk"):
    k = int(city.split("_k")[1].split("_")[0]); lane = city.endswith("_lane"); sym = "_sym_" in city
    mk = lambda f: CityShrink(base(f), use_lane=lane, region_k=k, symmetric=sym)
else: mk = base
M = master(); va = clean(load_validation()); tpl = load_template(); assert list(tpl.load_id) == list(va.load_id)
dec = load_december(); dc = clean(dec.assign(market_index=np.nan, quote_signal=np.nan, weight=dec.weight))
coords = {c: (M[M.pickup == c].iloc[0].pickup_lat, M[M.pickup == c].iloc[0].pickup_lon) for c in ("Lexington",)}
dd = M[M.delivery == "Fort Wayne"].iloc[0]; dc["pickup_lat"], dc["pickup_lon"] = coords["Lexington"]; dc["delivery_lat"], dc["delivery_lon"] = dd.delivery_lat, dd.delivery_lon
ctx = build_ctx([label_free(M), label_free(va)])              # transductive date-level context: train + validation feature rows
origin = pd.Timestamp("2025-11-01")
spec = Spec("tracer", mk, lambda c: Featurizer(ctx=c, **fk), wl, filt)
pv, model = fit_predict(spec, M, va, origin, ctx); pdc, _ = fit_predict(spec, M, dc, origin, ctx)
assert np.isfinite(pv).all() and (pv > 0).all() and np.isfinite(pdc).all() and (pdc > 0).all()
pd.DataFrame({"load_id": tpl.load_id, "predicted_rate": np.round(pv, 2)}).to_csv(ROOT / "outputs/validation_predictions.csv", index=False)
out = pd.read_csv(DATA / "december_chart_inputs.csv"); out["predicted_rate"] = np.round(pdc, 2); out.to_csv(ROOT / "outputs/december_chart_inputs.csv", index=False)
print("config:", cfg); print("validation preds: mean %.1f median %.1f min %.1f max %.1f" % (pv.mean(), np.median(pv), pv.min(), pv.max()))
print("December: min %.2f max %.2f unique %d; first week:" % (pdc.min(), pdc.max(), len(set(np.round(pdc, 2)))), np.round(pdc[:7], 2))
r = subprocess.run([sys.executable, str(ROOT / "score.py"), "--predictions", str(ROOT / "outputs/validation_predictions.csv"), "--december-predictions", str(ROOT / "outputs/december_chart_inputs.csv"), "--output-dir", str(ROOT / "outputs/scorer_results")], capture_output=True, text=True, cwd=ROOT)
print(r.stdout, r.stderr); sys.exit(r.returncode)
