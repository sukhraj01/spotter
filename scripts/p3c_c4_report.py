"""C4: row-level change of candidate-v3 vs candidate-final and vs candidate-v2 on the 12,000 validation rows (count, mean/max % change by equipment and city group), hashes of all outputs,
regenerated December chart with the level band of the v3 stack (RMS of its six rolling-origin level errors)."""
import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _p3bcommon import *
from src.level import level_band_rms, level_error_rms, level_bias_pct
from src.io import load_validation
O = {"final": ROOT / "outputs" / "candidate", "v2": ROOT / "outputs" / "candidate_v2", "v3": ROOT / "outputs" / "candidate_v3"}
va = load_validation(); tr = master(); seen = set(tr.pickup) | set(tr.delivery)
P = {k: pd.read_csv(v / "validation_predictions.csv") for k, v in O.items()}
assert all((P[k].load_id == P["v3"].load_id).all() for k in P)
d0 = va.assign(final=P["final"].predicted_rate.values, v2=P["v2"].predicted_rate.values, v3=P["v3"].predicted_rate.values)
d0["new_city"] = np.where(~(d0.pickup.isin(seen) & d0.delivery.isin(seen)), "touches a city unseen in training", "all cities seen"); d0["month"] = d0.date.dt.month
def summ(g, a, b):
    ch = 100 * (g[a] / g[b] - 1)
    return pd.Series(dict(rows=len(g), rows_changed=int((g[a] != g[b]).sum()), mean_chg_pct=ch.mean(), mean_abs_chg_pct=ch.abs().mean(), max_abs_chg_pct=ch.abs().max(), p95_abs_chg_pct=ch.abs().quantile(0.95), mean_chg_usd=(g[a] - g[b]).mean(), max_abs_chg_usd=(g[a] - g[b]).abs().max()))
for a, b, nm in (("v3", "final", "v3_vs_final"), ("v3", "v2", "v3_vs_v2")):
    rows = [dict(group="all", value="all", **summ(d0, a, b))]
    for col in ("equipment", "new_city", "month"):
        for k, g in d0.groupby(col): rows.append(dict(group=col, value=str(k), **summ(g, a, b)))
    c = d0.groupby("pickup").apply(lambda g: summ(g, a, b), include_groups=False).sort_values("mean_abs_chg_pct", ascending=False).head(5)
    for k, r in c.iterrows(): rows.append(dict(group="pickup city (top 5 by mean |change|)", value=k, **r.to_dict()))
    save(pd.DataFrame(rows).round(4), f"p3c_row_changes_{nm}")
da = {k: pd.read_csv(v / "december_chart_inputs.csv") for k, v in O.items()}
dec = pd.DataFrame(dict(date=da["v3"].date, final=da["final"].predicted_rate, v2=da["v2"].predicted_rate, v3=da["v3"].predicted_rate)); dec["v3_vs_final_pct"] = 100 * (dec.v3 / dec.final - 1); dec["v3_vs_v2_pct"] = 100 * (dec.v3 / dec.v2 - 1)
save(dec.round(3), "p3c_v3_december_chart")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
files = [O[k] / f for k in ("final", "v2", "v3") for f in ("validation_predictions.csv", "december_chart_inputs.csv")] + [O[k] / "scorer_results" / "candidate_december.png" for k in ("final", "v2", "v3")]
save(pd.DataFrame([dict(file=str(p.relative_to(ROOT)), sha256=sha(p)) for p in files if p.exists()]), "p3c_v3_hashes")
r = load_result("P3C_K5"); e = []
for k in ORIGINS:
    x = r.rolling[r.rolling.origin == k]; m = tr.loc[x.rid.values]; e.append(level_bias_pct(m.posted_rate.values, x.pred.values, m.out.values))
rms = level_error_rms(e); json.dump(dict(errors_pct=[float(x) for x in e], rms_pct=rms), open(TAB / "p3c_v3_level_band.json", "w"), indent=1)
db = da["v3"]; lo1, hi1 = level_band_rms(db.predicted_rate.values, rms, 1.0); lo2, hi2 = level_band_rms(db.predicted_rate.values, rms, 2.0); dd = pd.to_datetime(db.date); c0 = "#064A56"
fig, ax = plt.subplots(figsize=(10.8, 4.8), dpi=150)
ax.fill_between(dd, lo2, hi2, color=c0, alpha=0.10, label=f"+-2 x RMS ({2 * rms:.1f}%)"); ax.fill_between(dd, lo1, hi1, color=c0, alpha=0.20, label=f"+-1 x RMS ({rms:.1f}%)")
ax.plot(dd, db.predicted_rate, color=c0, lw=2.4, marker="o", ms=3, label="candidate-v3 prediction (persistence level + day-of-week)"); ax.plot(dd, da["v2"].predicted_rate, color="#2E7D32", lw=1.0, ls=":", label="candidate-v2"); ax.plot(dd, da["final"].predicted_rate, color="#B35C00", lw=1.2, ls="--", label="candidate-final")
ax.set_ylabel("Predicted rate ($)"); ax.grid(axis="y", color="#D9E2E4"); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="x", rotation=35); ax.legend(fontsize=8, loc="upper left")
ax.set_title("candidate-v3: December 2025 rate with historical 2-month persistence error", loc="left", fontsize=13, fontweight="bold"); ax.set_ylim(top=float(hi2.max()) * 1.14)
ax.text(0, -0.3, f"Band = RMS {rms:.2f}% of the six rolling-origin level errors of the v3 stack ({', '.join(f'{x:+.1f}%' for x in e)}); not a forecast interval. December levels are persistence-based.", transform=ax.transAxes, fontsize=8.5, color="#455A60")
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(FIG / "december_with_band_v3.png", bbox_inches="tight"); print("rms", rms)
