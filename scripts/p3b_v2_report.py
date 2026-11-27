"""D3: row-level change of candidate-v2 vs candidate-final, hashes, December band figure for candidate-v2."""
import hashlib, json, sys
from _p3bcommon import *
from src.level import level_band_rms, level_error_rms, level_bias_pct
from src.io import load_validation
A = ROOT / "outputs" / "candidate"; B = ROOT / "outputs" / "candidate_v2"
va = load_validation(); tr = master(); seen = set(tr.pickup) | set(tr.delivery)
a = pd.read_csv(A / "validation_predictions.csv"); b = pd.read_csv(B / "validation_predictions.csv"); assert (a.load_id == b.load_id).all()
d = va.assign(final=a.predicted_rate.values, v2=b.predicted_rate.values); d["chg_pct"] = 100 * (d.v2 / d.final - 1); d["abs_pct"] = d.chg_pct.abs()
d["new_city"] = ~(d.pickup.isin(seen) & d.delivery.isin(seen)); d["month"] = d.date.dt.month
def summ(g): return pd.Series(dict(rows=len(g), rows_changed=int((g.v2 != g.final).sum()), mean_chg_pct=g.chg_pct.mean(), mean_abs_chg_pct=g.abs_pct.mean(), max_abs_chg_pct=g.abs_pct.max(), mean_chg_usd=(g.v2 - g.final).mean(), max_abs_chg_usd=(g.v2 - g.final).abs().max()))
rows = [dict(group="all", value="all", **summ(d))]
for col in ("equipment", "new_city", "month"):
    for k, g in d.groupby(col): rows.append(dict(group=col, value=str(k), **summ(g)))
c = d.groupby("pickup").apply(summ).sort_values("mean_abs_chg_pct", ascending=False).head(5)
for k, r in c.iterrows(): rows.append(dict(group="pickup city (top 5 by mean |change|)", value=k, **r.to_dict()))
T = pd.DataFrame(rows); save(T.round(4), "p3b_v2_row_changes")
da = pd.read_csv(A / "december_chart_inputs.csv"); db = pd.read_csv(B / "december_chart_inputs.csv")
dec = pd.DataFrame(dict(date=da.date, final=da.predicted_rate, v2=db.predicted_rate)); dec["chg_pct"] = 100 * (dec.v2 / dec.final - 1); save(dec.round(3), "p3b_v2_december_chart")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
H = pd.DataFrame([dict(file=str(p.relative_to(ROOT)), sha256=sha(p)) for p in [A / "validation_predictions.csv", A / "december_chart_inputs.csv", B / "validation_predictions.csv", B / "december_chart_inputs.csv"]]); save(H, "p3b_v2_hashes")
# band: RMS of the six rolling-origin level errors of the candidate-v2 stack (C3b rolling predictions)
r = load_result("P3B_C3b"); M = master(); e = []
for k in ORIGINS:
    x = r.rolling[r.rolling.origin == k]; m = M.loc[x.rid.values]; e.append(level_bias_pct(m.posted_rate.values, x.pred.values, m.out.values))
rms = level_error_rms(e); json.dump(dict(errors_pct=[float(x) for x in e], rms_pct=rms), open(TAB / "p3b_v2_level_band.json", "w"), indent=1)
lo1, hi1 = level_band_rms(db.predicted_rate.values, rms, 1.0); lo2, hi2 = level_band_rms(db.predicted_rate.values, rms, 2.0); dd = pd.to_datetime(db.date); c0 = "#064A56"
fig, ax = plt.subplots(figsize=(10.8, 4.8), dpi=150)
ax.fill_between(dd, lo2, hi2, color=c0, alpha=0.10, label=f"+-2 x RMS ({2 * rms:.1f}%)"); ax.fill_between(dd, lo1, hi1, color=c0, alpha=0.20, label=f"+-1 x RMS ({rms:.1f}%)")
ax.plot(dd, db.predicted_rate, color=c0, lw=2.4, marker="o", ms=3, label="candidate-v2 prediction (persistence level + day-of-week)"); ax.plot(dd, da.predicted_rate, color="#B35C00", lw=1.2, ls="--", label="candidate-final")
ax.set_ylabel("Predicted rate ($)"); ax.grid(axis="y", color="#D9E2E4"); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="x", rotation=35); ax.legend(fontsize=8, loc="upper left")
ax.set_title("candidate-v2: December 2025 rate with historical 2-month persistence error", loc="left", fontsize=13, fontweight="bold"); ax.set_ylim(top=float(hi2.max()) * 1.14)
ax.text(0, -0.3, f"Band = RMS {rms:.2f}% of the six rolling-origin level errors of the v2 stack ({', '.join(f'{x:+.1f}%' for x in e)}); not a forecast interval. December levels are persistence-based.", transform=ax.transAxes, fontsize=8.5, color="#455A60")
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(FIG / "december_with_band_v2.png", bbox_inches="tight"); print("rms", rms)
