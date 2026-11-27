"""Phase 2C E8: December figure with a SYMMETRIC band of +-1 and +-2 x RMS of the six rolling-origin level errors (E1c).
Separate from score.py's own chart. usage: p2c_december_band.py [candidate dir]"""
import sys, json
from _p2common import *
from src.level import level_band_rms, level_error_rms
d = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs" / "candidate"
dec = pd.read_csv(d / "december_chart_inputs.csv", parse_dates=["date"])
err = pd.read_csv(TAB / "p2a_e1c_level_error_by_origin.csv"); col = [c for c in err.columns if c not in ("origin", "method", "model")][-1]
e = err[col].astype(float).values; assert len(e) == 6
rms = level_error_rms(e); json.dump(dict(n=len(e), errors_pct=[float(x) for x in e], rms_pct=rms), open(TAB / "p2c_level_band.json", "w"), indent=1)
lo1, hi1 = level_band_rms(dec.predicted_rate.values, rms, 1.0); lo2, hi2 = level_band_rms(dec.predicted_rate.values, rms, 2.0)
fig, ax = plt.subplots(figsize=(10.8, 4.8), dpi=150); c = "#064A56"
ax.fill_between(dec.date, lo2, hi2, color=c, alpha=0.10, label=f"+-2 x RMS ({2 * rms:.1f}%)")
ax.fill_between(dec.date, lo1, hi1, color=c, alpha=0.20, label=f"+-1 x RMS ({rms:.1f}%)")
ax.plot(dec.date, dec.predicted_rate, color=c, lw=2.4, marker="o", ms=3, label="candidate prediction (persistence level + day-of-week)")
ax.set_ylabel("Predicted rate ($)"); ax.grid(axis="y", color="#D9E2E4"); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="x", rotation=35)
ax.set_title("Candidate: December 2025 rate, with historical 2-month persistence error", loc="left", fontsize=14, fontweight="bold")
ax.set_ylim(top=float(hi2.max()) * 1.14); ax.legend(fontsize=8, loc="upper left")
ax.text(0, -0.36, f"Band = historical 2-month persistence error (RMS {rms:.2f}% of the six rolling-origin level errors: " + ", ".join(f"{x:+.1f}%" for x in e) + "), not a forecast interval.\n"
        "December levels are persistence-based: holiday effects cannot be learned from Jan-Oct. The band is symmetric around the line by construction.",
        transform=ax.transAxes, fontsize=8.5, color="#455A60")
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(FIG / "december_with_band.png", bbox_inches="tight"); print("wrote", FIG / "december_with_band.png", "rms", rms)
