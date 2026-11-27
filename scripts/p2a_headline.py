"""Adopted candidate vs the Phase-1 incumbent and Phase-0 B3 (paired CIs), plus the Phase 2A figures."""
import json
from _p2common import *
cfg = json.load(open(TAB / "adopted_config.json"))
R = {"B3 (Phase 0)": load_result("B3_ref"), "INCUMBENT (Phase 1 best)": load_result("P2A_C0"), "ADOPTED candidate": load_result(cfg["rolling_result_name"])}
save(score_table(R).round(3), "p2a_headline_scores")
rows = []
for n, ref in (("ADOPTED candidate", "INCUMBENT (Phase 1 best)"), ("ADOPTED candidate", "B3 (Phase 0)"), ("INCUMBENT (Phase 1 best)", "B3 (Phase 0)")):
    for sc in ("pooled", "common", "mix", "new", "seen"):
        d = compare(R[n], R[ref], sc, metrics=("MAE", "MedAPE", "RMSE", "R2")); d.insert(0, "scope", sc); d.insert(0, "ref", ref); d.insert(0, "model", n); rows.append(d)
H = pd.concat(rows); save(H.round(3), "p2a_headline_paired")
for n, r in R.items():
    g = scope_groups("new", {"m": r}); mae = [x.point("m", "all")["MAE"] for x in g]
    print(n, "new-city MAE across repeats: mean %.1f sd %.1f min %.1f max %.1f" % (np.mean(mae), np.std(mae, ddof=1), min(mae), max(mae)))
# ---- figures: E1b per-origin MAE difference and level bias
bt = pd.read_csv(TAB / "p2a_e1b_per_origin_long.csv")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for m in ("C0", "C1", "C2", "C3"):
    g = bt[bt.model == m]; ax[0].plot(g.origin, g.bias_pct, "o-", label=m)
    ax[1].plot(g.origin, g.MAE - bt[bt.model == "C0"].MAE.values, "o-", label=m)
ax[0].axhline(0, color="k", lw=.5); ax[0].set_title("E1b: signed level bias on clean rows (%), negative = under-prediction"); ax[1].axhline(0, color="k", lw=.5); ax[1].set_title("E1b: per-origin MAE minus C0")
ax[0].legend(); plt.tight_layout(); plt.savefig(FIG / "p2a_e1b_level_bias_and_mae.png", dpi=120); plt.close()
hs = [4, 8, 12, 16]; fig, ax = plt.subplots(figsize=(6, 3.6)); sc = pd.read_csv(TAB / "p2a_e1b_scores.csv").set_index("model")
for c in ("C2", "C3"): ax.plot(hs, [sc.loc[f"{c}_h{h}", "common_MAE"] for h in hs], "o-", label=f"{c} common")
ax.axhline(sc.loc["C0", "common_MAE"], color="k", ls="--", label="C0 common"); ax.set_xlabel("half-life (weeks)"); ax.set_ylabel("MAE"); ax.legend(); ax.set_title("E1b: stability over the half-life grid"); plt.tight_layout(); plt.savefig(FIG / "p2a_e1b_halflife_grid.png", dpi=120); plt.close()
st = json.load(open(TAB / "p2a_level_uncertainty.json")); print("E1c", st)
