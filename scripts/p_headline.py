"""Headline: best configuration vs the Phase-0 baseline B3 (paired CIs), plus the ladder of adopted decisions; figures."""
from _p1common import *
R = {"B3": load_result("B3_ref"), "M4_dow (T0,S0)": load_result("P3rob_P1_M4_T0"), "BEST: M4 + shrunk sym city + lane": load_result("P4X_sym_lane")}
save(score_table(R), "p1_headline_scores")
rows = []
for n in list(R)[1:]:
    for sc in ("pooled", "common", "mix", "new", "seen"):
        d = compare(R[n], R["B3"], sc, metrics=("MAE", "MedAPE", "RMSE", "R2")); d.insert(0, "scope", sc); d.insert(0, "model", n); rows.append(d)
H = pd.concat(rows); save(H.round(3), "p1_headline_paired_vs_B3")
a = compare(R["BEST: M4 + shrunk sym city + lane"], R["M4_dow (T0,S0)"], "mix", metrics=("MAE", "MedAPE", "RMSE")); save(a.round(3), "p1_headline_city_gain_mix")
# new-city spread across repeats
for n, r in R.items():
    g = scope_groups("new", {"m": r}); mae = [x.point("m", "all")["MAE"] for x in g]; print(n, "new-city MAE across repeats: mean %.1f sd %.1f min %.1f max %.1f" % (np.mean(mae), np.std(mae, ddof=1), min(mae), max(mae)))
# ---- figures
sc = pd.read_csv(TAB / "p2_scores_M4.csv"); fig, ax = plt.subplots(figsize=(9, 4))
for m in ["S0", "S1_k3m", "S1_k6m", "S2_hl3m", "S3_ewhl8w"]:
    s = sc[sc.model == m].iloc[0]; ax.plot(list(ORIGINS), [s[f"{k}_MAE"] for k in ORIGINS], "o-", label=m)
ax.set_ylabel("MAE (all rows)"); ax.set_title("P2: per-origin MAE by window strategy (M4, ratio-rule train)"); ax.legend(fontsize=8); plt.tight_layout(); plt.savefig(FIG / "p2_per_origin_mae.png", dpi=120); plt.close()
sw = pd.read_csv(TAB / "p3_scale_sweep.csv"); sw = sw[sw.family == "loglin"]; fig, ax = plt.subplots(figsize=(7, 4))
for t in ("T0", "T3", "T1"): s = sw[sw.treatment == t]; ax.plot(s.s, s.common_MAE, "o-", label=t)
ax.set_xlabel("scale factor on predictions"); ax.set_ylabel("MAE all rows (common origins)"); ax.legend(); ax.set_title("P3: scale sweep"); plt.tight_layout(); plt.savefig(FIG / "p3_scale_sweep.png", dpi=120); plt.close()
P = pd.read_csv(TAB / "p4_proximity_pairs.csv"); fig, ax = plt.subplots(figsize=(5, 5)); ax.scatter(P.nearest_level, P.level, s=12); ax.set_xlabel("nearest known city level (log residual)"); ax.set_ylabel("held-out city's true level"); ax.set_title("P4: coordinate proximity vs price level"); plt.tight_layout(); plt.savefig(FIG / "p4_proximity.png", dpi=120); plt.close()
co = pd.read_csv(TAB / "p1_coef_by_origin.csv"); fig, ax = plt.subplots(figsize=(7, 4))
for (m, c), g in co.groupby(["model", "coef"]):
    if m in ("M1", "M2", "M3"): ax.plot(list(ORIGINS), g[list(ORIGINS)].iloc[0], "o-", label=f"{m}:{c}")
ax.legend(fontsize=8); ax.set_title("P1: slow / fast coefficient by origin"); plt.tight_layout(); plt.savefig(FIG / "p1_coef_stability.png", dpi=120); plt.close()
