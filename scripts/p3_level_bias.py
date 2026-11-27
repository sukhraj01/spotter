"""Why does keeping outliers (T0) beat dropping them (T3) even on non-outlier rows? Mean log bias of the prediction on non-outlier test rows."""
from _p1common import *
M = master(); rows = []
for n, lab in (("P3rob_P1_M4_T0", "T0 (kept)"), ("P3rob_P1_M4_T3", "T3 (dropped)"), ("P3rob_P2_S2_hl3m_T3", "T3 + S2_hl3m"), ("P3rob_P2_S2_hl3m_T0", "T0 + S2_hl3m")):
    r = load_result(n)
    for k in ORIGINS:
        x = r.rolling[r.rolling.origin == k]; m = M.loc[x.rid.values]; ok = ~m.out.values
        b = np.log(x.pred.values[ok]) - np.log(m.posted_rate.values[ok])
        rows.append(dict(config=lab, origin=k, mean_log_bias_pct=100 * b.mean(), MAE_excl=np.abs(x.pred.values[ok] - m.posted_rate.values[ok]).mean()))
T = pd.DataFrame(rows); save(T.pivot(index="config", columns="origin", values="mean_log_bias_pct").round(2).reset_index(), "p3_level_bias_pct")
save(T.pivot(index="config", columns="origin", values="MAE_excl").round(1).reset_index(), "p3_level_bias_mae_excl")
