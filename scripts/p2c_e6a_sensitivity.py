"""E6a: how much does the arbitrary city ordering fed to KMeans move the partition and the final predictions?
Partition level: 50 random orderings + sorted order, n_init in {1, 10, 50}, KMeans seed 42 (training cities of the final model).
Prediction level: the complete candidate (incl. quarter-end term) refitted under 50 random orderings, n_init in {1, 10, 50};
n_init = 10 is the candidate's own setting."""
import json, sys
from _p2common import *
from itertools import combinations
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score as ari
from src.regions import fit_regions, city_table
from src.final_model import load_config, train_and_predict
from src.clean import clean
from src.io import load_validation

M = master(); va = clean(load_validation()); cfg0 = load_config()
cities = city_table(M); names = cities.sort_values("c").c.values
NEW8 = ["Chicago", "Charlotte", "Jackson", "Knoxville", "Laredo", "Norfolk", "San Diego", "Allentown"]
vc = city_table(va).set_index("c"); NEWC = {c: vc.loc[c, ["lat", "lon"]].values.astype(float) for c in NEW8}
assert not (set(NEW8) & set(cities.c)), "the 8 cities must be new"
N = 50

def labels(km):  # label per training city, in `names` order
    t = cities.set_index("c").loc[names, ["lat", "lon"]].values
    return km.predict(t)

def align(lab, ref):
    """relabel `lab` to best match `ref` (Hungarian on the contingency table)."""
    C = np.zeros((6, 6)); [C.__setitem__((a, b), C[a, b] + 1) for a, b in zip(lab, ref)]
    r, c = linear_sum_assignment(-C); mp = dict(zip(r, c)); return mp

rows, city_rows, parts = [], [], {}
for n_init in (1, 10, 50):
    ref_km = fit_regions(M, 6, mode="sorted", n_init=n_init, seed=42); ref = labels(ref_km)
    leg = fit_regions(M, 6, mode="appearance", n_init=n_init, seed=42); lleg = labels(leg)
    rnd = [fit_regions(M, 6, mode="random", n_init=n_init, seed=42, order_seed=i) for i in range(N)]
    L = [labels(k) for k in rnd]
    pair = [ari(a, b) for a, b in combinations(L, 2)]; vs_sorted = [ari(a, ref) for a in L]
    keyset = {tuple(np.unique(l, return_inverse=True)[1]) for l in L}
    distinct = len({tuple(sorted(map(tuple, [np.where(l == g)[0].tolist() for g in range(6)]))) for l in L})
    rows.append(dict(n_init=n_init, n_orderings=N, ARI_pairwise_mean=np.mean(pair), ARI_pairwise_min=np.min(pair), ARI_vs_sorted_mean=np.mean(vs_sorted),
                     ARI_vs_sorted_min=np.min(vs_sorted), ARI_appearance_vs_sorted=ari(lleg, ref), distinct_partitions=distinct))
    # the 8 real new validation cities: share of orderings per (aligned) region
    for c in NEW8:
        xy = NEWC[c][None, :]
        reg = []
        for k, l in zip(rnd, L):
            mp = align(l, ref); reg.append(mp[int(k.predict(xy)[0])])
        sh = np.bincount(reg, minlength=6) / N
        city_rows.append(dict(n_init=n_init, city=c, sorted_region=int(ref_km.predict(xy)[0]), appearance_region_aligned=align(lleg, ref)[int(leg.predict(xy)[0])],
                              **{f"share_region{g}": sh[g] for g in range(6)}, modal_share=sh.max(), n_regions_seen=int((sh > 0).sum())))
A = pd.DataFrame(rows); save(A.round(4), "p2c_e6a_partition_ari")
C8 = pd.DataFrame(city_rows); save(C8.round(3), "p2c_e6a_new_city_region_shares")

# ---- prediction level
P = {}
for n_init in (10, 1, 50):
    out = []
    for i in range(N):
        cfg = dict(cfg0); cfg["regions"] = dict(choice="random_order", order_seed=i, n_init=n_init)
        out.append(train_and_predict(cfg)["validation"])
    P[n_init] = np.array(out); print("n_init", n_init, "done", flush=True)
CACHE.mkdir(parents=True, exist_ok=True); np.savez(CACHE / "p2c_e6a_preds.npz", **{f"n{k}": v for k, v in P.items()})

def spread(Pm, tag):
    mean = Pm.mean(0); sd = Pm.std(0, ddof=1); rng_ = Pm.max(0) - Pm.min(0)
    s = dict(sd_pct=100 * sd / mean, range_pct=100 * rng_ / mean)
    dev = np.abs(Pm - mean).mean(0)                                              # per row: mean |pred_i - ordering mean|
    pw = np.mean([np.abs(Pm[i] - Pm[j]) for i, j in combinations(range(len(Pm)), 2)], axis=0)  # per row: mean |pred_i - pred_j|
    return s, dev, pw

out = []
for n_init, Pm in P.items():
    s, dev, pw = spread(Pm, n_init)
    inv = {c: ((va.pickup == c) | (va.delivery == c)).values for c in NEW8}
    anyn = np.any(list(inv.values()), axis=0)
    mae_inc = 102.27
    out.append(dict(n_init=n_init, group="ALL 12,000 rows", n_rows=len(va), sd_pct_mean=s["sd_pct"].mean(), range_pct_mean=s["range_pct"].mean(), mean_abs_dev_usd=dev.mean(), mean_pairwise_abs_change_usd=pw.mean(),
                    pct_of_mix_MAE=100 * pw.mean() / mae_inc, share_rows_changing_gt_0p5pct=float((s["range_pct"] > 0.5).mean())))
    for g, m in [("rows touching any of the 8 new cities", anyn), ("other rows", ~anyn)] + [(f"city: {c}", inv[c]) for c in NEW8]:
        out.append(dict(n_init=n_init, group=g, n_rows=int(m.sum()), sd_pct_mean=s["sd_pct"][m].mean(), range_pct_mean=s["range_pct"][m].mean(), range_pct_max=s["range_pct"][m].max(),
                        mean_abs_dev_usd=dev[m].mean(), mean_pairwise_abs_change_usd=pw[m].mean(), share_rows_changing_gt_0p5pct=float((s["range_pct"][m] > 0.5).mean())))
S = pd.DataFrame(out); save(S.round(4), "p2c_e6a_prediction_spread")
# MAE-equivalent: the total mean absolute change spread over all rows, in $ per row; a shift in MAE can be at most this large, and is
# generally smaller because signed errors partly cancel
ref = S[(S.n_init == 10) & (S.group == "ALL 12,000 rows")].iloc[0]
json.dump(dict(candidate_sd_pct_mean=float(ref.sd_pct_mean), candidate_range_pct_mean=float(ref.range_pct_mean), candidate_mean_abs_dev_usd=float(ref.mean_abs_dev_usd),
               candidate_mean_pairwise_abs_change_usd=float(ref.mean_pairwise_abs_change_usd)), open(TAB / "p2c_e6a_candidate_spread.json", "w"), indent=1)
