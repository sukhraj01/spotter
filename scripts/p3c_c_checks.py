"""Part C checks on the chosen candidate (candidate-v3 = K5 on the C3b stack): 
 C1' the SHIPPED model class (src.p3c_final_v3.V3Model, canonical row order inside fit) run through the full harness (R1-R6 + city holdout) reproduces the evaluated K5
     (P3C_K5, composed from the GBM suite and the cached C3b stack) on every prediction -> table p3c_c_shipped_vs_evaluated.csv
 C2  order independence: train and validation rows shuffled (3 shuffles, seeds 1-3), predictions identical per load_id -> p3c_c2_order_independence.csv"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _p3bcommon import *
from src.p3c_final_v3 import build_spec_v3, train_and_predict_v3
from src.io import load_validation
from src.clean import clean

if __name__ == "__main__":
    which = sys.argv[1:] or ["c1", "c2"]
    if "c1" in which:
        t0 = time.time(); r = run(build_spec_v3(CFG), "P3C_V3_shipped", multi=False, desc="shipped V3Model through the harness")[""]
        ev = load_result("P3C_K5"); rows = []
        a = r.rolling.set_index(["origin", "rid"]).pred; b = ev.rolling.set_index(["origin", "rid"]).pred.reindex(a.index)
        rows.append(dict(part="rolling R1-R6", n=len(a), max_abs_diff_usd=float((a - b).abs().max()), max_rel_diff=float((a / b - 1).abs().max())))
        a = r.hold.set_index(["origin", "rep", "rid"]).pred; b = ev.hold.set_index(["origin", "rep", "rid"]).pred.reindex(a.index)
        rows.append(dict(part="city holdout R4-R6 x 10", n=len(a), max_abs_diff_usd=float((a - b).abs().max()), max_rel_diff=float((a / b - 1).abs().max())))
        s = summarize(r); e = summarize(ev); rows.append(dict(part="mix MAE shipped / evaluated", n=0, max_abs_diff_usd=s["mix_MAE"], max_rel_diff=e["mix_MAE"]))
        save(pd.DataFrame(rows), "p3c_c_shipped_vs_evaluated"); print(f"harness run {time.time() - t0:.0f}s")
    if "c2" in which:
        M = master(); va = clean(load_validation()); base = train_and_predict_v3(CFG, train=M, validation=va); rows = []
        pb = pd.Series(base["validation"], index=va.load_id.values); db = base["december"]
        for sd in (1, 2, 3):
            Ms = M.sample(frac=1.0, random_state=sd); vs = va.sample(frac=1.0, random_state=sd + 10)
            r = train_and_predict_v3(CFG, train=Ms, validation=vs); p = pd.Series(r["validation"], index=vs.load_id.values).reindex(pb.index)
            rows.append(dict(shuffle_seed=sd, validation_rows=len(p), max_abs_diff_usd=float((p - pb).abs().max()), n_different=int((p.values != pb.values).sum()),
                             december_max_abs_diff=float(np.abs(r["december"] - db).max()), december_n_different=int((r["december"] != db).sum())))
        save(pd.DataFrame(rows), "p3c_c2_order_independence")
    if "mutation" in which:
        # mutation check of the order-independence test: with the canonical ordering switched OFF, a shuffled input must change predictions (otherwise the test has no power)
        M = master(); va = clean(load_validation()); base = train_and_predict_v3(CFG, train=M, validation=va, canonical=False); pb = pd.Series(base["validation"], index=va.load_id.values)
        Ms = M.sample(frac=1.0, random_state=1); vs = va.sample(frac=1.0, random_state=11)
        r = train_and_predict_v3(CFG, train=Ms, validation=vs, canonical=False); p = pd.Series(r["validation"], index=vs.load_id.values).reindex(pb.index)
        save(pd.DataFrame([dict(mutation="canonical row order OFF, train+validation shuffled (seed 1)", max_abs_diff_usd=float((p - pb).abs().max()), n_different=int((p.values != pb.values).sum()), mean_abs_diff_usd=float((p - pb).abs().mean()))]), "p3c_c2_mutation_check")
