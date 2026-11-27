"""Does the ratio rule (label / B1 > 1.6, B1 fit on the training window only) flag the same rows as rate-per-mile > 4?"""
from _p1common import *
M = master(); rows = []
for k, o in ORIGINS.items():
    tr, te = rolling_split(M, o)
    for label, frame in (("train_window", tr),):
        keep = ratio_rule(frame); flagged = ~keep
        rows.append(dict(origin=k, frame=label, n=len(frame), ratio_flagged=int(flagged.sum()), rpm4_flagged=int(frame.out.sum()),
                         both=int((flagged & frame.out.values).sum()), only_ratio=int((flagged & ~frame.out.values).sum()),
                         only_rpm4=int((~flagged & frame.out.values).sum())))
keep = ratio_rule(M); fl = ~keep
rows.append(dict(origin="ALL_48000 (B1 on all rows)", frame="diagnostic", n=len(M), ratio_flagged=int(fl.sum()), rpm4_flagged=int(M.out.sum()),
                 both=int((fl & M.out.values).sum()), only_ratio=int((fl & ~M.out.values).sum()), only_rpm4=int((~fl & M.out.values).sum())))
save(pd.DataFrame(rows), "p1_ratio_rule_agreement")
