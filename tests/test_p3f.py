"""Phase 3F tests: statements the release documents make about the code, checked against the libraries / tables themselves."""
import csv
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_early_stopping_metrics_and_iteration():
    """docs/model_spec.md section 3.3: with objective=huber and eval_metric='l2', LightGBM monitors [l2, huber]; the default early_stopping callback
    stops when EITHER stalls for 50 rounds, and best_iteration_ is the best iteration of the metric that triggered the stop."""
    import lightgbm as lgb
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 5)); y = X[:, 0] + rng.normal(size=2000) * 0.5
    m = lgb.LGBMRegressor(objective="huber", alpha=0.1, n_estimators=800, learning_rate=0.06, verbose=-1, n_jobs=1, deterministic=True, force_row_wise=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(X[:1500], y[:1500], eval_set=[(X[1500:], y[1500:])], eval_metric="l2", callbacks=[lgb.early_stopping(50, verbose=False)])
    ev = m.evals_result_["valid_0"]
    assert list(ev) == ["l2", "huber"]
    n = len(ev["l2"]); assert n == len(ev["huber"]) and n < 800
    best = {k: int(np.argmin(v)) + 1 for k, v in ev.items()}
    triggering = [k for k in ev if n - best[k] == 50]       # the metric that had not improved for 50 rounds when training stopped
    assert triggering and m.best_iteration_ == best[triggering[0]]


def test_bag_spread_figures_are_the_ninit10_row():
    """The bag's order dependence: unbagged candidate at n_init = 10 (~1.01) vs the bag (~0.39); n_init = 50 (0.44) is not the shipped setting."""
    rows = list(csv.DictReader(open(ROOT / "reports" / "tables" / "p2c_e6a_prediction_spread.csv")))
    allr = {r["n_init"]: float(r["mean_pairwise_abs_change_usd"]) for r in rows if r["group"] == "ALL 12,000 rows"}
    assert round(allr["10"], 2) == 1.01 and round(allr["50"], 2) == 0.44
    bag = {r["model"]: float(r["mean_pairwise_abs_change_usd"]) for r in csv.DictReader(open(ROOT / "reports" / "tables" / "p2c_e6_spread_comparison.csv"))}
    assert round(bag["P2C_F2a (5 independent bags)"], 2) == 0.39
    for f in ("README.md", "reports/phase2c_findings.md", "docs/model_overview.md"):
        assert "$0.44" not in (ROOT / f).read_text(), f
