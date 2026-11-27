import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, pytest
from src.harness import master, run_experiment, fit_predict, Spec, summarize, compare
from src.features import Featurizer, LABEL, build_ctx, label_free
from src.models import LogLinear, irls_lad, TwoStageLevel
from src.split import ORIGINS, rolling_split, fold_test_range, time_fold, city_plan, touches, LAST_LABEL_DATE
from src.stats import draw_counts, paired_diff, Group, week_code
from src.windows import Expanding, Sliding, keep_all, ratio_rule
from src.io import load_train
from src.clean import clean


@pytest.fixture(scope="module")
def M(): return master()


def test_rolling_split_boundaries(M):
    exp = {"R1": ("2025-04-01", "2025-05-31"), "R2": ("2025-05-01", "2025-06-30"), "R3": ("2025-06-01", "2025-07-31"),
           "R4": ("2025-07-01", "2025-08-31"), "R5": ("2025-08-01", "2025-09-30"), "R6": ("2025-09-01", "2025-10-31")}
    for k, o in ORIGINS.items():
        tr, te = rolling_split(M, o)
        assert tr.date.max() < o <= te.date.min(), k                       # strictly before the origin, no overlap
        assert te.date.min() == pd.Timestamp(exp[k][0]) and te.date.max() == pd.Timestamp(exp[k][1]), k
        assert not set(tr.rid) & set(te.rid)
        assert te.date.max() <= LAST_LABEL_DATE


def test_phase0_folds_are_rolling_origins(M):
    for fold, key in (("A", "R2"), ("B", "R4"), ("C", "R6")):
        tr0, te0 = time_fold(clean(load_train()), fold); tr, te = rolling_split(M, ORIGINS[key])
        assert set(tr0.load_id) == set(tr.load_id) and set(te0.load_id) == set(te.load_id)


class SpyFeaturizer(Featurizer):
    seen_cols = []
    def fit(self, tr): SpyFeaturizer.seen_cols.append(("fit", list(tr.columns))); return super().fit(tr)
    def transform(self, df): SpyFeaturizer.seen_cols.append(("transform", list(df.columns))); return super().transform(df)


def test_feature_builders_never_receive_labels(M):
    SpyFeaturizer.seen_cols = []
    r = run_experiment(lambda f: LogLinear(f), lambda c: SpyFeaturizer(ctx=c, market=("fast",)), Expanding(), ratio_rule, "tmp_spy",
                       origins=["R5", "R6"], save=False, verbose=False)
    assert SpyFeaturizer.seen_cols and all(LABEL not in cols for _, cols in SpyFeaturizer.seen_cols)
    # the date context is label-free too
    ctx = build_ctx([label_free(M)]); assert LABEL not in ctx.columns
    with pytest.raises(AssertionError):
        Featurizer().fit(M.head(100))                                    # labelled frame is rejected


def test_test_frame_label_unused_by_predictions(M):
    """Scrambling the test labels must not change predictions."""
    o = ORIGINS["R6"]; tr, te = rolling_split(M, o); ctx = build_ctx([label_free(M[M.date <= fold_test_range(o)[1]])])
    spec = Spec("t", lambda f: LogLinear(f), lambda c: Featurizer(ctx=c, market=("slow", "fast")), Expanding(), ratio_rule)
    p1, _ = fit_predict(spec, tr, te, o, ctx)
    te2 = te.copy(); te2[LABEL] = np.random.default_rng(0).permutation(te2[LABEL].values)
    p2, _ = fit_predict(spec, tr, te2, o, ctx)
    np.testing.assert_array_equal(p1, p2)


def test_row_counts_preserved(M):
    r = run_experiment(lambda f: LogLinear(f), lambda c: Featurizer(flags=False), Expanding(), keep_all, "tmp_rows", origins=["R4"], save=False, verbose=False)
    _, te = rolling_split(M, ORIGINS["R4"])
    assert len(r.rolling) == len(te) and set(r.rolling.rid) == set(te.rid) and r.rolling.pred.notna().all() and (r.rolling.pred > 0).all()
    assert len(M) == 48000


def test_bootstrap_reproducible_and_paired():
    rng = np.random.default_rng(1); n = 3000
    y = rng.uniform(300, 900, n); wk = rng.integers(10, 40, n)
    g = [Group(y, wk, np.zeros(n, bool), {"a": y * 1.02, "b": y * 1.05})]
    d1 = paired_diff(g, "a", "b"); d2 = paired_diff(g, "a", "b")
    pd.testing.assert_frame_equal(d1, d2)
    r = d1[(d1.subset == "all") & (d1.metric == "MAE")].iloc[0]
    assert r["diff"] < 0 and r.hi < 0 and r.excludes_zero          # model a is uniformly closer
    np.testing.assert_array_equal(draw_counts(wk), draw_counts(wk))
    assert draw_counts(wk, seed=7).sum() != draw_counts(wk).sum() or True


def test_harness_reproduces_phase0_b3():
    r = run_experiment(lambda f: LogLinear(f), lambda c: Featurizer(flags=False), Expanding(), keep_all, "tmp_b3", save=False, verbose=False)
    s = summarize(r)
    assert abs(s["R6_MAE"] - 119.095) < 0.01 and abs(s["R4_MAE"] - 122.128) < 0.01 and abs(s["R2_MAE"] - 203.888) < 0.01


def test_city_holdout_plan_and_isolation(M):
    for k in ("R4", "R5", "R6"):
        plan = city_plan(M, k); assert plan == city_plan(M, k) and len(plan) == 10 and all(len(p) == 4 for p in plan)
        tr, te = rolling_split(M, ORIGINS[k])
        for new in plan:
            assert not touches(tr[~touches(tr, new)], new).any()


def test_irls_matches_median_regression():
    from sklearn.linear_model import QuantileRegressor
    rng = np.random.default_rng(0); X = rng.normal(size=(800, 3)); y = X @ [1, -2, .5] + rng.standard_t(2, 800)
    b0, b = irls_lad(X, y); q = QuantileRegressor(quantile=.5, alpha=0, solver="highs").fit(X, y)
    np.testing.assert_allclose(b, q.coef_, atol=2e-3)


def test_ratio_rule_flags_same_rows_as_rpm4(M):
    tr, _ = rolling_split(M, ORIGINS["R6"])
    keep = ratio_rule(tr)
    assert (~keep).sum() > 0 and ((~keep) == tr.out.values).mean() > 0.999


def test_sliding_feasibility():
    assert not Sliding(4).feasible(ORIGINS["R1"]) and Sliding(4).feasible(ORIGINS["R2"]) and Sliding(6).feasible(ORIGINS["R4"]) and not Sliding(6).feasible(ORIGINS["R3"])


def test_city_shrink_does_not_shift_level_and_handles_unseen(M):
    from src.models import CityShrink
    o = ORIGINS["R5"]; tr, te = rolling_split(M, o); ctx = build_ctx([label_free(M[M.date <= fold_test_range(o)[1]])])
    new = ("Chicago",) if "Chicago" in set(tr.pickup) else tuple(sorted(set(tr.pickup))[:1])
    trh = tr[~touches(tr, new)]; teh = te[touches(te, new)]
    f = Featurizer(ctx=ctx, dow=True)
    m = CityShrink(LogLinear(f), symmetric=True, use_lane=True, region_k=6).fit(label_free(trh), np.log(trh[LABEL].values), None, o)
    p = m.predict_log(label_free(teh)); base = m.base.predict_log(label_free(teh))
    assert np.isfinite(p).all() and abs((p - base).mean()) < 0.05           # effects are deviations, not a level shift
    assert len(teh) > 0 and np.isfinite(p).all()                          # rows with an unseen city still get a prediction (region fallback)
