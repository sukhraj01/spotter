import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, pytest
from sklearn.metrics import adjusted_rand_score
from src.harness import master, fit_predict
from src.features import Featurizer, LABEL, SPLINE_Q, build_ctx, label_free, ns_basis
from src.regions import CANONICAL, LEGACY, city_table, fit_regions
from src.split import ORIGINS, rolling_split, fold_test_range
from src.final_model import build_spec, load_config, train_and_predict
from src.clean import clean
from src.io import load_validation


@pytest.fixture(scope="module")
def M(): return master()


def _labels(km, df):
    c = city_table(df).sort_values("c")
    return km.predict(c[["lat", "lon"]].values)


def test_canonical_partition_is_row_order_independent(M):
    """F1 sorts cities itself: any shuffle of the rows gives the identical partition (centroids bit-identical)."""
    base = fit_regions(M, 6, **CANONICAL)
    for i in range(3):
        sh = fit_regions(M.sample(frac=1.0, random_state=i), 6, **CANONICAL)
        np.testing.assert_array_equal(base.cluster_centers_, sh.cluster_centers_)
    # the random-order recipe used by the bagged members is also a function of (cities, order_seed) only
    rec = dict(mode="random", n_init=10, seed=3, order_seed=3)
    a = fit_regions(M, 6, **rec); b = fit_regions(M.sample(frac=1.0, random_state=9), 6, **rec)
    np.testing.assert_array_equal(a.cluster_centers_, b.cluster_centers_)


def test_legacy_partition_really_depends_on_order(M):
    """The canary: the Phase 1 recipe (appearance order) is NOT order independent, so the test above can fail."""
    ref = _labels(fit_regions(M, 6, **LEGACY), M)
    aris = [adjusted_rand_score(ref, _labels(fit_regions(M.sample(frac=1.0, random_state=i), 6, **LEGACY), M)) for i in range(6)]
    assert min(aris) < 1.0


def test_final_model_predictions_are_row_order_invariant(M):
    """End to end (the adopted configuration, i.e. the region recipe that is in adopted_config.json): shuffling the training rows
    changes no prediction beyond float summation order."""
    cfg = load_config(); o = ORIGINS["R5"]; tr, te = rolling_split(M, o); ctx = build_ctx([label_free(M[M.date <= fold_test_range(o)[1]])])
    spec = build_spec(cfg)
    p1, _ = fit_predict(spec, tr, te, o, ctx)
    p2, _ = fit_predict(spec, tr.sample(frac=1.0, random_state=11), te, o, ctx)
    np.testing.assert_allclose(p1, p2, rtol=1e-9)


@pytest.fixture(scope="module")
def qe_runs():
    cfg = load_config(); return train_and_predict(cfg, qe_lambda=0.0), train_and_predict(cfg, qe_lambda=0.5)


def test_quarter_end_changes_only_december_flatbed_reefer(qe_runs):
    a, b = qe_runs; va = clean(load_validation())
    m, e = va.date.dt.month.values, va.equipment.values
    ch = ~np.isclose(a["validation"], b["validation"], rtol=0, atol=1e-12)
    assert ch.sum() > 0
    assert (m[ch] == 12).all() and np.isin(e[ch], ["Flatbed", "Reefer"]).all()
    # and every December Flatbed/Reefer row did move, by exactly exp(0.5 * premium)
    sel = (m == 12) & np.isin(e, ["Flatbed", "Reefer"]); assert ch[sel].all()
    for name, mask in (("November", m == 11), ("Dry Van", e == "Dry Van")):
        np.testing.assert_array_equal(a["validation"][mask], b["validation"][mask], err_msg=name)
    np.testing.assert_array_equal(a["december"], b["december"])                      # the chart rows (Dry Van) never move


def test_structure_terms_use_training_window_statistics_only(M):
    o = ORIGINS["R5"]; tr, te = rolling_split(M, o); ctx = build_ctx([label_free(M[M.date <= fold_test_range(o)[1]])])
    kw = dict(dow=True, spline="S1b", reg_equip=dict(k=6, **CANONICAL), dow_equip=True, w_equip=True)
    f = Featurizer(ctx=ctx, **kw).fit(label_free(tr))
    knots0 = f.knots.copy(); centers0 = f.km_eq.cluster_centers_.copy(); wm, ws, ldm = f.wmean, f.wstd, f.ldm
    np.testing.assert_allclose(f.knots, np.quantile(np.log(tr.distance.values), SPLINE_Q))            # knots = training-window quantiles
    assert not np.allclose(f.knots, np.quantile(np.log(pd.concat([tr, te]).distance.values), SPLINE_Q), rtol=0, atol=1e-12)  # a leak would be visible
    X = f.transform(label_free(te))
    np.testing.assert_array_equal(f.knots, knots0); np.testing.assert_array_equal(f.km_eq.cluster_centers_, centers0)
    assert (f.wmean, f.wstd, f.ldm) == (wm, ws, ldm)                                                   # transform never refits anything
    np.testing.assert_array_equal(f.transform(label_free(te.iloc[:200])).values, X.iloc[:200].values)   # row-wise: no test-frame statistic enters
    # structure of the added columns: 6 regions x {Flatbed, Reefer} (Dry Van = reference), 6 dow x 2, 2 weight terms, 3 spline terms, 2 eq x logd
    cols = list(X.columns)
    assert sum(c.startswith("rq") for c in cols) == 12 and sum(c.startswith("dow") and "x" in c for c in cols) == 12
    assert sum(c.startswith("wx_") for c in cols) == 2 and sum(c.startswith("ns") for c in cols) == 3 and sum(c.startswith("eqx_") for c in cols) == 2
    assert not any("Dry Van" in c for c in cols)


def test_structure_pipeline_ignores_test_labels(M):
    from src.models import CityShrink, LogLinear
    from src.harness import Spec
    from src.windows import Expanding, keep_all
    o = ORIGINS["R6"]; tr, te = rolling_split(M, o); ctx = build_ctx([label_free(M[M.date <= fold_test_range(o)[1]])])
    kw = dict(dow=True, spline="S1a", reg_equip=dict(k=6, **CANONICAL), dow_equip=True, w_equip=True)
    spec = Spec("s", lambda f: CityShrink(LogLinear(f), use_lane=True, region_k=6, symmetric=True, regions=CANONICAL),
                lambda c: Featurizer(ctx=c, **kw), Expanding(), keep_all)
    p1, _ = fit_predict(spec, tr, te, o, ctx)
    te2 = te.copy(); te2[LABEL] = np.random.default_rng(5).permutation(te2[LABEL].values) * 2.0
    p2, _ = fit_predict(spec, tr, te2, o, ctx)
    np.testing.assert_array_equal(p1, p2)


def test_natural_spline_basis_properties():
    t = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert np.allclose(ns_basis(np.array([0.2, 0.9, 1.0]), t), 0.0)                    # zero left of the first knot
    x = np.array([5.5, 6.5, 7.5]); B = ns_basis(x, t)
    assert np.allclose(B[0] - 2 * B[1] + B[2], 0.0, atol=1e-9)                          # linear right of the last knot (natural)
    assert B.shape == (3, 3)
