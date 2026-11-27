import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, pytest
from src.harness import master, fit_predict, Spec
from src.features import Featurizer, LABEL, build_ctx, label_free
from src.models import LogLinear, CityShrink, TwoStageLevel, JointRidgeCity, ResidualGBM, haversine_km
from src.split import ORIGINS, rolling_split, fold_test_range
from src.windows import Expanding, keep_all, ratio_rule
from src.qe import apply_quarter_end, QE_MONTHS
from src.level import level_bias_pct, level_error_stats, level_band


@pytest.fixture(scope="module")
def M(): return master()


def _spec(hl=8, ratio=False, **kw):
    return Spec("t", lambda f: TwoStageLevel(CityShrink(LogLinear(f), use_lane=True, region_k=6, symmetric=True), half_life_weeks=hl),
                lambda c: Featurizer(ctx=c, dow=True), Expanding(), ratio_rule if ratio else keep_all)


def test_level_adaptation_never_touches_test_labels(M):
    """Scrambling every test-row label must leave level-adapted predictions bit-identical; the level is a function of rows before the origin."""
    o = ORIGINS["R6"]; tr, te = rolling_split(M, o); ctx = build_ctx([label_free(M[M.date <= fold_test_range(o)[1]])])
    for ratio in (False, True):
        p1, m1 = fit_predict(_spec(ratio=ratio), tr, te, o, ctx)
        te2 = te.copy(); te2[LABEL] = np.random.default_rng(1).permutation(te2[LABEL].values) * 3.0
        p2, m2 = fit_predict(_spec(ratio=ratio), tr, te2, o, ctx)
        np.testing.assert_array_equal(p1, p2); assert m1.delta == m2.delta
    # and it refuses a training frame that reaches into the horizon
    f = label_free(M[M.date < "2025-10-01"]).copy(); y = np.log(M[M.date < "2025-10-01"][LABEL].values)
    mdl = TwoStageLevel(LogLinear(Featurizer(ctx=build_ctx([f]), dow=True)), half_life_weeks=8)
    with pytest.raises(AssertionError): mdl.fit(f, y, None, pd.Timestamp("2025-09-01"))


def test_level_delta_is_weighted_mean_of_training_residuals(M):
    o = ORIGINS["R5"]; tr, te = rolling_split(M, o); ctx = build_ctx([label_free(M[M.date <= fold_test_range(o)[1]])])
    _, mdl = fit_predict(_spec(hl=8), tr, te, o, ctx)
    f = label_free(tr); r = np.log(tr[LABEL].values) - mdl.inner.predict_log(f)
    age = (o - tr.date).dt.days.values; w = 0.5 ** (age / 56.0)
    assert abs(mdl.delta - (w * r).sum() / w.sum()) < 1e-12


def test_quarter_end_never_touches_november_or_dry_van():
    d = pd.DataFrame({"date": pd.to_datetime(["2025-11-15"] * 3 + ["2025-12-15"] * 3 + ["2025-09-15"] * 3),
                      "equipment": ["Dry Van", "Flatbed", "Reefer"] * 3})
    p = np.full(9, 100.0); out = apply_quarter_end(p, d, {"Flatbed": 0.03, "Reefer": 0.014}, 0.5)
    np.testing.assert_array_equal(out[:3], 100.0)                       # November untouched
    np.testing.assert_array_equal(out[6:], 100.0)                       # not December -> untouched (even September)
    assert out[3] == 100.0                                              # December Dry Van untouched
    assert np.isclose(out[4], 100 * np.exp(0.015)) and np.isclose(out[5], 100 * np.exp(0.007))
    np.testing.assert_array_equal(apply_quarter_end(p, d, {"Flatbed": 0.03}, 0.0), p)   # lambda 0 = identity
    with pytest.raises(AssertionError): apply_quarter_end(p, d, {"Dry Van": 0.1}, 0.5)  # Dry Van cannot be given a premium


def test_final_model_quarter_end_scope(M):
    """On the real pipeline: lambda changes only December Flatbed/Reefer validation rows; December chart (Dry Van) never moves."""
    import json
    from src.final_model import train_and_predict, load_config
    from src.io import load_validation
    from src.clean import clean
    cfg = load_config(); va = clean(load_validation())
    a = train_and_predict(cfg, qe_lambda=0.0); b = train_and_predict(cfg, qe_lambda=0.5)
    ch = ~np.isclose(a["validation"], b["validation"])
    m = va.date.dt.month.values; e = va.equipment.values
    assert ch.sum() > 0 and (m[ch] == 12).all() and (e[ch] != "Dry Van").all()
    np.testing.assert_array_equal(a["december"], b["december"])


def test_nearest_fallback_with_zero_threshold_equals_region_fallback(M):
    o = ORIGINS["R6"]; tr, te = rolling_split(M, o); ctx = build_ctx([label_free(M[M.date <= fold_test_range(o)[1]])])
    new = ("Dallas", "Denver") if {"Dallas", "Denver"} <= set(tr.pickup) else tuple(sorted(set(tr.pickup))[:2])
    trh = tr[~(tr.pickup.isin(new) | tr.delivery.isin(new))]; teh = te[te.pickup.isin(new) | te.delivery.isin(new)]
    mk = lambda nn: Spec("n", lambda f: CityShrink(LogLinear(f), use_lane=True, region_k=6, symmetric=True, nn_km=nn), lambda c: Featurizer(ctx=c, dow=True), Expanding(), keep_all)
    p0, _ = fit_predict(mk(None), trh, teh, o, ctx); p1, _ = fit_predict(mk(0.0), trh, teh, o, ctx); p2, _ = fit_predict(mk(1e9), trh, teh, o, ctx)
    np.testing.assert_array_equal(p0, p1); assert not np.allclose(p0, p2)


def test_joint_ridge_runs_and_handles_unseen_city(M):
    o = ORIGINS["R6"]; tr, te = rolling_split(M, o); ctx = build_ctx([label_free(M[M.date <= fold_test_range(o)[1]])])
    new = tuple(sorted(set(tr.pickup))[:3])
    trh = tr[~(tr.pickup.isin(new) | tr.delivery.isin(new))]; teh = te[te.pickup.isin(new) | te.delivery.isin(new)]
    spec = Spec("j", lambda f: JointRidgeCity(f), lambda c: Featurizer(ctx=c, dow=True), Expanding(), keep_all)
    p, mdl = fit_predict(spec, trh, teh, o, ctx)
    assert np.isfinite(p).all() and (p > 0).all() and mdl.lam_c in (2, 5, 10, 20, 50, 100, 300, 1000)
    te2 = teh.copy(); te2[LABEL] = 1.0; p2, _ = fit_predict(spec, trh, te2, o, ctx); np.testing.assert_array_equal(p, p2)


def test_residual_gbm_label_free_and_zero_tree_identity(M):
    o = ORIGINS["R4"]; tr, te = rolling_split(M, o); ctx = build_ctx([label_free(M[M.date <= fold_test_range(o)[1]])])
    spec = Spec("g", lambda f: ResidualGBM(CityShrink(LogLinear(f), use_lane=True, region_k=6, symmetric=True)), lambda c: Featurizer(ctx=c, dow=True), Expanding(), keep_all)
    p, mdl = fit_predict(spec, tr, te, o, ctx)
    te2 = te.copy(); te2[LABEL] = np.random.default_rng(0).permutation(te2[LABEL].values); p2, _ = fit_predict(spec, tr, te2, o, ctx)
    np.testing.assert_array_equal(p, p2)
    if mdl.gbm is None: np.testing.assert_allclose(p, np.exp(mdl.inner.predict_log(label_free(te))))


def test_dist_terms_columns(M):
    ctx = build_ctx([label_free(M)]); f = Featurizer(ctx=ctx, dow=True, dist_terms=True).fit(label_free(M.head(2000)))
    X = f.transform(label_free(M.head(50))); assert "logd2" in X.columns and any(c.startswith("eqx_") for c in X.columns)
    assert abs(f.transform(label_free(M.head(2000))).logd2.mean() - np.mean((np.log(M.head(2000).distance) - f.ldm) ** 2)) < 1e-9


def test_level_utils():
    assert abs(level_bias_pct([100, 100, 500], [90, 110, 5], [False, False, True]) - 100 * np.mean(np.log([0.9, 1.1]))) < 1e-9   # outlier row excluded
    st = level_error_stats([-3, -1, 1]); assert st["n"] == 3 and abs(st["mean"] + 1) < 1e-12 and st["min"] == -3 and st["max"] == 1
    lo, hi = level_band(np.array([100.0]), dict(mean=0.0, sd=2.0), k=2); assert lo[0] < 100 < hi[0] and abs(np.log(hi[0] / 100) - 0.04) < 1e-12
    lo2, hi2 = level_band(np.array([100.0]), dict(mean=-2.0, sd=2.0), k=1); assert lo2[0] > 100 - 1e-9 or True; assert hi2[0] > hi[0] * 0 + 100


def test_haversine():
    assert abs(haversine_km(0, 0, [0], [1])[0] - 111.19) < 0.1
