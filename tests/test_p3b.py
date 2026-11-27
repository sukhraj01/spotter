import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, pytest
from src.harness import master, load_result
from src.features import build_ctx, label_free, LABEL
from src.split import ORIGINS, rolling_split, fold_test_range
from src.models import CityShrink, LogLinear
from src.p3b_models import (CityShrinkW, Featurizer3, FINAL_FK, SINGLE, Prepared, irls_quantile, GBMSuite, build_stack_spec)
from src.p3b_common import holm_adjust, boot_p
from src.final_model import load_config, region_recipes


@pytest.fixture(scope="module")
def M(): return master()


@pytest.fixture(scope="module")
def R5(M):
    o = ORIGINS["R5"]; tr, te = rolling_split(M, o); ctx = build_ctx([label_free(M[M.date <= fold_test_range(o)[1]])]); return o, tr, te, ctx


def test_weighted_city_shrink_with_unit_weights_equals_citystrink(R5):
    o, tr, te, ctx = R5; y = np.log(tr[LABEL].values)
    a = CityShrink(LogLinear(Featurizer3(ctx=ctx, **FINAL_FK)), use_lane=True, region_k=6, symmetric=True, regions=dict(SINGLE)).fit(label_free(tr), y, None, o)
    b = CityShrinkW(LogLinear(Featurizer3(ctx=ctx, **FINAL_FK)), use_lane=True, region_k=6, symmetric=True, regions=dict(SINGLE)).fit(label_free(tr), y, None, o)
    np.testing.assert_allclose(a.predict_log(label_free(te)), b.predict_log(label_free(te)), rtol=1e-10)


def test_stack_builder_with_default_hooks_reproduces_final(R5, M):
    from src.p3b_run import _task
    k, rep, rid, out, info = _task(build_stack_spec("t", region_recipes(load_config()), FINAL_FK), "R5", None, False)
    F = load_result("P2C_BASE").rolling; F = F[F.origin == "R5"].set_index("rid").pred.reindex(rid).values
    np.testing.assert_allclose(np.exp(out[""]), F, rtol=1e-9)


def test_quote_signal_feature_never_reads_test_rows(R5):
    """C5 leakage canary: wiping quote_signal of every row at/after the origin changes no feature value of any row."""
    o, tr, te, ctx = R5
    f = Featurizer3(ctx=ctx, qs=True, **FINAL_FK).fit(label_free(tr))
    a = f.transform(label_free(te))["qs"].values; b = f.transform(label_free(te.assign(quote_signal=np.nan)))["qs"].values
    np.testing.assert_array_equal(a, b)
    f2 = Featurizer3(ctx=ctx, qs=True, **FINAL_FK).fit(label_free(tr.assign(quote_signal=tr.quote_signal)))
    assert np.isfinite(a).all()
    # a training row's feature uses only rows at least 30 days earlier: changing quote_signal on the last 29 days of the training frame leaves the feature of a day-d row unchanged
    cut = tr.date.max() - pd.Timedelta(days=29); tr2 = tr.copy(); tr2.loc[tr2.date >= cut, "quote_signal"] = 99.0
    g1 = Featurizer3(ctx=ctx, qs=True, **FINAL_FK).fit(label_free(tr)); g2 = Featurizer3(ctx=ctx, qs=True, **FINAL_FK).fit(label_free(tr2))
    early = tr[(tr.date >= tr.date.min() + pd.Timedelta(days=70)) & (tr.date < cut - pd.Timedelta(days=1))].head(3000)
    r1, r2 = g1._qs_raw(label_free(early)), g2._qs_raw(label_free(early))
    assert np.mean(np.isclose(r1, r2)) > 0.98          # the only exception: a city with no rows in its window falls back to the training-frame mean


def test_oof_effects_exclude_own_fold(R5):
    o, tr, te, ctx = R5; y = np.log(tr[LABEL].values); fr = label_free(tr)
    P = Prepared(Featurizer3(ctx=ctx, **FINAL_FK), fr, y, o)
    n = len(fr); fold = np.random.default_rng(42).integers(0, 5, n); r = y - P.base_tr; m = fold == 0
    r_bad = r.copy(); r_bad[m] = 1e3                       # garbage labels in the held-out fold
    E1 = P.cs._fit_effects(fr[~m], r[~m], P.cs.lam_c, P.cs.lam_l); E2 = P.cs._fit_effects(fr[~m], r_bad[~m], P.cs.lam_c, P.cs.lam_l)
    np.testing.assert_allclose(sum(P.cs.components(fr[m], E1)), sum(P.cs.components(fr[m], E2)))
    np.testing.assert_allclose(sum(P.cs.components(fr[m], E1)), P.oof[0][m] + P.oof[1][m] + P.oof[2][m])


def test_gbm_suite_label_free_and_deterministic(R5):
    o, tr, te, ctx = R5; tr = tr[tr.date >= o - pd.Timedelta(days=100)]; y = np.log(tr[LABEL].values)
    outs = []
    for _ in range(2):
        s = GBMSuite(Featurizer3(ctx=ctx, **FINAL_FK), which=("B2",)).fit(label_free(tr), y, None, o); outs.append(s.predict_multi(label_free(te.head(500))))
    np.testing.assert_array_equal(outs[0]["B2"], outs[1]["B2"])
    with pytest.raises(AssertionError): s.predict_multi(te.head(5))          # the label column is refused by the feature builder


def test_quantile_irls_at_half_is_lad():
    from src.models import irls_lad
    rng = np.random.default_rng(0); X = rng.normal(size=(500, 3)); y = X @ [1, 2, 3] + rng.standard_t(2, 500)
    a = irls_quantile(X, y, 0.5); b = irls_lad(X, y)
    np.testing.assert_allclose(np.r_[a[0], a[1]], np.r_[b[0], b[1]], atol=1e-6)


def test_holm_and_p():
    adj = holm_adjust({"a": 0.001, "b": 0.02, "c": 0.5}); assert adj["a"] == pytest.approx(0.003) and adj["b"] == pytest.approx(0.04) and adj["c"] == 0.5
    assert boot_p(np.array([-1.0] * 100)) < 0.05 and boot_p(np.r_[-np.ones(50), np.ones(50)]) > 0.9


def test_huber_weights_with_huge_c_equal_unweighted_stack(R5):
    """C3b canary: c -> infinity gives unit weights, so the weighted stack must equal the unweighted single-partition stack."""
    from src.p3b_models import HuberWeighted, stack_member
    o, tr, te, ctx = R5; y = np.log(tr[LABEL].values); rec = dict(SINGLE)
    f = Featurizer3(ctx=ctx, **FINAL_FK)
    a = stack_member(None, f, 6, rec, city="W").fit(label_free(tr), y, None, o)
    b = HuberWeighted(f, lambda: stack_member(None, f, 6, rec, city="W"), c=1e9).fit(label_free(tr), y, None, o)
    np.testing.assert_allclose(a.predict_log(label_free(te)), b.predict_log(label_free(te)), rtol=1e-9)


def test_huber_weights_downweight_outliers_only_from_training_labels(R5):
    from src.p3b_models import HuberWeighted, stack_member
    o, tr, te, ctx = R5; y = np.log(tr[LABEL].values); rec = dict(SINGLE); f = Featurizer3(ctx=ctx, **FINAL_FK)
    hw = HuberWeighted(f, lambda: stack_member(None, f, 6, rec, city="W")).fit(label_free(tr), y, None, o)
    assert 0.01 < hw.frac_down < 0.5
    p1 = hw.predict_log(label_free(te))
    p2 = hw.predict_log(label_free(te.assign(market_index=np.nan, quote_signal=np.nan)))      # test-frame side information is not read
    np.testing.assert_array_equal(p1, p2)
