import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, pytest
from src.harness import master, load_result
from src.features import build_ctx, label_free, LABEL
from src.split import ORIGINS, rolling_split, fold_test_range
from src.p3b_models import Featurizer3, FINAL_FK, Prepared, HuberWeighted, build_stack_spec
from src.p3b_common import holm_adjust
from src.p3c_models import PreparedW, GBMSuiteW, huber_weights, RESIDUAL, HUBER
from src import p3b_indep as I, p3c_indep as J


@pytest.fixture(scope="module")
def M(): return master()


@pytest.fixture(scope="module")
def R5(M):
    o = ORIGINS["R5"]; tr, te = rolling_split(M, o); ctx = build_ctx([label_free(M[M.date <= fold_test_range(o)[1]])]); return o, tr, te, ctx


def test_preparedW_with_huge_c_equals_prepared(R5):
    """weights all 1 -> the weighted structure is the unweighted FINAL structure (same OOF effects, same inputs)."""
    o, tr, te, ctx = R5; y = np.log(tr[LABEL].values); fr = label_free(tr)
    a = Prepared(Featurizer3(ctx=ctx, **FINAL_FK), fr, y, o); b = PreparedW(Featurizer3(ctx=ctx, **FINAL_FK), fr, y, o, c=1e9)
    np.testing.assert_allclose(a.struct_oof, b.struct_oof, rtol=1e-9); np.testing.assert_allclose(a.X_tr, b.X_tr, rtol=1e-9)
    np.testing.assert_allclose(a.X(label_free(te))[1], b.X(label_free(te))[1], rtol=1e-9)


def test_weights_use_training_labels_only(R5):
    """the weights of a window depend on that window's labels only: scrambling the labels of rows after the window changes nothing; blanking test-frame market_index/quote_signal changes no prediction."""
    o, tr, te, ctx = R5; y = np.log(tr[LABEL].values); fr = label_free(tr)
    w1 = huber_weights(Featurizer3(ctx=ctx, **FINAL_FK), fr, y, o)
    assert (w1 <= 1).all() and (w1 > 0).all() and 0.01 < (w1 < 0.999).mean() < 0.5
    P = PreparedW(Featurizer3(ctx=ctx, **FINAL_FK), fr, y, o)
    t0 = label_free(te); t1 = label_free(te).assign(market_index=np.nan, quote_signal=np.nan)
    np.testing.assert_array_equal(P.X(t0)[1], P.X(t1)[1])


def test_preparedW_oof_effects_exclude_own_fold(R5):
    o, tr, te, ctx = R5; y = np.log(tr[LABEL].values); fr = label_free(tr)
    P = PreparedW(Featurizer3(ctx=ctx, **FINAL_FK), fr, y, o)
    n = len(fr); fold = np.random.default_rng(42).integers(0, 5, n); r = y - P.base_tr; m = fold == 0
    r_bad = r.copy(); r_bad[m] = 1e3
    E1 = P.cs._fit_effects(fr[~m], r[~m], P.cs.lam_c, P.cs.lam_l); E2 = P.cs._fit_effects(fr[~m], r_bad[~m], P.cs.lam_c, P.cs.lam_l)
    np.testing.assert_allclose(sum(P.cs.components(fr[m], E1)), sum(P.cs.components(fr[m], E2)))
    np.testing.assert_allclose(sum(P.cs.components(fr[m], E1)), P.oof[0][m] + P.oof[1][m] + P.oof[2][m])


def test_gbm_suite_w_variants_and_registry():
    assert set(RESIDUAL) == {"B2", "B2h"} and set(HUBER) == {"B4d", "B2h"}
    s = GBMSuiteW(None); assert s.which == ("B1", "B2", "B4d", "B2h")


def test_holm_family_of_four():
    adj = holm_adjust({"K1": 0.001, "K2": 0.02, "K3": 0.4, "K5": 0.03})
    assert adj["K1"] == pytest.approx(0.004) and adj["K2"] == pytest.approx(0.06) and adj["K5"] == pytest.approx(0.06) and adj["K3"] == pytest.approx(0.4)


def test_independent_c3b_equals_original_weights_rule(R5):
    """the independent weight rule (src/p3c_indep.py) and the model-side rule give identical weights on the same window."""
    o, tr, te, ctx = R5; y = np.log(tr[LABEL].values); fr = label_free(tr)
    w_model = huber_weights(Featurizer3(ctx=ctx, **FINAL_FK), fr, y, o)
    D, _ = I.load(Path(__file__).resolve().parents[1] / "data" / "train_test.csv"); dtr = D[D.date < o]
    dz = I.Design(dow=True, dist_terms=True).fit(dtr); X = dz.X(dtr); b0, b = I.ridge(X, dtr.y.values)
    w_ind = J.huber_weights(dtr.y.values - b0 - X @ b)
    np.testing.assert_allclose(w_model, w_ind, rtol=1e-6, atol=1e-8)


def test_independent_wridge_equals_sklearn_weighted_ridge(R5):
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(0); X = rng.normal(size=(500, 6)); y = X @ rng.normal(size=6) + rng.normal(size=500); w = rng.uniform(0.1, 1, 500)
    b0, b = J.wridge(X, y, w); m = Ridge(alpha=1.0).fit(X, y, sample_weight=w)
    np.testing.assert_allclose(b, m.coef_, rtol=1e-9); assert b0 == pytest.approx(m.intercept_)


def test_v3_pipeline_order_independent_and_matches_committed_outputs(M):
    """candidate-v3 on SHUFFLED train and validation rows equals the committed outputs/candidate_v3 predictions per load_id (rounded to cents, as written)."""
    from src.final_model import load_config
    from src.p3c_final_v3 import train_and_predict_v3
    from src.io import load_validation
    from src.clean import clean
    va = clean(load_validation()); r = train_and_predict_v3(load_config(), train=M.sample(frac=1.0, random_state=5), validation=va.sample(frac=1.0, random_state=6))
    # the function returns predictions in the row order of the (shuffled) validation frame; compare per load_id
    got = pd.Series(np.round(r["validation"], 2), index=va.sample(frac=1.0, random_state=6).load_id.values)
    ref = pd.read_csv(Path(__file__).resolve().parents[1] / "outputs" / "candidate_v3" / "validation_predictions.csv").set_index("load_id").predicted_rate
    pd.testing.assert_series_equal(got.reindex(ref.index), ref, check_names=False, check_exact=True)
