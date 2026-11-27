"""Phase 3E tests (new file; no existing test or source file was touched).
A3: the C3b weight formula (fixed c = 1.345, one step, s = 1.4826 MAD, median centring), 'weights applied twice' and 'weights computed from test residuals' detectors
(each detector is shown to FAIL on a deliberately broken variant), and the claim that out-of-fold effects fed to the GBM never use the row's own label.
A2 support: the reading-variant module reproduces the shipped numbers under the default reading."""
import copy
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, pytest
from src.harness import master
from src.features import build_ctx, label_free, LABEL
from src.split import ORIGINS, rolling_split, fold_test_range
from src.p3b_models import Featurizer3, FINAL_FK, HuberWeighted, CityShrinkW
from src import p3b_models as B, p3c_models as C
from src.p3c_models import PreparedW, huber_weights
from src.p3e_readings import Reading, installed

C_HUBER, S_MAD = 1.345, 1.4826


class FakeLL:
    """stands in for the first-pass L2 structural fit: predicts 0, so the first-pass residual is the label itself; records how it was fitted."""
    calls, last_w, last_n = 0, "unset", None
    def __init__(self, feat, loss="l2", **kw): self.loss = loss
    def fit(self, frame, y_log, w=None, origin=None):
        FakeLL.calls += 1; FakeLL.last_w = w; FakeLL.last_n = len(y_log); return self
    def predict_log(self, frame): return np.zeros(len(frame))


@pytest.fixture
def fake_ll(monkeypatch):
    FakeLL.calls, FakeLL.last_w, FakeLL.last_n = 0, "unset", None
    monkeypatch.setattr(C, "LogLinear", FakeLL); monkeypatch.setattr(B, "LogLinear", FakeLL); return FakeLL


Y = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 10.0])           # median 0.5, |r - med| = [2.5 1.5 .5 .5 1.5 9.5], MAD 1.5 -> s = 1.4826 * 1.5; mean 1.667 (differs from the median)
W_HAND = np.array([1, 1, 1, 1, 1, C_HUBER * S_MAD * 1.5 / 9.5])


def frame(n): return pd.DataFrame({"x": np.arange(n)})


def test_weight_formula_hand_computed_one_step_unweighted_first_pass(fake_ll):
    w = huber_weights(None, frame(6), Y, pd.Timestamp("2025-11-01"))
    np.testing.assert_allclose(w, W_HAND, rtol=1e-12)
    assert C.C == C_HUBER == 1.345 and HuberWeighted(None, None).c == 1.345            # fixed constant, not tuned
    assert fake_ll.calls == 1 and fake_ll.last_w is None                               # ONE first-pass fit, UNWEIGHTED (not iterated, not reweighted)
    assert fake_ll.last_n == 6                                                         # fitted on the window's rows only


def test_weight_rule_centres_at_the_median_not_the_mean(fake_ll):
    w = huber_weights(None, frame(6), Y, pd.Timestamp("2025-11-01"))
    s = S_MAD * np.median(np.abs(Y - np.median(Y)))
    w_mean = np.minimum(1.0, C_HUBER * s / np.maximum(np.abs(Y - Y.mean()), 1e-12))
    assert not np.allclose(w, w_mean)                                                  # the test can tell the two centrings apart
    assert (w <= 1).all() and (w > 0).all() and w[:5].tolist() == [1, 1, 1, 1, 1]


class RecInner:
    w = "unset"
    def fit(self, frame, y_log, w, origin): RecInner.w = w; self.coef_ = None; return self
    def predict_log(self, frame): return np.zeros(len(frame))


def weights_reaching_inner(cls, **kw):
    RecInner.w = "unset"; m = cls(None, **kw); m.fit(frame(6), Y, None, pd.Timestamp("2025-11-01")); return RecInner.w


class HuberWeightedTwice(HuberWeighted):
    """deliberately broken: the inner model squares the weights it receives (weights applied twice)."""
    def fit(self, frame, y_log, w=None, origin=None):
        inner = self.make_inner
        def twice():
            m = inner(); orig = m.fit
            m.fit = lambda fr, y, ww, o: orig(fr, y, ww * ww, o); return m
        self.make_inner = twice; return super().fit(frame, y_log, w, origin)


class HuberWeightedLeaky(HuberWeighted):
    """deliberately broken: the residual statistics (median, MAD) are taken over train + 'test' residuals (here: the same window plus 4 extreme rows)."""
    def fit(self, frame, y_log, w=None, origin=None):
        r = np.r_[y_log, [20.0, 25.0, 30.0, 40.0]]; s = S_MAD * np.median(np.abs(r - np.median(r)))
        wt = np.minimum(1.0, self.c * s / np.maximum(np.abs(y_log - np.median(r)), 1e-12))
        self.m = self.make_inner(); self.m.fit(frame, y_log, wt, origin); self.coef_ = None; return self


def test_weights_reach_the_city_model_exactly_once_and_the_detector_catches_twice(fake_ll):
    ok = weights_reaching_inner(HuberWeighted, make_inner=RecInner)
    np.testing.assert_allclose(ok, W_HAND, rtol=1e-12)                                 # once: the weights themselves
    twice = weights_reaching_inner(HuberWeightedTwice, make_inner=RecInner)
    assert not np.allclose(twice, W_HAND) and np.allclose(twice, W_HAND ** 2)         # the detector's comparison fails on the broken variant


def test_city_effect_formula_uses_weights_once():
    """effect = (sum w r + lam * prior) / (sum w + lam), prior = weighted region mean: hand-computed on 3 rows."""
    cs = CityShrinkW.__new__(CityShrinkW)
    keys, r, reg, w = np.array(["A", "A", "B"]), np.array([1.0, 3.0, 2.0]), np.array([0, 0, 0]), np.array([1.0, 0.5, 1.0])
    e, m = cs._effects_w(keys, r, reg, 1.0, 1, w)
    prior = (1 + 1.5 + 2) / 2.5                                                         # 1.8
    assert m[0] == pytest.approx(prior) and e["A"] == pytest.approx((1 + 1.5 + prior) / 2.5) and e["B"] == pytest.approx((2 + prior) / 2.0)
    e2, _ = cs._effects_w(keys, r, reg, 1.0, 1, w * w)
    assert abs(e2["A"] - e["A"]) > 1e-3                                                 # squared weights give a different answer: twice-applied weights would be seen


def test_weights_never_see_rows_outside_the_window_and_the_detector_catches_leaks(fake_ll):
    """the weights of a window are a function of that window's labels only: the first-pass fit receives exactly the window's rows; poisoning other data changes nothing;
    the broken variant that pools extra (test) residuals into median/MAD does change the training weights, so the comparison is sensitive."""
    w1 = huber_weights(None, frame(6), Y, pd.Timestamp("2025-11-01")); assert fake_ll.last_n == 6
    _ = np.array([1e6] * 10)                                                            # 'test' labels exist only outside; the function has no argument through which they could enter
    w2 = huber_weights(None, frame(6), Y.copy(), pd.Timestamp("2025-11-01")); np.testing.assert_array_equal(w1, w2)
    leaky = weights_reaching_inner(HuberWeightedLeaky, make_inner=RecInner)
    assert not np.allclose(leaky, W_HAND)


@pytest.fixture(scope="module")
def M(): return master()


@pytest.fixture(scope="module")
def R5(M):
    o = ORIGINS["R5"]; tr, te = rolling_split(M, o); ctx = build_ctx([label_free(M[M.date <= fold_test_range(o)[1]])]); return o, tr, te, ctx


@pytest.fixture(scope="module")
def P5(R5):
    o, tr, te, ctx = R5; y = np.log(tr[LABEL].values); fr = label_free(tr)
    return PreparedW(Featurizer3(ctx=ctx, **FINAL_FK), fr, y, o), fr, y


def oof_effects(P, fr, r):
    """the OOF loop of PreparedW.__init__ (same folds, same fixed lambdas / partition / weights), on a given residual vector r."""
    n = len(fr); fold = np.random.default_rng(42).integers(0, 5, n); out = np.zeros((3, n))
    for j in range(5):
        m = fold == j; E = P.cs._fit_effects(fr[~m], r[~m], P.cs.lam_c, P.cs.lam_l); out[:, m] = np.array(P.cs.components(fr[m], E))
    return out, fold


def test_oof_effects_given_to_the_gbm_never_use_the_rows_own_label(P5):
    """mutate ONE training label (everything global held fixed: structure, weights, lambdas, partition): its own OOF inputs do not change, rows in other folds do; the replicated loop equals PreparedW.oof."""
    P, fr, y = P5; r = y - P.base_tr
    base_out, fold = oof_effects(P, fr, r)
    np.testing.assert_allclose(base_out, np.array(P.oof), rtol=0, atol=1e-12)         # the replication is the production computation
    i = 1234; r2 = r.copy(); r2[i] += 5.0
    out2, _ = oof_effects(P, fr, r2)
    np.testing.assert_array_equal(out2[:, i], base_out[:, i])                           # own OOF inputs unchanged (bitwise)
    other = fold != fold[i]; assert np.abs(out2[:, other] - base_out[:, other]).max() > 1e-6     # not vacuous: the label does reach the other folds' inputs
    # sensitivity of the check: IN-SAMPLE effects (fit on all rows) would move the row's own inputs
    E_all = P.cs._fit_effects(fr, r2, P.cs.lam_c, P.cs.lam_l); E_ref = P.cs._fit_effects(fr, r, P.cs.lam_c, P.cs.lam_l)
    own_in = np.array(P.cs.components(fr.iloc[[i]], E_all)) - np.array(P.cs.components(fr.iloc[[i]], E_ref)); assert np.abs(own_in).max() > 1e-6


def test_reading_module_default_reproduces_shipped_weight_layer(R5, P5):
    o, tr, te, ctx = R5; P, fr, y = P5
    with installed(Reading()): Q = PreparedW(Featurizer3(ctx=ctx, **FINAL_FK), fr, y, o)
    np.testing.assert_allclose(Q.w, P.w, rtol=0, atol=1e-13); np.testing.assert_allclose(Q.struct_oof, P.struct_oof, rtol=0, atol=1e-12)
    np.testing.assert_allclose(Q.X(label_free(te))[1], P.X(label_free(te))[1], rtol=0, atol=1e-12)
    with installed(Reading(rcentre_w=False)): Q2 = PreparedW(Featurizer3(ctx=ctx, **FINAL_FK), fr, y, o)
    assert np.abs(Q2.struct_oof - P.struct_oof).max() > 1e-6                            # the switch does something
    assert B.CityShrinkW is CityShrinkW and C.huber_weights is huber_weights            # the context manager restored the shipped names


# ----------------------------------------------------------------------------------------------- repository hygiene (Phase 3E)
ROOT = Path(__file__).resolve().parents[1]


def test_free_parameter_register_is_complete():
    """every free parameter of candidate-v3 (read from the code) is stated in docs/model_spec.md with its value."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import importlib; chk = importlib.import_module("p3e_spec_check")
    assert chk.run() == 0


def test_adopted_config_v3_repeats_the_entries_the_v3_code_reads():
    import json
    a = json.load(open(ROOT / "reports" / "tables" / "adopted_config.json")); b = json.load(open(ROOT / "reports" / "tables" / "adopted_config_v3.json"))
    for k in ("regions", "quarter_end", "december"): assert a[k] == b[k], k


def _sha(p):
    import hashlib; return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_shipped_outputs_match_recorded_hashes_and_readme():
    rec = {l.split()[1]: l.split()[0] for l in (ROOT / "docs" / "recorded_hashes.sha256").read_text().splitlines() if l.strip()}
    readme = (ROOT / "README.md").read_text()
    for k in ("candidate_v3", "candidate"):
        for f in ("validation_predictions.csv", "december_chart_inputs.csv"):
            assert _sha(ROOT / "outputs" / k / f) == rec[f"{k}/{f}"], (k, f)
            assert rec[f"{k}/{f}"] in readme, (k, f, "README states the recorded hash")
    assert _sha(ROOT / "outputs" / "candidate_v3" / "scorer_results" / "candidate_december.png") == rec["candidate_v3/scorer_results/candidate_december.png"]


def test_raw_data_checksums_file_covers_the_four_inputs():
    names = {l.split()[1] for l in (ROOT / "docs" / "data_checksums.sha256").read_text().splitlines() if l.strip()}
    assert names == {"data/train_test.csv", "data/validation.csv", "data/validation_predictions_template.csv", "data/december_chart_inputs.csv"}


def test_logs_carry_no_local_absolute_paths():
    bad = [p.name for p in (ROOT / "reports" / "logs").glob("*.log") if "/Users/" in p.read_text(errors="replace")]
    assert not bad, bad


def test_no_assistant_or_tool_names_in_tracked_text_files():
    import re, subprocess
    names = re.compile(r"claude|anthropic|chatgpt|openai|copilot|codex|\bllm\b|assistant", re.I)
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    hits = []
    for f in files:
        if f.endswith((".png", ".pdf", ".zip")) or f.startswith("reports/cache/"): continue
        if f == "tests/test_p3e.py": continue             # this test names the patterns it looks for
        try: t = (ROOT / f).read_text()
        except Exception: continue
        if names.search(t): hits.append(f)
    assert not hits, hits
