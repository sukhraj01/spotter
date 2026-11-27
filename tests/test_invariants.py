import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, pytest
from src.io import *; from src.clean import clean, FLAGS; from src.split import *; from src.baselines import *; from src.metrics import *

@pytest.fixture(scope="module")
def train(): return load_train()
@pytest.fixture(scope="module")
def val(): return load_validation()

def test_clean_preserves_rows_and_raw_columns(train, val):
    for df in (train, val):
        c = clean(df); assert len(c) == len(df)
        pd.testing.assert_series_equal(c.weight, df.weight); pd.testing.assert_series_equal(c.market_index, df.market_index)
        assert set(FLAGS) <= set(c.columns) and (c.weight_abs.dropna() >= 0).all()

def test_clean_does_not_mutate_input(train):
    cols = list(train.columns); clean(train); assert list(train.columns) == cols

def test_time_folds_no_date_overlap_and_ordered(train):
    for k, (tr, te) in time_folds(train).items():
        assert tr.date.max() < te.date.min(), k
        assert not set(tr.load_id) & set(te.load_id)
        assert len(tr) > 0 and len(te) > 0

def test_fold_c_ends_at_oct31(train):
    tr, te = time_fold(train, "C"); assert te.date.max() == pd.Timestamp("2025-10-31") and te.date.min() == pd.Timestamp("2025-09-01")

def test_random_folds_partition(train):
    f = random_folds(train); ids = np.concatenate([te.load_id.values for _, te in f.values()])
    assert len(ids) == len(set(ids)) == len(train)

def test_unseen_lane_validation_share(train, val):
    assert abs(unseen_lane_share(train, val) - 0.1217) < 0.001

def test_baselines_positive_finite(train, val):
    tr, te = time_fold(clean(train), "C")
    for B in all_baselines():
        p = B.fit(tr).predict(te); assert np.isfinite(p).all() and (p > 0).all(), B.name

def test_metrics_excl_outliers_subset():
    y = np.array([100., 200., 5000.]); d = np.array([100., 100., 100.]); p = np.array([110., 190., 400.])
    m = metrics_both(y, p, d); assert m["all"]["n"] == 3 and m["excl_outliers"]["n"] == 2

OUT = Path(__file__).resolve().parents[1] / "outputs"
@pytest.mark.skipif(not (OUT / "validation_predictions.csv").exists(), reason="run scripts/tracer.py first")
def test_outputs_valid():
    p = pd.read_csv(OUT / "validation_predictions.csv"); t = load_template()
    assert list(p.columns) == ["load_id", "predicted_rate"] and len(p) == 12000
    assert list(p.load_id) == list(t.load_id)
    assert np.isfinite(p.predicted_rate).all() and (p.predicted_rate > 0).all()
    d = pd.read_csv(OUT / "december_chart_inputs.csv"); assert len(d) == 31 and list(d.columns) == list(load_december().columns)
    assert np.isfinite(d.predicted_rate).all() and (d.predicted_rate > 0).all()
