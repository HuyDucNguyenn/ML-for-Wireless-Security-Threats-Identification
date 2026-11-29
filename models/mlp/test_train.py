import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import train
from shared.config import NORMAL_INDEX


def test_select_training_rows_caps_and_subsamples_normal():
    train.CAP_PER_CLASS = 100
    y = np.concatenate([np.full(1000, NORMAL_INDEX), np.full(500, 1), np.full(30, 2)])
    rows = train.select_training_rows(y, np.random.default_rng(0))
    kept = y[rows]
    assert (kept == 1).sum() == 100
    assert (kept == 2).sum() == 30
    assert 50 < (kept == NORMAL_INDEX).sum() <= 100


def test_oversample_lifts_small_classes_only():
    X = np.arange(40, dtype=np.float32).reshape(20, 2)
    y = np.array([0] * 15 + [1] * 5)
    X2, y2 = train.oversample(X, y, 10, np.random.default_rng(0))
    assert (y2 == 0).sum() == 15
    assert (y2 == 1).sum() == 10
    assert len(X2) == len(y2)


def test_pipeline_pickles_and_predicts_proba(tmp_path):
    import joblib

    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 6)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int)
    params = {"hidden_layer_sizes": [8], "alpha": 1e-4, "learning_rate_init": 1e-2}
    model = train.build_pipeline(params).fit(X, y)
    joblib.dump(model, tmp_path / "m.joblib", compress=3)
    loaded = joblib.load(tmp_path / "m.joblib")
    X[0, 0] = 1e30
    assert loaded.predict_proba(X).shape == (300, 2)
    assert np.isfinite(loaded.predict_proba(X)).all()
