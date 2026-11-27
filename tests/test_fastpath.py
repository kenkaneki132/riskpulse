import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from riskpulse.data import FEATURES, generate
from riskpulse.fastpath import PY_ROWS, SMALL_BATCH, CompiledGBDT, compile_model
from riskpulse.pipeline import train


@pytest.fixture(scope="module")
def model():
    X, y = generate(8000, seed=4)
    return train(X, y)


def _messy(n=600, seed=11):
    X, _ = generate(n, seed=seed, scenario="festival")
    X[::7, FEATURES.index("distance_km")] = np.nan                 # missing numeric
    X[::13, FEATURES.index("merchant_category")] = 99              # unseen category
    X[::17, FEATURES.index("merchant_category")] = -1              # negative category
    X[::23, FEATURES.index("merchant_category")] = np.nan          # missing category
    return X


@pytest.mark.parametrize("batch", [1, PY_ROWS, PY_ROWS + 1, SMALL_BATCH])
def test_matches_sklearn_exactly(model, batch):
    fast, X = CompiledGBDT(model), _messy()
    ref = model.predict_proba(X)[:, 1]
    got = np.concatenate([fast.predict_proba(X[i:i + batch])[:, 1] for i in range(0, len(X), batch)])
    assert np.abs(got - ref).max() < 1e-12


def test_numeric_only_model():
    X, y = generate(4000, seed=5)
    m = HistGradientBoostingClassifier(max_iter=40, random_state=0).fit(X, y)    # no categorical features
    fast = CompiledGBDT(m)
    assert fast.perm is None
    np.testing.assert_allclose(fast.predict_proba(X[:200]), m.predict_proba(X[:200]), atol=1e-12)


def test_probabilities_are_well_formed(model):
    p = CompiledGBDT(model).predict_proba(_messy(50))
    assert p.shape == (50, 2) and np.allclose(p.sum(1), 1) and ((p >= 0) & (p <= 1)).all()


def test_rejects_wrong_shape(model):
    with pytest.raises(ValueError):
        CompiledGBDT(model).predict_proba(np.zeros((2, 3)))


def test_compile_model_falls_back_when_check_fails(model, monkeypatch):
    X = _messy(100)
    assert compile_model(model, X) is not None
    monkeypatch.setattr(CompiledGBDT, "decision_function", lambda self, X: np.zeros(len(X)))
    assert compile_model(model, X) is None


def test_compile_model_falls_back_on_unsupported_model():
    from sklearn.dummy import DummyClassifier
    X, y = generate(500, seed=1)
    assert compile_model(DummyClassifier().fit(X, y), X[:10]) is None
