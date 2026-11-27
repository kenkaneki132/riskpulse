import numpy as np
import pytest

from riskpulse.data import FEATURES, MERCHANTS, from_record, generate, to_record


def test_shapes_and_ranges():
    X, y = generate(5000, seed=3)
    assert X.shape == (5000, len(FEATURES)) and y.shape == (5000,)
    assert set(np.unique(y)) <= {0, 1}
    col = {f: X[:, i] for i, f in enumerate(FEATURES)}
    assert (col["amount"] > 0).all()
    assert col["hour"].min() >= 0 and col["hour"].max() <= 23
    assert set(np.unique(col["merchant_category"])) <= set(range(len(MERCHANTS)))
    assert set(np.unique(col["new_device"])) <= {0.0, 1.0}


def test_deterministic_per_seed():
    a, b, c = generate(1000, seed=7), generate(1000, seed=7), generate(1000, seed=8)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[0], c[0])


def test_fraud_rate_is_realistic():
    _, y = generate(40000, seed=0)
    assert 0.005 < y.mean() < 0.03


def test_festival_shifts_inputs_and_raises_fraud():
    Xn, yn = generate(30000, seed=1, scenario="normal")
    Xf, yf = generate(30000, seed=1, scenario="festival")
    amount, velocity, device = FEATURES.index("amount"), FEATURES.index("txns_last_hour"), FEATURES.index("new_device")
    assert np.median(Xf[:, amount]) > 1.5 * np.median(Xn[:, amount])
    assert Xf[:, velocity].mean() > 2 * Xn[:, velocity].mean()
    assert Xf[:, device].mean() > 2 * Xn[:, device].mean()
    assert yf.mean() > 2 * yn.mean()          # riskier inputs -> more fraud under the same mechanism


def test_unknown_scenario():
    with pytest.raises(ValueError):
        generate(10, scenario="blackfriday")


def test_record_roundtrip():
    X, _ = generate(50, seed=2)
    for row in X:
        r = to_record(row)
        assert r["merchant_category"] in MERCHANTS
        back = np.array(from_record(r))
        assert np.allclose(back[[0, 3]], row[[0, 3]], atol=0.006)          # amount, distance rounded to cents / 10 m
        assert np.array_equal(back[[1, 2, 4, 5, 7]], row[[1, 2, 4, 5, 7]])  # discrete features are exact
        assert back[6] == np.floor(row[6])                                  # account age in whole days
