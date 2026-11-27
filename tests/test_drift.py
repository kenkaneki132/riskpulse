import numpy as np
import pytest

from riskpulse.data import FEATURES, generate
from riskpulse.drift import PSI_ALERT, PSI_WARN, DriftMonitor, ks_statistic, psi, status


def test_psi_identical_is_near_zero():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) == pytest.approx(0, abs=1e-9)


def test_psi_same_distribution_small_and_shift_large():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=5000)
    assert psi(ref, rng.normal(size=5000)) < PSI_WARN
    assert psi(ref, rng.normal(loc=1.0, size=5000)) > PSI_ALERT


def test_psi_discrete_uses_one_bin_per_value():
    ref = np.array([0] * 90 + [1] * 10, float)
    live = np.array([0] * 50 + [1] * 50, float)
    expected = (0.5 - 0.9) * np.log(0.5 / 0.9) + (0.5 - 0.1) * np.log(0.5 / 0.1)
    assert psi(ref, live) == pytest.approx(expected, rel=1e-6)


def test_psi_handles_unseen_category():
    ref = np.zeros(100)
    live = np.array([0] * 50 + [2] * 50, float)
    assert np.isfinite(psi(ref, live)) and psi(ref, live) > PSI_ALERT


def test_ks():
    a = np.arange(100, dtype=float)
    assert ks_statistic(a, a) == 0
    assert ks_statistic(a, a + 1000) == 1
    assert 0 < ks_statistic(a, a + 30) < 1


def test_status_thresholds():
    assert status(0.05) == "ok" and status(PSI_WARN) == "warn" and status(PSI_ALERT) == "alert"


def _monitor(window=1000):
    X, _ = generate(5000, seed=0)
    return DriftMonitor(X, np.random.default_rng(0).random(5000) * 0.1, FEATURES, window=window, min_samples=200)


def test_monitor_warms_up_then_reports_ok_on_same_traffic():
    m = _monitor()
    assert m.report()["status"] == "warming_up"
    X, _ = generate(1000, seed=9)
    for x in X:
        m.observe(x, 0.05)
    r = m.report()
    assert r["ready"] and r["features"]["amount"]["status"] == "ok"
    assert r["features"]["txns_last_hour"]["status"] == "ok"


def test_monitor_flags_festival_drift_and_bounds_its_window():
    m = _monitor(window=800)
    X, _ = generate(2000, seed=9, scenario="festival")
    for x in X:
        m.observe(x, 0.2)
    r = m.report()
    assert r["samples"] == 800
    assert r["status"] == "alert"
    assert "txns_last_hour" in r["drifted_features"] and "amount" in r["drifted_features"]
    assert r["drifted_features"][0] in ("txns_last_hour", "amount")   # sorted by PSI, worst first
    assert r["prediction"]["status"] == "alert"                      # 0.2 vs reference scores <= 0.1
