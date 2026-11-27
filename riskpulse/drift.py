"""Data drift detection: Population Stability Index, two-sample Kolmogorov-Smirnov, and a rolling monitor."""

from __future__ import annotations

from collections import deque

import numpy as np

PSI_WARN, PSI_ALERT = 0.10, 0.25          # common industry thresholds (credit-risk practice)


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    """PSI = Σ (a − e)·ln(a / e) over quantile bins of the reference distribution.
    Discrete features with few unique values get one bin per value."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    uniq = np.unique(expected)
    if len(uniq) <= bins:
        cats = np.union1d(uniq, np.unique(actual))
        e = np.array([(expected == c).mean() for c in cats])
        a = np.array([(actual == c).mean() for c in cats])
    else:
        edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        e = np.histogram(expected, edges)[0] / len(expected)
        a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample KS statistic: max distance between the empirical CDFs."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / len(a)
    cdf_b = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def status(value: float) -> str:
    return "alert" if value >= PSI_ALERT else "warn" if value >= PSI_WARN else "ok"


class DriftMonitor:
    """Compares a rolling window of live inputs and scores against the training reference."""

    def __init__(self, reference_X: np.ndarray, reference_scores: np.ndarray, features: list[str], window: int = 2000, min_samples: int = 200):
        self.ref_X, self.ref_scores, self.features = np.asarray(reference_X), np.asarray(reference_scores), features
        self.window, self.min_samples = window, min_samples
        self.X: deque = deque(maxlen=window)
        self.scores: deque = deque(maxlen=window)

    def observe(self, x, score: float) -> None:
        self.X.append(list(x))
        self.scores.append(float(score))

    def report(self) -> dict:
        n = len(self.X)
        if n < self.min_samples:
            return {"samples": n, "ready": False, "features": {}, "prediction": None, "status": "warming_up"}
        live = np.array(self.X)
        feats = {}
        for j, name in enumerate(self.features):
            p = psi(self.ref_X[:, j], live[:, j])
            feats[name] = {"psi": round(p, 4), "ks": round(ks_statistic(self.ref_X[:, j], live[:, j]), 4), "status": status(p)}
        pred_psi = psi(self.ref_scores, np.array(self.scores))
        worst = max([v["psi"] for v in feats.values()] + [pred_psi])
        return {
            "samples": n, "ready": True, "features": feats,
            "prediction": {"psi": round(pred_psi, 4), "status": status(pred_psi), "mean_score": round(float(np.mean(self.scores)), 4)},
            "status": status(worst),
            "drifted_features": sorted([k for k, v in feats.items() if v["status"] != "ok"], key=lambda k: -feats[k]["psi"]),
        }
