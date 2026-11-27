"""Synthetic card/UPI transactions with a known fraud-generating process.

`scenario="festival"` simulates a sale event: bigger baskets, more late-evening shopping, more first-time
devices and bursts of purchases. The *fraud mechanism stays the same*, so this is covariate drift: inputs
shift and a model trained on normal traffic starts flagging legitimate shoppers.
"""

from __future__ import annotations

import numpy as np

FEATURES = ["amount", "hour", "merchant_category", "distance_km", "new_device", "txns_last_hour", "account_age_days", "foreign"]
MERCHANTS = ["grocery", "fuel", "electronics", "travel", "dining", "fashion", "gaming", "utilities"]


def generate(n: int, seed: int = 0, scenario: str = "normal") -> tuple[np.ndarray, np.ndarray]:
    """Returns (X, y): X has columns FEATURES, y is 1 for fraud."""
    if scenario not in ("normal", "festival"):
        raise ValueError(f"unknown scenario {scenario!r}")
    rng = np.random.default_rng(seed)
    fest = scenario == "festival"

    amount = rng.lognormal(mean=3.6 + (0.55 if fest else 0.0), sigma=1.0, size=n)          # ~₹/$ 36 median normally
    hour_probs = np.array([1, 1, 1, 1, 1, 2, 4, 6, 7, 7, 7, 7, 8, 7, 6, 6, 6, 7, 8, 9, 9, 8, 5, 3], float)
    if fest:
        hour_probs[18:24] *= 1.8
    hour = rng.choice(24, size=n, p=hour_probs / hour_probs.sum())
    merchant_p = np.array([0.22, 0.12, 0.08, 0.06, 0.18, 0.12, 0.07, 0.15])
    if fest:
        merchant_p = merchant_p * np.array([0.8, 0.8, 2.2, 1.2, 1.0, 1.8, 1.3, 0.6])
    merchant = rng.choice(len(MERCHANTS), size=n, p=merchant_p / merchant_p.sum())
    distance = rng.exponential(8.0, size=n)
    new_device = rng.random(n) < (0.12 if fest else 0.05)
    velocity = rng.poisson(2.2 if fest else 1.0, size=n)
    account_age = rng.gamma(2.0, 400.0, size=n)
    foreign = rng.random(n) < 0.04

    # Fraud mechanism (identical in both scenarios)
    night = (hour <= 4).astype(float)
    logit = (
        -6.4
        + 1.5 * np.log1p(amount / 150.0)
        + 2.3 * night
        + 2.4 * new_device
        + 0.8 * np.clip(velocity - 2, 0, None)
        + 2.3 * foreign
        + 1.9 * (account_age < 60)
        + 1.0 * np.isin(merchant, [2, 6])                 # electronics, gaming
        + 0.05 * np.clip(distance - 30, 0, None)
    )
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    X = np.column_stack([amount, hour, merchant, distance, new_device, velocity, account_age, foreign]).astype(float)
    return X, y


def to_record(row) -> dict:
    """One transaction as the JSON the API accepts."""
    return {
        "amount": round(float(row[0]), 2), "hour": int(row[1]), "merchant_category": MERCHANTS[int(row[2])],
        "distance_km": round(float(row[3]), 2), "new_device": bool(row[4]), "txns_last_hour": int(row[5]),
        "account_age_days": int(row[6]), "foreign": bool(row[7]),
    }


def from_record(r: dict) -> list[float]:
    """Inverse of to_record: API payload → feature vector in FEATURES order."""
    return [float(r["amount"]), float(r["hour"]), float(MERCHANTS.index(r["merchant_category"])), float(r["distance_km"]),
            float(bool(r["new_device"])), float(r["txns_last_hour"]), float(r["account_age_days"]), float(bool(r["foreign"]))]
