"""Training pipeline: ingest → train → evaluate → register → gated promotion.

    python -m riskpulse.pipeline --n 40000 --festival-frac 0.0      # initial model
    python -m riskpulse.pipeline --n 40000 --festival-frac 0.8      # retrain on a recent window that is mostly sale traffic

The gate re-scores the *current production model on the same fresh holdout* as the candidate, so the
comparison reflects today's traffic instead of stale stored metrics.
"""

from __future__ import annotations

import argparse
import hashlib

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score

from .data import FEATURES, generate
from .registry import Registry, promotion_decision

REVIEW_BUDGET = 0.03          # analysts can review ~3% of traffic
DECLINE_PRECISION = 0.50      # auto-decline only when at least half of declines would be fraud (the rest go to review)


def build_dataset(n: int, seed: int, festival_frac: float):
    n_f = int(n * festival_frac)
    parts = [generate(n - n_f, seed=seed, scenario="normal")]
    if n_f:
        parts.append(generate(n_f, seed=seed + 1, scenario="festival"))
    X = np.vstack([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
    perm = np.random.default_rng(seed).permutation(len(y))
    return X[perm], y[perm]


def train(X, y, seed: int = 0):
    model = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0,
                                           categorical_features=[FEATURES.index("merchant_category")], random_state=seed)
    return model.fit(X, y)


def thresholds(scores: np.ndarray, y: np.ndarray) -> dict:
    """review: top REVIEW_BUDGET of traffic; decline: lowest score whose precision ≥ DECLINE_PRECISION."""
    review = float(np.quantile(scores, 1 - REVIEW_BUDGET))
    decline = 1.0
    for t in np.unique(np.quantile(scores, np.linspace(0.97, 0.9999, 60))):
        mask = scores >= t
        if mask.sum() >= 5 and y[mask].mean() >= DECLINE_PRECISION:
            decline = float(t)
            break
    return {"review": round(review, 6), "decline": round(max(decline, review), 6)}


def evaluate(model, X, y, th: dict | None = None) -> dict:
    s = model.predict_proba(X)[:, 1]
    th = th or thresholds(s, y)
    flagged = s >= th["review"]
    declined = s >= th["decline"]
    return {
        "roc_auc": round(float(roc_auc_score(y, s)), 4),
        "pr_auc": round(float(average_precision_score(y, s)), 4),
        "fraud_rate": round(float(y.mean()), 4),
        "review_rate": round(float(flagged.mean()), 4),
        "recall_at_review": round(float(recall_score(y, flagged, zero_division=0)), 4),
        "precision_at_review": round(float(precision_score(y, flagged, zero_division=0)), 4),
        "decline_rate": round(float(declined.mean()), 4),
        "precision_at_decline": round(float(precision_score(y, declined, zero_division=0)), 4),
    }, th


def run(n: int = 40000, seed: int = 1, festival_frac: float = 0.0, registry: str = "models", promote: bool = True, log=print) -> dict:
    X, y = build_dataset(n, seed, festival_frac)
    cut = int(len(y) * 0.8)
    Xtr, ytr, Xte, yte = X[:cut], y[:cut], X[cut:], y[cut:]
    model = train(Xtr, ytr, seed)
    cand_eval, th = evaluate(model, Xte, yte)
    reg = Registry(registry)
    ref = Xtr[np.random.default_rng(seed).choice(len(Xtr), size=min(5000, len(Xtr)), replace=False)]
    meta = {
        "features": FEATURES, "thresholds": th, "eval": cand_eval, "n_train": int(cut), "festival_frac": festival_frac, "seed": seed,
        "data_hash": hashlib.sha1(Xtr[:1000].tobytes()).hexdigest()[:12],
        "reference": {"X": ref.tolist(), "scores": model.predict_proba(ref)[:, 1].round(6).tolist()},
    }
    version = reg.register(model, meta)
    prod = reg.production()
    prod_meta = None
    if prod:
        pm = reg.meta(prod)
        prod_eval, _ = evaluate(reg.load(prod), Xte, yte, pm["thresholds"])   # same holdout as the candidate
        prod_meta = {**pm, "eval": prod_eval}
    ok, why = promotion_decision({"eval": cand_eval}, prod_meta)
    log(f"registered {version}: ROC-AUC {cand_eval['roc_auc']} PR-AUC {cand_eval['pr_auc']} recall@review {cand_eval['recall_at_review']}")
    if prod_meta:
        log(f"production {prod} on the same holdout: ROC-AUC {prod_meta['eval']['roc_auc']} PR-AUC {prod_meta['eval']['pr_auc']}")
    if promote and ok:
        reg.set_alias("production", version)
        log(f"promoted {version} to production ({why})")
    else:
        reg.set_alias("candidate", version)
        log(f"kept {prod} in production; {version} is candidate ({why})")
    return {"version": version, "promoted": bool(promote and ok), "reason": why, "eval": cand_eval, "production_eval": prod_meta and prod_meta["eval"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--festival-frac", type=float, default=0.0)
    ap.add_argument("--registry", default="models")
    ap.add_argument("--no-promote", action="store_true")
    a = ap.parse_args(argv)
    run(a.n, a.seed, a.festival_frac, a.registry, promote=not a.no_promote)


if __name__ == "__main__":
    main()
