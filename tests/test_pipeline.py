import numpy as np

from riskpulse.pipeline import DECLINE_PRECISION, REVIEW_BUDGET, build_dataset, evaluate, run, thresholds, train
from riskpulse.registry import Registry


def test_build_dataset_mixes_scenarios():
    X, y = build_dataset(4000, seed=1, festival_frac=0.5)
    assert X.shape[0] == 4000 and y.shape == (4000,)
    X0, _ = build_dataset(4000, seed=1, festival_frac=0.0)
    assert X[:, 5].mean() > X0[:, 5].mean()                      # festival half raises txns_last_hour


def test_thresholds_respect_budget_and_precision():
    rng = np.random.default_rng(0)
    y = (rng.random(20000) < 0.02).astype(int)
    s = np.clip(rng.normal(0.1 + 0.5 * y, 0.1), 0, 1)
    th = thresholds(s, y)
    assert abs((s >= th["review"]).mean() - REVIEW_BUDGET) < 0.002
    assert th["decline"] >= th["review"]
    declined = s >= th["decline"]
    assert declined.sum() == 0 or y[declined].mean() >= DECLINE_PRECISION


def test_model_beats_chance_and_evaluate_reports_everything():
    X, y = build_dataset(8000, seed=2, festival_frac=0.0)
    model = train(X[:6000], y[:6000])
    ev, th = evaluate(model, X[6000:], y[6000:])
    assert ev["roc_auc"] > 0.72
    assert ev["pr_auc"] > y.mean() * 3                         # far above the base rate
    assert set(ev) >= {"roc_auc", "pr_auc", "review_rate", "recall_at_review", "precision_at_review", "decline_rate", "precision_at_decline"}
    assert set(th) == {"review", "decline"}


def test_run_registers_promotes_and_gates(tmp_path):
    logs = []
    r1 = run(n=8000, seed=1, festival_frac=0.0, registry=str(tmp_path), log=logs.append)
    assert r1["version"] == "v1" and r1["promoted"] and r1["production_eval"] is None
    meta = Registry(tmp_path).meta("v1")
    assert len(meta["reference"]["X"]) == len(meta["reference"]["scores"]) > 0
    assert meta["features"][0] == "amount" and meta["thresholds"]["review"] > 0

    # Retrain on drifted traffic: the gate re-scores production on the *same* holdout.
    r2 = run(n=8000, seed=2, festival_frac=0.8, registry=str(tmp_path), log=logs.append)
    assert r2["production_eval"] is not None
    assert r2["promoted"] == (r2["eval"]["pr_auc"] >= r2["production_eval"]["pr_auc"]
                              and r2["eval"]["roc_auc"] >= r2["production_eval"]["roc_auc"] - 0.005)
    assert any("same holdout" in line for line in logs)


def test_run_without_promotion_sets_candidate(tmp_path):
    run(n=6000, seed=1, registry=str(tmp_path), log=lambda *_: None)
    r = run(n=6000, seed=3, festival_frac=0.5, registry=str(tmp_path), promote=False, log=lambda *_: None)
    reg = Registry(tmp_path)
    assert not r["promoted"] and reg.production() == "v1" and reg.aliases()["candidate"] == "v2"
