import os
import time

import pytest
from fastapi.testclient import TestClient

from riskpulse.api import create_app
from riskpulse.pipeline import run
from riskpulse.registry import Registry

TX = {"amount": 42.5, "hour": 14, "merchant_category": "grocery", "distance_km": 3.2, "new_device": False,
      "txns_last_hour": 1, "account_age_days": 900, "foreign": False}
RISKY = {"amount": 1800, "hour": 2, "merchant_category": "electronics", "distance_km": 150, "new_device": True,
         "txns_last_hour": 6, "account_age_days": 12, "foreign": True}


@pytest.fixture
def client(registry_copy):
    return TestClient(create_app(registry_copy, window=1000, demo=True))


def test_health_and_dashboard(client):
    assert client.get("/health").json() == {"status": "ok", "model_version": "v1", "fast_path": True, "demo": True}
    r = client.get("/")
    assert r.status_code == 200 and "RiskPulse" in r.text
    assert client.get("/replay.json").status_code == 200


def test_score_contract_and_ordering(client):
    safe, risky = client.post("/score", json={**TX, "id": "a"}).json(), client.post("/score", json={**RISKY, "id": "b"}).json()
    assert set(safe) == {"id", "score", "decision", "risk_factors", "model_version", "latency_ms"}
    assert safe["id"] == "a" and safe["model_version"] == "v1"
    assert safe["decision"] == "approve" and safe["risk_factors"] == []
    assert risky["score"] > 10 * safe["score"]
    assert risky["decision"] in ("review", "decline")
    assert "first time on this device" in risky["risk_factors"] and "foreign merchant" in risky["risk_factors"]


def test_decision_follows_thresholds(client, registry_copy):
    th = Registry(registry_copy).meta("v1")["thresholds"]
    for r in client.post("/score/batch", json=[TX, RISKY] * 50).json():
        expected = "decline" if r["score"] >= th["decline"] else "review" if r["score"] >= th["review"] else "approve"
        assert r["decision"] == expected


@pytest.mark.parametrize("bad", [
    {**TX, "merchant_category": "casino"}, {**TX, "amount": -5}, {**TX, "hour": 24},
    {k: v for k, v in TX.items() if k != "foreign"}, {**TX, "txns_last_hour": "many"},
])
def test_validation(client, bad):
    assert client.post("/score", json=bad).status_code == 422


def test_batch_limits(client):
    assert client.post("/score/batch", json=[]).status_code == 422
    assert client.post("/score/batch", json=[TX] * 1001).status_code == 422
    assert len(client.post("/score/batch", json=[TX] * 3).json()) == 3


def test_feedback_lifecycle(client):
    client.post("/score", json={**TX, "id": "tx-1"})
    assert client.post("/feedback", json={"id": "tx-1", "is_fraud": False}).json() == {"ok": True}
    assert client.post("/feedback", json={"id": "tx-1", "is_fraud": False}).status_code == 404   # already labeled
    assert client.post("/feedback", json={"id": "nope", "is_fraud": True}).status_code == 404


def test_monitoring_warmup_then_ready(client):
    m = client.get("/monitoring").json()
    assert m["drift"]["status"] == "warming_up" and m["online_performance"] is None and m["alerts"] == []
    client.post("/demo/traffic", params={"scenario": "normal", "n": 1000})
    m = client.get("/monitoring").json()
    assert m["drift"]["ready"] and m["drift"]["status"] == "ok"
    assert m["traffic"]["total"] == 1000 and m["traffic"]["review_rate"] < 0.06
    assert m["online_performance"]["labels"] > 300
    assert m["latency_ms"]["p95"] < 50


def test_festival_traffic_raises_drift_and_queue_alerts(client):
    client.post("/demo/traffic", params={"scenario": "festival", "n": 1000})
    m = client.get("/monitoring").json()
    assert m["drift"]["status"] == "alert" and "txns_last_hour" in m["drift"]["drifted_features"]
    assert m["traffic"]["review_rate"] > 1.5 * m["traffic"]["review_budget"]
    messages = " ".join(a["message"] for a in m["alerts"])
    assert "drift" in messages and "Review queue" in messages


def test_prometheus_metrics(client):
    client.post("/demo/traffic", params={"n": 300})
    text = client.get("/metrics").text
    assert 'riskpulse_decisions_total{decision="approve"}' in text
    assert 'riskpulse_inference_seconds_bucket{le="+Inf"} 300' in text
    assert "riskpulse_inference_seconds_count 300" in text
    assert 'riskpulse_feature_psi{feature="amount"}' in text
    assert 'riskpulse_model_info{version="v1"} 1' in text
    total = sum(int(line.rsplit(" ", 1)[1]) for line in text.splitlines() if line.startswith("riskpulse_decisions_total{"))
    assert total == 300


def test_hot_reload_and_rollback_without_restart(client, registry_copy):
    reg = Registry(registry_copy)
    run(n=6000, seed=5, festival_frac=0.5, registry=str(registry_copy), promote=False, log=lambda *_: None)
    assert client.post("/score", json=TX).json()["model_version"] == "v1"
    time.sleep(0.01)
    reg.set_alias("production", "v2")
    assert client.post("/score", json=TX).json()["model_version"] == "v2"
    m = client.get("/monitoring").json()
    assert [c["to"] for c in m["model"]["changes"]] == ["v1", "v2"]
    time.sleep(0.01)
    reg.rollback()
    assert client.post("/score", json=TX).json()["model_version"] == "v1"


def test_demo_retrain_promotes_and_serves_new_model(client):
    client.post("/demo/traffic", params={"scenario": "festival", "n": 600})
    r = client.post("/demo/retrain", params={"festival_frac": 0.8, "n": 8000}).json()
    assert r["version"] == "v2" and r["production_eval"] is not None
    assert r["serving"] == ("v2" if r["promoted"] else "v1")
    if r["promoted"]:
        m = client.get("/monitoring").json()
        assert m["traffic"]["window"] == 0 and m["drift"]["samples"] == 0      # rolling state reset for the new model
        assert m["traffic"]["total"] == 600                                      # cumulative counters survive


def test_demo_endpoints_can_be_disabled(registry_copy):
    c = TestClient(create_app(registry_copy, demo=False))
    assert c.post("/demo/traffic").status_code == 404
    assert c.post("/demo/retrain").status_code == 404
    assert c.get("/health").json()["demo"] is False


def test_requires_a_production_model(tmp_path):
    with pytest.raises(RuntimeError, match="no production model"):
        create_app(tmp_path)


def test_registry_from_environment(registry_copy, monkeypatch):
    monkeypatch.setenv("RISKPULSE_REGISTRY", os.fspath(registry_copy))
    monkeypatch.setenv("RISKPULSE_DEMO", "0")
    c = TestClient(create_app())
    assert c.get("/health").json() == {"status": "ok", "model_version": "v1", "fast_path": True, "demo": False}


def test_fast_path_scores_match_sklearn_path(registry_copy):
    fast = TestClient(create_app(registry_copy, demo=False))
    slow = TestClient(create_app(registry_copy, demo=False, fast_path=False))
    assert slow.get("/health").json()["fast_path"] is False
    batch = [TX, RISKY, {**TX, "merchant_category": "gaming", "hour": 3}, {**RISKY, "foreign": False}] * 5
    a = [r["score"] for r in fast.post("/score/batch", json=batch).json()]
    b = [r["score"] for r in slow.post("/score/batch", json=batch).json()]
    assert a == b
    assert fast.post("/score", json=RISKY).json()["score"] == slow.post("/score", json=RISKY).json()["score"]
