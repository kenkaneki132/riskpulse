"""Real-time fraud scoring API with drift monitoring, Prometheus metrics and model hot-reload.

    uvicorn riskpulse.api:create_app --factory --port 8000     # RISKPULSE_REGISTRY=models by default

The service watches the registry's aliases file: promoting or rolling back a model is picked up on the next
request, without a restart. Set RISKPULSE_DEMO=0 to hide the /demo endpoints and RISKPULSE_FAST_PATH=0 to
score every request with sklearn instead of the compiled trees.
"""

from __future__ import annotations

import os
import threading
import time
from collections import Counter, deque
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .data import FEATURES, MERCHANTS, from_record, generate, to_record
from .drift import DriftMonitor
from .fastpath import SMALL_BATCH, compile_model
from .pipeline import REVIEW_BUDGET, run
from .registry import Registry

LATENCY_BUCKETS = [0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1]
SCORE_BUCKETS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]
STATIC = Path(__file__).resolve().parents[1] / "static"


class Transaction(BaseModel):
    id: str | None = Field(default=None, max_length=64)
    amount: float = Field(gt=0, le=1_000_000)
    hour: int = Field(ge=0, le=23)
    merchant_category: Literal[tuple(MERCHANTS)]                     # type: ignore[valid-type]
    distance_km: float = Field(ge=0, le=20_000)
    new_device: bool
    txns_last_hour: int = Field(ge=0, le=500)
    account_age_days: int = Field(ge=0, le=36_500)
    foreign: bool


class Feedback(BaseModel):
    id: str
    is_fraud: bool


def risk_factors(t: Transaction) -> list[str]:
    """Human-readable reasons for analysts (mirrors the main fraud signals)."""
    out = []
    if t.hour <= 4: out.append("night-time transaction")
    if t.new_device: out.append("first time on this device")
    if t.foreign: out.append("foreign merchant")
    if t.txns_last_hour > 3: out.append(f"{t.txns_last_hour} transactions in the last hour")
    if t.account_age_days < 60: out.append("account younger than 60 days")
    if t.merchant_category in ("electronics", "gaming"): out.append(f"high-risk category ({t.merchant_category})")
    if t.amount > 500: out.append("unusually large amount")
    if t.distance_km > 100: out.append("far from usual location")
    return out


class Histogram:
    """Cumulative Prometheus histogram."""

    def __init__(self, buckets):
        self.buckets, self.counts, self.sum, self.n = buckets, [0] * len(buckets), 0.0, 0

    def observe(self, v):
        self.sum += v; self.n += 1
        for i, b in enumerate(self.buckets):
            if v <= b: self.counts[i] += 1

    def lines(self, name, help_):
        out = [f"# HELP {name} {help_}", f"# TYPE {name} histogram"]
        out += [f'{name}_bucket{{le="{b}"}} {c}' for b, c in zip(self.buckets, self.counts)]
        out += [f'{name}_bucket{{le="+Inf"}} {self.n}', f"{name}_sum {self.sum:.6f}", f"{name}_count {self.n}"]
        return out


class Service:
    def __init__(self, registry: str | Path, window: int = 2000, fast_path: bool = True):
        self.registry = Registry(registry)
        self.window = window
        self.use_fast_path = fast_path
        self.lock = threading.RLock()
        self.retrain_lock = threading.Lock()
        self.version, self.alias_mtime = None, None
        self.requests = Counter({"approve": 0, "review": 0, "decline": 0})
        self.latency = Histogram(LATENCY_BUCKETS)
        self.score_hist = Histogram(SCORE_BUCKETS)
        self.recent_lat: deque = deque(maxlen=5000)
        self.recent_times: deque = deque(maxlen=5000)
        self.model_changes: list[dict] = []
        self._reset_windows()
        self.reload()

    def _reset_windows(self):
        """Per-model rolling state; cumulative Prometheus counters are never reset."""
        self.recent_decisions: deque = deque(maxlen=self.window)
        self.pending: dict[str, float] = {}               # id -> score, waiting for a label
        self.labeled: deque = deque(maxlen=self.window)   # (score, is_fraud)

    def reload(self, force: bool = False) -> bool:
        """Loads the production alias if it changed. Returns True when a new model went live."""
        with self.lock:
            p = self.registry.aliases_path
            mtime = p.stat().st_mtime_ns if p.exists() else None
            if not force and self.version is not None and mtime == self.alias_mtime:
                return False
            self.alias_mtime = mtime
            version = self.registry.production()
            if version is None:
                raise RuntimeError("no production model: run `python -m riskpulse.pipeline` first")
            if version == self.version:
                return False
            meta = self.registry.meta(version)
            model = self.registry.load(version)
            ref = meta["reference"]
            # Compiled trees for small requests, verified against sklearn on the reference sample first.
            self.fast = compile_model(model, np.array(ref["X"][:512])) if self.use_fast_path else None
            self.monitor = DriftMonitor(np.array(ref["X"]), np.array(ref["scores"]), FEATURES, window=self.window)
            if self.version is not None:
                self._reset_windows()
            self.model_changes.append({"from": self.version, "to": version, "at": time.time(), "after_requests": sum(self.requests.values())})
            self.model, self.thresholds, self.meta, self.version = model, meta["thresholds"], meta, version
            return True

    def decide(self, s: float, th: dict) -> str:
        return "decline" if s >= th["decline"] else "review" if s >= th["review"] else "approve"

    def score(self, txs: list[Transaction]) -> list[dict]:
        self.reload()
        with self.lock:
            model, fast, th, version, monitor = self.model, self.fast, self.thresholds, self.version, self.monitor
        X = np.array([from_record(t.model_dump()) for t in txs])
        scorer = fast if fast is not None and len(X) <= SMALL_BATCH else model
        t0 = time.perf_counter()
        scores = scorer.predict_proba(X)[:, 1]
        per_item = (time.perf_counter() - t0) / len(txs)
        out = []
        with self.lock:
            now = time.time()
            for t, x, s in zip(txs, X, scores):
                s = float(s)
                d = self.decide(s, th)
                self.requests[d] += 1
                self.latency.observe(per_item); self.recent_lat.append(per_item)
                self.score_hist.observe(s); self.recent_decisions.append(d); self.recent_times.append(now)
                monitor.observe(x, s)
                if t.id:
                    self.pending[t.id] = s
                    if len(self.pending) > 50_000:
                        self.pending.pop(next(iter(self.pending)))
                out.append({"id": t.id, "score": round(s, 5), "decision": d, "risk_factors": risk_factors(t),
                            "model_version": version, "latency_ms": round(per_item * 1000, 4)})
        return out

    def feedback(self, fb: Feedback) -> bool:
        with self.lock:
            s = self.pending.pop(fb.id, None)
            if s is None:
                return False
            self.labeled.append((s, fb.is_fraud))
            return True

    def labeled_metrics(self) -> dict | None:
        """Online performance from analyst / chargeback labels that came back through /feedback."""
        if len(self.labeled) < 50:
            return None
        s = np.array([x[0] for x in self.labeled]); y = np.array([x[1] for x in self.labeled], bool)
        flagged = s >= self.thresholds["review"]
        tp = int((flagged & y).sum())
        return {"labels": int(len(y)), "fraud_rate": round(float(y.mean()), 4),
                "precision_at_review": round(tp / max(1, int(flagged.sum())), 4),
                "recall_at_review": round(tp / max(1, int(y.sum())), 4)}

    def monitoring(self) -> dict:
        with self.lock:
            lat = np.array(self.recent_lat) * 1000 if self.recent_lat else np.array([0.0])
            dec = list(self.recent_decisions)
            times = list(self.recent_times)
            drift = self.monitor.report()
            online = self.labeled_metrics()
            by_decision = dict(self.requests)
        review_rate = (dec.count("review") + dec.count("decline")) / len(dec) if dec else 0.0
        rps = (len(times) / max(1e-9, times[-1] - times[0])) if len(times) > 1 and times[-1] > times[0] else 0.0
        alerts = []
        if drift["ready"] and drift["status"] != "ok":
            names = ", ".join(drift["drifted_features"][:4]) or "prediction scores"
            alerts.append({"severity": "high" if drift["status"] == "alert" else "medium",
                           "message": f"{'Significant' if drift['status'] == 'alert' else 'Moderate'} input drift: {names}"})
        if len(dec) >= 200 and review_rate > 1.5 * REVIEW_BUDGET:
            alerts.append({"severity": "high",
                           "message": f"Review queue at {review_rate:.1%} of traffic vs {REVIEW_BUDGET:.0%} budget: retrain or recalibrate"})
        p95 = float(np.percentile(lat, 95))
        if p95 > 50:
            alerts.append({"severity": "medium", "message": f"p95 inference latency {p95:.1f} ms"})
        return {
            "model": {"version": self.version, "thresholds": self.thresholds, "offline_eval": self.meta["eval"], "fast_path": self.fast is not None,
                      "trained_on_festival_frac": self.meta.get("festival_frac"), "created": self.meta.get("created"),
                      "changes": self.model_changes[-10:]},
            "traffic": {"total": sum(by_decision.values()), "by_decision": by_decision, "requests_per_s": round(rps, 1),
                        "window": len(dec), "review_rate": round(review_rate, 4), "review_budget": REVIEW_BUDGET},
            "latency_ms": {"p50": round(float(np.percentile(lat, 50)), 4), "p95": round(p95, 4), "p99": round(float(np.percentile(lat, 99)), 4)},
            "drift": drift, "online_performance": online, "alerts": alerts,
        }

    def prometheus(self) -> str:
        m = self.monitoring()
        lines = ["# HELP riskpulse_decisions_total Scored transactions by decision", "# TYPE riskpulse_decisions_total counter"]
        lines += [f'riskpulse_decisions_total{{decision="{k}"}} {v}' for k, v in m["traffic"]["by_decision"].items()]
        lines += self.latency.lines("riskpulse_inference_seconds", "Model inference time per transaction")
        lines += self.score_hist.lines("riskpulse_score", "Fraud score distribution")
        lines += ["# HELP riskpulse_review_rate Share of recent traffic sent to review or declined",
                  "# TYPE riskpulse_review_rate gauge", f"riskpulse_review_rate {m['traffic']['review_rate']}"]
        if m["drift"]["ready"]:
            lines += ["# HELP riskpulse_feature_psi Population Stability Index per input feature", "# TYPE riskpulse_feature_psi gauge"]
            lines += [f'riskpulse_feature_psi{{feature="{k}"}} {v["psi"]}' for k, v in m["drift"]["features"].items()]
            lines += ["# HELP riskpulse_prediction_psi PSI of the score distribution", "# TYPE riskpulse_prediction_psi gauge",
                      f"riskpulse_prediction_psi {m['drift']['prediction']['psi']}"]
        if m["online_performance"]:
            lines += ["# HELP riskpulse_online_recall Recall at the review threshold on labeled feedback", "# TYPE riskpulse_online_recall gauge",
                      f"riskpulse_online_recall {m['online_performance']['recall_at_review']}"]
        lines += ["# HELP riskpulse_model_info Model currently serving", "# TYPE riskpulse_model_info gauge",
                  f'riskpulse_model_info{{version="{self.version}"}} 1']
        return "\n".join(lines) + "\n"


def create_app(registry: str | Path | None = None, window: int = 2000, demo: bool | None = None, fast_path: bool | None = None) -> FastAPI:
    fast_path = os.getenv("RISKPULSE_FAST_PATH", "1") != "0" if fast_path is None else fast_path
    demo = os.getenv("RISKPULSE_DEMO", "1") != "0" if demo is None else demo
    svc = Service(registry or os.getenv("RISKPULSE_REGISTRY", "models"), window=window, fast_path=fast_path)
    app = FastAPI(title="RiskPulse", version="1.0.0", description="Real-time fraud scoring with drift monitoring")
    app.state.svc = svc

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": svc.version, "fast_path": svc.fast is not None, "demo": demo}

    @app.post("/score")
    def score(t: Transaction):
        return svc.score([t])[0]

    @app.post("/score/batch")
    def score_batch(ts: list[Transaction]):
        if not 1 <= len(ts) <= 1000:
            raise HTTPException(422, "batch size must be 1..1000")
        return svc.score(ts)

    @app.post("/feedback")
    def feedback(fb: Feedback):
        if not svc.feedback(fb):
            raise HTTPException(404, "unknown or already-labeled transaction id")
        return {"ok": True}

    @app.get("/monitoring")
    def monitoring():
        return svc.monitoring()

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        return svc.prometheus()

    @app.post("/admin/reload")
    def reload():
        svc.reload(force=True)
        return {"model_version": svc.version}

    if demo:
        counter = {"seed": 10_000}

        @app.post("/demo/traffic")
        def demo_traffic(scenario: Literal["normal", "festival"] = "normal", n: int = Query(500, ge=1, le=5000),
                         label_frac: float = Query(0.5, ge=0, le=1)):
            """Replays synthetic traffic through the real scoring path; a share of the true labels comes back as feedback."""
            counter["seed"] += 1
            seed = counter["seed"]
            X, y = generate(n, seed=seed, scenario=scenario)
            txs = [Transaction(id=f"sim-{seed}-{i}", **to_record(r)) for i, r in enumerate(X)]
            results = []
            for i in range(0, n, 1000):
                results += svc.score(txs[i:i + 1000])
            rng = np.random.default_rng(seed)
            labeled = sum(svc.feedback(Feedback(id=t.id, is_fraud=bool(lbl))) for t, lbl in zip(txs, y) if rng.random() < label_frac)
            return {"scenario": scenario, "scored": n, "labeled": int(labeled), "fraud_in_batch": int(y.sum()),
                    "decisions": dict(Counter(r["decision"] for r in results))}

        @app.post("/demo/retrain")
        def demo_retrain(festival_frac: float = Query(0.8, ge=0, le=1), n: int = Query(40_000, ge=2_000, le=200_000)):
            """Runs the training pipeline (train -> evaluate -> gated promotion); the API hot-reloads the winner."""
            if not svc.retrain_lock.acquire(blocking=False):
                raise HTTPException(409, "a retrain is already running")
            try:
                seed = len(svc.registry.versions()) + 1
                result = run(n=n, seed=seed, festival_frac=festival_frac, registry=str(svc.registry.root), log=lambda *_: None)
            finally:
                svc.retrain_lock.release()
            svc.reload(force=True)
            return {**{k: result[k] for k in ("version", "promoted", "reason", "eval", "production_eval")}, "serving": svc.version}

    @app.get("/", include_in_schema=False)
    def dashboard():
        return FileResponse(STATIC / "index.html")

    @app.get("/replay.json", include_in_schema=False)
    def replay():
        return FileResponse(STATIC / "replay.json")

    return app
