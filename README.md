# RiskPulse

Real-time fraud scoring with the parts that usually get skipped: a model registry, a promotion gate, drift monitoring, Prometheus metrics, hot model reload, and a compiled scorer that answers a single request in about 0.1 ms of model time. All in one small codebase you can run with `docker compose up`.

**[Live dashboard (replay of a recorded run)](https://kenkaneki132.github.io/riskpulse/)** · run it locally for the live version.

![dashboard](docs/dashboard.png)

## The scenario

A payments team scores every card/UPI transaction. Analysts can review about **3% of traffic**, so the review threshold is set to the top 3% of scores on training data. Then a festival sale starts: bigger baskets, more late-evening shopping, more first-time devices, bursts of purchases.

Nothing about *how fraud works* changes (the synthetic generator uses the same fraud mechanism in both scenarios). What changes is the input distribution, and two things break:

1. **The review queue explodes.** Riskier-looking traffic pushes 10.7% of transactions over a threshold tuned for 3%, so analysts get 3.6× their capacity.
2. **Ranking gets worse.** Gradient-boosted trees can't extrapolate: feature values the model never saw (e.g. 6+ transactions in an hour) all land in the same edge leaves. PR-AUC on sale traffic drops from what a sale-aware model achieves (0.32) to 0.22.

RiskPulse catches both, retrains on a recent window, re-checks the new model against production on the same holdout, and swaps it in without a restart.

## What happens in the recorded run

`python scripts/simulate.py` drives 16,000 transactions through the real `/score` endpoint. Half of the true labels come back through `/feedback`, the way chargebacks and analyst decisions arrive later.

| Phase | Model | Review queue | Drift | Analyst hit rate (precision@review) | Recall@review |
|---|---|---|---|---|---|
| Normal traffic | v1 | 2.9% | OK | 0.11 | 0.33 |
| Festival sale starts | v1 | **10.7%** | **Act** (txns_last_hour, amount, merchant_category) | 0.17 | 0.52 |
| Retrain on the recent window → gate: PR-AUC 0.256 → 0.357 on the same holdout → promoted | | | | | |
| Sale continues | v2 | 3.6% | OK | **0.45** | 0.49 |
| Sale ends | v2 | 0.8% | **Act** again (training data is now mostly sale traffic) | 0.13 | 0.11 |

After the retrain, analysts see a queue that fits their capacity and **2.6× more fraud per case reviewed**. The last row is deliberate: a model fitted to sale traffic drifts again when the sale ends, which is why the monitor stays on and retraining is a loop rather than a one-off.

### How much sale traffic should the retraining window hold?

`python scripts/compare_mixes.py`: each model trained on 40k transactions, evaluated with its own thresholds on fresh traffic.

| Sale share in training | Sale: review rate | Sale: precision@review | Sale: PR-AUC | Normal: review rate | Normal: PR-AUC | Max PSI sale / normal |
|---|---|---|---|---|---|---|
| 0% | 11.1% | 0.17 | 0.224 | 2.9% | 0.131 | 1.04 / 0.01 |
| 50% | 5.6% | 0.31 | 0.318 | 0.7% | 0.148 | 0.23 / 0.25 |
| 80% | 3.3% | 0.38 | 0.324 | 0.6% | 0.151 | 0.05 / 0.61 |
| 100% | 3.0% | 0.39 | 0.318 | 0.4% | 0.147 | 0.01 / 0.98 |

The demo retrains on an 80% sale window (a 10-day window, 8 of which were the sale): best PR-AUC, the queue back near budget, and no drift on the traffic it's serving.

## Architecture

```mermaid
flowchart LR
  subgraph Training
    D[data.py<br/>synthetic generator] --> P[pipeline.py<br/>train + evaluate + thresholds]
    P --> R[(registry/<br/>v1, v2, ...<br/>aliases.json)]
    P -- "re-score production<br/>on the same holdout" --> G{promotion gate}
    G -- pass --> A[set alias production]
    G -- fail --> C[set alias candidate]
  end
  subgraph Serving
    API[FastAPI /score<br/>/score/batch] -- "watches aliases.json<br/>(hot reload)" --> R
    API --> M[DriftMonitor<br/>PSI + KS per feature,<br/>prediction PSI]
    FB[/feedback/] --> O[online precision / recall]
    API --> MET[/metrics<br/>Prometheus/]
    MET --> PROM[Prometheus + alert rules]
    API --> DASH[dashboard]
  end
```

| Piece | What it does |
|---|---|
| `riskpulse/data.py` | Synthetic transactions (amount, hour, merchant, distance, new device, velocity, account age, foreign) with a known logistic fraud mechanism; `festival` scenario shifts inputs only. |
| `riskpulse/pipeline.py` | `HistGradientBoostingClassifier` with native categorical merchant; review threshold = top 3% of scores; decline threshold = lowest score where ≥ 50% of declines are fraud; registers model + metadata + a 5k-row reference sample. |
| `riskpulse/registry.py` | Versioned folders, `production`/`candidate` aliases written atomically (temp file + rename, so the API never reads half a file), alias history, `rollback()`. |
| Promotion gate | The candidate must not lose more than 0.005 ROC-AUC and must not lose PR-AUC. Production is **re-scored on the candidate's holdout**, so the comparison reflects today's traffic instead of numbers stored months ago. |
| `riskpulse/drift.py` | Population Stability Index (quantile bins; one bin per value for discrete features), two-sample KS, rolling `DriftMonitor` over the last 2,000 transactions. 0.10 = watch, 0.25 = act. |
| `riskpulse/fastpath.py` | Compiles the fitted gradient-boosted trees into flat arrays for small requests (details below). |
| `riskpulse/api.py` | `/score`, `/score/batch` (≤ 1000), `/feedback`, `/monitoring`, `/metrics`, `/admin/reload`, `/health`; demo endpoints `/demo/traffic` and `/demo/retrain` (disable with `RISKPULSE_DEMO=0`). Pydantic validation, human-readable `risk_factors` for analysts, per-model rolling state reset on swap while cumulative counters survive. |
| `ops/` | Prometheus scrape config and alert rules: input drift, review queue over budget, score-distribution shift, online recall drop, slow inference. |
| `static/index.html` | Dashboard. Served by the API it runs live (send normal/sale traffic, stream, retrain). On static hosting it replays `static/replay.json`. |

## Latency: compiling the trees

sklearn's `predict_proba` is built for big batches. For one row, input validation, the internal column transformer and thread-pool start-up cost milliseconds, while the 63 trees themselves need microseconds. `riskpulse/fastpath.py` flattens every tree into a few arrays once per model load and reproduces sklearn's traversal exactly: categorical columns moved first and ordinal-encoded, `<=` thresholds, NaN routing, categorical split bitsets, unseen categories treated as missing. Up to 32 rows walk plain Python lists (no numpy call overhead); up to 64 rows walk all (row, tree) pairs level by level in numpy; bigger batches go to sklearn, which is faster there.

On every model load the API checks the compiled scorer against sklearn on 512 reference rows and falls back to sklearn if anything differs by more than 1e-9, so an sklearn upgrade that moves private internals can only make the service slower, never wrong. Tests check the result is identical to sklearn for missing values, unseen and negative categories, and every batch-size tier.

Measured in the Docker image (Python 3.12, Linux container), 1,000 sequential `POST /score` requests over HTTP:

| | Model time per request (p50 / p95) | End-to-end HTTP (p50 / p95 / p99) | Batch throughput (500 per request) |
|---|---|---|---|
| sklearn `predict_proba` (`RISKPULSE_FAST_PATH=0`) | 2.71 / 3.93 ms | 6.55 / 8.29 / 10.01 ms | ~18k tx/s |
| compiled trees (default) | **0.11 / 0.16 ms** | **2.58 / 4.23 / 4.67 ms** | ~18k tx/s (sklearn path) |

That is 25× less model time per request and less than half the end-to-end latency, with identical scores.

## Run it on a new machine

**Requirements:** either **Docker** (Docker Desktop on Windows/macOS) or **Python 3.11–3.14** (CI tests 3.11 and 3.12; a fresh install was also checked on 3.14). No API keys and no external services: the data is synthetic and generated on the fly.

```bash
git clone https://github.com/kenkaneki132/riskpulse.git
cd riskpulse
docker compose up --build
# dashboard   http://localhost:8000
# API docs    http://localhost:8000/docs
# Prometheus  http://localhost:9090  (Alerts tab shows the rules)
# port 8000 already taken?  RISKPULSE_PORT=8040 docker compose up --build
```

Click **Festival sale**, then **Stream**: within a few seconds the dashboard raises the drift and queue alerts, and Prometheus moves `InputDrift` and `ReviewQueueOverBudget` to *pending* (they fire after their `for:` window). Click **Retrain & promote** to close the loop.

Without Docker:

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest httpx
python -m pytest -q                                   # 54 tests, about 2 minutes
python -m riskpulse.pipeline --n 40000 --seed 1       # trains v1 into ./models and promotes it
uvicorn riskpulse.api:create_app --factory --port 8000
```

Score a transaction:

```bash
curl -s localhost:8000/score -H 'content-type: application/json' -d '{
  "id": "tx-1001", "amount": 1800, "hour": 2, "merchant_category": "electronics", "distance_km": 150,
  "new_device": true, "txns_last_hour": 6, "account_age_days": 12, "foreign": true }'
```

```json
{ "id": "tx-1001", "score": 0.71805, "decision": "decline",
  "risk_factors": ["night-time transaction", "first time on this device", "foreign merchant",
                   "6 transactions in the last hour", "account younger than 60 days",
                   "high-risk category (electronics)", "unusually large amount", "far from usual location"],
  "model_version": "v1", "latency_ms": 0.11 }
```

Report the outcome later (feeds online precision/recall):

```bash
curl -s localhost:8000/feedback -H 'content-type: application/json' -d '{"id": "tx-1001", "is_fraud": true}'
```

Retrain from the command line and let the gate decide (the running API picks up a promotion on its next request):

```bash
python -m riskpulse.pipeline --n 40000 --seed 2 --festival-frac 0.8
python -c "from riskpulse.registry import Registry; print(Registry('models').rollback())"   # undo
```

Re-record the dashboard replay: `python scripts/simulate.py` (or `--url http://localhost:8000` against a running stack).

## Tests

```bash
pytest          # 54 tests, ~2 minutes
```

- **data**: shapes, determinism per seed, realistic fraud rate, the sale scenario shifts inputs and raises fraud, record round-trip.
- **drift**: PSI is 0 for identical samples, small for same-distribution samples, large for shifted ones; discrete-feature PSI matches the hand-computed formula; unseen categories; KS bounds; the monitor warms up, flags sale traffic, and keeps a bounded window.
- **registry**: numeric version order (v10 after v9), atomic alias writes, history, rollback, the gate's accept/reject cases.
- **pipeline**: thresholds hit the review budget and decline precision, the model beats chance by a wide margin, the gate re-scores production on the same holdout, `--no-promote` leaves a candidate.
- **API**: response contract, decisions match thresholds, validation errors (unknown merchant, negative amount, hour 24, missing field, wrong type), batch limits, the feedback lifecycle, warm-up then ready, sale traffic raising drift and queue alerts, Prometheus exposition, **hot reload and rollback without a restart**, retrain-and-serve, demo endpoints disabled, config from the environment.
- **fast path**: identical scores to sklearn (to 1e-12) with missing numerics, unseen/negative/missing categories, at every batch-size tier; numeric-only models; fallback when the self-check fails or the model isn't a supported GBDT; the API's fast and sklearn paths return the same scores.
- **simulation**: the whole scenario end to end.

CI runs the suite on Python 3.11 and 3.12, runs the scenario, builds the Docker image and smoke-tests `/score` and `/metrics` inside it.

## Limits

- The data is synthetic so the fraud mechanism is known and the drift is controlled. Real fraud also has *concept* drift (fraudsters adapt), label delay of weeks, and heavy class imbalance; the structure here (registry, gate, monitor, feedback loop) is what carries over, not the numbers.
- The registry is a folder and the monitor is in-process, which is right for one replica. With several replicas, move the registry to object storage or MLflow and compute drift from the metrics stream instead.
- `/demo/*` and `/admin/reload` have no authentication. Turn the demo off (`RISKPULSE_DEMO=0`) and put the admin route behind your gateway.

## Inspiration

Built around three common "production ML" project briefs: real-time inference behind an API, an orchestrated training pipeline with a registry, and model monitoring with drift detection. The PSI thresholds follow credit-risk practice; the review-budget framing comes from how fraud operations teams actually size queues.

MIT licensed.
