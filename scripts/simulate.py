"""Drift scenario end to end: normal traffic -> sale starts -> alerts -> retrain + gated promotion -> sale ends.

    python scripts/simulate.py                              # in-process, fresh registry, writes static/replay.json
    python scripts/simulate.py --url http://localhost:8000  # drive a running API (docker compose up)

Every batch goes through the real /score path; half of the true labels come back through /feedback (like
chargebacks arriving later), so online precision/recall is measured, not assumed.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PHASES = [
    ("normal", "Normal traffic on v1"),
    ("festival", "Festival sale starts"),
    ("retrain", "Retrain on the recent window"),
    ("festival", "Sale continues on the new model"),
    ("normal", "Sale ends"),
]


def trim(m: dict) -> dict:
    """Keeps what the dashboard draws, so the replay file stays small."""
    d = m["drift"]
    return {
        "model": {k: m["model"][k] for k in ("version", "thresholds", "offline_eval", "trained_on_festival_frac")},
        "traffic": m["traffic"], "latency_ms": m["latency_ms"], "alerts": m["alerts"], "online_performance": m["online_performance"],
        "drift": {"ready": d["ready"], "status": d["status"], "samples": d["samples"], "drifted_features": d.get("drifted_features", []),
                  "prediction": d["prediction"], "features": {k: {"psi": v["psi"], "status": v["status"]} for k, v in d["features"].items()}},
    }


def simulate(client, batches: int = 8, batch_size: int = 500, retrain_frac: float = 0.8, log=print) -> list[dict]:
    frames, step = [], 0
    for phase, label in PHASES:
        if phase == "retrain":
            r = client.post("/demo/retrain", params={"festival_frac": retrain_frac}).json()
            log(f"  retrain -> {r['version']}: promoted={r['promoted']} ({r['reason']}); serving {r['serving']}")
            frames.append({"step": step, "phase": phase, "label": label, "event": r["reason"], "promoted": r["promoted"],
                           "monitoring": trim(client.get("/monitoring").json())})
            continue
        for _ in range(batches):
            client.post("/demo/traffic", params={"scenario": phase, "n": batch_size, "label_frac": 0.5}).raise_for_status()
            step += 1
            frames.append({"step": step, "phase": phase, "label": label, "monitoring": trim(client.get("/monitoring").json())})
        m = frames[-1]["monitoring"]
        online = m["online_performance"] or {}
        log(f"{label:34s} model {m['model']['version']}  review {m['traffic']['review_rate']:.1%}  drift {m['drift']['status']:5s} "
            f"precision@review {online.get('precision_at_review', 0):.2f}  recall@review {online.get('recall_at_review', 0):.2f}  "
            f"alerts {len(m['alerts'])}")
    return frames


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="drive a running API instead of an in-process one")
    ap.add_argument("--out", default=str(ROOT / "static" / "replay.json"))
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=500)
    a = ap.parse_args(argv)

    tmp = None
    if a.url:
        import httpx
        client = httpx.Client(base_url=a.url, timeout=120)
    else:
        from fastapi.testclient import TestClient
        from riskpulse.api import create_app
        from riskpulse.pipeline import run
        tmp = Path(tempfile.mkdtemp(prefix="riskpulse-sim-"))
        run(n=40000, seed=1, festival_frac=0.0, registry=str(tmp), log=lambda *_: None)
        client = TestClient(create_app(tmp, demo=True))
    try:
        frames = simulate(client, a.batches, a.batch_size)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    Path(a.out).write_text(json.dumps({"budget": frames[0]["monitoring"]["traffic"]["review_budget"], "frames": frames}, separators=(",", ":")))
    print(f"wrote {len(frames)} frames to {a.out}")


if __name__ == "__main__":
    main()
