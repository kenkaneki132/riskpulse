import importlib.util
from pathlib import Path

from fastapi.testclient import TestClient

from riskpulse.api import create_app

spec = importlib.util.spec_from_file_location("simulate", Path(__file__).resolve().parents[1] / "scripts" / "simulate.py")
simulate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(simulate)


def test_scenario_runs_end_to_end(registry_copy):
    client = TestClient(create_app(registry_copy, window=600, demo=True))
    lines = []
    frames = simulate.simulate(client, batches=3, batch_size=300, log=lines.append)
    assert len(frames) == 4 * 3 + 1                                   # four traffic phases + the retrain event
    phases = [f["phase"] for f in frames]
    assert phases.count("retrain") == 1 and phases[0] == "normal"
    sale_on_v1 = frames[5]["monitoring"]
    assert sale_on_v1["drift"]["status"] == "alert"
    retrain = next(f for f in frames if f["phase"] == "retrain")
    versions = {f["monitoring"]["model"]["version"] for f in frames}
    assert versions == ({"v1", "v2"} if retrain["promoted"] else {"v1"})
    assert len(lines) == 5
    # the replay keeps only what the dashboard draws
    assert set(frames[-1]["monitoring"]) == {"model", "traffic", "latency_ms", "alerts", "online_performance", "drift"}
