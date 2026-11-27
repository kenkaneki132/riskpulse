"""File-based model registry with versioning, aliases (production/candidate) and a promotion gate."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib


class Registry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.aliases_path = self.root / "aliases.json"

    # ── versions ──
    def versions(self) -> list[str]:
        return sorted((p.name for p in self.root.iterdir() if p.is_dir() and p.name.startswith("v")), key=lambda v: int(v[1:]))

    def register(self, model, meta: dict) -> str:
        version = f"v{len(self.versions()) + 1}"
        d = self.root / version
        d.mkdir()
        joblib.dump(model, d / "model.joblib")
        (d / "meta.json").write_text(json.dumps({**meta, "version": version, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=2))
        return version

    def meta(self, version: str) -> dict:
        return json.loads((self.root / version / "meta.json").read_text())

    def load(self, version: str):
        return joblib.load(self.root / version / "model.joblib")

    # ── aliases ──
    def aliases(self) -> dict:
        return json.loads(self.aliases_path.read_text()) if self.aliases_path.exists() else {}

    def set_alias(self, alias: str, version: str) -> None:
        if version not in self.versions():
            raise KeyError(version)
        a = self.aliases()
        history = a.get("_history", [])
        history.append({"alias": alias, "from": a.get(alias), "to": version, "at": time.time()})
        a[alias], a["_history"] = version, history[-50:]
        tmp = self.aliases_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(a, indent=2))
        tmp.replace(self.aliases_path)                     # atomic swap: the API never reads a half-written file

    def production(self) -> str | None:
        return self.aliases().get("production")

    def rollback(self) -> str:
        """Points production back to the version it replaced."""
        hist = [h for h in self.aliases().get("_history", []) if h["alias"] == "production" and h["from"]]
        if not hist:
            raise RuntimeError("nothing to roll back to")
        self.set_alias("production", hist[-1]["from"])
        return hist[-1]["from"]


def promotion_decision(candidate: dict, production: dict | None, *, max_auc_drop: float = 0.005, min_pr_auc_gain: float = 0.0) -> tuple[bool, str]:
    """Gate: promote only if the candidate doesn't lose ranking quality on the shared evaluation set."""
    if production is None:
        return True, "no production model yet"
    if candidate["eval"]["roc_auc"] < production["eval"]["roc_auc"] - max_auc_drop:
        return False, f"ROC-AUC dropped {production['eval']['roc_auc']:.4f} -> {candidate['eval']['roc_auc']:.4f}"
    if candidate["eval"]["pr_auc"] < production["eval"]["pr_auc"] + min_pr_auc_gain - 1e-12:
        return False, f"PR-AUC did not improve ({production['eval']['pr_auc']:.4f} -> {candidate['eval']['pr_auc']:.4f})"
    return True, f"PR-AUC {production['eval']['pr_auc']:.4f} -> {candidate['eval']['pr_auc']:.4f}"
