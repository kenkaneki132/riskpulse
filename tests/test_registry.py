import json

import pytest
from sklearn.dummy import DummyClassifier

from riskpulse.registry import Registry, promotion_decision


def _model():
    return DummyClassifier(strategy="prior").fit([[0], [1]], [0, 1])


def test_register_versions_and_meta(tmp_path):
    reg = Registry(tmp_path)
    assert reg.versions() == [] and reg.production() is None
    v1 = reg.register(_model(), {"eval": {"roc_auc": 0.8}})
    v2 = reg.register(_model(), {"eval": {"roc_auc": 0.9}})
    assert (v1, v2) == ("v1", "v2") and reg.versions() == ["v1", "v2"]
    assert reg.meta("v2")["eval"]["roc_auc"] == 0.9 and reg.meta("v2")["version"] == "v2" and "created" in reg.meta("v2")
    assert reg.load("v1").predict([[0]]).shape == (1,)


def test_versions_sort_numerically(tmp_path):
    reg = Registry(tmp_path)
    for _ in range(11):
        reg.register(_model(), {})
    assert reg.versions()[-2:] == ["v10", "v11"]


def test_aliases_history_and_rollback(tmp_path):
    reg = Registry(tmp_path)
    for _ in range(3):
        reg.register(_model(), {})
    reg.set_alias("production", "v1")
    reg.set_alias("production", "v2")
    reg.set_alias("candidate", "v3")
    assert reg.production() == "v2" and reg.aliases()["candidate"] == "v3"
    assert not (tmp_path / "aliases.tmp").exists()                 # atomic write leaves no temp file
    assert reg.rollback() == "v1" and reg.production() == "v1"
    hist = json.loads((tmp_path / "aliases.json").read_text())["_history"]
    assert [h["to"] for h in hist] == ["v1", "v2", "v3", "v1"]


def test_set_alias_unknown_version(tmp_path):
    reg = Registry(tmp_path)
    with pytest.raises(KeyError):
        reg.set_alias("production", "v9")


def test_rollback_without_history(tmp_path):
    reg = Registry(tmp_path)
    reg.register(_model(), {})
    reg.set_alias("production", "v1")
    with pytest.raises(RuntimeError):
        reg.rollback()


def ev(roc, pr):
    return {"eval": {"roc_auc": roc, "pr_auc": pr}}


def test_promotion_gate():
    assert promotion_decision(ev(0.8, 0.2), None)[0]
    assert promotion_decision(ev(0.90, 0.35), ev(0.88, 0.23))[0]
    ok, why = promotion_decision(ev(0.85, 0.40), ev(0.88, 0.23))
    assert not ok and "ROC-AUC" in why                               # better PR-AUC can't hide a ranking regression
    ok, why = promotion_decision(ev(0.88, 0.22), ev(0.88, 0.23))
    assert not ok and "PR-AUC" in why
    assert promotion_decision(ev(0.878, 0.25), ev(0.88, 0.23))[0]     # tiny ROC dip inside tolerance
    assert not promotion_decision(ev(0.90, 0.24), ev(0.88, 0.23), min_pr_auc_gain=0.02)[0]
