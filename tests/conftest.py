import shutil

import pytest

from riskpulse.pipeline import run


@pytest.fixture(scope="session")
def trained_registry(tmp_path_factory):
    """A registry with one production model trained on normal traffic (small, so the suite stays fast)."""
    root = tmp_path_factory.mktemp("registry")
    run(n=8000, seed=1, festival_frac=0.0, registry=str(root), log=lambda *_: None)
    return root


@pytest.fixture
def registry_copy(trained_registry, tmp_path):
    """A private copy for tests that promote or roll back models."""
    dst = tmp_path / "models"
    shutil.copytree(trained_registry, dst)
    return dst
