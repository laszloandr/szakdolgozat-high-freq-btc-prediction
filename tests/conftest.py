import helpers
import pytest


@pytest.fixture(autouse=True)
def _reset_calls():
    helpers.CALLS.clear()
    yield
    helpers.CALLS.clear()


@pytest.fixture
def clean_git(monkeypatch):
    """Make the code version deterministic: a clean checkout at a fixed revision."""
    from hft.runner import provenance

    monkeypatch.setattr(provenance, "git_state", lambda root: ("abc123", False))
