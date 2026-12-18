import pytest


@pytest.fixture(autouse=True)
def _dev_passcode(monkeypatch):
    """The Developer tab is locked unless DEV_PASSCODE is set, so every test run configures a known one."""
    monkeypatch.setenv("DEV_PASSCODE", "test-pass")
    monkeypatch.setenv("ANSWERABILITY_CHECK", "off")            # the gate makes extra model calls; tests that want it turn it on with fakes
    monkeypatch.setenv("DEFAULT_ANSWER_MODE", "Extractive")     # a real key in .env must never make a test call the paid API


@pytest.fixture(autouse=True)
def _workspace_dir(monkeypatch, tmp_path):
    """Uploads, conversations and settings are written under WORKSPACE_DIR; tests never touch the repo's data/ folder."""
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path / "workspace"))
