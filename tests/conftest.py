import pytest


@pytest.fixture(autouse=True)
def _dev_passcode(monkeypatch):
    """The Developer tab is locked unless DEV_PASSCODE is set, so every test run configures a known one."""
    monkeypatch.setenv("DEV_PASSCODE", "test-pass")
