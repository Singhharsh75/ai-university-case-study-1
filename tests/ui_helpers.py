"""Shared helpers for headless UI tests. The app has sidebar navigation; widgets that the chat reads (retrieval settings, answer
mode, cache switches...) keep their value across pages, so tests can set them through session state and read the metrics on the
Developer page."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def new_app(timeout: int = 60) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=timeout)
    at.run()
    assert not at.exception, at.exception
    return at


def go(at: AppTest, page: str) -> AppTest:
    at.session_state["nav"] = page
    at.run()
    return at


def login(at: AppTest, passcode: str = "test-pass") -> AppTest:
    go(at, "Developer")
    next(x for x in at.text_input if x.key == "dev_passcode").set_value(passcode)
    next(b for b in at.button if b.key == "dev_login").click()
    at.run()
    return at


def dev_app() -> AppTest:
    """App with the Developer page unlocked, left on AI Chat."""
    at = login(new_app())
    assert not at.exception, at.exception
    return go(at, "AI Chat")


def setv(at: AppTest, **values) -> AppTest:
    for k, v in values.items():
        at.session_state[k] = v
    at.run()
    return at


def ask(at: AppTest, question: str, mode: str | None = None) -> AppTest:
    """Type a question into the chat page (switching to it, and to `mode`, first)."""
    if mode:
        at.session_state["rag_mode"] = mode
    if not at.chat_input:
        go(at, "AI Chat")
    elif mode:
        at.run()
    at.chat_input[0].set_value(question).run()
    assert not at.exception, at.exception
    return at


def metric(at: AppTest, label: str):
    return next(m for m in at.metric if m.label == label)


def key_buttons(at: AppTest, prefix: str):
    return [b for b in at.button if b.key and b.key.startswith(prefix)]
