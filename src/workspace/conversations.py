"""Conversation persistence: one JSON file per conversation, per browser session. No database exists in this project, so
files are the established persistence mechanism (like the vault and golden set). Writes are atomic."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path

from hybrid_rag.data import DATA_DIR

SESSIONS_DIR = DATA_DIR / "sessions"
_ID = re.compile(r"[0-9a-f]{32}")


def new_id() -> str:
    return uuid.uuid4().hex


def valid_id(value: str | None) -> bool:
    return bool(value) and bool(_ID.fullmatch(value))


class ConversationStore:
    def __init__(self, base: Path, session_id: str):
        if not valid_id(session_id):
            raise ValueError("invalid session id")
        self.dir = Path(base) / session_id / "conversations"
        self.dir.mkdir(parents=True, exist_ok=True)

    def _file(self, conv_id: str) -> Path:
        if not valid_id(conv_id):
            raise ValueError("invalid conversation id")
        return self.dir / f"{conv_id}.json"

    def save(self, conv_id: str, mode: str, kb: str, messages: list[dict]) -> None:
        if not messages:
            return
        f = self._file(conv_id)
        try:
            created = json.loads(f.read_text()).get("created")
        except (FileNotFoundError, json.JSONDecodeError):
            created = None
        title = next((m["content"] for m in messages if m["role"] == "user"), "Conversation")[:80]
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps({"id": conv_id, "title": title, "mode": mode, "kb": kb, "created": created or now, "updated": now,
                                   "messages": messages}, default=str))
        os.replace(tmp, f)

    def load(self, conv_id: str) -> dict | None:
        try:
            return json.loads(self._file(conv_id).read_text())
        except (FileNotFoundError, json.JSONDecodeError, ValueError):
            return None

    def list(self) -> list[dict]:
        out = []
        for f in self.dir.glob("*.json"):
            try:
                d = json.loads(f.read_text())
                out.append({k: d[k] for k in ("id", "title", "mode", "kb", "created", "updated")} | {"turns": sum(m["role"] == "user" for m in d["messages"])})
            except (json.JSONDecodeError, KeyError):
                continue
        return sorted(out, key=lambda d: d["updated"], reverse=True)

    def delete(self, conv_id: str) -> bool:
        try:
            self._file(conv_id).unlink()
            return True
        except (FileNotFoundError, ValueError):
            return False
