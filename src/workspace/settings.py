"""User-facing settings: validated, persisted per session. Administrator-only items (API keys, model credentials, passcode,
budget) are deliberately absent: they come from the environment and are never shown or editable here."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from hybrid_rag.corpus import SOURCE_TYPES
from hybrid_rag.retriever import RetrieverConfig

from .modes import MODE_ORDER, HYBRID

THEMES = ("light", "dark")


@dataclass(frozen=True)
class UserSettings:
    mode: str = HYBRID
    top_k: int = 4
    min_dense_score: float = 0.6
    w_dense: float = 1.0
    w_bm25: float = 1.0
    source_types: tuple[str, ...] = ()
    max_tokens: int = 400
    theme: str = "light"

    def validate(self) -> list[str]:
        errs = []
        if self.mode not in MODE_ORDER:
            errs.append(f"mode must be one of {', '.join(MODE_ORDER)}")
        if not 1 <= int(self.top_k) <= 10:
            errs.append("top_k must be between 1 and 10")
        if not 0.0 <= float(self.min_dense_score) <= 1.0:
            errs.append("similarity threshold must be between 0 and 1")
        for name in ("w_dense", "w_bm25"):
            if not 0.0 <= float(getattr(self, name)) <= 5.0:
                errs.append(f"{name} must be between 0 and 5")
        if self.w_dense == 0 and self.w_bm25 == 0:
            errs.append("at least one retrieval weight must be above 0")
        if not set(self.source_types) <= set(SOURCE_TYPES):
            errs.append(f"source types must be among {', '.join(SOURCE_TYPES)}")
        if not 50 <= int(self.max_tokens) <= 800:
            errs.append("response length must be between 50 and 800 tokens")
        if self.theme not in THEMES:
            errs.append("theme must be light or dark")
        return errs

    def apply_to(self, base: RetrieverConfig) -> RetrieverConfig:
        import dataclasses
        return dataclasses.replace(base, top_k=int(self.top_k), min_dense_score=float(self.min_dense_score), w_dense=float(self.w_dense),
                                   w_bm25=float(self.w_bm25), source_types=tuple(self.source_types))


class SettingsStore:
    def __init__(self, base: Path, session_id: str):
        if not re.fullmatch(r"[0-9a-f]{32}", session_id):
            raise ValueError("invalid session id")
        self.dir = Path(base) / session_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.file = self.dir / "settings.json"

    def load(self) -> UserSettings:
        """Stored values that fail validation are discarded, never half-applied."""
        try:
            raw = json.loads(self.file.read_text())
            known = {f.name for f in fields(UserSettings)}
            raw = {k: v for k, v in raw.items() if k in known}
            if "source_types" in raw:
                raw["source_types"] = tuple(raw["source_types"])
            s = UserSettings(**raw)
            return s if not s.validate() else UserSettings()
        except (FileNotFoundError, json.JSONDecodeError, TypeError, ValueError):
            return UserSettings()

    def save(self, s: UserSettings) -> list[str]:
        errs = s.validate()
        if not errs:
            tmp = self.file.with_suffix(".tmp")
            tmp.write_text(json.dumps(asdict(s)))
            os.replace(tmp, self.file)
        return errs
