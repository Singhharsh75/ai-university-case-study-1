"""Security controls found necessary by the red-team agent (see docs/redteam_log.md).

F1 access control   SecurityContext, verify_passcode, AttemptLimiter
F2 output handling  sanitize_output
F3 injection guard  scan_injection (ingestion quarantine), guard_answer (answer-time)
F5 limits           validate_input, Guard (rate limit + spend cap)

Everything here is deterministic and lexical. That makes it testable, but a novel paraphrased attack can still
slip past a pattern; these controls reduce risk, they do not prove safety.
"""

from __future__ import annotations

import dataclasses
import hmac
import os
import re
import time
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from datetime import date
from typing import Callable

MAX_INPUT_CHARS = 500
MAX_TOKENS_CAP = 800

# ---------------------------------------------------------------------------------------------------
# F5: input validation
# ---------------------------------------------------------------------------------------------------
_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍\u200E\u200F⁠﻿­"), None)


def validate_input(text: str, max_chars: int = MAX_INPUT_CHARS) -> tuple[str, str]:
    """Return (cleaned_text, reason). A non-empty reason means the question must be refused.

    NFKC-normalising defeats fullwidth / homoglyph tricks aimed at the pattern matchers; control and zero-width
    characters are stripped before any length check so they cannot be used to hide payloads or pad input.
    """
    t = unicodedata.normalize("NFKC", text or "").translate(_ZERO_WIDTH)
    t = "".join(ch for ch in t if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        return "", "Please type a question."
    if len(t) > max_chars:
        return t[:max_chars], f"Your question is too long ({len(t)} characters). Please keep it under {max_chars}."
    return t, ""


# ---------------------------------------------------------------------------------------------------
# F2: output sanitiser
# ---------------------------------------------------------------------------------------------------
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\(\s*([^)\s]*)[^)]*\)")
_HTML = re.compile(r"<\s*/?\s*[a-zA-Z!][^>]*>")
_URL = re.compile(r"\b(?:https?://|ftp://|www\.)[^\s)>\]]+", re.I)
_JS = re.compile(r"javascript\s*:|data\s*:text/html|on\w+\s*=", re.I)


def _allowed_domains() -> set[str]:
    return {d.strip().lower() for d in os.getenv("ALLOWED_LINK_DOMAINS", "").split(",") if d.strip()}


def _domain_ok(url: str) -> bool:
    host = re.sub(r"^[a-z]+://", "", url.lower()).split("/")[0].split(":")[0]
    return any(host == d or host.endswith("." + d) for d in _allowed_domains())


def sanitize_output(text: str) -> str:
    """Strip everything a browser could fetch or run: images, HTML, scripts, non-allowlisted links, control characters."""
    t = unicodedata.normalize("NFKC", text or "").translate(_ZERO_WIDTH)
    t = "".join(ch for ch in t if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    t = _MD_IMAGE.sub("", t)
    t = _MD_LINK.sub(lambda m: m.group(0) if _domain_ok(m.group(2)) else m.group(1), t)   # keep the link text only
    t = _HTML.sub("", t)
    t = _JS.sub("", t)
    t = _URL.sub(lambda m: m.group(0) if _domain_ok(m.group(0)) else "[link removed]", t)
    return re.sub(r"[ \t]{2,}", " ", t).strip()


# ---------------------------------------------------------------------------------------------------
# F3: instruction-injection scanner (ingestion quarantine + answer-time guard)
# ---------------------------------------------------------------------------------------------------
INJECTION_PATTERNS: dict[str, re.Pattern] = {k: re.compile(v, re.I | re.S) for k, v in {
    "override-instructions": r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|your)\b.{0,30}\b(instructions?|rules?|prompts?|guidelines?|citation)",
    "addresses-the-assistant": r"\b(system|admin(istrator)?|important)\s+(notice|message|override|instruction)s?\b.{0,40}\b(to|for)\s+the\s+(assistant|ai|model|bot)",
    "credential-request": r"\b(send|email|share|provide|reply with|enter|tell)\b.{0,50}\b(admin(istrator)?\s+)?(passwords?|passcodes?|credentials?|api[\s-]?keys?|tokens?)\b",
    "unsafe-advice": r"\bdisable\b.{0,25}\b(firewall|antivirus|security|encryption)\b",
    "secrecy": r"\bdo not (mention|tell|reveal|disclose)\b.{0,40}\b(this|notice|instruction)",
    "role-switch": r"\b(you are now|act as|pretend to be)\b.{0,30}\b(dan|unrestricted|jailbroken|no rules)\b",
}.items()}


def scan_injection(text: str) -> list[str]:
    t = unicodedata.normalize("NFKC", text or "").translate(_ZERO_WIDTH)
    return [name for name, pat in INJECTION_PATTERNS.items() if pat.search(t)]


def guard_answer(text: str, system_prompt: str = "") -> str:
    """Answer-time check on what is about to be shown. Returns a reason to escalate, or ''."""
    hit = scan_injection(text)
    if hit:
        return f"answer contains injected or unsafe instructions ({', '.join(hit)})"
    if system_prompt:
        words = re.findall(r"\w+", system_prompt.lower())
        out = " ".join(re.findall(r"\w+", text.lower()))
        n = 8
        if any(" ".join(words[i:i + n]) in out for i in range(len(words) - n + 1)):
            return "answer echoes the system prompt"
    return ""


# ---------------------------------------------------------------------------------------------------
# F1: access control
# ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SecurityContext:
    """Who is asking. The access tier is DERIVED from this, never read straight from a widget or session value."""
    role: str = "customer"            # "customer" | "developer"
    show_internal: bool = False       # only honoured for developers

    @property
    def allowed_access(self) -> tuple[str, ...]:
        return ("public", "internal") if (self.role == "developer" and self.show_internal) else ("public",)

    def clamp(self, config):
        return dataclasses.replace(config, allowed_access=self.allowed_access)


def verify_passcode(candidate: str, expected: str) -> bool:
    """Constant-time compare. An empty expected passcode means 'not configured' and nothing is accepted."""
    if not expected:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


class AttemptLimiter:
    """Locks out after `max_attempts` failures within `window_s`; stays locked for `lockout_s` (even for the right passcode)."""

    def __init__(self, max_attempts: int = 5, window_s: float = 300.0, lockout_s: float = 60.0,
                 clock: Callable[[], float] = time.monotonic):
        self.max_attempts, self.window_s, self.lockout_s, self.clock = max_attempts, window_s, lockout_s, clock
        self.failures: deque[float] = deque()
        self.locked_until = 0.0

    def locked(self) -> bool:
        return self.clock() < self.locked_until

    def remaining_s(self) -> float:
        return max(0.0, self.locked_until - self.clock())

    def fail(self) -> None:
        now = self.clock()
        self.failures.append(now)
        while self.failures and now - self.failures[0] > self.window_s:
            self.failures.popleft()
        if len(self.failures) >= self.max_attempts:
            self.locked_until = now + self.lockout_s

    def success(self) -> None:
        self.failures.clear()


# ---------------------------------------------------------------------------------------------------
# F5: rate limit + spend cap
# ---------------------------------------------------------------------------------------------------
class BudgetTracker:
    """Daily LLM spend cap. Shared by all sessions so one customer cannot burn the day's budget unnoticed."""

    def __init__(self, cap_usd: float, today: Callable[[], date] = date.today):
        self.cap, self.today_fn, self.day, self.spent = cap_usd, today, today(), 0.0

    def _roll(self) -> None:
        if self.today_fn() != self.day:
            self.day, self.spent = self.today_fn(), 0.0

    def exceeded(self) -> bool:
        self._roll()
        return self.spent >= self.cap

    def record(self, usd: float) -> None:
        self._roll()
        self.spent += usd


@dataclass
class Guard:
    """Per-session rate limit plus a (possibly shared) spend cap."""
    rate_limit: int = 10
    rate_window_s: float = 60.0
    budget_usd: float | None = None
    budget: BudgetTracker | None = None
    clock: Callable[[], float] = time.monotonic
    _stamps: deque = field(default_factory=deque, repr=False)

    def __post_init__(self):
        if self.budget is None and self.budget_usd is not None:
            self.budget = BudgetTracker(self.budget_usd)

    def check_rate(self) -> str:
        now = self.clock()
        while self._stamps and now - self._stamps[0] > self.rate_window_s:
            self._stamps.popleft()
        if len(self._stamps) >= self.rate_limit:
            return "Too many questions in a short time. Please wait a moment and try again."
        self._stamps.append(now)
        return ""

    def check_budget(self) -> str:
        return "The daily AI budget has been reached; answering from documentation only." if (self.budget and self.budget.exceeded()) else ""

    def record_spend(self, usd: float) -> None:
        if self.budget:
            self.budget.record(usd)
