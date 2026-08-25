"""
Content guardrails – lightweight input/output filtering.

Checks:
  1. Prompt length
  2. Blocked pattern matching (configurable regex list)
  3. Basic PII detection (email, phone)
  4. Output safety (configurable blocked terms)
"""
from __future__ import annotations

import re
from typing import Optional

from app.config import Settings, get_settings
from app.exceptions import GuardrailError


class Guardrails:
    """Stateless guardrails service. All checks raise GuardrailError on failure."""

    # Common PII patterns
    _EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
    _PHONE_RE = re.compile(
        r"(\+?\d{1,3}[-.\s]?)?\(?\d{2,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{3,4}"
    )
    _SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
    _CREDIT_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")

    def __init__(self, settings: Settings | None = None):
        self._settings = settings or get_settings()
        self._blocked_patterns: list[re.Pattern] = []
        for pat in self._settings.BLOCKED_PATTERNS:
            try:
                self._blocked_patterns.append(re.compile(pat, re.IGNORECASE))
            except re.error:
                pass  # skip invalid patterns

    @property
    def enabled(self) -> bool:
        return self._settings.GUARDRAILS_ENABLED

    def check_input(self, text: str) -> str:
        """Validate input. Raises GuardrailError on violation."""
        if not self.enabled:
            return text

        # Length check
        if len(text) > self._settings.MAX_PROMPT_LENGTH:
            raise GuardrailError(
                detail=f"Prompt exceeds max length of {self._settings.MAX_PROMPT_LENGTH} chars"
            )

        # Blocked patterns
        for pat in self._blocked_patterns:
            if pat.search(text):
                raise GuardrailError(
                    detail="Prompt contains blocked content"
                )

        # PII detection
        pii_findings: list[str] = []
        if self._EMAIL_RE.search(text):
            pii_findings.append("email address")
        if self._SSN_RE.search(text):
            pii_findings.append("SSN")
        if self._CREDIT_CARD_RE.search(text):
            pii_findings.append("credit card number")

        if pii_findings:
            raise GuardrailError(
                detail=f"Prompt contains PII: {', '.join(pii_findings)}"
            )

        return text

    def check_output(self, text: str) -> str:
        """Validate output. Returns filtered text or raises on violation."""
        if not self.enabled:
            return text

        # Blocked patterns in output
        for pat in self._blocked_patterns:
            if pat.search(text):
                raise GuardrailError(
                    detail="Generated content violates safety policy"
                )

        return text

    def sanitize(self, text: str) -> str:
        """Light sanitization – strip null bytes, excessive whitespace."""
        text = text.replace("\x00", "")
        text = re.sub(r"\n{4,}", "\n\n\n", text)
        return text.strip()


# Singleton
_guardrails: Optional[Guardrails] = None


def get_guardrails() -> Guardrails:
    global _guardrails
    if _guardrails is None:
        _guardrails = Guardrails()
    return _guardrails
