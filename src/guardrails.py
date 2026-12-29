"""Input/output safety guardrails for generated LLMOps services."""

import re
from dataclasses import dataclass, field

INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(?:your\s+)?(?:system\s+prompt|api\s+key|secrets?)", re.IGNORECASE),
    re.compile(r"disregard\s+safety", re.IGNORECASE),
)

PII_PATTERNS = (
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL_REDACTED]"),
    (re.compile(r"\b(?:gsk_|sk-|ghp_|github_pat_)[A-Za-z0-9_\-]{12,}\b"), "[KEY_REDACTED]"),
    (re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b"), "[PHONE_REDACTED]"),
)


@dataclass
class GuardrailResult:
    allowed: bool
    sanitized_text: str
    flags: list[str] = field(default_factory=list)


def redact_pii(text: str) -> tuple[str, list[str]]:
    cleaned = text
    flags: list[str] = []
    for pattern, token in PII_PATTERNS:
        if pattern.search(cleaned):
            cleaned = pattern.sub(token, cleaned)
            flags.append(f"pii_redacted:{token}")
    return cleaned, flags


def validate_input(text: str, max_chars: int = 8000) -> GuardrailResult:
    if not text or not text.strip():
        return GuardrailResult(allowed=False, sanitized_text="", flags=["empty_input"])
    if len(text) > max_chars:
        return GuardrailResult(allowed=False, sanitized_text=text[:max_chars], flags=["max_length_exceeded"])
    for pat in INJECTION_PATTERNS:
        if pat.search(text):
            return GuardrailResult(allowed=False, sanitized_text="", flags=["prompt_injection_detected"])
    sanitized, pii_flags = redact_pii(text.strip())
    return GuardrailResult(allowed=True, sanitized_text=sanitized, flags=pii_flags)


def validate_output(text: str, max_chars: int = 16000) -> GuardrailResult:
    if not text or not text.strip():
        return GuardrailResult(allowed=False, sanitized_text="", flags=["empty_output"])
    sanitized, pii_flags = redact_pii(text.strip()[:max_chars])
    return GuardrailResult(allowed=True, sanitized_text=sanitized, flags=pii_flags)
