"""Local, deterministic PII redaction applied before any sample enters a training dataset."""
from __future__ import annotations

import re
from dataclasses import dataclass

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]){11,30}\b")),
    (
        "API_KEY",
        re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,})\b"),
    ),
    ("IPV4", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")),
    (
        "PHONE",
        re.compile(r"(?<!\w)(?:\+|00)\d[\d\s().-]{7,17}\d(?!\w)"),
    ),
    (
        "CARD",
        re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
    ),
]


@dataclass(slots=True)
class RedactionResult:
    text: str
    redactions: dict[str, int]


def _luhn_ok(digits: str) -> bool:
    if len(set(digits)) == 1:
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


class PIIRedactor:
    def redact(self, text: str) -> RedactionResult:
        counts: dict[str, int] = {}
        out = text
        for label, pattern in _PATTERNS:
            def repl(match: re.Match[str]) -> str:
                raw = match.group(0)
                if label == "CARD":
                    digits = re.sub(r"\D", "", raw)
                    if not (13 <= len(digits) <= 19 and _luhn_ok(digits)):
                        return raw
                counts[label] = counts.get(label, 0) + 1
                return f"[REDACTED_{label}]"

            out = pattern.sub(repl, out)
        return RedactionResult(text=out, redactions=counts)
