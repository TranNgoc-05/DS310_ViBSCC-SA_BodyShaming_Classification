"""Helpers to understand rate-limit errors from OpenAI-style APIs (duck-typed: no SDK import needed)."""
from __future__ import annotations

import re

_DAILY = re.compile(r"per day|\(rpd\)|\(tpd\)|requests per day|tokens per day", re.I)
_NO_CREDIT = re.compile(r"insufficient_quota|exceeded your current quota|billing", re.I)


def estimate_tokens(text: str) -> int:
    """Conservative token estimate (Vietnamese tokenises badly): about 2.5 characters per token."""
    return int(len(text) / 2.5) + 1


def parse_wait(text: str) -> float | None:
    """'try again in 1m30s' / '6.5s' / '120ms' -> seconds."""
    t = text.lower()
    i = t.find("try again in")
    seg = t[i + 12:i + 40] if i >= 0 else t
    m = re.search(r"(\d+)m(\d+(?:\.\d+)?)s", seg)
    if m:
        return int(m.group(1)) * 60 + float(m.group(2))
    m = re.search(r"(\d+(?:\.\d+)?)ms", seg)
    if m:
        return float(m.group(1)) / 1000
    m = re.search(r"(\d+(?:\.\d+)?)s", seg)
    return float(m.group(1)) if m else None


def classify(exc: Exception) -> tuple[str, str]:
    """Return (kind, message). kind: daily | minute | no_credit | auth | not_found | bad_request | other."""
    status = getattr(exc, "status_code", None)
    msg = str(getattr(exc, "message", None) or exc)
    body = getattr(exc, "body", None)
    text = f"{msg} {body}" if body else msg
    if status == 429:
        if _NO_CREDIT.search(text):
            return "no_credit", msg
        return ("daily" if _DAILY.search(text) else "minute"), msg
    if status in (401, 403):
        return "auth", msg
    if status == 404:
        return "not_found", msg
    if status == 400:
        return "bad_request", msg
    return "other", msg
