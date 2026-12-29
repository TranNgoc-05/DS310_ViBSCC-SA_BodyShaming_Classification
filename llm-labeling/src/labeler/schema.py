"""Parse + validate a model's raw output."""
from __future__ import annotations

import json
import re
from typing import Any

from .config import Config

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _extract_json(raw: str) -> Any:
    s = _FENCE.sub("", raw.strip())
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        i, j = s.find("{"), s.rfind("}")
        if i != -1 and j > i:
            return json.loads(s[i : j + 1])
        raise


def validate_item(obj: Any, cfg: Config) -> tuple[dict[str, dict[str, Any]] | None, str | None]:
    """Validate ONE row's answer: {task: {label, confidence?, reason?}} -> normalised dict or an error."""
    if not isinstance(obj, dict):
        return None, "answer is not a JSON object"
    parsed: dict[str, dict[str, Any]] = {}
    for task in cfg.tasks:
        item = obj.get(task)
        if not isinstance(item, dict):
            return None, f"missing task {task!r}"
        label = str(item.get("label", "")).strip()
        canon = {a.lower(): a for a in cfg.allowed(task)}
        if label.lower() not in canon:
            return None, f"task {task!r}: label {label!r} not allowed"
        conf = item.get("confidence")
        try:
            conf = min(1.0, max(0.0, float(conf))) if conf is not None else None
        except (TypeError, ValueError):
            conf = None
        parsed[task] = {"label": canon[label.lower()], "confidence": conf, "reason": str(item.get("reason", ""))[:200]}
    return parsed, None


def parse_output(raw: str, cfg: Config) -> tuple[dict[str, dict[str, Any]] | None, str | None]:
    """Single-row mode. Return ({task: {...}}, None) or (None, error message)."""
    try:
        obj = _extract_json(raw)
    except Exception as e:  # noqa: BLE001
        return None, f"invalid JSON: {e}"
    return validate_item(obj, cfg)


def parse_batch_output(raw: str, cfg: Config, n: int) -> tuple[dict[str, dict], dict[str, str]]:
    """Batch mode: {"results": [{"id": "1", <task>: {...}, ...}, ...]} for n rows with ids "1".."n".

    Returns (ok, errors) keyed by id. Missing / duplicate / invalid ids never break the other rows.
    """
    ids = [str(i) for i in range(1, n + 1)]
    try:
        obj = _extract_json(raw)
    except Exception as e:  # noqa: BLE001
        return {}, {i: f"invalid JSON: {e}" for i in ids}
    items = obj.get("results") if isinstance(obj, dict) else obj
    if not isinstance(items, list):
        return {}, {i: "response has no `results` list" for i in ids}
    ok: dict[str, dict] = {}
    errors: dict[str, str] = {}
    for it in items:
        rid = str(it.get("id", "")).strip() if isinstance(it, dict) else ""
        if rid not in ids or rid in ok or rid in errors:  # unknown id or duplicate: ignore
            continue
        parsed, err = validate_item(it, cfg)
        if parsed is not None:
            ok[rid] = parsed
        else:
            errors[rid] = err or "invalid"
    for i in ids:
        if i not in ok and i not in errors:
            errors[i] = "missing from the model's response"
    return ok, errors
