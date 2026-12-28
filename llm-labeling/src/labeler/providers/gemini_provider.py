"""Gemini via the plain REST API (stdlib only), with key rotation + RPM/RPD pacing.

Config (models.<A|B>):
  provider: gemini
  model: gemini-2.5-flash-lite
  rpm: 4            # per KEY. Use a bit less than the limit shown in AI Studio -> Limits
  rpd: 20           # per KEY, per model. The number shown in AI Studio -> Limits
  batch_size: 25    # rows per request (see README): the main lever when rpd is small
  options:
    keys_env: GEMINI_API_KEYS    # env var with comma-separated keys (falls back to GEMINI_API_KEY)
    relax_safety: false          # true -> safety thresholds BLOCK_NONE (use only if comments get blocked)
    thinking_budget: null        # e.g. 0 to disable thinking on models that allow it (check the docs)
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

from ..config import Config, ModelCfg
from .base import Completion
from .errors import BlockedError, FatalProviderError, ProviderError
from .keypool import KeyPool, mask

DEFAULT_BASE = "https://generativelanguage.googleapis.com/v1beta"
SAFETY = ["HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH",
          "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT"]
_sleep = time.sleep  # patched in tests


def load_keys(env_name: str = "GEMINI_API_KEYS") -> list[str]:
    raw = os.environ.get(env_name) or os.environ.get("GEMINI_API_KEY") or ""
    return [k.strip() for k in re.split(r"[,\s;]+", raw) if k.strip()]


def _post(url: str, key: str, body: dict, timeout: int = 120) -> tuple[int, dict]:
    req = urllib.request.Request(url, method="POST", data=json.dumps(body).encode("utf-8"),
                                 headers={"x-goog-api-key": key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, {"raw": raw[:500]}
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise ProviderError(f"network error: {getattr(e, 'reason', e)}") from e


def _retry_delay(data: dict) -> float | None:
    m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', json.dumps(data))
    return float(m.group(1)) if m else None


class GeminiProvider:
    def __init__(self, mcfg: ModelCfg, cfg: Config):
        self.m = mcfg
        keys = load_keys(str(mcfg.options.get("keys_env", "GEMINI_API_KEYS")))
        if not keys:
            raise FatalProviderError("no Gemini key: set GEMINI_API_KEYS=key1,key2 (or GEMINI_API_KEY) in .env")
        self.pool = KeyPool(keys, mcfg.rpm, mcfg.rpd, cfg.root / ".quota" / f"gemini_{mcfg.model}")
        self.url = f"{os.environ.get('GEMINI_BASE_URL', DEFAULT_BASE)}/models/{mcfg.model}:generateContent"

    def _body(self, system: str, user: str) -> dict:
        gen: dict = {"maxOutputTokens": self.m.max_tokens, "responseMimeType": "application/json"}
        if self.m.temperature is not None:
            gen["temperature"] = self.m.temperature
        if self.m.options.get("thinking_budget") is not None:
            gen["thinkingConfig"] = {"thinkingBudget": int(self.m.options["thinking_budget"])}
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": gen}
        if self.m.options.get("relax_safety"):
            body["safetySettings"] = [{"category": c, "threshold": "BLOCK_NONE"} for c in SAFETY]
        return body

    def complete(self, system: str, user: str) -> Completion:
        body = self._body(system, user)
        minute_hits = 0
        while True:
            key = self.pool.acquire()  # may raise QuotaExhausted / FatalProviderError
            status, data = _post(self.url, key, body)
            if status == 200:
                return self._completion(data)
            blob = json.dumps(data, ensure_ascii=False)
            msg = ((data.get("error") or {}).get("message") or blob)[:200] if isinstance(data, dict) else blob[:200]
            if status == 429:
                if "PerDay" in blob:  # this key is done for today -> use the others
                    self.pool.mark_exhausted(key)
                    continue
                minute_hits += 1
                if minute_hits > 5:
                    raise ProviderError(f"rate limited per minute repeatedly: {msg}")
                _sleep(_retry_delay(data) or 15.0)  # our pacing was too optimistic: wait as told
                continue
            if status in (400, 401, 403) and ("API key" in blob or status in (401, 403)):
                self.pool.disable(key)  # bad key: skip it, the others may be fine
                continue
            if status in (400, 404):
                raise FatalProviderError(f"HTTP {status}: {msg} (check the model name / request)")
            raise ProviderError(f"HTTP {status} (key {mask(key)}): {msg}")  # 5xx etc.: runner retries

    @staticmethod
    def _completion(data: dict) -> Completion:
        cands = data.get("candidates") or []
        parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        usage = data.get("usageMetadata") or {}
        block = (data.get("promptFeedback") or {}).get("blockReason")
        finish = cands[0].get("finishReason") if cands else None
        if block or not text.strip():
            raise BlockedError(f"blockReason={block}, finishReason={finish}")
        return Completion(text, usage.get("promptTokenCount") or 0,
                          (usage.get("candidatesTokenCount") or 0) + (usage.get("thoughtsTokenCount") or 0))
