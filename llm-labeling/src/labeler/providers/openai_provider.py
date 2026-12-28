"""OpenAI chat completions, with key rotation + RPM/TPM/RPD pacing and rate-limit handling.

Config (models.<A|B>) - the pacing fields are optional but needed on low-limit tiers:
  provider: openai
  model: gpt-5.5
  rpm: 2          # per KEY, a bit below the limit shown in the OpenAI dashboard
  tpm: 9000       # per KEY. Estimated as (input + max_tokens) per request
  rpd: 50         # per KEY
  batch_size: 20  # rows per request
  options:
    keys_env: OPENAI_API_KEYS    # comma-separated; falls back to OPENAI_API_KEY
    reasoning_effort: low        # none|low|medium|high... Reasoning tokens are BILLED as output and count
                                 # toward max_tokens: lowering this matters a lot for reasoning models
    json_mode: true
"""
from __future__ import annotations

import os
import re
import time

from ..config import Config, ModelCfg
from .base import Completion
from .errors import BlockedError, FatalProviderError, ProviderError
from .keypool import KeyPool, mask
from .ratelimit import classify, estimate_tokens, parse_wait

_sleep = time.sleep  # patched in tests


def load_keys(env_name: str = "OPENAI_API_KEYS") -> list[str]:
    raw = os.environ.get(env_name) or os.environ.get("OPENAI_API_KEY") or ""
    return [k.strip() for k in re.split(r"[,\s;]+", raw) if k.strip()]


class OpenAIProvider:
    def __init__(self, mcfg: ModelCfg, cfg: Config):
        self.m = mcfg
        keys = load_keys(str(mcfg.options.get("keys_env", "OPENAI_API_KEYS")))
        if not keys:
            raise FatalProviderError("no OpenAI key: set OPENAI_API_KEY (or OPENAI_API_KEYS=k1,k2) in .env")
        self.clients = {k: self._make_client(k) for k in keys}
        self.pool = KeyPool(keys, mcfg.rpm, mcfg.rpd, cfg.root / ".quota" / f"openai_{mcfg.model}", tpm=mcfg.tpm)

    @staticmethod
    def _make_client(key: str):
        try:
            import openai
        except ImportError as e:  # pragma: no cover
            raise FatalProviderError("pip install 'llm-labeling[openai]'") from e
        # max_retries=0: the SDK's hidden retries would spend our tiny per-minute / per-day budget unseen
        return openai.OpenAI(api_key=key, max_retries=0, timeout=180)

    def _call(self, key: str, system: str, user: str) -> Completion:
        kwargs: dict = {}
        if self.m.temperature is not None:
            kwargs["temperature"] = self.m.temperature
        if self.m.options.get("reasoning_effort"):
            kwargs["reasoning_effort"] = str(self.m.options["reasoning_effort"])
        # JSON mode needs the word "JSON" in the prompt (the template has it)
        if self.m.options.get("json_mode", True):
            kwargs["response_format"] = {"type": "json_object"}
        resp = self.clients[key].chat.completions.create(
            model=self.m.model, max_completion_tokens=self.m.max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **kwargs)
        choice = resp.choices[0]
        text = choice.message.content or ""
        u = resp.usage
        if not text.strip():
            raise BlockedError(f"empty output (finish_reason={choice.finish_reason}); if 'length': raise max_tokens "
                               f"or lower options.reasoning_effort (reasoning tokens count toward max_tokens)")
        return Completion(text, getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0)

    def complete(self, system: str, user: str) -> Completion:
        est = estimate_tokens(system) + estimate_tokens(user) + self.m.max_tokens
        minute_hits = 0
        while True:
            key = self.pool.acquire(tokens=est)  # may raise QuotaExhausted / FatalProviderError
            try:
                return self._call(key, system, user)
            except (BlockedError, FatalProviderError):
                raise
            except Exception as e:  # noqa: BLE001 - classify SDK errors without importing the SDK
                kind, msg = classify(e)
                if kind == "daily":
                    self.pool.mark_exhausted(key)
                    continue
                if kind == "minute":
                    minute_hits += 1
                    if minute_hits > 6:
                        raise ProviderError(f"rate limited per minute repeatedly: {msg[:200]}") from e
                    _sleep((parse_wait(msg) or 20.0) + 1.0)
                    continue
                if kind == "no_credit":
                    raise FatalProviderError(f"OpenAI account has no credit / quota: {msg[:200]}") from e
                if kind == "auth":
                    self.pool.disable(key)
                    continue
                if kind in ("not_found", "bad_request"):
                    raise FatalProviderError(f"{kind}: {msg[:300]} (check model name / unsupported parameter such as "
                                             f"temperature -> set `temperature: null`)") from e
                raise ProviderError(f"{type(e).__name__} (key {mask(key)}): {msg[:200]}") from e
