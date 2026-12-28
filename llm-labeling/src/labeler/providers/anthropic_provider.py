from __future__ import annotations

from ..config import ModelCfg
from .base import Completion


class AnthropicProvider:
    def __init__(self, mcfg: ModelCfg):
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("pip install 'llm-labeling[anthropic]'") from e
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.m = mcfg

    def complete(self, system: str, user: str) -> Completion:
        kwargs = {}
        if self.m.temperature is not None:
            kwargs["temperature"] = self.m.temperature
        resp = self.client.messages.create(
            model=self.m.model,
            max_tokens=self.m.max_tokens,
            # cache_control: the long fixed prompt is billed at the cheaper cached rate on repeat calls
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            **kwargs,
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return Completion(text, resp.usage.input_tokens, resp.usage.output_tokens)
