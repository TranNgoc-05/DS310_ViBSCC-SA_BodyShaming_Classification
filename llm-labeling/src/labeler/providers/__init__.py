from __future__ import annotations

from ..config import Config, ModelCfg
from .base import Completion, Provider


def make_provider(mcfg: ModelCfg, cfg: Config) -> Provider:
    if mcfg.provider == "anthropic":
        from .anthropic_provider import AnthropicProvider

        return AnthropicProvider(mcfg)
    if mcfg.provider == "openai":
        from .openai_provider import OpenAIProvider

        return OpenAIProvider(mcfg, cfg)
    if mcfg.provider == "gemini":
        from .gemini_provider import GeminiProvider

        return GeminiProvider(mcfg, cfg)
    if mcfg.provider == "mock":
        from .mock_provider import MockProvider

        return MockProvider(mcfg, cfg)
    raise ValueError(
        f"Unknown provider {mcfg.provider!r}. Add one in src/labeler/providers/ "
        f"(implement `complete(system, user) -> Completion`) and register it here."
    )


__all__ = ["make_provider", "Completion", "Provider"]
