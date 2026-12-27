from __future__ import annotations

import logging
from collections.abc import Mapping

from promptlint.core.types import ProviderConfig
from promptlint.providers.base import ModelProvider
from promptlint.providers.openai_compatible import OpenAICompatibleProvider


def build_providers(configs: Mapping[str, ProviderConfig]) -> dict[str, ModelProvider]:
    providers: dict[str, ModelProvider] = {}
    for name, config in configs.items():
        if config.kind == "openai_compatible":
            providers[name] = OpenAICompatibleProvider(config)
        else:
            raise RuntimeError(f"Unknown provider kind: {config.kind}")
    return providers


async def close_providers(providers: Mapping[str, ModelProvider]) -> None:
    for provider in providers.values():
        try:
            await provider.aclose()
        except Exception:
            logging.getLogger(__name__).warning("Provider close failed")
