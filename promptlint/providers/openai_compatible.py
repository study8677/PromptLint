from __future__ import annotations

from typing import Any

from promptlint.core.types import ModelOutput, ModelSpec, Prompt, ProviderConfig, SamplingConfig
from promptlint.providers.base import ModelProvider
from promptlint.providers.http import JsonClient, ProviderError, RetryableProviderError
from promptlint.utils.data import redact

__all__ = ["OpenAICompatibleProvider", "ProviderError", "RetryableProviderError"]


class OpenAICompatibleProvider(JsonClient, ModelProvider):
    """OpenAI-compatible provider using /chat/completions."""

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self.name = config.name

    async def generate_async(
        self, prompt: Prompt, model: ModelSpec, sampling: SamplingConfig
    ) -> ModelOutput:
        config = self.config
        if config is None:
            raise ProviderError("Provider config is required")
        payload: dict[str, Any] = {
            "model": model.name,
            "messages": [{"role": "user", "content": prompt.text}],
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "max_tokens": sampling.max_tokens,
        }
        if sampling.seed is not None:
            payload["seed"] = sampling.seed
        params = config.metadata.get("params", {})
        if not isinstance(params, dict):
            raise ProviderError("metadata.params must be a mapping")
        payload.update(params)
        data = await self.post_json(config, payload)
        return ModelOutput(
            _extract_text(data), {"response": redact(data)}, _extract_usage(data)
        )


def _extract_text(payload: dict[str, Any]) -> str:
    if isinstance(payload, dict):
        choices = payload.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            choice = choices[0]
            message = choice.get("message")
            text = message.get("content") if isinstance(message, dict) else None
            if text is None:
                text = choice.get("text")
        else:
            text = payload.get("output_text")
            if text is None:
                text = payload.get("content")
        if isinstance(text, str):
            return text
    raise ProviderError("Missing or malformed response text")


def _extract_usage(payload: dict[str, Any]) -> dict[str, int]:
    if not isinstance(payload, dict):
        raise ProviderError("Malformed usage")
    usage = payload.get("usage")
    if usage is None:
        return {}
    if not isinstance(usage, dict):
        raise ProviderError("Malformed usage")
    return {
        k: v
        for k, v in usage.items()
        if k in ("prompt_tokens", "completion_tokens", "total_tokens")
        and type(v) is int
        and 0 <= v <= 2**63 - 1
    }
