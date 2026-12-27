from __future__ import annotations

from typing import Any

from promptlint.core.types import EmbeddingConfig, ProviderConfig
from promptlint.providers.http import JsonClient, ProviderError, RetryableProviderError
from promptlint.utils.embeddings import valid_vector


class EmbeddingError(ProviderError):
    """Invalid embedding request or response."""


class RetryableEmbeddingError(EmbeddingError):
    """Transient embedding failure."""


class OpenAICompatibleEmbedder(JsonClient):
    def __init__(self, provider: ProviderConfig, config: EmbeddingConfig) -> None:
        self.provider = provider
        self.config = config

    async def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            payload = await self.post_json(
                self.provider, {"model": self.config.model, "input": texts}, embedding=True
            )
        except RetryableProviderError as exc:
            raise RetryableEmbeddingError(str(exc)) from exc
        except ProviderError as exc:
            raise EmbeddingError(str(exc)) from exc
        vectors = _extract_embeddings(payload)
        if len(vectors) != len(texts):
            raise EmbeddingError("Embedding count mismatch")
        return vectors


def _extract_embeddings(payload: dict[str, Any]) -> list[list[float]]:
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list) or not data:
        raise EmbeddingError("Missing embedding data")
    indexed = any(isinstance(item, dict) and "index" in item for item in data)
    vectors: dict[int, list[float]] = {}
    for position, item in enumerate(data):
        if not isinstance(item, dict) or not valid_vector(item.get("embedding")):
            raise EmbeddingError("Invalid embedding vector")
        index = item.get("index") if indexed else position
        if type(index) is not int or not 0 <= index < len(data) or index in vectors:
            raise EmbeddingError("Invalid embedding index")
        vectors[index] = item["embedding"]
    if len({len(v) for v in vectors.values()}) != 1:
        raise EmbeddingError("Inconsistent embedding dimensions")
    return [vectors[i] for i in range(len(data))]
