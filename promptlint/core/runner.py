from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from collections.abc import Awaitable, Sequence
from dataclasses import asdict, dataclass, replace
from itertools import product
from typing import Any, Callable

from tqdm import tqdm

from promptlint.aggregators.base import Aggregator
from promptlint.cache.sqlite_cache import CacheStore
from promptlint.config.loader import SuiteSpec
from promptlint.core.types import (
    AggregateScore,
    Measure,
    ModelOutput,
    ModelSpec,
    Prompt,
    ProviderConfig,
    RunResult,
    SamplingConfig,
)
from promptlint.embeddings.openai_compatible import EmbeddingError, OpenAICompatibleEmbedder
from promptlint.evaluators.base import Evaluator
from promptlint.providers.base import ModelProvider
from promptlint.providers.http import OPENAI_BASE
from promptlint.utils.data import finite, jsonable, redact, safe_error
from promptlint.utils.embeddings import valid_vector

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PromptResult:
    prompt: Prompt
    runs: Sequence[RunResult]
    measures: Sequence[Measure]
    score: AggregateScore


@dataclass(frozen=True)
class SuiteResult:
    suite: SuiteSpec
    prompt_results: Sequence[PromptResult]


class SuiteRunner:
    def __init__(
        self,
        providers: dict[str, ModelProvider],
        evaluator: Evaluator,
        aggregator: Aggregator,
        cache: CacheStore | None = None,
        embedder: OpenAICompatibleEmbedder | None = None,
        concurrency: int = 8,
        show_progress: bool = True,
    ) -> None:
        self.providers = providers
        self.evaluator = evaluator
        self.aggregator = aggregator
        self.cache = cache
        self.embedder = embedder
        self.concurrency = max(1, concurrency)
        self.show_progress = show_progress

    async def run(self, suite: SuiteSpec) -> SuiteResult:
        models = suite.ladder.ordered()
        for model in models:
            if model.provider not in self.providers:
                raise RuntimeError(f"Provider not configured: {model.provider}")
        if self.embedder and self.embedder.config.batch_size < 1:
            raise ValueError("batch_size must be positive")

        width = len(models) * len(suite.sampling)
        total = len(suite.prompts) * width
        cache = self.cache if suite.run.use_cache else None
        jobs = enumerate(product(suite.prompts, models, suite.sampling))
        completed: dict[int, RunResult] = {}
        progress = tqdm(total=total, desc="Runs", disable=not self.show_progress)

        # A bounded set of workers shares the iterator on this event loop.
        async def worker() -> None:
            for index, (prompt, model, sampling) in jobs:
                completed[index] = await self._run_single(prompt, model, sampling, cache)
                progress.update(1)

        tasks = [asyncio.create_task(worker()) for _ in range(min(total, self.concurrency))]
        try:
            await asyncio.gather(*tasks)
        finally:
            progress.close()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        ordered = [completed[i] for i in range(total)]
        if self.embedder:
            ordered = await _attach_embeddings(ordered, self.embedder, cache, suite)
        results = []
        for i, prompt in enumerate(suite.prompts):
            runs = ordered[i * width : (i + 1) * width]
            measures = self.evaluator.evaluate(prompt, runs)
            score = self.aggregator.aggregate(prompt, measures)
            costs = [run.cost_usd for run in runs if run.cost_usd is not None]
            if costs and finite(sum(costs)):
                score = replace(score, details={**score.details, "cost_usd": sum(costs)})
            results.append(PromptResult(prompt, runs, measures, score))
        return SuiteResult(suite, results)

    async def _run_single(
        self,
        prompt: Prompt,
        model: ModelSpec,
        sampling: SamplingConfig,
        cache: CacheStore | None,
    ) -> RunResult:
        provider = self.providers[model.provider]
        output = None
        duration = None
        if cache:
            key = _run_cache_key(prompt, model, sampling, provider.config)
            entry = await _read_cache(cache.get_run, key)
            if (
                entry
                and isinstance(entry.get("output_text"), str)
                and isinstance(entry.get("usage"), dict)
            ):
                usage = entry["usage"]
                if all(type(v) is int and 0 <= v <= 2**63 - 1 for v in usage.values()):
                    output = ModelOutput(entry["output_text"], entry.get("raw"), usage)
                    duration = entry.get("duration_ms")
        cached = output is not None
        if output is None:
            start = time.perf_counter()
            try:
                output = await provider.generate_async(prompt, model, sampling)
            except Exception as exc:
                return RunResult(
                    prompt.id,
                    model,
                    sampling,
                    ModelOutput(""),
                    int((time.perf_counter() - start) * 1000),
                    False,
                    metadata={"cached": False, "error": safe_error(exc)},
                )
            duration = int((time.perf_counter() - start) * 1000)
            if cache:
                await _write_cache(
                    cache.set_run,
                    key,
                    {
                        "output_text": output.text,
                        "usage": output.usage,
                        "duration_ms": duration,
                        "raw": redact(output.raw),
                    },
                )

        return RunResult(
            prompt.id,
            model,
            sampling,
            output,
            duration,
            prompt_tokens=output.usage.get("prompt_tokens"),
            completion_tokens=output.usage.get("completion_tokens"),
            total_tokens=output.usage.get("total_tokens"),
            cost_usd=_estimate_cost(output.usage, model, provider.config),
            metadata={"cached": cached},
        )


async def _read_cache(
    read: Callable[[str], Awaitable[dict[str, Any] | None]], key: str
) -> dict[str, Any] | None:
    try:
        return await read(key)
    except Exception:
        logger.warning("Cache read failed")
        return None


async def _write_cache(
    write: Callable[[str, dict[str, Any]], Awaitable[None]], key: str, value: dict[str, Any]
) -> None:
    try:
        await write(key, value)
    except Exception:
        logger.warning("Cache write failed")


async def _attach_embeddings(
    runs: list[RunResult],
    embedder: OpenAICompatibleEmbedder,
    cache: CacheStore | None,
    suite: SuiteSpec,
) -> list[RunResult]:
    config = embedder.config
    provider = getattr(embedder, "provider", None) or suite.providers.get(config.provider)
    texts = dict.fromkeys(r.output.text for r in runs if r.success and r.output.text)
    keys = {
        text: _hash_payload(
            {
                "provider": _identity(provider),
                "name": config.provider,
                "model": config.model,
                "text": text,
            }
        )
        for text in texts
    }
    missing = []
    metadata: dict[str, dict[str, Any]] = {}
    for text, key in keys.items():
        entry = await _read_cache(cache.get_embedding, key) if cache else None
        if entry and valid_vector(entry.get("vector")):
            metadata[text] = {"embedding": entry["vector"], "embedding_model": config.model}
        else:
            missing.append(text)
    for start in range(0, len(missing), config.batch_size):
        batch = missing[start : start + config.batch_size]
        try:
            vectors = await embedder.embed(batch)
            if len(vectors) != len(batch) or not all(valid_vector(v) for v in vectors):
                raise EmbeddingError("Invalid embedding batch or count mismatch")
        except Exception as exc:
            logger.warning("Embedding batch failed, using text similarity")
            for text in batch:
                metadata[text] = {"embedding_error": safe_error(exc)}
            continue
        for text, vector in zip(batch, vectors):
            metadata[text] = {"embedding": vector, "embedding_model": config.model}
            if cache:
                await _write_cache(
                    cache.set_embedding, keys[text], {"model": config.model, "vector": vector}
                )
    return [
        replace(r, metadata={**r.metadata, **metadata.get(r.output.text, {})}) for r in runs
    ]


def _identity(config: ProviderConfig | None) -> dict[str, Any]:
    if config is None:
        return {}
    base = config.api_base or (OPENAI_BASE if config.name == "openai" else "")
    return {
        "name": config.name,
        "kind": config.kind,
        "api_base": base,
        "metadata": config.metadata,
        "api_key_env": config.api_key_env,
        "credential": os.getenv(config.api_key_env) if config.api_key_env else None,
    }


def _run_cache_key(
    prompt: Prompt,
    model: ModelSpec,
    sampling: SamplingConfig,
    provider_config: ProviderConfig | None,
) -> str:
    spec = asdict(model)
    spec["metadata"] = {
        k: v
        for k, v in model.metadata.items()
        if k not in ("price_per_1k_prompt", "price_per_1k_completion")
    }
    return _hash_payload(
        {
            "prompt": asdict(prompt),
            "model": spec,
            "sampling": asdict(sampling),
            "provider": _identity(provider_config),
        }
    )


def _hash_payload(payload: dict[str, Any]) -> str:
    data = json.dumps(jsonable(payload), sort_keys=True, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _estimate_cost(
    usage: dict[str, int], model: ModelSpec, config: ProviderConfig | None
) -> float | None:
    costs = []
    for kind in ("prompt", "completion"):
        field = f"price_per_1k_{kind}"
        price = model.metadata.get(field, getattr(config, field, None))
        tokens = usage.get(f"{kind}_tokens")
        if tokens is not None and price is not None and finite(tokens) and finite(price):
            costs.append(price * (tokens / 1000.0))
    return sum(costs) if costs and finite(sum(costs)) else None
