import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from promptlint.core.runner import SuiteRunner
from promptlint.core.types import (
    EmbeddingConfig,
    ModelOutput,
    ModelSpec,
    Prompt,
    RunConfig,
    SamplingConfig,
)
from promptlint.aggregators.robustness import RobustnessAggregator
from promptlint.cache.sqlite_cache import CacheStore
from promptlint.config.loader import SuiteSpec
from promptlint.evaluators.robustness import RobustnessEvaluator
from promptlint.ladder.ladder import ModelLadder
from promptlint.providers.base import ModelProvider


class DummyProvider(ModelProvider):
    async def generate_async(self, prompt, model, sampling):
        return ModelOutput(text=model.name)


class EmbeddingDimensionTests(unittest.IsolatedAsyncioTestCase):
    async def test_incompatible_vectors_from_separate_batches_and_cache(self) -> None:
        cache = CacheStore(":memory:")
        self.addCleanup(cache.close)
        config = EmbeddingConfig(provider="dummy", model="embed", batch_size=1)
        embed = AsyncMock(side_effect=[[[1, 0]], [[1, 0, 0]]])
        runner = SuiteRunner(
            providers={"dummy": DummyProvider()},
            evaluator=RobustnessEvaluator(),
            aggregator=RobustnessAggregator(),
            embedder=SimpleNamespace(config=config, embed=embed),
            cache=cache,
            show_progress=False,
        )
        models = [ModelSpec("dummy", name, tier) for tier, name in enumerate(("a", "b"))]
        suite = SuiteSpec(
            name="dimensions",
            prompts=[Prompt(id="p", text="hello")],
            ladder=ModelLadder(name="default", models=models),
            sampling=[SamplingConfig()],
            providers={},
            run=RunConfig(embeddings=config),
        )

        with self.assertRaisesRegex(ValueError, "dimensions"):
            await runner.run(suite)
        self.assertEqual(embed.await_count, 2)

        # Replaying the cached vectors must not turn the mismatch into a score.
        with self.assertRaisesRegex(ValueError, "dimensions"):
            await runner.run(suite)
        self.assertEqual(embed.await_count, 2)
