import tempfile
import unittest
from unittest.mock import AsyncMock

from promptlint.aggregators.robustness import RobustnessAggregator
from promptlint.cache.sqlite_cache import CacheStore
from promptlint.core.runner import SuiteRunner
from promptlint.core.types import (
    Constraint, ModelOutput, ModelSpec, Prompt, ProviderConfig, RunConfig, SamplingConfig,
)
from promptlint.config.loader import SuiteSpec
from promptlint.evaluators.robustness import RobustnessEvaluator
from promptlint.ladder.ladder import ModelLadder
from promptlint.providers.base import ModelProvider


class DummyProvider(ModelProvider):
    name = "dummy"

    async def generate_async(self, prompt, model, sampling):
        return ModelOutput(
            text=f"output:{prompt.id}",
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )


class FailingProvider(ModelProvider):
    name = "dummy"

    async def generate_async(self, prompt, model, sampling):
        raise RuntimeError("should not be called")


class RunnerAsyncTests(unittest.IsolatedAsyncioTestCase):
    def make_suite(self, prompts):
        return SuiteSpec(
            name="test",
            prompts=prompts,
            ladder=ModelLadder(name="default", models=[ModelSpec("dummy", "model", 1)]),
            sampling=[SamplingConfig()],
            providers={},
            run=RunConfig(use_cache=False),
        )

    def make_runner(self, provider):
        return SuiteRunner(
            providers={"dummy": provider},
            evaluator=RobustnessEvaluator(),
            aggregator=RobustnessAggregator(),
            show_progress=False,
        )

    async def test_invalid_ids_make_no_provider_calls(self) -> None:
        provider = DummyProvider()
        provider.generate_async = AsyncMock(wraps=provider.generate_async)
        runner = self.make_runner(provider)
        for second_id in ("same", "  "):
            with self.subTest(second_id=second_id):
                suite = self.make_suite([Prompt("same", "one"), Prompt(second_id, "two")])
                with self.assertRaises(ValueError):
                    await runner.run(suite)
                provider.generate_async.assert_not_called()

    async def test_distinct_ids_keep_outputs_scores_and_costs_separate(self) -> None:
        provider = DummyProvider(ProviderConfig(name="dummy", price_per_1k_prompt=1.0))

        async def generate(prompt, model, sampling):
            tokens = 1000 if prompt.id == "a" else 2000
            return ModelOutput(text=prompt.text, usage={"prompt_tokens": tokens})

        provider.generate_async = generate
        prompts = [
            Prompt(key, text, [Constraint("match", "exact", rules={"type": "regex", "pattern": text})])
            for key, text in [("a", "one"), ("A", "two")]
        ]
        result = await self.make_runner(provider).run(self.make_suite(prompts))
        self.assertEqual(len(result.prompt_results), 2)
        for item, text, cost in zip(result.prompt_results, ["one", "two"], [1.0, 2.0]):
            self.assertEqual([run.output.text for run in item.runs], [text])
            measures = {m.name: m.value for m in item.measures}
            self.assertEqual(measures["constraint_adherence"], 1.0)
            self.assertEqual(item.score.details["cost_usd"], cost)

    async def test_runner_uses_cache(self) -> None:
        prompt = Prompt(id="p1", text="hello")
        model = ModelSpec(provider="dummy", name="dummy-1", tier=1)
        ladder = ModelLadder(name="default", models=[model])
        sampling = [SamplingConfig(temperature=0.0, top_p=1.0, max_tokens=16)]

        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = f"{temp_dir}/cache.sqlite"
            run = RunConfig(concurrency=1, cache_path=cache_path, use_cache=True)
            suite = SuiteSpec(
                name="test",
                prompts=[prompt],
                ladder=ladder,
                sampling=sampling,
                providers={},
                run=run,
            )

            cache = CacheStore(cache_path)
            runner = SuiteRunner(
                providers={"dummy": DummyProvider()},
                evaluator=RobustnessEvaluator(),
                aggregator=RobustnessAggregator(),
                cache=cache,
                concurrency=1,
                show_progress=False,
            )
            first = await runner.run(suite)
            self.assertFalse(first.prompt_results[0].runs[0].metadata.get("cached"))
            cache.close()

            cache = CacheStore(cache_path)
            runner = SuiteRunner(
                providers={"dummy": FailingProvider()},
                evaluator=RobustnessEvaluator(),
                aggregator=RobustnessAggregator(),
                cache=cache,
                concurrency=1,
                show_progress=False,
            )
            second = await runner.run(suite)
            self.assertTrue(second.prompt_results[0].runs[0].metadata.get("cached"))
            cache.close()


if __name__ == "__main__":
    unittest.main()
