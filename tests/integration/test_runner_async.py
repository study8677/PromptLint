import tempfile
import unittest
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

from promptlint.core.runner import SuiteRunner
from promptlint.aggregators.robustness import RobustnessAggregator
from promptlint.cache.sqlite_cache import CacheStore
from promptlint.core.types import ModelOutput, ModelSpec, Prompt, RunConfig, SamplingConfig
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

    async def test_cache_flag_applies_per_suite_to_runs_and_embeddings(self) -> None:
        suite = SuiteSpec(
            name="cache",
            prompts=[Prompt(id="p1", text="hello")],
            ladder=ModelLadder(name="default", models=[
                ModelSpec(provider="dummy", name="dummy-1", tier=1)
            ]),
            sampling=[SamplingConfig(temperature=0.0, top_p=1.0, max_tokens=16)],
            providers={},
            run=RunConfig(concurrency=1, cache_path=":memory:", use_cache=True),
        )
        cache = Mock(spec=CacheStore)
        cache.get_run.return_value = cache.get_embedding.return_value = None
        embedder = Mock()
        embedder.config.model = "dummy"
        embedder.config.batch_size = 1
        embedder.embed = AsyncMock(side_effect=[[[1.0]], [[2.0]]])
        runner = SuiteRunner(
            providers={"dummy": DummyProvider()},
            evaluator=RobustnessEvaluator(),
            aggregator=RobustnessAggregator(),
            cache=cache,
            embedder=embedder,
            show_progress=False,
        )

        first = await runner.run(suite)
        self.assertEqual(first.prompt_results[0].runs[0].metadata["embedding"], [1.0])
        cache.set_run.assert_awaited_once()
        cache.set_embedding.assert_awaited_once()
        cache.get_run.return_value = cache.set_run.await_args.args[1]
        cache.get_embedding.return_value = cache.set_embedding.await_args.args[1]
        cache.reset_mock()

        fresh = await runner.run(replace(suite, run=replace(suite.run, use_cache=False)))
        self.assertEqual(cache.mock_calls, [])
        self.assertEqual(fresh.prompt_results[0].runs[0].metadata["embedding"], [2.0])

        cached = await runner.run(suite)
        cache.get_run.assert_awaited_once()
        cache.get_embedding.assert_awaited_once()
        cache.set_run.assert_not_awaited()
        cache.set_embedding.assert_not_awaited()
        self.assertEqual(cached.prompt_results[0].runs[0].metadata["embedding"], [1.0])
        self.assertEqual(embedder.embed.await_count, 2)


if __name__ == "__main__":
    unittest.main()
