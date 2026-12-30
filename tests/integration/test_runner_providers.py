import unittest
from unittest.mock import AsyncMock, Mock, patch

from promptlint.core.runner import SuiteRunner
from promptlint.aggregators.robustness import RobustnessAggregator
from promptlint.config.loader import SuiteSpec
from promptlint.core.types import ModelOutput, ModelSpec, Prompt, RunConfig, SamplingConfig
from promptlint.evaluators.robustness import RobustnessEvaluator
from promptlint.ladder.ladder import ModelLadder
from promptlint.providers.base import ModelProvider


def suite_for(first, last):
    return SuiteSpec(
        name="offline",
        prompts=[Prompt(id="p1", text="hello")],
        ladder=ModelLadder(
            name="test",
            models=[
                ModelSpec(provider=first, name="large", tier=2),
                ModelSpec(provider=last, name="small", tier=1),
            ],
        ),
        sampling=[SamplingConfig(seed=1), SamplingConfig(seed=2)],
        providers={},
        run=RunConfig(use_cache=False),
    )


class RunnerProviderTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.provider = Mock(spec=ModelProvider, config=None)
        self.provider.generate_async = AsyncMock(return_value=ModelOutput(text="ok"))
        self.runner = SuiteRunner(
            providers={"local": self.provider},
            evaluator=RobustnessEvaluator(),
            aggregator=RobustnessAggregator(),
            show_progress=False,
        )

    async def test_missing_provider_creates_no_coroutines(self):
        for first, last, model in [
            ("missing", "local", "large"),
            ("local", "missing", "small"),
        ]:
            with self.subTest(model=model):
                with patch.object(self.runner, "_run_single", new_callable=Mock) as create:
                    with self.assertRaises(RuntimeError) as raised:
                        await self.runner.run(suite_for(first, last))
                    create.assert_not_called()
                self.provider.generate_async.assert_not_called()
                self.assertIn("missing", str(raised.exception))
                self.assertIn(model, str(raised.exception))

    async def test_both_models_run_each_sampling_configuration(self):
        result = await self.runner.run(suite_for("local", "local"))
        self.assertEqual(self.provider.generate_async.await_count, 4)
        runs = result.prompt_results[0].runs
        self.assertTrue(all(run.success for run in runs))
        self.assertCountEqual(
            [(run.model.name, run.sampling.seed) for run in runs],
            [("large", 1), ("large", 2), ("small", 1), ("small", 2)],
        )
