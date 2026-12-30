import unittest
from unittest.mock import AsyncMock, Mock

from promptlint.core import (
    Constraint, ModelOutput, ModelSpec, Prompt, RunConfig, SamplingConfig, SuiteRunner,
)
from promptlint.aggregators.robustness import RobustnessAggregator
from promptlint.config.loader import SuiteSpec
from promptlint.evaluators.robustness import RobustnessEvaluator
from promptlint.ladder.ladder import ModelLadder


class ConstraintPatternTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.generate = AsyncMock(return_value=ModelOutput(text="alpha\nbeta"))
        provider = Mock(config=None, generate_async=self.generate)
        self.runner = SuiteRunner(
            {"dummy": provider}, RobustnessEvaluator(), RobustnessAggregator(),
            show_progress=False,
        )

    def suite(self, rules):
        constraint = Constraint(name="lines", description="", rules=rules)
        prompt = Prompt(id="answer", text="test", constraints=[constraint])
        models = [ModelSpec("dummy", name, 1) for name in ("a", "b")]
        return SuiteSpec(
            name="patterns", prompts=[prompt], ladder=ModelLadder("test", models),
            sampling=[SamplingConfig(seed=i) for i in range(2)], providers={}, run=RunConfig(),
        )

    async def test_invalid_patterns_stop_before_any_generation(self):
        for kind in ("regex", "count", "all_lines_match"):
            for pattern in ("[", "a{999999999999}", 42):
                with self.subTest(kind=kind, pattern=pattern):
                    suite = self.suite({"type": kind, "pattern": pattern})
                    suite.prompts.insert(0, Prompt(id="first", text="valid"))
                    with self.assertRaisesRegex(ValueError, "answer.*lines.*pattern"):
                        await self.runner.run(suite)
                    self.generate.assert_not_called()

    async def test_valid_patterns_and_defaults_keep_scores(self):
        for rules, expected in (
            ({"type": "regex", "pattern": "alpha.beta"}, 1.0),
            ({"type": "count", "exact": 2}, 1.0),
            ({"type": "all_lines_match", "pattern": "^a"}, 0.5),
            ({"type": "regex"}, 0.0),
        ):
            with self.subTest(rules=rules):
                self.generate.reset_mock()
                result = await self.runner.run(self.suite(rules))
                self.assertEqual(self.generate.await_count, 4)
                measures = result.prompt_results[0].measures
                score = next(m.value for m in measures if m.name == "constraint_adherence")
                self.assertEqual(score, expected)
