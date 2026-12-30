import unittest
from unittest.mock import AsyncMock

from promptlint.core import Constraint, ModelSpec, Prompt, RunConfig, SamplingConfig, SuiteRunner
from promptlint.aggregators.robustness import RobustnessAggregator
from promptlint.config.loader import SuiteSpec
from promptlint.evaluators.constraints import evaluate_constraint
from promptlint.evaluators.robustness import RobustnessEvaluator
from promptlint.ladder.ladder import ModelLadder


class LengthUnitTests(unittest.IsolatedAsyncioTestCase):
    def test_documented_units_and_default(self):
        for options, expected in [({}, 7), ({"unit": "chars"}, 7),
                                  ({"unit": "words"}, 2), ({"unit": "lines"}, 1)]:
            with self.subTest(options=options):
                rule = Constraint("size", "", rules={"type": "length", **options})
                result = evaluate_constraint("one two", rule)
                self.assertEqual(result.details["value"], expected)

    async def test_invalid_unit_stops_the_whole_suite_before_generation(self):
        for unit in ["word", "tokens", "", None]:
            with self.subTest(unit=unit):
                provider = AsyncMock()
                rule = Constraint("size", "", rules={"type": "length", "unit": unit, "min": 5})
                suite = SuiteSpec(
                    name="example",
                    prompts=[Prompt("first", "hello"), Prompt("second", "hi", [rule])],
                    ladder=ModelLadder(name="test", models=[ModelSpec("fake", "test", 1)]),
                    sampling=[SamplingConfig()],
                    providers={},
                    run=RunConfig(use_cache=False),
                )
                runner = SuiteRunner(
                    providers={"fake": provider},
                    evaluator=RobustnessEvaluator(),
                    aggregator=RobustnessAggregator(),
                    show_progress=False,
                )
                with self.assertRaisesRegex(ValueError, "second.*size.*unit"):
                    await runner.run(suite)
                provider.generate_async.assert_not_called()
                with self.assertRaisesRegex(ValueError, "unit"):
                    evaluate_constraint("one two", rule)
