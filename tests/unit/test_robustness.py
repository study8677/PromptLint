import unittest

from promptlint.core.types import ModelOutput, ModelSpec, Prompt, RunResult, SamplingConfig
from promptlint.evaluators.robustness import RobustnessEvaluator, _matches_format


class RobustnessTests(unittest.TestCase):
    def test_numbered_list_requires_a_separated_item(self) -> None:
        for text, expected in (
            ("10. Install", True),
            ("Intro\n  11. Test", True),
            ("1. Install", True),
            ("3.14 is pi", False),
            ("1.", False),
            ("1.   \nPlain prose", False),
            ("Plain prose", False),
        ):
            with self.subTest(text=text):
                self.assertEqual(_matches_format(text, "numbered_list"), expected)

    def test_task_alignment_scores_numbered_lists(self) -> None:
        prompt = Prompt(
            id="steps",
            text="List the steps.",
            metadata={"expected_format": "numbered_list"},
        )
        model = ModelSpec(provider="offline", name="fixture", tier=1)
        for text, expected in (("10. Install", 1.0), ("3.14 is pi", 0.0)):
            with self.subTest(text=text):
                run = RunResult(
                    prompt_id=prompt.id,
                    model=model,
                    sampling=SamplingConfig(),
                    output=ModelOutput(text=text),
                )
                alignment = next(
                    measure
                    for measure in RobustnessEvaluator().evaluate(prompt, [run])
                    if measure.name == "task_alignment"
                )
                self.assertEqual(alignment.value, expected)
