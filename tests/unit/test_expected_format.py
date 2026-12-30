import tempfile
import unittest
from pathlib import Path

from promptlint.core.types import (
    Constraint,
    Measure,
    ModelOutput,
    ModelSpec,
    Prompt,
    RunResult,
    SamplingConfig,
)
from promptlint.config.loader import load_suite
from promptlint.evaluators.robustness import RobustnessEvaluator


def alignment(prompt: Prompt, *outputs: str) -> Measure:
    runs = [
        RunResult(
            prompt_id=prompt.id,
            model=ModelSpec(provider="dummy", name="test", tier=1),
            sampling=SamplingConfig(),
            output=ModelOutput(text=text),
        )
        for text in outputs
    ]
    measures = RobustnessEvaluator().evaluate(prompt, runs)
    return next(m for m in measures if m.name == "task_alignment")


class ExpectedFormatTests(unittest.TestCase):
    def test_suite_rejects_a_typo_before_running(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "suite.yaml"
            path.write_text(
                "prompts:\n"
                "  - id: ok\n"
                "    metadata: {expected_format: JSON}\n"
                "  - id: p1\n"
                "    metadata: {expected_format: jsno}\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "p1.*expected_format.*jsno"):
                load_suite(str(path))

    def test_unknown_format_is_a_configuration_error(self) -> None:
        prompt = Prompt(id="p1", text="", metadata={"expected_format": "jsno"})
        for outputs in (("{}", "plain text", ""), ()):
            with self.subTest(outputs=outputs):
                with self.assertRaisesRegex(ValueError, "p1.*expected_format.*jsno"):
                    alignment(prompt, *outputs)

    def test_non_string_format_reports_the_prompt(self) -> None:
        prompt = Prompt(id="p1", text="", metadata={"expected_format": ["json"]})
        with self.assertRaisesRegex(ValueError, "p1.*expected_format.*json"):
            alignment(prompt, "{}")

    def test_supported_formats_and_aliases(self) -> None:
        cases = {
            ("json", "json_object"): '{"a": 1}',
            ("bullets", "bullet", "list"): "- one",
            ("numbered_list", "numbered", "steps"): "1. one",
            ("code",): "```python\npass\n```",
            ("table",): "| a | b |\n| --- | --- |\n| 1 | 2 |",
        }
        for names, example in cases.items():
            for name in names:
                with self.subTest(name=name):
                    prompt = Prompt(
                        id="p1", text="", metadata={"expected_format": name.upper()}
                    )
                    measure = alignment(prompt, example, "plain text", "")
                    self.assertAlmostEqual(measure.value, 1 / 3)
                    self.assertEqual(measure.details["expected_format"], name)
                    self.assertGreater(measure.details["weight"], 0)

    def test_missing_or_empty_format_falls_back_to_constraints(self) -> None:
        constraint = Constraint(name="json", description="", rules={"type": "json"})
        for metadata in ({}, {"expected_format": ""}, {"expected_format": None}):
            with self.subTest(metadata=metadata):
                prompt = Prompt(
                    id="p1", text="", constraints=[constraint], metadata=metadata
                )
                measure = alignment(prompt, "{}", "plain text")
                self.assertEqual(measure.value, 0.5)
                self.assertGreater(measure.details["weight"], 0)

                prompt = Prompt(id="p1", text="", metadata=metadata)
                self.assertEqual(alignment(prompt, "{}").details["weight"], 0)


if __name__ == "__main__":
    unittest.main()
