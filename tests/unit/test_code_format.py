import unittest

from promptlint.core.types import (
    ModelOutput,
    ModelSpec,
    Prompt,
    RunResult,
    SamplingConfig,
)
from promptlint.evaluators.robustness import RobustnessEvaluator, _matches_format


class CodeFormatTests(unittest.TestCase):
    def test_rejects_incomplete_or_empty_blocks(self) -> None:
        for text in (
            "plain prose",
            "Use ``` to start a block",
            "```inline```",
            "```\n  \n```",
            "```python\npass",
            "````\npass\n```",
        ):
            with self.subTest(text=text):
                self.assertFalse(_matches_format(text, "code"))

    def test_accepts_populated_blocks(self) -> None:
        for text in ("```\npass\n```", "```\n```\nExample:\n```python\npass\n```"):
            with self.subTest(text=text):
                self.assertTrue(_matches_format(text, "code"))

    def test_task_alignment_counts_only_populated_blocks(self) -> None:
        prompt = Prompt(id="p1", text="Write code", metadata={"expected_format": "code"})
        runs = [
            RunResult(
                prompt_id=prompt.id,
                model=ModelSpec(provider="dummy", name="test", tier=1),
                sampling=SamplingConfig(),
                output=ModelOutput(text=text),
            )
            for text in ("```python\npass\n```", "```\n```")
        ]
        measures = RobustnessEvaluator().evaluate(prompt, runs)
        alignment = next(m for m in measures if m.name == "task_alignment")
        self.assertEqual(alignment.value, 0.5)
