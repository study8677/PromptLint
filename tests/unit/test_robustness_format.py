import unittest

from promptlint.core.types import (
    Measure,
    ModelOutput,
    ModelSpec,
    Prompt,
    RunResult,
    SamplingConfig,
)
from promptlint.evaluators.robustness import RobustnessEvaluator, _matches_format


def _make_run(text: str) -> RunResult:
    return RunResult(
        prompt_id="p1",
        model=ModelSpec(provider="offline", name="stub", tier=1),
        sampling=SamplingConfig(),
        output=ModelOutput(text=text),
    )


class RobustnessFormatTests(unittest.TestCase):
    def _task_alignment_measure(
        self, runs: list[RunResult], expected_format: str = "table"
    ) -> Measure:
        prompt = Prompt(
            id="p1",
            text="Return a table.",
            metadata={"expected_format": expected_format},
        )
        measures = RobustnessEvaluator().evaluate(prompt, runs)
        for measure in measures:
            if measure.name == "task_alignment":
                return measure
        self.fail("task_alignment measure was not returned")

    def test_valid_markdown_tables(self) -> None:
        valid_cases = [
            "| A | B |\n| --- | --- |\n| 1 | 2 |",
            "A | B\n--- | ---\n1 | 2",
            "| Left | Center | Right |\n| :--- | :---: | ---: |\n| 1 | 2 | 3 |",
            "Left | Center | Right\n:--- | :---: | ---:",
            "| A | B |\n| --- | --- |",
            "| A |\n| --- |\n| 1 |",
            "| A | B |\n| - | - |",
            "| A | B |\n| :- | -: |",
            "Here is the result:\n\n| A | B |\n| --- | --- |\n| 1 | 2 |",
            r"| A \| B | C |" + "\n| --- | --- |\n| 1 | 2 |",
            r"| A \\| B |" + "\n| --- | --- |\n| 1 | 2 |",
            "  | A | B |  \r\n  | --- | --- |  \r\n  | 1 | 2 |  ",
            "| | Name |\n| --- | --- |",
            "| A | B |\n| --- |\n\n| C | D |\n| --- | --- |",
            "A | B\n| --- | --- |",
        ]
        for text in valid_cases:
            with self.subTest(text=text):
                self.assertTrue(_matches_format(text, "table"))

    def test_invalid_markdown_tables_rejected(self) -> None:
        invalid_cases = [
            "A | B is a choice.\n\n---",
            "a | b --- c",
            "| A | B |\n| --- |",
            "A | B\n---",
            "A | B\n| --- |",
            "| A | B |\n---",
            "| A | B |\n| --- | --- | --- |",
            "| A | B ||\n| --- | --- |",
            "| A | B |\n\n| --- | --- |",
            "| A | B |\nnote\n| --- | --- |",
            "| A | B |\n| abc | def |",
            "| A | B |\n| : | : |",
            "| A | B |\n| :: | :: |",
            "| A | B |\n| ::--- | --- |",
            "| A | B |\n| ---:: | --- |",
            "| A | B |\n| : --- : | --- |",
            "| A | B |\n| - - | --- |",
            "| A | B |\n|  |  |",
            "A\n---",
            r"A \| B" + "\n" + r"--- \| ---",
            r"\|" + "\n| --- |",
            "|\n| --- |",
            "| | |\n| --- | --- |",
            "",
        ]
        for text in invalid_cases:
            with self.subTest(text=text):
                self.assertFalse(_matches_format(text, "table"))

    def test_other_format_rules_unchanged(self) -> None:
        self.assertTrue(_matches_format('{"a": 1}', "json"))
        self.assertTrue(_matches_format('{"a": 1}', "json_object"))
        self.assertFalse(_matches_format("not json", "json"))
        self.assertTrue(_matches_format("- item", "bullets"))
        self.assertTrue(_matches_format("* item", "bullet"))
        self.assertFalse(_matches_format("item", "list"))
        self.assertTrue(_matches_format("1. first", "numbered_list"))
        self.assertTrue(_matches_format("2. second", "numbered"))
        self.assertFalse(_matches_format("first", "steps"))
        self.assertTrue(_matches_format("```python\nprint(1)\n```", "code"))
        self.assertFalse(_matches_format("print(1)", "code"))
        self.assertTrue(_matches_format("plain text", "prose"))

    def test_task_alignment_scoring_for_valid_tables(self) -> None:
        for text in (
            "| A | B |\n| --- | --- |\n| 1 | 2 |",
            "A | B\n:--- | ---:",
        ):
            with self.subTest(text=text):
                measure = self._task_alignment_measure([_make_run(text)])
                self.assertEqual(measure.value, 1.0)
                self.assertEqual(
                    measure.details,
                    {"has_signal": True, "expected_format": "table", "weight": 0.1},
                )

    def test_task_alignment_scoring_rejects_false_positives(self) -> None:
        for text in (
            "A | B is a choice.\n\n---",
            "a | b --- c",
            "| A | B |\n| --- |",
        ):
            with self.subTest(text=text):
                measure = self._task_alignment_measure([_make_run(text)])
                self.assertEqual(measure.value, 0.0)
                self.assertEqual(
                    measure.details,
                    {"has_signal": True, "expected_format": "table", "weight": 0.1},
                )

    def test_task_alignment_scoring_mixed_empty_and_case_insensitive(self) -> None:
        mixed = self._task_alignment_measure(
            [
                _make_run("| A | B |\n| --- | --- |"),
                _make_run("a | b --- c"),
            ]
        )
        self.assertEqual(mixed.value, 0.5)
        self.assertEqual(
            mixed.details,
            {"has_signal": True, "expected_format": "table", "weight": 0.1},
        )

        empty = self._task_alignment_measure([])
        self.assertEqual(empty.value, 0.0)
        self.assertEqual(
            empty.details,
            {"has_signal": True, "expected_format": "table", "weight": 0.1},
        )

        upper = self._task_alignment_measure(
            [_make_run("A | B\n--- | ---")],
            expected_format="TABLE",
        )
        self.assertEqual(upper.value, 1.0)
        self.assertEqual(
            upper.details,
            {"has_signal": True, "expected_format": "table", "weight": 0.1},
        )


if __name__ == "__main__":
    unittest.main()
