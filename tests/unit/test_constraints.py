import unittest

from promptlint.core.types import Constraint
from promptlint.evaluators.constraints import evaluate_constraint


class ConstraintTests(unittest.TestCase):
    def test_count_rule(self) -> None:
        constraint = Constraint(
            name="bullets",
            description="",
            kind="format",
            weight=1.0,
            rules={"type": "count", "pattern": r"^\s*[-*]\s+", "exact": 2},
        )
        text = "- one\n- two\n"
        result = evaluate_constraint(text, constraint)
        self.assertEqual(result.score, 1.0)

    def test_json_rule(self) -> None:
        constraint = Constraint(
            name="json",
            description="",
            kind="format",
            weight=1.0,
            rules={"type": "json", "expect": "object"},
        )
        result = evaluate_constraint('{"a": 1}', constraint)
        self.assertEqual(result.score, 1.0)

    def test_json_numeric_constants(self) -> None:
        cases = (
            ('{"n":NaN}', "object", 0.0, "invalid_json"),
            ("[Infinity]", "array", 0.0, "invalid_json"),
            ('{"x":[-Infinity]}', "object", 0.0, "invalid_json"),
            ('{"n":"NaN"}', "object", 1.0, "ok"),
            ('["Infinity","-Infinity"]', "array", 1.0, "ok"),
            ("[3.5,null]", "array", 1.0, "ok"),
            ("[]", "object", 0.0, "not_object"),
            ("{}", "array", 0.0, "not_array"),
        )
        for text, expect, score, status in cases:
            with self.subTest(text=text, expect=expect):
                constraint = Constraint(
                    name="json",
                    description="",
                    kind="format",
                    rules={"type": "json", "expect": expect},
                )
                result = evaluate_constraint(text, constraint)
                self.assertEqual(result.score, score)
                self.assertEqual(result.details["status"], status)

    def test_all_lines_match_rule(self) -> None:
        constraint = Constraint(
            name="lines",
            description="",
            kind="structure",
            weight=1.0,
            rules={"type": "all_lines_match", "pattern": r"^\s*\d+\.",},
        )
        text = "1. a\n2. b\n"
        result = evaluate_constraint(text, constraint)
        self.assertEqual(result.score, 1.0)


if __name__ == "__main__":
    unittest.main()
