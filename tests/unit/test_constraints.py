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

    def test_substring_rules(self) -> None:
        cases = (
            ({"terms": "apple"}, "paper", []),
            ({"terms": "apple"}, "pineapple", ["apple"]),
            ({"terms": "咖啡"}, "咖喱", []),
            ({"terms": "咖啡"}, "冰咖啡", ["咖啡"]),
            ({"term": "apple"}, "apple", ["apple"]),
            ({"terms": ["b", "", "a", "b"]}, "ab", ["b", "a", "b"]),
            ({"terms": ["tea", "milk"]}, "tea", ["tea"]),
            ({"terms": ""}, "anything", []),
            ({"terms": "", "term": "tea"}, "tea", ["tea"]),
        )
        for options, text, matches in cases:
            for rule in ("contains", "not_contains"):
                with self.subTest(rule=rule, options=options, text=text):
                    constraint = Constraint(
                        name="substring",
                        description="",
                        rules={"type": rule, **options},
                    )
                    result = evaluate_constraint(text, constraint)
                    self.assertEqual(result.details["matches"], matches)
                    expected = bool(matches) if rule == "contains" else not matches
                    self.assertEqual(result.score, float(expected))


if __name__ == "__main__":
    unittest.main()
