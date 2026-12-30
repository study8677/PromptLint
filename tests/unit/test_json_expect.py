from dataclasses import replace
import json
import tempfile
import unittest
from pathlib import Path

from promptlint.core import Constraint
from promptlint.config.loader import load_suite
from promptlint.evaluators.constraints import evaluate_constraint


class JsonExpectTests(unittest.TestCase):
    def load_suite_with_rule(self, **options):
        rules = {"type": "json", **options}
        prompt = {"id": "summary", "constraints": [{"name": "shape", "rules": rules}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "suite.yaml"
            path.write_text(json.dumps({"prompts": [prompt]}), encoding="utf-8")
            return load_suite(str(path))

    def test_invalid_expect_fails_during_suite_loading(self):
        for value in ("objects", "string", "", None, False, 0, [], {}):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "summary.*shape.*expect.*object.*array"):
                    self.load_suite_with_rule(expect=value)

    def test_invalid_expect_in_later_prompt(self):
        suite = self.load_suite_with_rule()
        bad = Constraint(name="items", description="", rules={"type": "json", "expect": "arrays"})
        later = replace(suite.prompts[0], id="later", constraints=[bad])
        with self.assertRaisesRegex(ValueError, "later.*items.*arrays"):
            replace(suite, prompts=[*suite.prompts, later])

    def test_json_syntax_and_shape(self):
        for options, scores in (
            ({}, (1, 1, 1, 0)),
            ({"expect": "object"}, (1, 0, 0, 0)),
            ({"expect": "array"}, (0, 1, 0, 0)),
        ):
            constraint = self.load_suite_with_rule(**options).prompts[0].constraints[0]
            for text, score in zip(("{}", "[]", "42", "{"), scores):
                with self.subTest(options=options, text=text):
                    self.assertEqual(evaluate_constraint(text, constraint).score, score)
