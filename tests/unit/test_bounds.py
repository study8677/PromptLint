import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from promptlint.core.types import Constraint
from promptlint.cli.main import main
from promptlint.config.loader import load_suite
from promptlint.evaluators.constraints import evaluate_constraint


class BoundTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "suite.yaml"

    def write_suite(self, kind, **bounds):
        rule = {"type": kind, **bounds}
        if kind == "length":
            rule["unit"] = "words"
        prompt = {"id": "summary", "constraints": [{"name": "size", "rules": rule}]}
        data = {"providers": [{"name": "mock"}], "prompts": [prompt]}
        self.path.write_text(json.dumps(data), encoding="utf-8")

    def test_invalid_bounds_stop_before_provider_setup(self):
        for kind in ("count", "length"):
            fields = ("min", "max", "exact") if kind == "count" else ("min", "max")
            for field in fields:
                for value in (2.5, True, False, -1, "1.5"):
                    with self.subTest(kind=kind, field=field, value=value):
                        self.write_suite(kind, **{field: value})
                        errors = io.StringIO()
                        with patch("promptlint.cli.main.build_providers") as build:
                            with redirect_stderr(errors):
                                self.assertEqual(main(["--suite", str(self.path)]), 2)
                            build.assert_not_called()
                        self.assertRegex(errors.getvalue(), f"summary.*size.*{field}")

    def test_inclusive_bounds(self):
        for kind in ("count", "length"):
            self.write_suite(kind, min="2", max=2)
            constraint: Constraint = load_suite(str(self.path)).prompts[0].constraints[0]
            for text, score in (("a", 0), ("a\nb", 1), ("a\nb\nc", 0)):
                with self.subTest(kind=kind, text=text):
                    self.assertEqual(evaluate_constraint(text, constraint).score, score)

    def test_zero_and_omitted_bounds(self):
        for kind in ("count", "length"):
            self.write_suite(kind, min=0)
            constraint: Constraint = load_suite(str(self.path)).prompts[0].constraints[0]
            self.assertEqual(evaluate_constraint("", constraint).score, 1)
