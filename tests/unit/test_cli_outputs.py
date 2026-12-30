import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import AsyncMock, patch

from promptlint.core.types import ModelOutput
from promptlint.cli.main import main
from promptlint.providers.base import ModelProvider

SUITE = """
name: "cli-output-suite"
providers:
  - name: "fake"
    kind: "openai_compatible"
    api_base: "http://localhost.invalid/v1"
run:
  concurrency: 1
  use_cache: false
ladder:
  name: "default"
  models:
    - provider: "fake"
      name: "fake-model"
      tier: 1
sampling:
  - temperature: 0.0
    top_p: 1.0
    max_tokens: 16
prompts:
  - id: "p1"
    text: "Say hello"
"""


class FakeProvider(ModelProvider):
    name = "fake"

    def __init__(self):
        super().__init__(None)
        self.generate_calls = 0

    async def generate_async(self, prompt, model, sampling):
        self.generate_calls += 1
        return ModelOutput(
            text="hello from the fake provider",
            usage={"prompt_tokens": 2, "completion_tokens": 5, "total_tokens": 7},
        )


class CliOutputPathTests(unittest.TestCase):
    def write_suite(self, tmp):
        suite_path = Path(tmp) / "suite.yaml"
        suite_path.write_text(SUITE, encoding="utf-8")
        return str(suite_path)

    def run_cli(self, suite, report, runs=None):
        provider = FakeProvider()

        def build_providers(configs):
            provider.config = configs["fake"]
            return {"fake": provider}

        argv = ["--suite", suite, "--report", report]
        if runs is not None:
            argv += ["--runs-output", runs]

        stdout = io.StringIO()
        stderr = io.StringIO()
        with patch(
            "promptlint.cli.main.build_providers", side_effect=build_providers
        ) as build_mock, patch(
            "promptlint.cli.main.close_providers", new=AsyncMock()
        ), patch(
            "promptlint.cli.main.build_embedder", return_value=None
        ), redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(argv)
        return code, stdout.getvalue(), stderr.getvalue(), provider, build_mock

    def test_equivalent_output_paths_rejected_without_generation_or_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite = self.write_suite(tmp)
            report = tmp + "/summary.json"
            equivalent_spellings = [
                tmp + "/summary.json",
                tmp + "/./summary.json",
                tmp + "/nested/../summary.json",
            ]
            for runs in equivalent_spellings:
                with self.subTest(runs=runs):
                    if runs != report:
                        self.assertNotEqual(report, runs)
                    code, _, stderr, provider, build_mock = self.run_cli(
                        suite, report, runs
                    )
                    self.assertEqual(code, 1)
                    self.assertIn("different files", stderr)
                    self.assertEqual(provider.generate_calls, 0)
                    build_mock.assert_not_called()
                    self.assertFalse(Path(report).exists())
                    self.assertEqual(sorted(os.listdir(tmp)), ["suite.yaml"])

    def test_distinct_output_paths_write_report_and_run_details(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite = self.write_suite(tmp)
            report = tmp + "/report.md"
            runs = tmp + "/runs.json"

            code, stdout, stderr, provider, _ = self.run_cli(suite, report, runs)

            self.assertEqual(code, 0, stderr)
            self.assertEqual(provider.generate_calls, 1)
            self.assertIn("Completed suite: cli-output-suite (1 prompts)", stdout)
            report_text = Path(report).read_text(encoding="utf-8")
            self.assertIn("# PromptLint Report", report_text)
            self.assertIn("## Prompt: p1", report_text)
            details = json.loads(Path(runs).read_text(encoding="utf-8"))
            self.assertEqual(details["suite"]["name"], "cli-output-suite")
            run = details["prompts"][0]["runs"][0]
            self.assertTrue(run["success"])
            self.assertEqual(
                run["output"]["text"], "hello from the fake provider"
            )

    def test_omitted_runs_output_writes_only_the_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite = self.write_suite(tmp)
            report = tmp + "/report.md"

            code, stdout, stderr, provider, _ = self.run_cli(suite, report)

            self.assertEqual(code, 0, stderr)
            self.assertEqual(provider.generate_calls, 1)
            self.assertIn("Completed suite: cli-output-suite (1 prompts)", stdout)
            self.assertIn(
                "# PromptLint Report",
                Path(report).read_text(encoding="utf-8"),
            )
            self.assertEqual(
                sorted(os.listdir(tmp)), ["report.md", "suite.yaml"]
            )


if __name__ == "__main__":
    unittest.main()
