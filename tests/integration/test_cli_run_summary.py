import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import AsyncMock, patch

from promptlint.core.types import ModelOutput, ProviderConfig
from promptlint.cli.main import main


class RunSummaryTests(unittest.TestCase):
    def test_summary_counts_actual_runs_and_keeps_reports(self):
        for total, failed in [(2, 0), (2, 1), (2, 2), (0, 0)]:
            with self.subTest(total=total, failed=failed), tempfile.TemporaryDirectory() as tmp:
                suite = Path(tmp) / "suite.yaml"
                report = Path(tmp) / "report.md"
                runs = Path(tmp) / "runs.json"
                config = {
                    "name": "offline",
                    "providers": [{"name": "dummy"}],
                    "ladder": {"models": [{"provider": "dummy", "name": "local"}]},
                    "prompts": [{"id": "p1", "text": "hello"}] if total else [],
                    "sampling": [{"seed": 1}, {"seed": 2}],
                    "run": {"use_cache": False},
                }
                suite.write_text(json.dumps(config), encoding="utf-8")
                provider = AsyncMock()
                provider.config = ProviderConfig(name="dummy")
                provider.generate_async.side_effect = [
                    RuntimeError("offline failure") if i < failed else ModelOutput(text="ok")
                    for i in range(total)
                ]
                output = io.StringIO()
                with patch("promptlint.cli.main.build_providers", return_value={"dummy": provider}):
                    with redirect_stdout(output):
                        status = main([
                            "--suite", str(suite), "--report", str(report),
                            "--runs-output", str(runs),
                        ])

                self.assertEqual(status, 0)
                self.assertEqual(provider.generate_async.await_count, total)
                self.assertIn(f"Runs: {total} ({failed} failed)", output.getvalue().splitlines())
                self.assertTrue(report.is_file())
                self.assertTrue(runs.is_file())
