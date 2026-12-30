import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from promptlint.cli.main import main


class CliOutputPathTests(unittest.TestCase):
    def run_cli(self, report, runs=None):
        argv = ["--suite", "missing-suite.yaml", "--report", str(report)]
        if runs is not None:
            argv += ["--runs-output", str(runs)]
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            code = main(argv)
        return code, stderr.getvalue()

    def test_equivalent_output_paths_are_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "summary.json"
            for runs in (report, Path(tmp) / "." / "summary.json"):
                code, stderr = self.run_cli(report, runs)
                self.assertEqual(code, 1)
                self.assertIn("different files", stderr)
                self.assertFalse(report.exists())

    def test_distinct_or_omitted_runs_output_is_not_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "summary.json"
            for runs in (Path(tmp) / "runs.json", None):
                code, stderr = self.run_cli(report, runs)
                self.assertEqual(code, 1)  # suite file does not exist
                self.assertIn("Suite file not found", stderr)


if __name__ == "__main__":
    unittest.main()
