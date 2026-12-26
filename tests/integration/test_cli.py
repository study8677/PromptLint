import subprocess
import sys
import unittest


class CliTests(unittest.TestCase):
    def test_help_in_fresh_process(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "promptlint.cli.main", "--help"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("usage: promptlint", result.stdout)
        self.assertIn("--suite", result.stdout)
