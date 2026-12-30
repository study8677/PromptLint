import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import AsyncMock, patch

# Import core first until the package initialization cycle in #5 is resolved.
import promptlint.core
from promptlint.cli.main import main
from promptlint.config.loader import load_suite


class ProviderNameTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "suite.yaml"

    def write_suite(self, last_name):
        self.path.write_text(
            "providers:\n"
            "  - {name: mock, price_per_1k_prompt: 1}\n"
            "  - {name: ''}\n"
            f"  - {{name: {last_name}, price_per_1k_prompt: 2}}\n"
            "ladder:\n"
            "  models:\n"
            "    - {provider: mock, name: small, tier: 1}\n"
            f"    - {{provider: {last_name}, name: large, tier: 2}}\n"
            "prompts: [{id: p1, text: hello}]\n"
            "run: {use_cache: false}\n",
            encoding="utf-8",
        )

    def test_duplicate_identifies_both_positions_in_original_list(self):
        self.write_suite("mock")
        with self.assertRaisesRegex(ValueError, r"Duplicate provider name 'mock'.*1 and 3"):
            load_suite(str(self.path))

    def test_distinct_names_preserve_prices_and_ladder_references(self):
        for name in ("other", "Mock"):
            with self.subTest(name=name):
                self.write_suite(name)
                suite = load_suite(str(self.path))
                self.assertEqual(list(suite.providers), ["mock", name])
                prices = [
                    suite.providers[model.provider].price_per_1k_prompt
                    for model in suite.ladder.models
                ]
                self.assertEqual(prices, [1, 2])

    def test_cli_stops_before_provider_setup_or_generation(self):
        self.write_suite("mock")
        report = self.path.with_suffix(".md")
        errors = io.StringIO()
        provider = AsyncMock()
        with patch("promptlint.providers.registry.OpenAICompatibleProvider", return_value=provider) as build:
            with redirect_stderr(errors):
                status = main(["--suite", str(self.path), "--report", str(report)])
        build.assert_not_called()
        provider.generate_async.assert_not_called()
        self.assertNotEqual(status, 0)
        self.assertIn("Duplicate provider name", errors.getvalue())
        self.assertFalse(report.exists())
