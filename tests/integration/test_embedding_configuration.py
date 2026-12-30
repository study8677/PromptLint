import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from promptlint.core.types import ModelOutput
from promptlint.cli import main as cli
from promptlint.embeddings.openai_compatible import OpenAICompatibleEmbedder
from promptlint.providers.openai_compatible import OpenAICompatibleProvider


SUITE = """\
name: embedding-config-test
providers:
  - name: local
    kind: openai_compatible
    api_base: https://example.invalid/v1
ladder:
  models:
    - provider: local
      name: dummy-model
      tier: 1
prompts:
  - id: p1
    text: Hello
run:
  use_cache: false
"""


class EmbeddingConfigurationTests(unittest.TestCase):
    def test_invalid_embedding_config_fails_before_provider_calls(self):
        for block, missing in (
            ("{provider: local}", "model"),
            ("{model: dummy-embed}", "provider"),
        ):
            with self.subTest(block=block), tempfile.TemporaryDirectory() as directory:
                suite_path = Path(directory) / "suite.yaml"
                report = Path(directory) / "report.md"
                suite_path.write_text(SUITE + f"  embeddings: {block}\n", encoding="utf-8")
                stderr = io.StringIO()
                with (
                    patch("httpx.AsyncClient", autospec=True) as client,
                    patch.object(cli, "build_providers", wraps=cli.build_providers) as build,
                    patch.object(cli, "build_embedder", wraps=cli.build_embedder) as build_embedder,
                    patch.object(OpenAICompatibleProvider, "generate_async", autospec=True,
                                 return_value=ModelOutput(text="offline")) as generate,
                    patch.object(OpenAICompatibleEmbedder, "embed", autospec=True,
                                 return_value=[[1.0, 0.0]]) as embed,
                    contextlib.redirect_stderr(stderr),
                ):
                    result = cli.main(["--suite", str(suite_path), "--report", str(report)])

                self.assertEqual(result, 2)
                self.assertIn(f"run.embeddings.{missing} is required", stderr.getvalue())
                client.assert_not_called()
                build.assert_not_called()
                build_embedder.assert_not_called()
                generate.assert_not_called()
                embed.assert_not_called()
                self.assertFalse(report.exists())

    def test_disabled_and_complete_embedding_configs(self):
        for block, should_embed in (
            ("", False),
            ("  embeddings: {}\n", False),
            ("  embeddings: {provider: local, model: dummy-embed}\n", True),
        ):
            with self.subTest(block=block), tempfile.TemporaryDirectory() as directory:
                suite_path = Path(directory) / "suite.yaml"
                report = Path(directory) / "report.md"
                suite_path.write_text(SUITE + block, encoding="utf-8")
                stdout, stderr = io.StringIO(), io.StringIO()
                with (
                    patch("httpx.AsyncClient", autospec=True),
                    patch.object(OpenAICompatibleProvider, "generate_async", autospec=True,
                                 return_value=ModelOutput(text="offline")) as generate,
                    patch.object(OpenAICompatibleEmbedder, "embed", autospec=True,
                                 return_value=[[1.0, 0.0]]) as embed,
                    contextlib.redirect_stdout(stdout),
                    contextlib.redirect_stderr(stderr),
                ):
                    result = cli.main(["--suite", str(suite_path), "--report", str(report)])

                self.assertEqual(result, 0, stderr.getvalue())
                generate.assert_awaited_once()
                if should_embed:
                    embed.assert_awaited_once()
                    self.assertEqual(embed.call_args.args[1], ["offline"])
                else:
                    embed.assert_not_called()
                self.assertTrue(report.is_file())


if __name__ == "__main__":
    unittest.main()
