import tempfile
import unittest
from pathlib import Path

from promptlint.config.loader import load_suite


class ConfigLoaderTests(unittest.TestCase):
    def test_load_suite_with_run_and_provider(self) -> None:
        config = """
name: "test-suite"
providers:
  - name: "openai"
    kind: "openai_compatible"
    api_base: "https://api.openai.com/v1"
    api_key_env: "OPENAI_API_KEY"
    timeout_s: 30
    max_retries: 3
    price_per_1k_prompt: 0.001
    price_per_1k_completion: 0.002
run:
  concurrency: 4
  cache_path: ".promptlint/cache.sqlite"
  use_cache: true
  embeddings:
    provider: "openai"
    model: "text-embedding-3-small"
    batch_size: 8
ladder:
  name: "default"
  models:
    - provider: "openai"
      name: "gpt-5"
      tier: 5
sampling:
  - temperature: 0.0
    top_p: 1.0
    max_tokens: 64
prompts:
  - id: "p1"
    text: "Hello"
    constraints:
      - name: "c1"
        description: "must be json"
        kind: "format"
        weight: 1.0
        rules:
          type: "json"
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "suite.yaml"
            path.write_text(config, encoding="utf-8")
            suite = load_suite(str(path))
        self.assertEqual(suite.name, "test-suite")
        self.assertEqual(suite.run.concurrency, 4)
        self.assertEqual(suite.run.embeddings.model, "text-embedding-3-small")
        self.assertIn("openai", suite.providers)
        self.assertEqual(len(suite.prompts), 1)
        self.assertEqual(suite.prompts[0].constraints[0].rules["type"], "json")

    def test_optional_embedding_configuration(self) -> None:
        for config in ("{}", "run: {}", "run: {embeddings: null}", "run: {embeddings: {}}"):
            with self.subTest(config=config), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "suite.yaml"
                path.write_text(config, encoding="utf-8")
                self.assertIsNone(load_suite(str(path)).run.embeddings)

    def test_incomplete_embedding_configuration_is_rejected(self) -> None:
        for config, missing in (
            ("{provider: local}", "model"),
            ("{model: embed}", "provider"),
            ("{provider: local, model: '  '}", "model"),
            ("{batch_size: 8}", "provider"),
        ):
            with self.subTest(config=config), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "suite.yaml"
                path.write_text(f"run: {{embeddings: {config}}}", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, rf"run\.embeddings\.{missing} is required"):
                    load_suite(str(path))

    def test_non_mapping_embedding_configuration_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "suite.yaml"
            path.write_text("run: {embeddings: true}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "run.embeddings must be a mapping"):
                load_suite(str(path))


if __name__ == "__main__":
    unittest.main()
