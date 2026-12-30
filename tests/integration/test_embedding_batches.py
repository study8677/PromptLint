import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock

from promptlint.core import EmbeddingConfig, ModelOutput, SuiteRunner
from promptlint.config.loader import load_suite


class EmbeddingBatchTests(unittest.IsolatedAsyncioTestCase):
    def load(self, **options):
        config = {
            "ladder": {"models": [{"provider": "dummy", "name": "test"}]},
            "prompts": [{"id": name, "text": name} for name in ("a", "b", "c")],
            "run": {"embeddings": {"provider": "dummy", "model": "vec", **options}},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "suite.yaml"
            path.write_text(json.dumps(config), encoding="utf-8")
            return load_suite(str(path))

    async def test_invalid_size_prevents_generation(self):
        for size in (0, -1, True, False, 1.5, None, "bad", "0", []):
            with self.subTest(size=size):
                provider = Mock(config=None, generate_async=AsyncMock(return_value=ModelOutput(text="x")))
                runner = SuiteRunner({"dummy": provider}, Mock(), Mock(), show_progress=False)
                with self.assertRaisesRegex(ValueError, r"run\.embeddings\.batch_size"):
                    await runner.run(self.load(batch_size=size))
                provider.generate_async.assert_not_called()

    def test_programmatic_config_rejects_zero(self):
        with self.assertRaisesRegex(ValueError, r"run\.embeddings\.batch_size"):
            EmbeddingConfig("dummy", "vec", batch_size=0)

    async def test_default_and_partial_batches(self):
        for options, size, lengths in (
            ({}, 16, [3]),
            ({"batch_size": 1}, 1, [1, 1, 1]),
            ({"batch_size": 2}, 2, [2, 1]),
            ({"batch_size": "2"}, 2, [2, 1]),
        ):
            with self.subTest(options=options):
                suite = self.load(**options)
                self.assertEqual(suite.run.embeddings.batch_size, size)
                provider = Mock(config=None)
                provider.generate_async = AsyncMock(
                    side_effect=lambda prompt, *_: ModelOutput(text=prompt.text)
                )
                embedder = Mock(config=suite.run.embeddings)
                embedder.embed = AsyncMock(side_effect=lambda texts: [[1.0] for _ in texts])
                runner = SuiteRunner(
                    {"dummy": provider}, Mock(), Mock(), embedder=embedder, show_progress=False
                )
                await runner.run(suite)
                self.assertEqual(provider.generate_async.await_count, 3)
                calls = embedder.embed.await_args_list
                self.assertEqual([len(call.args[0]) for call in calls], lengths)
                self.assertCountEqual([t for call in calls for t in call.args[0]], "abc")
