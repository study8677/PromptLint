import unittest
from unittest.mock import AsyncMock, Mock

from promptlint.core import (
    EmbeddingConfig, ModelOutput, ModelSpec, ProviderConfig, RunResult,
    SamplingConfig, SuiteRunner,
)
from promptlint.cache.sqlite_cache import CacheStore
from promptlint.embeddings.openai_compatible import EmbeddingError, OpenAICompatibleEmbedder


class BatchIndexTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        client = OpenAICompatibleEmbedder(
            ProviderConfig(name="openai"), EmbeddingConfig("openai", "test")
        )
        self.addAsyncCleanup(client.aclose)
        self.response = Mock(status_code=200)
        self.post = AsyncMock(return_value=self.response)
        client._client.post = self.post
        cache = CacheStore(":memory:")
        self.addCleanup(cache.close)
        self.runner = SuiteRunner({}, Mock(), Mock(), cache=cache, embedder=client)

    async def vectors(self, data):
        self.response.json.return_value = {"data": data}
        runs = [
            RunResult("p", ModelSpec("test", "test", 1), SamplingConfig(), ModelOutput(t))
            for t in ("a", "b", "c")
        ]
        result = await self.runner._attach_embeddings({"p": runs})
        return [run.metadata["embedding"] for run in result["p"]]

    async def test_reordered_results_are_cached_by_input(self):
        rows = [{"index": i, "embedding": [i]} for i in (1, 0, 2)]
        self.assertEqual(await self.vectors(rows), [[0], [1], [2]])
        self.assertEqual(await self.vectors([]), [[0], [1], [2]])
        self.post.assert_awaited_once()

    async def test_unindexed_provider_preserves_order(self):
        rows = [{"embedding": [i]} for i in (2, 0, 1)]
        self.assertEqual(await self.vectors(rows), [[2], [0], [1]])

    async def test_bad_batches_leave_no_partial_cache_entries(self):
        rows = [{"index": i, "embedding": [i]} for i in range(3)]
        for data in (
            rows[:2], rows + rows[:1], [{"embedding": [0]}],
            rows[:2] + [{"embedding": [2]}], rows[:2] + [{"index": 2}],
            *[rows[:2] + [{"index": i, "embedding": [2]}] for i in (1, -1, 3, True, 2.0)],
        ):
            with self.subTest(data=data):
                with self.assertRaises(EmbeddingError):
                    await self.vectors(data)
        self.assertEqual(await self.vectors(rows), [[0], [1], [2]])
        self.assertEqual(self.post.await_args.kwargs["json"]["input"], ["a", "b", "c"])
