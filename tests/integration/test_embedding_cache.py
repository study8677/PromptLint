import unittest
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

from promptlint.core import (
    EmbeddingConfig, ModelOutput, ModelSpec, ProviderConfig, RunResult,
    SamplingConfig, SuiteRunner,
)
from promptlint.cache.sqlite_cache import CacheStore
from promptlint.core.runner import _hash_payload, _text_hash
from promptlint.embeddings.openai_compatible import OpenAICompatibleEmbedder


class EmbeddingCacheTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.cache = CacheStore(":memory:")
        self.addCleanup(self.cache.close)
        self.provider = ProviderConfig(name="openai")

    async def lookup(self, provider, vector, model="small"):
        client = OpenAICompatibleEmbedder(provider, EmbeddingConfig(provider.name, model))
        self.addAsyncCleanup(client.aclose)
        client.embed = AsyncMock(return_value=[vector])
        runner = SuiteRunner({}, Mock(), Mock(), cache=self.cache, embedder=client)
        run = RunResult("p", ModelSpec("dummy", "test", 1), SamplingConfig(), ModelOutput("hello"))
        result = await runner._attach_embeddings({"p": [run]})
        return result["p"][0].metadata["embedding"], client.embed.await_count

    async def test_switching_backends_keeps_each_vector(self):
        for i, provider in enumerate([
            self.provider,
            replace(self.provider, name="other", api_base="https://api.openai.com/v1"),
            replace(self.provider, api_base="https://example.org/v1"),
            replace(self.provider, metadata={"embedding_endpoint": "custom"}),
            replace(self.provider, metadata={"embedding_endpoint": "custom?version=2"}),
        ]):
            with self.subTest(i=i):
                self.assertEqual(await self.lookup(provider, [i]), ([i], 1))
                self.assertEqual(await self.lookup(provider, [-1]), ([i], 0))
        self.assertEqual(await self.lookup(self.provider, [7], "large"), ([7], 1))
        self.assertEqual(await self.lookup(self.provider, [8]), ([0], 0))

    async def test_equivalent_defaults_and_rotated_headers(self):
        await self.lookup(self.provider, [1])
        explicit = replace(
            self.provider, api_base="https://api.openai.com/v1/", api_key_env="NEW_KEY",
            metadata={"embedding_endpoint": "/embeddings", "headers": {"Authorization": "dummy"}},
        )
        self.assertEqual(await self.lookup(explicit, [2]), ([1], 0))

    async def test_legacy_entry_is_ignored_but_preserved(self):
        key = _hash_payload({"model": "small", "text_hash": _text_hash("hello")})
        await self.cache.set_embedding(key, {"vector": [0]})
        self.assertEqual(await self.lookup(self.provider, [1]), ([1], 1))
        self.assertEqual(await self.cache.get_embedding(key), {"vector": [0]})

    async def test_cache_does_not_expose_credentials(self):
        provider = replace(
            self.provider,
            api_base="https://user:fake_password@example.org",
            metadata={"embedding_endpoint": "vectors?key=fake_token"},
        )
        with unittest.mock.patch.object(
            self.cache, "set_embedding", wraps=self.cache.set_embedding
        ) as write:
            await self.lookup(provider, [1])
            write.assert_awaited_once()
            self.assertNotIn("fake_password", str(write.await_args))
            self.assertNotIn("fake_token", str(write.await_args))
