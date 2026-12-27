import asyncio
import os
import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from promptlint.aggregators import RobustnessAggregator
from promptlint.cache import CacheStore
from promptlint.cache.sqlite_cache import _enable_wal
from promptlint.config import SuiteSpec
from promptlint.core import (
    EmbeddingConfig,
    ModelOutput,
    ModelSpec,
    Prompt,
    ProviderConfig,
    RunConfig,
    SamplingConfig,
    SuiteRunner,
)
from promptlint.core.runner import _run_cache_key
from promptlint.evaluators import RobustnessEvaluator
from promptlint.ladder import ModelLadder
from promptlint.providers.base import ModelProvider

CONFIG = ProviderConfig("openai", price_per_1k_prompt=1)
MODEL = ModelSpec("openai", "test", 1)
PROMPT = Prompt("p", "text")
SUITE = SuiteSpec(
    "test",
    [PROMPT],
    ModelLadder("ladder", [MODEL]),
    [SamplingConfig()],
    {"openai": CONFIG},
    RunConfig(),
)


class Fake(ModelProvider):
    async def generate_async(self, prompt, model, sampling):
        await asyncio.sleep(0)
        return ModelOutput(prompt.text, raw={"token": "secret"}, usage={"prompt_tokens": 1000})


def runner(provider=None, **kwargs):
    return SuiteRunner(
        {"openai": provider or Fake(CONFIG)},
        RobustnessEvaluator(),
        RobustnessAggregator(),
        show_progress=False,
        **kwargs,
    )


class ExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_duplicate_ids_and_ordering(self):
        suite = replace(
            SUITE,
            prompts=[PROMPT, Prompt("p", "second")],
            ladder=ModelLadder("ladder", [MODEL, replace(MODEL, name="larger", tier=3)]),
            sampling=[SamplingConfig(0), SamplingConfig(1)],
        )
        result = await runner(concurrency=2).run(suite)
        for item, text in zip(result.prompt_results, ["text", "second"]):
            self.assertEqual([r.output.text for r in item.runs], [text] * 4)
            self.assertEqual([r.model.tier for r in item.runs], [3, 3, 1, 1])
            self.assertEqual([r.sampling.temperature for r in item.runs], [0, 1, 0, 1])
            self.assertEqual(item.score.details["cost_usd"], 4)

    async def test_missing_provider_and_invalid_batch(self):
        instance = runner()
        instance.providers.clear()
        with self.assertRaises(RuntimeError):
            await instance.run(SUITE)
        with self.assertRaisesRegex(ValueError, "batch_size"):
            await runner(embedder=AsyncMock(config=EmbeddingConfig("openai", "v", 0))).run(
                SUITE
            )

    async def test_cancellation_and_worker_exception(self):
        for external_cancel in (True, False):
            started = asyncio.Event()
            stopped = asyncio.Event()
            release = asyncio.Event()

            async def generate(
                prompt, model, sampling, started=started, stopped=stopped, release=release
            ):
                if sampling.temperature == 1:
                    started.set()
                    try:
                        await asyncio.Event().wait()
                    finally:
                        stopped.set()
                await release.wait()
                return ModelOutput("ok")

            fake = Fake()
            fake.generate_async = generate
            suite = replace(SUITE, sampling=[SamplingConfig(1), SamplingConfig(0)])
            with patch("promptlint.core.runner.tqdm") as bar:
                bar.return_value.update.side_effect = RuntimeError("progress failure")
                task = asyncio.create_task(runner(fake).run(suite))
                await asyncio.wait_for(started.wait(), 1)
                if external_cancel:
                    task.cancel()
                else:
                    release.set()
                with self.assertRaises(
                    asyncio.CancelledError if external_cancel else RuntimeError
                ):
                    await task
                self.assertTrue(stopped.is_set())
                bar.return_value.close.assert_called_once()

    async def test_embedding_and_run_cache(self):
        cache = CacheStore(":memory:")
        self.addCleanup(cache.close)
        embedder = AsyncMock(config=EmbeddingConfig("openai", "vector"), provider=CONFIG)
        embedder.embed.return_value = [[1.0]]
        fake = Fake(CONFIG)
        instance = runner(fake, cache=cache, embedder=embedder)
        first = (await instance.run(SUITE)).prompt_results[0]
        self.assertEqual(first.runs[0].metadata["embedding"], [1])
        self.assertEqual(first.score.details["cost_usd"], 1)
        fake.config = replace(CONFIG, price_per_1k_prompt=2)
        second = (await instance.run(SUITE)).prompt_results[0]
        self.assertTrue(second.runs[0].metadata["cached"])
        self.assertNotIn("secret", str(second.runs[0].output.raw))
        self.assertEqual(second.score.details["cost_usd"], 2)
        embedder.embed.assert_awaited_once()
        embedder.provider = replace(CONFIG, api_base="https://example.org")
        await instance.run(SUITE)
        embedder.provider = replace(CONFIG, metadata={"embedding_endpoint": "v2"})
        await instance.run(SUITE)
        self.assertEqual(embedder.embed.await_count, 3)
        instance.cache = AsyncMock()
        await instance.run(replace(SUITE, run=RunConfig(use_cache=False)))
        self.assertFalse(instance.cache.mock_calls)
        self.assertEqual(embedder.embed.await_count, 4)

    async def test_embedding_fallback(self):
        embedder = AsyncMock(config=EmbeddingConfig("openai", "vector"), provider=CONFIG)
        embedder.embed.side_effect = [[], RuntimeError("Bearer sk-secret")]
        instance = runner(embedder=embedder)
        for message in ("count mismatch", "REDACTED"):
            run = (await instance.run(SUITE)).prompt_results[0].runs[0]
            self.assertTrue(run.success)
            self.assertIn(message, run.metadata["embedding_error"])

    async def test_cache_faults(self):
        cache = AsyncMock()
        cache.get_run.side_effect = [
            OSError(),
            {"usage": [], "output_text": "abc"},
            {"usage": {"tokens": True}, "output_text": "abc"},
        ]
        cache.set_run.side_effect = RuntimeError
        for _ in range(3):
            run = (await runner(cache=cache).run(SUITE)).prompt_results[0].runs[0]
            self.assertTrue(run.success)
            self.assertEqual(run.output.text, "text")

    def test_cache_identity(self):
        def key(config=CONFIG, prompt=PROMPT, model=MODEL, sampling=SUITE.sampling[0]):
            return _run_cache_key(prompt, model, sampling, config)

        self.assertEqual(key(), key(replace(CONFIG, api_base="https://api.openai.com/v1")))
        self.assertEqual(key(), key(model=replace(MODEL, metadata={"price_per_1k_prompt": 2})))
        for config in [
            replace(CONFIG, kind="other"),
            replace(CONFIG, api_base="https://example.org"),
            replace(CONFIG, metadata={"headers": {"X-Tenant": "a"}}),
            replace(CONFIG, metadata={"params": {"extra": True}}),
        ]:
            self.assertNotEqual(key(), key(config))
        self.assertNotEqual(key(), key(sampling=SamplingConfig(seed=4)))
        self.assertNotEqual(key(), key(prompt=replace(PROMPT, text="changed")))


class CacheTests(unittest.IsolatedAsyncioTestCase):
    @patch("promptlint.cache.sqlite_cache.time.sleep")
    def test_wal_retry_only_on_contention(self, sleep):
        conn = Mock()
        busy = sqlite3.OperationalError("database is locked")
        conn.execute.side_effect = [busy, Mock()]
        _enable_wal(conn)
        sleep.assert_called_once()
        conn.execute.side_effect = busy
        with self.assertRaises(sqlite3.OperationalError):
            _enable_wal(conn)
        self.assertEqual(sleep.call_count, 5)
        conn.execute.side_effect = sqlite3.OperationalError("disk I/O error")
        with self.assertRaises(sqlite3.OperationalError):
            _enable_wal(conn)
        self.assertEqual(sleep.call_count, 5)

    async def test_simultaneous_creation(self):
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=4) as pool:
            path = str(Path(tmp) / "cache")
            barrier = threading.Barrier(4, timeout=5)
            real_open = os.open

            def synchronized_open(file, flags, mode):
                barrier.wait()
                return real_open(file, flags, mode)

            with patch("promptlint.cache.sqlite_cache.os.open", synchronized_open):
                stores = list(pool.map(CacheStore, [path] * 4))
            try:
                for i, store in enumerate(stores):
                    self.assertIsNotNone(store._conn)
                    await store.set_run(str(i), {"id": i})
                    self.assertEqual(await stores[i - 1].get_run(str(i)), {"id": i})
            finally:
                for store in stores:
                    store.close()

    async def test_concurrent_connections(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache"
            a, b = CacheStore(str(path)), CacheStore(str(path))
            try:
                if os.name == "posix":
                    self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                self.assertEqual(a._conn.execute("PRAGMA journal_mode").fetchone()[0], "wal")
                self.assertEqual(a._conn.execute("PRAGMA busy_timeout").fetchone()[0], 5000)
                await asyncio.gather(
                    *(store.set_run(str(i), {"id": i}) for i, store in enumerate([a, b] * 8))
                )
                self.assertEqual(await a.get_run("15"), {"id": 15})
                self.assertEqual(await b.get_run("0"), {"id": 0})
            finally:
                a.close()
                b.close()

    async def test_corrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad"
            path.write_bytes(b"corrupt")
            store = CacheStore(str(path))
            await store.set_run("x", {})
            self.assertIsNone(await store.get_run("x"))
            store.close()
            self.assertEqual(path.read_bytes(), b"corrupt")

    async def test_bad_rows(self):
        store = CacheStore(":memory:")
        self.addCleanup(store.close)
        for payload in (None, "[1]", "bad", "null", '{"x":NaN}'):
            store._conn.execute("INSERT OR REPLACE INTO runs VALUES ('x',?)", (payload,))
            self.assertIsNone(await store.get_run("x"))
        for value in (object(), float("inf")):
            await store.set_run("y", {"bad": value})
            self.assertIsNone(await store.get_run("y"))
        with self.assertRaises(ValueError):
            store._get_payload("unknown", "x")
        with self.assertRaises(ValueError):
            store._set_payload("unknown", "x", {})
        store._conn.execute("DROP TABLE runs")
        store._conn.commit()
        await store.set_run("x", {})
        self.assertIsNone(await store.get_run("x"))
