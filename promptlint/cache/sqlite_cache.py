from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from promptlint.utils.data import strict_loads

logger = logging.getLogger(__name__)


def _enable_wal(conn: sqlite3.Connection) -> None:
    # A concurrent switch from rollback journaling can return SQLITE_BUSY
    # immediately, without invoking SQLite's busy timeout.
    for attempt in range(5):
        try:
            conn.execute("PRAGMA journal_mode=WAL").fetchone()
            return
        except sqlite3.OperationalError as exc:
            if str(exc) != "database is locked" or attempt == 4:
                raise
            time.sleep(0.01 * 2**attempt)


class CacheStore:
    """Best-effort SQLite cache. A broken database is left untouched."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        try:
            if path != ":memory:":
                target = Path(path)
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.close(os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
                except FileExistsError:
                    pass  # Another process may have just created the database.
            self._conn = sqlite3.connect(path, check_same_thread=False)
            self._conn.execute("PRAGMA busy_timeout=5000")
            _enable_wal(self._conn)
            self._conn.execute("PRAGMA synchronous=NORMAL")
            for table in ("runs", "embeddings"):
                self._conn.execute(
                    f"CREATE TABLE IF NOT EXISTS {table} (key TEXT PRIMARY KEY, payload TEXT)"
                )
        except (OSError, sqlite3.Error):
            self.close()
            logger.warning("Cache unavailable, running without persistence")

    async def get_run(self, key: str) -> dict[str, Any] | None:
        return await asyncio.to_thread(self._get_payload, "runs", key)

    async def set_run(self, key: str, payload: dict[str, Any]) -> None:
        await asyncio.to_thread(self._set_payload, "runs", key, payload)

    async def get_embedding(self, key: str) -> dict[str, Any] | None:
        return await asyncio.to_thread(self._get_payload, "embeddings", key)

    async def set_embedding(self, key: str, payload: dict[str, Any]) -> None:
        await asyncio.to_thread(self._set_payload, "embeddings", key, payload)

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def _get_payload(self, table: str, key: str) -> dict[str, Any] | None:
        if table not in {"runs", "embeddings"}:
            raise ValueError("Invalid cache table")
        try:
            with self._lock:
                if self._conn is None:
                    return None
                row = self._conn.execute(
                    f"SELECT payload FROM {table} WHERE key = ?", (key,)
                ).fetchone()
            if row:
                value = strict_loads(row[0])
                if isinstance(value, dict):
                    return value
        except (sqlite3.Error, TypeError, ValueError, RecursionError):
            logger.warning("Ignoring unreadable cache entry")
        return None

    def _set_payload(self, table: str, key: str, payload: dict[str, Any]) -> None:
        if table not in {"runs", "embeddings"}:
            raise ValueError("Invalid cache table")
        try:
            serialized = json.dumps(payload, allow_nan=False)
            with self._lock:
                if self._conn is not None:
                    with self._conn:
                        self._conn.execute(
                            f"INSERT OR REPLACE INTO {table} (key,payload) VALUES (?,?)",
                            (key, serialized),
                        )
        except (sqlite3.Error, TypeError, ValueError, RecursionError):
            logger.warning("Skipping cache write")
