"""Bounded HTTP transport shared by chat and embedding adapters."""

from __future__ import annotations

import asyncio
import os
import re
import zlib
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from promptlint.core.types import ProviderConfig
from promptlint.utils.data import finite, strict_loads

MAX_RESPONSE_BYTES = 10 * 1024 * 1024
_MAX_GZIP_MEMBERS = 1024
OPENAI_BASE = "https://api.openai.com/v1"


class ProviderError(Exception):
    """Invalid request, failed transport or malformed provider response."""


class RetryableProviderError(ProviderError):
    """Transient request failure."""


def endpoint_url(config: ProviderConfig, embedding: bool = False) -> str:
    base = config.api_base or (OPENAI_BASE if config.name == "openai" else "")
    key, default = (
        ("embedding_endpoint", "embeddings") if embedding else ("endpoint", "chat/completions")
    )
    endpoint = config.metadata.get(key, default)
    if not isinstance(base, str):
        raise ProviderError("Invalid api_base")
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise ProviderError(f"metadata.{key} must be a relative path")
    try:
        parts = urlsplit(base)
        extra = urlsplit(endpoint)
        if (
            parts.scheme not in ("http", "https")
            or not parts.hostname
            or extra.scheme
            or extra.netloc
        ):
            raise ValueError
        path = parts.path.rstrip("/") + "/" + extra.path.lstrip("/")
        query = "&".join(q for q in (parts.query, extra.query) if q)
        url = urlunsplit((parts.scheme, parts.netloc, path, query, ""))
        httpx.URL(url)
        return url
    except (ValueError, httpx.InvalidURL):
        raise ProviderError(f"Invalid api_base or {key} for {config.name}") from None


def request_headers(config: ProviderConfig) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
    if config.api_key_env:
        key = os.getenv(config.api_key_env)
        if not key:
            raise ProviderError(
                f"Missing API key env var: {config.api_key_env} for provider {config.name}"
            )
        headers.update(custom_headers({"Authorization": f"Bearer {key}"}))
    merged = {name.lower(): (name, value) for name, value in headers.items()}
    for name, value in custom_headers(config.metadata.get("headers", {})).items():
        merged[name.lower()] = (name, value)
    return dict(merged.values())


def custom_headers(custom: object) -> dict[str, str]:
    headers: dict[str, str] = {}
    if not isinstance(custom, dict) or not all(isinstance(name, str) for name in custom):
        raise ProviderError("metadata.headers must be a mapping")
    for name, value in custom.items():
        if not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", name) or not isinstance(
            value, (str, int, float, bool)
        ):
            raise ProviderError("Invalid metadata.headers entry")
        headers[name] = str(value)
    if any(
        not value.isascii() or any(c in value for c in "\r\n\x00") for value in headers.values()
    ):
        raise ProviderError("Invalid request header value")
    return headers


def _retry_after(value: str) -> float | None:
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = (
                parsedate_to_datetime(value) - datetime.now(timezone.utc)
            ).total_seconds()
        except (ValueError, OverflowError, TypeError):
            return None
    return min(60.0, max(0.0, seconds)) if finite(seconds) else None


def _check_length(headers: httpx.Headers) -> None:
    # httpx joins repeated fields with commas. Only one decimal length is valid.
    value = headers.get("content-length", "0").strip(" \t")
    if "," in value:
        raise ProviderError("Duplicate Content-Length")
    if not re.fullmatch("[0-9]+", value):
        raise ProviderError("Invalid Content-Length")
    digits = value.lstrip("0") or "0"
    if len(digits) > len(str(MAX_RESPONSE_BYTES)) or int(digits) > MAX_RESPONSE_BYTES:
        raise ProviderError("Response too large")


async def _wire_chunks(response: httpx.Response) -> AsyncIterator[bytes]:
    # Limit the tail copied into unused_data when a chunk spans many members.
    block = 64 * 1024
    if response.is_stream_consumed:
        for offset in range(0, len(response.content), block):
            yield response.content[offset : offset + block]
        return
    wire_size = 0
    async for chunk in response.aiter_raw():
        wire_size += len(chunk)
        if wire_size > MAX_RESPONSE_BYTES:
            raise ProviderError("Response too large")
        for offset in range(0, len(chunk), block):
            yield chunk[offset : offset + block]


async def _body(response: httpx.Response) -> bytes | bytearray:
    _check_length(response.headers)
    encoding = response.headers.get("content-encoding", "").strip().lower()
    if encoding == "x-gzip":
        encoding = "gzip"
    if encoding not in ("", "identity", "gzip", "deflate"):
        raise ProviderError("Unsupported content encoding")
    if response.is_stream_consumed:
        # In-memory transports may return content already decoded by httpx.
        if max(response.num_bytes_downloaded, len(response.content)) > MAX_RESPONSE_BYTES:
            raise ProviderError("Response too large")
        # httpx can leave x-gzip bytes untouched on in-memory transports.
        if encoding != "gzip" or not response.content.startswith(b"\x1f\x8b"):
            return response.content

    # aiter_bytes would let httpx expand a whole chunk before we can bound it.
    data = bytearray()
    decoder = None
    members = 0
    prefix = b""
    async for chunk in _wire_chunks(response):
        if encoding == "deflate" and decoder is None:
            # Some gateways send raw DEFLATE without the two-byte zlib header.
            chunk = prefix + chunk
            if len(chunk) < 2:
                prefix = chunk
                continue
            wrapped = chunk[0] & 15 == 8 and int.from_bytes(chunk[:2], "big") % 31 == 0
            decoder = zlib.decompressobj(zlib.MAX_WBITS if wrapped else -zlib.MAX_WBITS)
        while chunk:
            if encoding == "gzip" and (decoder is None or decoder.eof):
                members += 1
                if members > _MAX_GZIP_MEMBERS:
                    raise ProviderError("Too many gzip members")
                decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
            if decoder is None:
                data.extend(chunk)
                break
            remaining = MAX_RESPONSE_BYTES - len(data)
            decoded = decoder.decompress(chunk, remaining + 1)
            if len(decoded) > remaining or decoder.unconsumed_tail:
                raise ProviderError("Response too large")
            data.extend(decoded)
            chunk = decoder.unused_data
            if chunk and encoding != "gzip":
                raise ProviderError("Trailing compressed data")
    if encoding in ("gzip", "deflate") and (decoder is None or not decoder.eof):
        raise ProviderError("Incomplete compressed response")
    return data


async def _read(response: httpx.Response) -> dict[str, Any]:
    try:
        data = await _body(response)
        result = strict_loads(data.decode("utf-8"))
        if not isinstance(result, dict):
            raise ValueError
        return result
    except (ValueError, RecursionError, zlib.error):
        raise ProviderError("Expected a valid JSON object") from None


class JsonClient:
    """Create the client on first use so registry construction owns no sockets."""

    _client: httpx.AsyncClient | None = None

    async def aclose(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            await client.aclose()

    async def post_json(
        self, config: ProviderConfig, payload: dict[str, Any], embedding: bool = False
    ) -> dict[str, Any]:
        url = endpoint_url(config, embedding)
        headers = request_headers(config)
        timeout = 60.0 if config.timeout_s is None else config.timeout_s
        if (
            not finite(timeout)
            or timeout <= 0
            or type(config.max_retries) is not int
            or config.max_retries < 0
        ):
            raise ProviderError("Invalid timeout_s or max_retries")
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=timeout)
        attempt = 0
        while True:
            delay = None
            try:
                async with self._client.stream(
                    "POST", url, json=payload, headers=headers, timeout=timeout
                ) as response:
                    status = response.status_code
                    if response.is_success:
                        return await _read(response)
                    # Never include proxy bodies or request URLs in exception messages.
                    if status != 429 and status < 500:
                        raise ProviderError(f"HTTP {status}")
                    reason = f"HTTP {status}"
                    delay = _retry_after(response.headers.get("retry-after", ""))
            except httpx.RequestError as exc:
                reason = f"Request failed ({type(exc).__name__})"
            except (TypeError, ValueError, httpx.InvalidURL):
                raise ProviderError("Invalid request parameters") from None
            if attempt >= config.max_retries:
                raise RetryableProviderError(reason)
            await asyncio.sleep(delay if delay is not None else min(20, 2 ** min(attempt, 5)))
            attempt += 1
