import asyncio
import gzip
import json
import zlib
from dataclasses import replace
from unittest.mock import AsyncMock

import httpx
import pytest

from promptlint.core import EmbeddingConfig, ModelSpec, Prompt, ProviderConfig, SamplingConfig
from promptlint.embeddings import build_embedder
from promptlint.embeddings.openai_compatible import (
    EmbeddingError,
    OpenAICompatibleEmbedder,
    _extract_embeddings,
)
from promptlint.providers import OpenAICompatibleProvider, build_providers, close_providers
from promptlint.providers.http import (
    ProviderError,
    RetryableProviderError,
    _retry_after,
    endpoint_url,
    request_headers,
)
from promptlint.providers.openai_compatible import _extract_text, _extract_usage

CONFIG = ProviderConfig("openai", max_retries=0)
EMBED = EmbeddingConfig("openai", "vector")
ARGS = (Prompt("p", "hello"), ModelSpec("openai", "small", 1), SamplingConfig(seed=3))


async def chat(handler, config=CONFIG):
    provider = OpenAICompatibleProvider(config)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider._client = client
    try:
        return await provider.generate_async(*ARGS)
    finally:
        await provider.aclose()
        assert client.is_closed


async def embed(handler):
    client = OpenAICompatibleEmbedder(CONFIG, EMBED)
    transport = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client._client = transport
    try:
        return await client.embed(["a", "b"])
    finally:
        await client.aclose()
        assert transport.is_closed and client._client is None


def test_retry_and_request(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "secret")
    config = replace(
        CONFIG,
        api_base="https://example.org/v1/?version=1",
        api_key_env="TEST_KEY",
        timeout_s=5,
        max_retries=2,
        metadata={
            "endpoint": "/chat?debug=yes",
            "headers": {"X-Test": 42},
            "params": {"extra": 1},
        },
    )
    sleep = AsyncMock()
    monkeypatch.setattr("promptlint.providers.http.asyncio.sleep", sleep)
    responses = iter(
        [
            httpx.Response(429, headers={"Retry-After": "3"}),
            httpx.Response(503),
            httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "answer"}}],
                    "usage": {
                        "prompt_tokens": True,
                        "completion_tokens": 2,
                        "total_tokens": -1,
                    },
                    "authorization": "private",
                },
            ),
        ]
    )

    def handler(request):
        assert str(request.url) == "https://example.org/v1/chat?version=1&debug=yes"
        assert request.headers["X-Test"] == "42"
        assert request.headers["Authorization"] == "Bearer secret"
        assert request.extensions["timeout"]["read"] == 5
        body = json.loads(request.content)
        assert (
            body["seed"] == 3
            and body["extra"] == 1
            and body["messages"][0]["content"] == "hello"
        )
        return next(responses)

    result = asyncio.run(chat(handler, config))
    assert result.text == "answer" and result.usage == {"completion_tokens": 2}
    assert result.raw["response"]["authorization"] == "[REDACTED]"
    assert [c.args[0] for c in sleep.await_args_list] == [3, 2]
    assert _retry_after("Thu, 01 Jan 1970 00:00:00 GMT") == 0
    assert _retry_after("inf") is None and _retry_after("1000") == 60


def test_client_lifecycle(monkeypatch):
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"content": "yes"})
        )
    )
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client)
    providers = build_providers({"openai": CONFIG})
    provider = providers["openai"]
    assert provider.supports(ARGS[1]) and not provider.list_models()
    assert provider.with_config(CONFIG).generate(*ARGS).text == "yes"

    async def exercise():
        with pytest.raises(RuntimeError, match="event loop"):
            provider.generate(*ARGS)
        bad = AsyncMock()
        bad.aclose.side_effect = RuntimeError
        await close_providers({"bad": bad, **providers})
        await OpenAICompatibleProvider(CONFIG).aclose()
        assert client.is_closed
        provider.config = None
        with pytest.raises(ProviderError):
            await provider.generate_async(*ARGS)

    asyncio.run(exercise())


def test_registries():
    assert build_embedder({"openai": CONFIG}, EMBED).provider == CONFIG
    assert build_embedder({}, None) is None
    bad = replace(CONFIG, kind="unsupported")
    with pytest.raises(RuntimeError):
        build_providers({"ok": CONFIG, "bad": bad})
    for providers in ({}, {"openai": bad}):
        with pytest.raises(RuntimeError):
            build_embedder(providers, EMBED)


@pytest.mark.parametrize(
    "config",
    [
        replace(CONFIG, api_base="ftp://example.com"),
        replace(CONFIG, metadata={"endpoint": None}),
        replace(CONFIG, metadata={"endpoint": "//evil.example.com"}),
        replace(CONFIG, metadata={"params": 42}),
        replace(CONFIG, metadata={"headers": None}),
        replace(CONFIG, timeout_s=0),
        replace(CONFIG, max_retries=-1),
        replace(CONFIG, metadata={"params": {"x": object()}}),
    ],
)
def test_invalid_request(config):
    with pytest.raises(ProviderError):
        asyncio.run(chat(lambda request: pytest.fail("unexpected request"), config))


@pytest.mark.parametrize(
    "payload",
    [
        b"null",
        b"[]",
        b"not json",
        b"\xff",
        b"{}",
        b'{"choices":[null]}',
        b'{"choices":[{"message":{"content":1}}]}',
        b'{"content":"hi","usage":[]}',
        b'{"content":"hi","value":Infinity}',
    ],
)
def test_invalid_response(payload):
    with pytest.raises(ProviderError):
        asyncio.run(chat(lambda request: httpx.Response(200, content=payload)))


def test_response_variants():
    assert _extract_text({"choices": [{"text": "a"}]}) == "a"
    assert _extract_text({"output_text": "b"}) == "b"
    for extract in [_extract_text, _extract_usage]:
        with pytest.raises(ProviderError):
            extract([])
    assert endpoint_url(CONFIG, True) == "https://api.openai.com/v1/embeddings"


def test_error_redaction():
    def broken(request):
        raise httpx.ReadTimeout("Bearer sk-secret https://host/?token=private")

    with pytest.raises(RetryableProviderError, match="ReadTimeout") as error:
        asyncio.run(chat(broken))
    assert "secret" not in str(error.value) and "private" not in str(error.value)
    calls = []

    def reject(request):
        calls.append(1)
        return httpx.Response(401, text="Bearer sk-secret" + "x" * 5000)

    with pytest.raises(ProviderError) as error:
        asyncio.run(chat(reject, replace(CONFIG, max_retries=2)))
    assert str(error.value) == "HTTP 401" and len(calls) == 1


def test_size_bounds(monkeypatch):
    monkeypatch.setattr("promptlint.providers.http.MAX_RESPONSE_BYTES", 4)

    async def stream():
        yield b"123"
        yield b"45"

    for response in (
        httpx.Response(200, content=b"12345"),
        httpx.Response(200, content=stream()),
    ):
        with pytest.raises(ProviderError, match="too large"):
            asyncio.run(chat(lambda request, response=response: response))


def test_embedding_order():
    def handler(request):
        assert request.url.path == "/v1/embeddings"
        assert json.loads(request.content) == {"input": ["a", "b"], "model": "vector"}
        return httpx.Response(
            200, json={"data": [{"index": 1, "embedding": [2]}, {"index": 0, "embedding": [1]}]}
        )

    assert asyncio.run(embed(handler)) == [[1], [2]]
    assert _extract_embeddings({"data": [{"embedding": [3]}]}) == [[3]]


@pytest.mark.parametrize(
    "data",
    [
        None,
        [],
        [None],
        [{}],
        [{"embedding": [True]}],
        [{"embedding": [1]}],
        [{"embedding": [1]}, {"embedding": [2, 3]}],
        [{"embedding": [1], "index": 1}, {"embedding": [2], "index": 1}],
        [{"embedding": [1], "index": 1}, {"embedding": [2]}],
        [{"embedding": [1], "index": True}],
    ],
)
def test_bad_embeddings(data):
    with pytest.raises(EmbeddingError):
        asyncio.run(embed(lambda request: httpx.Response(200, json={"data": data})))


@pytest.mark.parametrize("code", [400, 500])
def test_embedding_status(code):
    with pytest.raises(EmbeddingError, match=str(code)):
        asyncio.run(embed(lambda request: httpx.Response(code)))


def test_compression_and_seed_default():
    provider = OpenAICompatibleProvider(CONFIG)

    def handler(request):
        assert "seed" not in json.loads(request.content)
        assert request.headers["Accept-Encoding"] == "identity"
        return httpx.Response(200, headers={"Content-Encoding": "custom"}, content=b"{}")

    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(ProviderError, match="Unsupported content encoding"):
            provider.generate(ARGS[0], ARGS[1], SamplingConfig())
    finally:
        asyncio.run(provider.aclose())


def test_invalid_base_type():
    with pytest.raises(ProviderError):
        endpoint_url(replace(CONFIG, api_base=123))


def test_nullable_fields():
    payload = {"choices": [{"message": {"content": None}, "text": "fallback"}], "usage": None}
    result = asyncio.run(chat(lambda request: httpx.Response(200, json=payload)))
    assert result.text == "fallback" and result.usage == {}
    assert _extract_text({"output_text": None, "content": "ok"}) == "ok"
    assert _extract_text({"output_text": "", "content": "unused"}) == ""
    assert _extract_text({"choices": [{"message": {}, "text": "ok"}]}) == "ok"
    with pytest.raises(ProviderError):
        _extract_text({"output_text": 0, "content": "unused"})


def test_case_insensitive_headers(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "default")
    custom = {
        "authorization": "Basic override",
        "accept-Encoding": "gzip",
        "content-type": "application/custom",
        "X-Custom": "one",
        "x-custom": "two",
    }
    config = replace(CONFIG, api_key_env="TEST_KEY", metadata={"headers": custom})
    headers = request_headers(config)
    assert len(headers) == 4
    assert dict(httpx.Headers(headers)) == {
        "authorization": "Basic override",
        "accept-encoding": "gzip",
        "content-type": "application/custom",
        "x-custom": "two",
    }


def stream_response(encoding, body):
    async def chunks():
        yield body[:1]
        yield body[1:6]
        yield body[6:]

    return httpx.Response(200, headers={"Content-Encoding": encoding}, content=chunks())


PAYLOAD = b'{"content":"hello"}'


@pytest.mark.parametrize(
    ("encoding", "body"),
    [
        ("", PAYLOAD),
        ("identity", PAYLOAD),
        ("GZip", gzip.compress(PAYLOAD)),
        ("deflate", zlib.compress(PAYLOAD)),
        ("deflate", zlib.compress(PAYLOAD)[2:-4]),
    ],
)
def test_stream_decoding(encoding, body):
    result = asyncio.run(chat(lambda request: stream_response(encoding, body)))
    assert result.text == "hello"


@pytest.mark.parametrize("encoding", ["gzip", "x-GZip"])
@pytest.mark.parametrize("split", ["whole", "members", "bytes"])
def test_gzip_members(encoding, split):
    members = [gzip.compress(part) for part in (b'{"content":', b"", b'"hello"}')]
    body = b"".join(members)

    async def chunks():
        if split == "whole":
            yield body
        elif split == "members":
            for member in members:
                yield member
        else:
            for byte in body:
                yield bytes([byte])

    def handler(request):
        return httpx.Response(200, headers={"Content-Encoding": encoding}, content=chunks())

    assert asyncio.run(chat(handler)).text == "hello"


def test_in_memory_x_gzip():
    def handler(request):
        return httpx.Response(
            200, headers={"Content-Encoding": "x-gzip"}, content=gzip.compress(PAYLOAD)
        )

    assert asyncio.run(chat(handler)).text == "hello"


def test_gzip_member_limits(monkeypatch):
    monkeypatch.setattr("promptlint.providers.http.MAX_RESPONSE_BYTES", 128)
    first = gzip.compress(PAYLOAD.ljust(64))
    exact = first + gzip.compress(b" " * 64)
    assert asyncio.run(chat(lambda request: stream_response("gzip", exact))).text == "hello"
    for body in (first + gzip.compress(b" " * 65), first + gzip.compress(b"") * 5):
        with pytest.raises(ProviderError, match="too large"):
            asyncio.run(chat(lambda request, body=body: stream_response("gzip", body)))
    monkeypatch.setattr("promptlint.providers.http._MAX_GZIP_MEMBERS", 1)
    with pytest.raises(ProviderError, match="Too many gzip members"):
        asyncio.run(chat(lambda request: stream_response("gzip", exact)))


@pytest.mark.parametrize(
    ("values", "error"),
    [
        (["16", "16"], "Duplicate Content-Length"),
        (["16, 17"], "Duplicate Content-Length"),
        ([""], "Invalid Content-Length"),
        (["-1"], "Invalid Content-Length"),
        (["+16"], "Invalid Content-Length"),
        (["1_6"], "Invalid Content-Length"),
        (["abc"], "Invalid Content-Length"),
        (["9" * 5000], "Response too large"),
    ],
)
def test_invalid_content_length(values, error):
    headers = [("Content-Length", value) for value in values]
    with pytest.raises(ProviderError, match=error):
        asyncio.run(chat(lambda request: httpx.Response(200, headers=headers, content=PAYLOAD)))


def test_trailing_deflate():
    with pytest.raises(ProviderError, match="Trailing compressed data"):
        asyncio.run(
            chat(lambda request: stream_response("deflate", zlib.compress(PAYLOAD) * 2))
        )


@pytest.mark.parametrize(
    "body",
    [
        b"bad data",
        gzip.compress(PAYLOAD)[:-1],
        gzip.compress(PAYLOAD) + b"extra",
        gzip.compress(PAYLOAD) + gzip.compress(b" ")[:-1],
    ],
)
def test_bad_compression(body):
    with pytest.raises(ProviderError):
        asyncio.run(chat(lambda request: stream_response("gzip", body)))


def test_compression_limits(monkeypatch):
    monkeypatch.setattr("promptlint.providers.http.MAX_RESPONSE_BYTES", 128)
    for body in (gzip.compress(b" " * 50000 + PAYLOAD), gzip.compress(b" " * 120 + PAYLOAD)):
        assert len(body) < 128
        with pytest.raises(ProviderError, match="too large"):
            asyncio.run(chat(lambda request, body=body: stream_response("gzip", body)))
    # A valid small document whose wire representation alone exceeds the limit.
    monkeypatch.setattr("promptlint.providers.http.MAX_RESPONSE_BYTES", len(PAYLOAD))
    with pytest.raises(ProviderError, match="too large"):
        asyncio.run(chat(lambda request: stream_response("gzip", gzip.compress(PAYLOAD))))
    monkeypatch.setattr("promptlint.providers.http.MAX_RESPONSE_BYTES", 128)
    exact = gzip.compress(PAYLOAD.ljust(128))
    assert asyncio.run(chat(lambda request: stream_response("gzip", exact))).text == "hello"
    with pytest.raises(ProviderError, match="too large"):
        asyncio.run(
            chat(
                lambda request: httpx.Response(
                    200, content=b"x" * 129, headers={"content-length": "1"}
                )
            )
        )


def test_client_reset_on_close_failure():
    provider = OpenAICompatibleProvider(CONFIG)
    provider._client = AsyncMock()
    provider._client.aclose.side_effect = RuntimeError
    with pytest.raises(RuntimeError):
        asyncio.run(provider.aclose())
    assert provider._client is None
