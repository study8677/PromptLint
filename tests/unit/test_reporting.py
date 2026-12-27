import json
from datetime import date, datetime
from math import inf, nan

import pytest

from promptlint.core import AggregateScore, ProviderConfig
from promptlint.reporting import (
    HtmlReport,
    JsonReport,
    MarkdownReport,
    provider_config_to_safe_dict,
)
from promptlint.utils.data import jsonable, public_url, redact, safe_error


def test_escaping():
    attack = "evil\r\n<script>alert(1)</script>![x](https://example.org) | # ` x *"
    score = AggregateScore(
        attack, inf, {attack: nan, "a": 2, "b": -1}, {attack: attack, "cost_usd": "bad"}
    )
    normal = AggregateScore(123, 0.3, {}, {"cost_usd": 1})
    md = MarkdownReport().render([score, normal])
    html = HtmlReport().render([score, normal])
    assert "evil\r" not in md and "evil\n" not in md
    assert "![" not in md and r"\!\[x\]\(" in md
    assert "Content-Security-Policy" in html and "default-src 'none'" in html
    assert "nan%" not in html and "width:100.0%" in html and "width:0.0%" in html
    for report in [md, html]:
        assert "<script>" not in report and "&lt;script&gt;" in report
        assert "1.0000" in report and "123" in report


def test_markdown_apostrophes_and_markup():
    score = AggregateScore("it's #1", 1, {"don't <script> [link](url)": 1})
    report = MarkdownReport().render([score])
    assert r"it&#x27;s \#1" in report
    assert r"don&#x27;t &lt;script&gt; \[link\]\(url\)" in report


def test_json_types():
    score = AggregateScore(
        "p", nan, {"c": inf}, {"dates": [date(2026, 1, 1), datetime(2026, 1, 1)], "cost": -inf}
    )
    report = JsonReport().render([score])
    assert "Infinity" not in report and "NaN" not in report
    assert json.loads(report)[0]["details"]["dates"] == ["2026-01-01", "2026-01-01T00:00:00"]
    assert isinstance(jsonable(object()), str)


def test_credentials():
    config = ProviderConfig(
        "x",
        api_base="https://user:private@host:123/v1?version=2&key=private#private",
        metadata={
            "headers": {
                "Proxy-Authorization": "private",
                "X-Api-Key": "private",
                "cookie": "private",
                "X-Organization": "public",
            },
            "params": {
                "api_key": "private",
                "nested": [
                    {"secret": "private", "password": "private", "access_token": "private"}
                ],
                "max_tokens": 3,
            },
        },
    )
    data = provider_config_to_safe_dict(config)
    assert data["api_base"] == "https://host:123/v1"
    assert "private" not in json.dumps(data)
    assert data["metadata"]["headers"]["X-Organization"] == "public"
    assert data["metadata"]["params"]["max_tokens"] == 3
    assert config.metadata["headers"]["cookie"] == "private"
    assert public_url("http://[") == "[REDACTED]"
    msg = safe_error(
        "Bearer private sk-private https://u:private@example.com/?token=private&key=private\nAuthorization: Bearer private "
        + "x" * 1000
    )
    assert "private" not in msg and "\n" not in msg and len(msg) <= 500


def test_endpoint_query_and_raw_data():
    from promptlint.core import ModelOutput, ModelSpec, RunResult, SamplingConfig
    from promptlint.reporting import run_result_to_dict
    from promptlint.utils.data import dumps

    config = ProviderConfig(
        "openai",
        metadata={
            "endpoint": "chat?sig=private",
            "embedding_endpoint": "embeddings?token=private",
        },
    )
    assert "private" not in dumps(provider_config_to_safe_dict(config))
    nested = {}
    for _ in range(70):
        nested = {"value": nested}
    assert "REDACTED" in dumps(redact(nested))
    output = ModelOutput("x", {"authorization": "private"}, {"total_tokens": 1})
    run = RunResult("p", ModelSpec("openai", "m", 1), SamplingConfig(), output)
    data = run_result_to_dict(run, True)
    assert "private" not in dumps(data) and data["output"]["usage"]["total_tokens"] == 1
    assert json.loads(dumps("\ud800")) == "\ud800"


def test_auth_schemes_and_sensitive_parameters():
    for scheme in ("Basic", "Token", "ApiKey", "Bearer", "tOkEn"):
        for template in (
            "Authorization: {}",
            "Proxy-Authorization: {}",
            '"authorization": "{}"',
        ):
            value = template.format(scheme + " private==")
            assert "private" not in safe_error(value)
            assert "private" not in redact({"error": value})["error"]
    digest = 'Authorization: Digest username="private", realm="private", response="private"'
    assert "private" not in safe_error(digest)
    assert "private" not in safe_error(digest.removeprefix("Authorization: "))
    assert "private" not in redact(digest)
    assert "private" not in safe_error('password: "two private words"')
    assert safe_error("usage.prompt_tokens_details: 7") == "usage.prompt_tokens_details: 7"
    assert safe_error("token=") == "token="
    keys = [
        "X-Auth",
        "Proxy-Auth",
        "X-API-Key-Id",
        "api_key_v2",
        "access_tokens",
        "sig",
        "auth",
        "pwd",
        "pass",
        "X-Amz-Signature",
        "access_token",
        "refresh_token",
        "accessToken",
        "signedKey",
        "X-Bearer",
        "X-OAuth",
        "X-Session-Id",
        "X-XSRF",
        "CSRF",
        "accessKeyId",
    ]
    query = "https://host/path?" + "&".join(f"{key}=private" for key in keys)
    assert "private" not in safe_error(query)
    assert "private" not in redact(query)
    config = ProviderConfig("test", metadata={"headers": dict.fromkeys(keys, "private")})
    assert "private" not in json.dumps(provider_config_to_safe_dict(config))
    for key in keys:
        assert "private" not in safe_error(f"{key}: private")


@pytest.mark.parametrize(
    "message",
    [
        "Cookie: a=private; sid=private; id=private",
        "Set-Cookie: a=private; Path=/; second=private; HttpOnly",
        "Authorization: Api-Key private",
        "Authorization: OAuth private",
        "Authorization: Bot private",
        "Proxy-Authorization: Negotiate private",
        "Authorization: SharedKey account:private",
        "Authorization: FutureScheme public, data=private",
        "socks5://user:private@proxy.internal:1080",
        "wss://user:p@ss@private@host/path",
        "custom+v1://user:p@private@host:80",
        "token Bearer private",
        "Token private-ABC123",
        "ApiKey private.12345",
        "Basic private-123456",
        r"{'password': 'a\'private'}",
        r'{"api_key": "a\"private',
    ],
)
def test_text_credentials(message):
    for result in (safe_error(message), redact({"error": message})["error"]):
        assert "private" not in result and "[REDACTED]" in result


def test_quoted_secrets_and_header_boundaries():
    data = dict.fromkeys(["api_key", "Authorization", "Cookie"], 'a\\"private"; sid=private')
    data["public"] = "visible"
    assert json.loads(safe_error(json.dumps(data))) == redact(data)
    assert safe_error("Cookie: a=1; sid=private\r\nstatus: ok") == "[REDACTED] status: ok"
    assert safe_error("Basic dXNlcjpwYXNz") == "[REDACTED]"


def test_public_text_and_sampling_params():
    for text in (
        "Basic Prompt Evaluation",
        "Basic Robustness Check",
        "Basic Authentication",
        "Invalid token count in response",
        "A basic overview of token limits",
        "Digest of results",
    ):
        assert safe_error(text) == redact(text) == text
    params = {
        "min_tokens": 1,
        "max_new_tokens": 50,
        "skip_special_tokens": True,
        "stop_token_ids": [1, 2],
    }
    config = ProviderConfig("test", metadata={"params": params})
    assert provider_config_to_safe_dict(config)["metadata"]["params"] == params


def test_usage_counters_remain_visible():
    usage = {
        "cache_creation_input_tokens": 5,
        "cache_read_input_tokens": 3,
        "prompt_tokens": 3,
        "completion_tokens": 7,
        "total_tokens": 10,
        "prompt_tokens_details": {"cached_tokens": 2, "audio_tokens": 0},
        "completion_tokens_details": {
            "reasoning_tokens": 4,
            "accepted_prediction_tokens": 1,
            "rejected_prediction_tokens": 0,
        },
        "input_tokens_details": {"text_tokens": 1, "image_tokens": 2},
        "output_tokens_details": {"audio_tokens": 0},
    }
    assert redact({"usage": usage}) == {"usage": usage}
    assert redact({"prompt_tokens_details": {"access_tokens": ["private"]}}) == {
        "prompt_tokens_details": {"access_tokens": "[REDACTED]"}
    }
