"""Shared validation and serialization for untrusted API and configuration data."""

from __future__ import annotations

import base64
import binascii
import json
import math
import re
from datetime import date
from typing import Any
from urllib.parse import urlsplit, urlunsplit


def finite(value: Any) -> bool:
    try:
        return type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        return False


def _parse_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def strict_loads(text: str | bytes) -> Any:
    return json.loads(text, parse_constant=_parse_float, parse_float=_parse_float)


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (int, float, str)):
        return value
    return str(value)


def dumps(value: Any) -> str:
    text = json.dumps(jsonable(value), ensure_ascii=False, indent=2, allow_nan=False)
    # JSON strings may contain escaped, unpaired surrogates from providers.
    return text.encode("utf-8", errors="backslashreplace").decode("utf-8")


_TOKEN_FIELDS = re.compile(
    r"(?:usage\.)?(?:skip_special_tokens|stop_token_ids|"
    r"(?:prompt|completion|total|min|max(?:_completion|_output|_new)?|cached|audio|reasoning|"
    r"cache_(?:creation|read)_input|input|output|accepted_prediction|rejected_prediction|"
    r"text|image)_tokens(?:_details)?)",
    re.I,
)
_SECRET = re.compile(
    r"authorization|cookie|password|passwd|secret|credential|signature|token|api[-_]?key|key$|"
    r"bearer|oauth|session|xsrf|csrf|key[-_]?id$|"
    r"(?:^|[-_.])(?:auth|keys?|sig|pwd|pass)(?:$|[-_.])",
    re.I,
)
_FIELD = re.compile(r"""(?<![\w.-])([\w.-]+)(["']?)[ \t]*[:=]\s*""")
_HEADER = re.compile(r"(?:authorization|cookie)$", re.I)
_LINE = re.compile(r"[^\r\n]+")
_VALUE = re.compile(
    r"""(?ix)
    "(?:\\[^\r\n]|[^"\\\r\n])*"? | '(?:\\[^\r\n]|[^'\\\r\n])*'? |
    digest[ \t]+[^\r\n]+ |
    (?:(?:bearer|basic|token|api-?key)\s+)?[^\s"',;&]+
    """
)
_STANDALONE = re.compile(
    r"""\bbearer[ \t]+[^\s"',;]+|\bdigest[ \t]+[\w-]+[ \t]*=[^\r\n]*|"""
    r"\bsk-[\w-]+|(?<![a-z0-9+.-])[a-z][a-z0-9+.-]*://[^\s/?#]+@",
    re.I,
)
_SCHEME = re.compile(r"""\b(basic|token|api-?key)[ \t]+([^\s"',;]+)""", re.I)


def _sensitive(name: str) -> bool:
    return not _TOKEN_FIELDS.fullmatch(name) and bool(_SECRET.search(name))


def _redact_scheme(match: re.Match[str]) -> str:
    scheme, value = match.groups()
    # In prose "basic" and "token" are common. Look for encoded user:password
    # or a credential-shaped value before removing text outside a header.
    if scheme.lower() == "basic":
        try:
            encoded = value.rstrip(".")
            if b":" in base64.b64decode(encoded + "=" * (-len(encoded) % 4), validate=True):
                return "[REDACTED]"
        except (ValueError, binascii.Error):
            pass
    if len(value) >= 12 and any(c.isdigit() for c in value) and not value.isalnum():
        return "[REDACTED]"
    return match[0]


def _redact_text(text: str) -> str:
    # Unquoted headers can contain multiple cookies or arbitrary auth schemes.
    # In serialized mappings, respect the quoted value's escape sequences.
    parts: list[str] = []
    offset = 0
    for field in _FIELD.finditer(text):
        if field.start() < offset or not _sensitive(field[1]):
            continue
        quoted = field[2] and text.startswith(("'", '"'), field.end())
        header = not quoted and _HEADER.search(field[1])
        value = (_LINE if header else _VALUE).match(text, field.end())
        if value and quoted:
            quote = value[0][0]
            parts.extend((text[offset : field.end()], f"{quote}[REDACTED]{quote}"))
            offset = value.end()
        elif value:
            parts.extend((text[offset : field.start()], "[REDACTED]"))
            offset = value.end()
    parts.append(text[offset:])
    return _SCHEME.sub(_redact_scheme, _STANDALONE.sub("[REDACTED]", "".join(parts)))


def safe_error(error: object) -> str:
    return " ".join(_redact_text(str(error)[:2048]).splitlines())[:500]


def redact(value: Any, depth: int = 0) -> Any:
    if depth > 64:
        return "[REDACTED]"
    if isinstance(value, dict):
        return {
            str(k): "[REDACTED]" if _sensitive(str(k)) else redact(v, depth + 1)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(item, depth + 1) for item in value]
    if isinstance(value, str):
        return _redact_text(value)
    return jsonable(value)


def public_url(url: str) -> str:
    try:
        parts = urlsplit(url)
        return urlunsplit((parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", ""))
    except ValueError:
        return "[REDACTED]"
