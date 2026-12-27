from __future__ import annotations

import re
from collections.abc import Iterable
from time import monotonic

from promptlint.utils._patterns import compile_pattern as compile_pattern

_WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(normalize_text(text))


def non_empty_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.strip()]


MAX_INPUT = 65536
MATCH_TIMEOUT = 0.1


def match_lines(lines: Iterable[str], pattern: str, count_all: bool) -> int:
    compiled = compile_pattern(pattern)
    deadline = monotonic() + MATCH_TIMEOUT
    size = count = 0
    for line in lines:
        size += len(line) + 1
        if size > MAX_INPUT + 1:
            raise ValueError("regex input too long")
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("regex timeout")
        if count_all:
            count += sum(1 for _ in compiled.finditer(line, timeout=remaining))
        elif compiled.search(line, timeout=remaining):
            count += 1
    return count


def count_lines_matching(lines: Iterable[str], pattern: str) -> int:
    return match_lines(lines, pattern, False)
