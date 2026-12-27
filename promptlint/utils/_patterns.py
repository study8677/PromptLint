"""Bound regex expansion before invoking the native matching engine."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from functools import lru_cache

import regex

_MAX_PRODUCT = 1000
_MAX_EXPANSION = 2000

# Only scan the Python re subset. Keep escapes and classes opaque even in
# verbose mode. A closing bracket can be literal at the start of a class.
# Exclude nested POSIX classes, whose closing bracket differs across engines.
_ATOM = re.compile(
    r"\[\^?\]?(?:\\.|(?!\[:)[^\\\]])*\]"  # character class
    r"|\\(?:N\{[^}]+\}|.)"  # escape, including a named Unicode character
    r"|\(\?P=\w+\)"  # named backreference
    r"|.",
    re.S,
)
_GROUP = re.compile(
    r"\(\?(?:P<\w+>|\(\w+\)|[=!>]|<[=!]|(?P<on>[aimsux]*)(?:-(?P<off>[imsx]+))?[:)])"
)
_COMMENT = re.compile(r"\(\?\#(?:\\.|[^\\)])*\)", re.S)
_VERBOSE = re.compile(r"(?:[ \t\n\r\v\f]+|#[^\n]*)")
_BOUNDS = re.compile(r"([0-9]*)(?:,([0-9]*))?")


@dataclass
class _Cost:
    size: int = 1
    product: int = 1
    unbounded: bool = False

    def repeat(self, minimum: int, maximum: int | None) -> None:
        if maximum is None and self.unbounded:
            raise ValueError("pattern contains unsafe nested repetition")
        self.unbounded |= maximum is None
        count = minimum if maximum is None else maximum
        self.product *= max(1, count)
        # Native compilation can emit one extra copy of a repeated subtree.
        self.size *= count + 1
        if self.product > _MAX_PRODUCT:
            raise ValueError("pattern repeat limit exceeded")


class _Scanner:
    def __init__(self, pattern: str) -> None:
        self.pattern = pattern
        self.pos = 0

    def skip(self, verbose: bool) -> None:
        while True:
            match = _COMMENT.match(self.pattern, self.pos)
            if verbose and not match:
                match = _VERBOSE.match(self.pattern, self.pos)
            if not match:
                return
            self.pos = match.end()

    def bounds(self, verbose: bool) -> tuple[int, int | None]:
        # Unlike re, regex can skip verbose whitespace and comments even
        # between digits. Never pass an unrecognised brace extension through.
        digits = ""
        while True:
            self.skip(verbose)
            char = self.pattern[self.pos : self.pos + 1]
            self.pos += 1
            if char == "}":
                break
            if not char or char not in "0123456789,":
                raise ValueError("unsupported regex extension or unescaped brace")
            digits += char
        match = _BOUNDS.fullmatch(digits)
        if not digits or not match:
            raise ValueError("invalid pattern repeat")
        minimum = int(match[1] or 0)
        maximum: int | None = minimum
        if match[2] is not None:
            maximum = int(match[2]) if match[2] else None
        if maximum is not None and maximum < minimum:
            raise ValueError("invalid pattern repeat")
        return minimum, maximum

    def quantify(self, cost: _Cost, verbose: bool) -> None:
        self.skip(verbose)
        repeat = self.pattern[self.pos : self.pos + 1]
        if repeat not in ("*", "+", "?", "{"):
            return
        self.pos += 1
        if repeat == "{":
            cost.repeat(*self.bounds(verbose))
        else:
            cost.repeat(int(repeat == "+"), 1 if repeat == "?" else None)
        self.skip(verbose)
        if self.pattern[self.pos : self.pos + 1] in ("?", "+"):
            self.pos += 1  # lazy or possessive suffix

    def group(self, verbose: bool = False, *, nested: bool = False) -> _Cost:
        total = _Cost(size=int(nested))
        while True:
            self.skip(verbose)
            closing = self.pattern.startswith(")", self.pos)
            if closing or self.pos == len(self.pattern):
                if closing != nested:
                    raise ValueError("unbalanced pattern")
                self.pos += int(closing)
                return total

            start = self.pos
            token = _ATOM.match(self.pattern, start)
            assert token is not None
            self.pos = token.end()
            atom = token[0]
            if atom == "(":
                scoped = verbose
                if self.pattern.startswith("?", self.pos):
                    header = _GROUP.match(self.pattern, start)
                    if not header:
                        raise ValueError("unsupported regex extension")
                    self.pos = header.end()
                    scoped = (verbose or "x" in (header["on"] or "")) and "x" not in (
                        header["off"] or ""
                    )
                    if header["on"] is not None and header[0].endswith(")"):
                        verbose = scoped
                        continue
                cost = self.group(scoped, nested=True)
            elif atom in ("{", "*", "+", "?", "["):
                raise ValueError("unsupported regex extension or misplaced repeat")
            elif atom.startswith("["):
                cost = _Cost(size=len(atom) - 2)
            else:
                cost = _Cost()

            self.quantify(cost, verbose)
            # Alternatives add to the compiled size, but only the largest
            # product on a single path contributes to the nesting limit.
            total.size += cost.size
            total.product = max(total.product, cost.product)
            total.unbounded |= cost.unbounded
            if total.size > _MAX_EXPANSION:
                raise ValueError("pattern expansion limit exceeded")


@lru_cache(maxsize=32)
def compile_pattern(pattern: str, dotall: bool = False) -> regex.Pattern[str]:
    if not pattern or len(pattern) > 512:
        raise ValueError("pattern must contain 1..512 characters")
    flags = regex.VERSION0 | (regex.DOTALL if dotall else 0)
    try:
        _Scanner(pattern).group()
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            re.compile(pattern)
        compiled = regex.compile(pattern, flags, cache_pattern=False)
        if compiled.__sizeof__() > 1024 * 1024:
            raise ValueError("compiled pattern too large")
        return compiled
    except (
        re.error,
        FutureWarning,
        regex.error,
        OverflowError,
        RecursionError,
        TimeoutError,
    ) as exc:
        raise ValueError("invalid pattern or compilation limit exceeded") from exc
