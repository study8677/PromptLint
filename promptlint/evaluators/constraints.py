from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from promptlint.core.types import Constraint
from promptlint.utils.data import strict_loads
from promptlint.utils.text import (
    MATCH_TIMEOUT,
    MAX_INPUT,
    compile_pattern,
    match_lines,
    non_empty_lines,
    tokenize,
)


@dataclass
class ConstraintResult:
    score: float
    details: dict[str, Any]


def _terms(rules: dict[str, Any]) -> list[str]:
    terms = rules.get("terms", [rules.get("term")])
    if (
        not isinstance(terms, list)
        or not terms
        or not all(isinstance(t, str) and t for t in terms)
    ):
        raise ValueError("terms must be a non-empty list of non-empty strings")
    return terms


def validate_rules(rules: dict[str, Any]) -> None:
    if not isinstance(rules, dict):
        raise ValueError("expected a mapping")
    if not rules:
        return
    kind = rules.get("type")
    if kind in ("count", "regex", "all_lines_match"):
        pattern = rules.get("pattern")
        if not isinstance(pattern, str):
            raise ValueError("pattern must be a string")
        compile_pattern(pattern, kind == "regex")
    elif kind == "json":
        if rules.get("expect", "object") not in ("object", "array"):
            raise ValueError("expect must be object or array")
    elif kind == "length":
        if rules.get("unit", "chars") not in ("chars", "words", "lines"):
            raise ValueError("unit must be chars, words or lines")
    elif kind in ("contains", "not_contains"):
        _terms(rules)
        if rules.get("match", "any") not in ("all", "any"):
            raise ValueError("match must be any or all")
    else:
        raise ValueError("unknown rule type")
    if kind in ("count", "length"):
        keys = {"min", "max", "exact"} & rules.keys()
        if not keys:
            raise ValueError("expected min, max or exact")
        for key in keys:
            if type(rules[key]) is not int or rules[key] < 0:
                raise ValueError(f"{key} must be a non-negative integer")
        low = rules.get("min", 0)
        if not low <= rules.get("exact", low) <= rules.get("max", float("inf")):
            raise ValueError("inconsistent min, max or exact")


def evaluate_constraint(text: str, constraint: Constraint) -> ConstraintResult:
    rules = constraint.rules
    try:
        validate_rules(rules)
        if not rules:
            desc = constraint.description.lower()
            if re.search(r"\bjson\b", desc):
                rules = {"type": "json", "expect": "object"}
            elif re.search(r"\b(numbered|steps?)\b", desc):
                rules = {"type": "count", "pattern": r"^\s*\d+\.\s+", "min": 1}
            elif re.search(r"\b(bullets?|list)\b", desc):
                rules = {"type": "count", "pattern": r"^\s*[-*]\s+", "min": 1}
            else:
                return ConstraintResult(0.5, {"status": "heuristic_default"})
        return _evaluate_rules(text, rules)
    except (ValueError, TimeoutError) as exc:
        return ConstraintResult(0.0, {"status": "error", "error": str(exc)})


def _result(passed: bool, **details: Any) -> ConstraintResult:
    return ConstraintResult(float(passed), {"status": "ok" if passed else "fail", **details})


def _evaluate_rules(text: str, rules: dict[str, Any]) -> ConstraintResult:
    kind = rules["type"]
    if kind in ("count", "all_lines_match", "regex") and len(text) > MAX_INPUT:
        raise ValueError("regex input too long")
    if kind == "regex":
        return _result(
            bool(compile_pattern(rules["pattern"], True).search(text, timeout=MATCH_TIMEOUT))
        )
    if kind == "all_lines_match":
        lines = non_empty_lines(text)
        if not lines:
            return ConstraintResult(0.0, {"status": "empty"})
        matched = match_lines(lines, rules["pattern"], False)
        return ConstraintResult(
            matched / len(lines),
            {
                "status": "ok" if matched == len(lines) else "partial",
                "matched": matched,
                "total": len(lines),
            },
        )
    if kind in ("count", "length"):
        if kind == "count":
            value = match_lines(non_empty_lines(text), rules["pattern"], True)
        elif rules.get("unit") == "words":
            value = len(tokenize(text))
        elif rules.get("unit") == "lines":
            value = len(non_empty_lines(text))
        else:
            value = len(text)
        passed = rules.get("min", 0) <= value <= rules.get("max", value) and value == rules.get(
            "exact", value
        )
        return _result(passed, **{"count" if kind == "count" else "value": value})
    if kind == "json":
        try:
            payload = strict_loads(text)
        except (ValueError, RecursionError):
            return ConstraintResult(0.0, {"status": "invalid_json"})
        expected = rules.get("expect")
        if expected == "object" and not isinstance(payload, dict):
            return ConstraintResult(0.0, {"status": "not_object"})
        if expected == "array" and not isinstance(payload, list):
            return ConstraintResult(0.0, {"status": "not_array"})
        return _result(True)
    terms = _terms(rules)
    matches = [term for term in terms if term in text]
    found = len(matches) == len(terms) if rules.get("match") == "all" else bool(matches)
    negate = kind == "not_contains"
    return _result(found != negate, matches=matches, negate=negate)
