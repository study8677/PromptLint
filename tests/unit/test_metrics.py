from dataclasses import replace
from math import inf, nan

import pytest

from promptlint.aggregators.robustness import RobustnessAggregator, _stability_penalty
from promptlint.core import (
    Constraint,
    Measure,
    ModelOutput,
    ModelSpec,
    Prompt,
    RunResult,
    SamplingConfig,
)
from promptlint.evaluators.constraints import evaluate_constraint
from promptlint.evaluators.robustness import (
    RobustnessEvaluator,
    _matches_format,
    _weighted_average,
)
from promptlint.utils import average_pairwise_cosine, cosine_similarity
from promptlint.utils.data import finite
from promptlint.utils.similarity import (
    clamp,
    jaccard_similarity,
    sequence_similarity,
    structural_signature,
)
from promptlint.utils.text import count_lines_matching


@pytest.mark.parametrize(
    "rules",
    [
        {"type": "regex", "pattern": p}
        for p in [None, 123, "", "[", "x" * 513, "^(a+)+$", "(a|aa)*b", "x{999999}"]
    ]
    + [
        {"type": "other"},
        {"type": []},
        {"type": "json", "expect": "xml"},
        {"type": "length", "unit": "word"},
        {"type": "count", "pattern": "x"},
        {"type": "count", "pattern": "x", "min": "1"},
        {"type": "length", "min": 3, "max": 1},
        {"type": "contains", "terms": "word"},
        {"type": "contains", "terms": [1]},
        {"type": "contains", "term": "x", "match": "wrong"},
        {"type": "contains"},
        {"type": "all_lines_match", "pattern": "a"},
        None,
    ],
)
def test_invalid_rules(rules):
    result = evaluate_constraint("a" * 70000 + "!", Constraint("c", "", rules=rules))
    assert result.score == 0 and result.details["error"]


@pytest.mark.parametrize(
    ("text", "rules", "score"),
    [
        ("xxx", {"type": "count", "pattern": "x", "exact": 3}, 1),
        ("x\nx", {"type": "count", "pattern": "x", "max": 1}, 0),
        ("x\ny", {"type": "all_lines_match", "pattern": "x"}, 0.5),
        (" ", {"type": "all_lines_match", "pattern": "x"}, 0),
        ("a\nb", {"type": "regex", "pattern": "a.b"}, 1),
        ("a\nb", {"type": "length", "unit": "lines", "exact": 2}, 1),
        ("x y", {"type": "length", "unit": "words", "max": 1}, 0),
        ("abc", {"type": "length", "min": 2}, 1),
        ("abc", {"type": "contains", "terms": ["ab", "d"]}, 1),
        ("abc", {"type": "contains", "terms": ["ab", "d"], "match": "all"}, 0),
        ("abc", {"type": "not_contains", "term": "abc"}, 0),
        ("NaN", {"type": "json"}, 0),
        ("Infinity", {"type": "json"}, 0),
        ("[-Infinity]", {"type": "json"}, 0),
        ("1e999", {"type": "json"}, 0),
        ("[]", {"type": "json", "expect": "object"}, 0),
        ("{}", {"type": "json", "expect": "array"}, 0),
        ("[]", {"type": "json", "expect": "array"}, 1),
    ],
)
def test_rules(text, rules, score):
    assert evaluate_constraint(text, Constraint("c", "", rules=rules)).score == score


@pytest.mark.parametrize(
    ("description", "text", "value"),
    [
        ("steps", "10. xyz", 1),
        ("realistic", "hi", 0.5),
        ("must not contain numbers", "hello", 0.5),
        ("bullet list", "- xyz", 1),
        ("json", "{}", 1),
    ],
)
def test_heuristic(description, text, value):
    assert evaluate_constraint(text, Constraint("c", description)).score == value


def test_regex_limits(monkeypatch):
    assert count_lines_matching(["a", "aa", "x"], "a") == 2
    with pytest.raises(ValueError, match="too long"):
        count_lines_matching(["x" * 70000], "a")
    monkeypatch.setattr("promptlint.utils.text.MATCH_TIMEOUT", 0)
    with pytest.raises(TimeoutError):
        count_lines_matching(["x"], "a")


@pytest.mark.parametrize(
    ("kind", "value", "ok"),
    [
        ("json_object", "[]", False),
        ("json", "{}", True),
        ("json", "NaN", False),
        ("steps", "3.14", False),
        ("numbered", "10. exact", True),
        ("bullets", "- abc", True),
        ("code", "```", True),
        ("table", "|---", True),
        ("other", "whatever", False),
        (2, "x", False),
    ],
)
def test_formats(kind, value, ok):
    assert _matches_format(value, kind) is ok


P = Prompt(
    "p",
    "text",
    [Constraint("c", "", rules={"type": "not_contains", "term": "z"})],
    {"expected_format": "json"},
)
R = RunResult("p", ModelSpec("test", "one", 1), SamplingConfig(), ModelOutput("{}"))
TWO = replace(R, model=ModelSpec("test", "two", 2))
FAIL = replace(R, output=ModelOutput(""), success=False)


def measures(runs, prompt=P):
    return {m.name: m for m in RobustnessEvaluator().evaluate(prompt, runs)}


def test_constraint_named_count():
    count = Constraint("count", "", rules={"type": "count", "pattern": "a", "min": 1})
    prompt = replace(P, constraints=[count, *P.constraints])
    details = measures([R], prompt)["constraint_adherence"].details
    assert details["constraint_count"] == 2
    assert details["constraints"] == {"count": 0.0, "c": 1.0}
    assert details["constraint_c"] == 1.0


@pytest.mark.parametrize("runs", [[], [FAIL, FAIL], [FAIL, replace(FAIL, model=TWO.model)]])
def test_failed(runs):
    metrics = measures(runs)
    assert not any(m.value for m in metrics.values())
    assert RobustnessAggregator().aggregate(P, list(metrics.values())).overall == 0


def test_partial_failures_and_missing_signal():
    metrics = measures([R, TWO, FAIL])
    assert metrics["cross_model_consistency"].value == 1
    for key in ("constraint_adherence", "success_rate", "task_alignment"):
        assert metrics[key].value == pytest.approx(2 / 3)
    metrics = measures(
        [R, R, replace(TWO, sampling=SamplingConfig(seed=7))], replace(P, metadata={})
    )
    for key in ("cross_model_consistency", "cross_temperature_stability", "task_alignment"):
        assert not metrics[key].details["has_signal"]
        assert not metrics[key].details["weight"]
    assert (
        measures([R, replace(R, sampling=SamplingConfig(temperature=1))])[
            "cross_temperature_stability"
        ].value
        == 1
    )
    invalid = replace(P, constraints=[Constraint("c", "", rules={"type": "invalid"})])
    assert measures([R], invalid)["constraint_adherence"].details["errors"]


def test_embeddings():
    a = replace(R, metadata={"embedding": [1]})
    b = replace(TWO, metadata={"embedding": [-1]})
    m = measures([a, b])["cross_model_consistency"]
    assert m.value == pytest.approx(0.3)
    assert m.details["semantic_similarity"] == 0
    m = measures([a, replace(b, metadata={"embedding": [1, 2]})])["cross_model_consistency"]
    assert m.value == 1 and m.details["dimension_mismatch"]
    assert (
        measures([a, replace(b, metadata={"embedding": [nan]})])[
            "cross_model_consistency"
        ].value
        == 1
    )
    assert cosine_similarity([1e308], [1e308]) == 1
    assert average_pairwise_cosine([[1], [1], [-1]]) == pytest.approx(1 / 3)
    assert average_pairwise_cosine([[1]]) == 1
    for v in ([0], [], [1, 2], [nan], [inf], [True]):
        assert cosine_similarity(v, [1]) == 0


@pytest.mark.parametrize("weight", [-1, inf, nan])
def test_bad_weights(weight):
    with pytest.raises(ValueError):
        _weighted_average([1.0], [weight])
    with pytest.raises(ValueError):
        RobustnessAggregator().aggregate(P, [Measure("a", 1, {"weight": weight})])


def test_aggregate_boundaries():
    aggregate = RobustnessAggregator().aggregate
    for items in ([Measure("a", 1), Measure("a", 0.7)], [Measure("x", nan)]):
        with pytest.raises(ValueError):
            aggregate(P, items)
    assert aggregate(P, []).overall == 0
    assert aggregate(P, [Measure("a", 1, {"weight": 0})]).overall == 0
    assert aggregate(P, [Measure("a", 1), Measure("success_rate", 0)]).overall == 0
    assert aggregate(P, [Measure(k, 1, {"weight": 1e308}) for k in "ab"]).overall == 1
    assert _stability_penalty({}) == 1
    assert _stability_penalty({"constraint_adherence": 0.699}) == 0.85
    assert _stability_penalty({"constraint_adherence": 0.7}) == 1
    for spread in (0.75, 1):
        assert _stability_penalty({"a": 0, "b": spread}) == 0.7
    assert not finite(10**500)
    assert clamp(nan) == clamp(-inf) == 0 and clamp(inf) == 1
    assert sequence_similarity("a" * 9000, "b" * 9000) == 0
    assert jaccard_similarity("", "") == 1 and jaccard_similarity("", "x") == 0
    assert structural_signature("")["has_json"] == 0


def test_regex_timeout_and_recursive_extensions(monkeypatch):
    monkeypatch.setattr("promptlint.evaluators.constraints.MATCH_TIMEOUT", 0)
    for pattern in ("^a+$", "(?R)", "(?0)", "["):
        result = evaluate_constraint(
            "a" * 1000, Constraint("c", "", rules={"type": "regex", "pattern": pattern})
        )
        assert not result.score and result.details["error"]
