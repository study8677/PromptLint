from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from itertools import combinations
from typing import Any

from promptlint.core.types import Measure, Prompt, RunResult
from promptlint.evaluators.base import Evaluator
from promptlint.evaluators.constraints import evaluate_constraint
from promptlint.utils.data import finite, strict_loads
from promptlint.utils.embeddings import cosine_similarity, valid_vector
from promptlint.utils.similarity import clamp, combined_similarity

FORMATS = {
    "json",
    "json_object",
    "bullets",
    "bullet",
    "list",
    "numbered_list",
    "numbered",
    "steps",
    "code",
    "table",
}


class RobustnessEvaluator(Evaluator):
    """Compare only successful runs varying the dimension under test."""

    name = "robustness"

    def __init__(self) -> None:
        self.weights = {
            "constraint_adherence": 0.3,
            "cross_model_consistency": 0.3,
            "cross_temperature_stability": 0.2,
            "task_alignment": 0.1,
            "success_rate": 0.1,
        }

    def evaluate(self, prompt: Prompt, runs: Sequence[RunResult]) -> Sequence[Measure]:
        expected = prompt.metadata.get("expected_format")
        matched = sum(
            run.success and _matches_format(run.output.text, expected) for run in runs
        )
        success = sum(run.success for run in runs) / len(runs) if runs else 0.0
        measures = [
            _adherence(prompt, runs),
            _comparison(runs, across_models=True),
            _comparison(runs, across_models=False),
            Measure(
                "task_alignment",
                matched / len(runs) if runs else 0.0,
                {"has_signal": expected is not None, "expected_format": expected},
            ),
            Measure("success_rate", success, {"total": len(runs), "failure_rate": 1 - success}),
        ]
        for measure in measures:
            measure.details["weight"] = (
                self.weights[measure.name] if measure.details.get("has_signal", True) else 0.0
            )
        return measures


def _adherence(prompt: Prompt, runs: Sequence[RunResult]) -> Measure:
    details: dict[str, Any] = {"constraint_count": len(prompt.constraints), "constraints": {}}
    weights = []
    scores = []
    for constraint in prompt.constraints:
        weights.append(constraint.weight)
        total = 0.0
        for run in runs:
            if run.success:
                result = evaluate_constraint(run.output.text, constraint)
                total += result.score
                if "error" in result.details:
                    details.setdefault("errors", {})[constraint.name] = result.details["error"]
        score = total / len(runs) if runs else 0.0
        scores.append(score)
        details["constraints"][constraint.name] = score
        # Retain existing flat scores for readers of earlier run reports.
        details.setdefault(f"constraint_{constraint.name}", score)
    overall = _weighted_average(scores, weights)
    details.update(per_run_avg=overall, has_signal=any(weights))
    return Measure("constraint_adherence", overall, details)


def _weighted_average(values: list[float], weights: list[float]) -> float:
    if len(values) != len(weights) or any(not finite(w) or w < 0 for w in weights):
        raise ValueError("Invalid constraint weights")
    scale = max(weights, default=0.0)
    if not scale:
        return 0.0
    normalized = [weight / scale for weight in weights]
    return clamp(
        sum(value * weight for value, weight in zip(values, normalized)) / sum(normalized)
    )


def _comparison(runs: Sequence[RunResult], across_models: bool) -> Measure:
    groups: dict[object, list[RunResult]] = defaultdict(list)
    for run in runs:
        if run.success:
            key: object = (
                run.sampling
                if across_models
                else (run.model.provider, run.model.name, replace(run.sampling, temperature=0))
            )
            groups[key].append(run)

    scores = []
    text_scores = []
    semantic_scores = []
    details: dict[str, Any] = {}
    for group in groups.values():
        text_total = combined_total = semantic_total = 0.0
        pairs = embedded = 0
        for a, b in combinations(group, 2):
            if across_models:
                if (a.model.provider, a.model.name) == (b.model.provider, b.model.name):
                    continue
            elif a.sampling.temperature == b.sampling.temperature:
                continue
            pairs += 1
            score = combined_similarity(a.output.text, b.output.text)["combined"]
            text_total += score
            left, right = a.metadata.get("embedding"), b.metadata.get("embedding")
            if isinstance(left, list) and isinstance(right, list):
                if len(left) != len(right):
                    details["dimension_mismatch"] = True
                elif valid_vector(left) and valid_vector(right):
                    semantic = cosine_similarity(left, right)
                    semantic_total += semantic
                    embedded += 1
                    score = 0.7 * semantic + 0.3 * score
            combined_total += score
        if pairs:
            scores.append(combined_total / pairs)
            text_scores.append(text_total / pairs)
        if embedded:
            semantic_scores.append(semantic_total / embedded)

    details["groups" if across_models else "models"] = len(scores)
    details["has_signal"] = bool(scores)
    if text_scores:
        details["text_similarity"] = sum(text_scores) / len(text_scores)
    if semantic_scores:
        details["semantic_similarity"] = sum(semantic_scores) / len(semantic_scores)
    return Measure(
        "cross_model_consistency" if across_models else "cross_temperature_stability",
        clamp(sum(scores) / len(scores)) if scores else 0.0,
        details,
    )


def _matches_format(text: str, expected_format: object) -> bool:
    if not isinstance(expected_format, str):
        return False
    kind = expected_format.lower()
    if kind in {"json", "json_object"}:
        try:
            data = strict_loads(text)
            return kind == "json" or isinstance(data, dict)
        except (ValueError, RecursionError):
            return False
    if kind in {"bullets", "bullet", "list"}:
        return any(re.match(r"^\s*[-*]\s+", line) for line in text.splitlines())
    if kind in {"numbered_list", "numbered", "steps"}:
        return any(re.match(r"^\s*\d+\.\s+", line) for line in text.splitlines())
    if kind == "code":
        return "```" in text
    return kind == "table" and "|" in text and "---" in text
