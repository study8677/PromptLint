from __future__ import annotations

import math
from collections.abc import Sequence

from promptlint.aggregators.base import Aggregator
from promptlint.core.types import AggregateScore, Measure, Prompt
from promptlint.utils.data import finite
from promptlint.utils.similarity import clamp


class RobustnessAggregator(Aggregator):
    """Weighted geometric mean with stability penalties."""

    name = "robustness"

    def aggregate(self, prompt: Prompt, measures: Sequence[Measure]) -> AggregateScore:
        components = {}
        weights = {}
        seen: set[str] = set()
        for measure in measures:
            if measure.name in seen:
                raise ValueError(f"Duplicate measure: {measure.name}")
            seen.add(measure.name)
            weight = measure.details.get("weight", 1.0)
            if not finite(weight) or weight < 0 or not finite(measure.value):
                raise ValueError(f"Invalid weight or score: {measure.name}")
            if weight:
                components[measure.name] = clamp(measure.value)
                weights[measure.name] = weight
        if not weights:
            return AggregateScore(prompt.id, 0.0, {})
        scale = max(weights.values())
        normalized = {k: w / scale for k, w in weights.items()}
        weighted_log_sum = sum(
            w * math.log(max(components[k], 1e-6)) for k, w in normalized.items()
        )
        values = list(components.values())
        base_score = (
            0.0
            if components.get("success_rate") == 0
            else math.exp(weighted_log_sum / sum(normalized.values()))
        )
        penalty = _stability_penalty(components)
        overall = clamp(base_score * penalty)
        return AggregateScore(
            prompt_id=prompt.id,
            overall=overall,
            components=components,
            details={
                "method": "weighted_geometric_mean",
                "base_score": base_score,
                "penalty": penalty,
                "min_component": min(values),
                "spread": max(values) - min(values),
                "weights": weights,
            },
        )


def _stability_penalty(components: dict[str, float]) -> float:
    if not components:
        return 1.0

    values = list(components.values())
    spread = max(values) - min(values) if len(values) > 1 else 0.0
    penalty = 1.0 - min(0.3, spread * 0.4)

    constraint_value = components.get("constraint_adherence")
    if constraint_value is not None and constraint_value < 0.7:
        penalty *= 0.85

    return clamp(penalty)
