from __future__ import annotations

from collections.abc import Sequence

from promptlint.core.types import AggregateScore
from promptlint.reporting.base import ReportRenderer
from promptlint.utils.data import dumps


class JsonReport(ReportRenderer):
    name = "json"

    def render(self, scores: Sequence[AggregateScore]) -> str:
        payload = [
            {
                "prompt_id": score.prompt_id,
                "overall": score.overall,
                "components": score.components,
                "details": score.details,
            }
            for score in scores
        ]
        return dumps(payload)
