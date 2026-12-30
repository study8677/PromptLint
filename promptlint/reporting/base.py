from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from promptlint.core.types import AggregateScore


class ReportRenderer(ABC):
    """Render aggregate scores into a report format."""

    name: str

    @abstractmethod
    def render(self, scores: Sequence[AggregateScore]) -> str:
        """Return a report string."""



def format_cost(cost: float) -> str:
    """Keep positive estimates distinguishable from true zero in summaries."""
    rendered = f"{cost:.4f}"
    return "<0.0001" if cost > 0 and rendered == "0.0000" else rendered
