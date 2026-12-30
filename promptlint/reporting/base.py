from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from promptlint.core.types import AggregateScore


def format_cost_usd(cost: float) -> str:
    """Format a cost estimate to four decimal places.

    A positive estimate small enough to round to ``0.0000`` is shown as
    ``<0.0001`` so it stays distinguishable from a genuine zero cost.
    """
    formatted = f"{cost:.4f}"
    if cost > 0 and formatted == "0.0000":
        return "<0.0001"
    return formatted


class ReportRenderer(ABC):
    """Render aggregate scores into a report format."""

    name: str

    @abstractmethod
    def render(self, scores: Sequence[AggregateScore]) -> str:
        """Return a report string."""
