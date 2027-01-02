from __future__ import annotations

import re
from typing import Sequence

from promptlint.core.types import AggregateScore
from promptlint.reporting.base import ReportRenderer

# Markdown reads these characters instead of showing them, so a prompt id or a
# metric label that holds one has to be escaped to keep its visible text.
_INLINE_SPECIAL = re.compile(r"([\\`*\[\]<>#|~])")
# Line breaks and runs of spaces collapse into a single space: a label with a
# line break would otherwise end the heading or the list item it sits in.
_WHITESPACE = re.compile(r"\s+")


def _literal(text: object) -> str:
    """Return text as one line of Markdown that displays what the label says."""
    flattened = _WHITESPACE.sub(" ", str(text)).strip()
    return _INLINE_SPECIAL.sub(r"\\\1", flattened)


class MarkdownReport(ReportRenderer):
    name = "markdown"

    def render(self, scores: Sequence[AggregateScore]) -> str:
        lines = ["# PromptLint Report", ""]
        for score in scores:
            lines.append(f"## Prompt: {_literal(score.prompt_id)}")
            lines.append("")
            lines.append(f"- Overall: {score.overall:.3f}")
            for key in sorted(score.components):
                value = score.components[key]
                lines.append(f"- {_literal(key)}: {value:.3f}")
            cost = score.details.get("cost_usd") if score.details else None
            if cost is not None:
                lines.append(f"- cost_usd: {cost:.4f}")
            lines.append("")
        return "\n".join(lines)
