from __future__ import annotations

from typing import Sequence

from promptlint.core.types import AggregateScore
from promptlint.reporting.base import ReportRenderer


def _escape_markdown(value: object) -> str:
    """Escape Markdown inline/heading formatting characters in a label.

    Line breaks (``\\r\\n``, ``\\r``, ``\\n``) are replaced with single spaces so
    that every prompt stays on a single heading line and every metric stays on
    a single list item line.
    """
    text = str(value).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    for char in ("\\", "`", "*", "_", "#"):
        text = text.replace(char, f"\\{char}")
    return text


class MarkdownReport(ReportRenderer):
    name = "markdown"

    def render(self, scores: Sequence[AggregateScore]) -> str:
        lines = ["# PromptLint Report", ""]
        for score in scores:
            lines.append(f"## Prompt: {_escape_markdown(score.prompt_id)}")
            lines.append("")
            lines.append(f"- Overall: {score.overall:.3f}")
            for key in sorted(score.components):
                value = score.components[key]
                lines.append(f"- {_escape_markdown(key)}: {value:.3f}")
            cost = score.details.get("cost_usd") if score.details else None
            if cost is not None:
                lines.append(f"- cost_usd: {cost:.4f}")
            lines.append("")
        return "\n".join(lines)
