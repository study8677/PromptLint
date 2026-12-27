from __future__ import annotations

import html
from collections.abc import Sequence

from promptlint.core.types import AggregateScore
from promptlint.reporting.base import ReportRenderer
from promptlint.utils.data import finite
from promptlint.utils.similarity import clamp


class MarkdownReport(ReportRenderer):
    name = "markdown"

    def render(self, scores: Sequence[AggregateScore]) -> str:
        lines = ["# PromptLint Report", ""]
        for score in scores:
            lines.append(f"## Prompt: {_escape(score.prompt_id)}")
            lines.append("")
            lines.append(f"- Overall: {clamp(score.overall):.3f}")
            for key in sorted(score.components, key=str):
                value = clamp(score.components[key])
                lines.append(f"- {_escape(key)}: {value:.3f}")
            cost = score.details.get("cost_usd") if score.details else None
            if finite(cost):
                lines.append(f"- cost_usd: {cost:.4f}")
            lines.append("")
        return "\n".join(lines)


def _escape(value: object) -> str:
    text = " ".join(str(value).splitlines())
    escaped = "".join("\\" + ch if ch in r"\`*_[]()#|!~" else ch for ch in text)
    return html.escape(escaped, quote=True)
