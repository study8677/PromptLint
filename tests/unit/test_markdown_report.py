from __future__ import annotations

from promptlint.core.types import AggregateScore
from promptlint.reporting.markdown import MarkdownReport


def test_markdown_report_preserves_plain_and_special_labels() -> None:
    renderer = MarkdownReport()
    scores = [
        AggregateScore(
            prompt_id="plain-id",
            overall=0.9,
            components={"accuracy": 0.9, "fluency": 0.8},
            details={"cost_usd": 0.0123},
        ),
        AggregateScore(
            prompt_id="*bold* `code` ##",
            overall=0.5,
            components={
                "metric*star": 0.4,
                "metric`tick`": 0.6,
                "trailing ##": 0.7,
                "line1\nline2\r\nline3": 0.8,
            },
            details={},
        ),
        AggregateScore(
            prompt_id=42,  # type: ignore[arg-type]
            overall=1.0,
            components={7: 1.0},  # type: ignore[dict-item]
            details={},
        ),
    ]

    output = renderer.render(scores)
    lines = output.splitlines()

    # One H2 heading per prompt
    h2_headings = [line for line in lines if line.startswith("## ")]
    assert h2_headings == [
        "## Prompt: plain-id",
        r"## Prompt: \*bold\* \`code\` \#\#",
        "## Prompt: 42",
    ]

    # Multiline metric labels collapse newlines to single spaces on one list item
    assert "- line1 line2 line3: 0.800" in lines
    assert r"- metric\*star: 0.400" in lines
    assert r"- metric\`tick\`: 0.600" in lines
    assert r"- trailing \#\#: 0.700" in lines
    assert "- 7: 1.000" in lines
    assert "- cost_usd: 0.0123" in lines
    assert "- Overall: 0.900" in lines
