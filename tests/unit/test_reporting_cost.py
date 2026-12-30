import unittest
from typing import Optional

from promptlint.core.types import AggregateScore
from promptlint.reporting.html_report import HtmlReport
from promptlint.reporting.markdown import MarkdownReport


def _score(cost: Optional[float]) -> AggregateScore:
    details = {} if cost is None else {"cost_usd": cost}
    return AggregateScore(
        prompt_id="p1",
        overall=0.9,
        components={"a": 0.9},
        details=details,
    )


class ReportingCostTests(unittest.TestCase):
    def test_markdown_cost_formatting(self) -> None:
        cases = [
            (0.0, "- cost_usd: 0.0000"),
            (0.00001, "- cost_usd: <0.0001"),
            (0.00004, "- cost_usd: <0.0001"),
            (0.00006, "- cost_usd: 0.0001"),
            (0.123456, "- cost_usd: 0.1235"),
        ]
        for cost, expected in cases:
            with self.subTest(cost=cost):
                self.assertIn(expected, MarkdownReport().render([_score(cost)]))

    def test_markdown_unknown_cost_is_omitted(self) -> None:
        self.assertNotIn("cost_usd", MarkdownReport().render([_score(None)]))

    def test_html_cost_formatting(self) -> None:
        cases = [
            (0.0, "<td>0.0000</td>"),
            (0.00001, "<td>&lt;0.0001</td>"),
            (0.00004, "<td>&lt;0.0001</td>"),
            (0.00006, "<td>0.0001</td>"),
            (0.123456, "<td>0.1235</td>"),
        ]
        for cost, expected in cases:
            with self.subTest(cost=cost):
                html = HtmlReport().render([_score(cost)])
                self.assertIn(expected, html)
                self.assertNotIn("<td><0.0001</td>", html)

    def test_html_unknown_cost_is_empty(self) -> None:
        self.assertIn("<td></td>", HtmlReport().render([_score(None)]))


if __name__ == "__main__":
    unittest.main()
