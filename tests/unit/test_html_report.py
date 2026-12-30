import unittest

from promptlint.core.types import AggregateScore
from promptlint.reporting.html_report import HtmlReport
from promptlint.reporting.markdown import MarkdownReport
from promptlint.reporting.json_report import JsonReport
import json


class HtmlReportTests(unittest.TestCase):
    def test_html_report_contains_prompt(self) -> None:
        report = HtmlReport()
        scores = [
            AggregateScore(
                prompt_id="p1",
                overall=0.9,
                components={"a": 0.9},
                details={"method": "weighted_geometric_mean"},
            )
        ]
        html = report.render(scores)
        self.assertIn("PromptLint Report", html)
        self.assertIn("p1", html)
        self.assertIn("<html", html)


    def test_cost_summary_distinguishes_tiny_positive_values(self) -> None:
        for cost, markdown, html in [
            (0.0, "0.0000", "0.0000"),
            (0.00001, "<0.0001", "&lt;0.0001"),
            (0.000049, "<0.0001", "&lt;0.0001"),
            (0.000051, "0.0001", "0.0001"),
            (1.23456, "1.2346", "1.2346"),
        ]:
            with self.subTest(cost=cost):
                scores = [AggregateScore("p", 0.9, {}, {"cost_usd": cost})]
                self.assertIn(f"- cost_usd: {markdown}", MarkdownReport().render(scores))
                self.assertIn(f"<td>{html}</td>", HtmlReport().render(scores))
                self.assertEqual(json.loads(JsonReport().render(scores))[0]["details"]["cost_usd"], cost)

    def test_unknown_cost_is_not_zero(self) -> None:
        scores = [AggregateScore("p", 0.9, {}, {"cost_usd": None})]
        self.assertNotIn("- cost_usd:", MarkdownReport().render(scores))
        self.assertIn("<td></td>", HtmlReport().render(scores))


if __name__ == "__main__":
    unittest.main()
