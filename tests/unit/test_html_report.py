import unittest

from promptlint.core.types import AggregateScore
from promptlint.reporting.html_report import HtmlReport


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

    def test_long_identifiers_wrap_without_changing_copyable_text(self) -> None:
        prompt_id, metric, value = "P" * 120, "M" * 120, "V" * 120
        score = AggregateScore(
            prompt_id=prompt_id,
            overall=0.9,
            components={metric: 0.8},
            details={"method": value, "cost_usd": 0.1234},
        )
        html = HtmlReport().render([score])

        self.assertIn(f"<td>{prompt_id}</td><td>0.900</td><td>0.1234</td>", html)
        self.assertIn(f"<h2>{prompt_id}</h2>", html)
        self.assertIn(f"<div class='label'>{metric}</div>", html)
        self.assertIn(f"<span>method</span>: {value}</div>", html)
        self.assertRegex(
            html, r"td:first-child,\s*section\.prompt\s*\{\s*overflow-wrap:\s*anywhere;"
        )


if __name__ == "__main__":
    unittest.main()
