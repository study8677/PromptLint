import unittest

from promptlint.core.types import AggregateScore
from promptlint.reporting.html_report import HtmlReport


class HtmlReportTests(unittest.TestCase):
    def test_mixed_prompt_ids_in_summary_and_details(self) -> None:
        ids = [0, 12, "12", "a<&>"]
        scores = [AggregateScore(prompt_id=i, overall=0.9, components={}) for i in ids]
        html = HtmlReport().render(scores)

        for tag in ("td", "h2"):
            self.assertIn(f"<{tag}>0</{tag}>", html)
            self.assertEqual(html.count(f"<{tag}>12</{tag}>"), 2)
            self.assertIn(f"<{tag}>a&lt;&amp;&gt;</{tag}>", html)
        self.assertEqual([score.prompt_id for score in scores], ids)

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


if __name__ == "__main__":
    unittest.main()
