import unittest

from promptlint.core.types import AggregateScore
from promptlint.reporting.html_report import HtmlReport
from promptlint.reporting.json_report import JsonReport
from promptlint.reporting.markdown import MarkdownReport


def score(prompt_id: str, components=None, details=None) -> AggregateScore:
    return AggregateScore(
        prompt_id=prompt_id,
        overall=0.9,
        components=components if components is not None else {"accuracy": 0.9},
        details=details if details is not None else {},
    )


def heading_lines(markdown: str):
    return [line for line in markdown.splitlines() if line.startswith("## Prompt:")]


def item_lines(markdown: str):
    return [line for line in markdown.splitlines() if line.startswith("- ")]


class MarkdownReportLiteralLabelTests(unittest.TestCase):
    def render(self, *scores) -> str:
        return MarkdownReport().render(list(scores))

    def test_an_ordinary_id_and_label_are_unchanged(self):
        markdown = self.render(score("p1", {"accuracy": 0.9125}, {"cost_usd": 0.0012}))

        self.assertIn("## Prompt: p1", markdown)
        self.assertIn("- accuracy: 0.912", markdown)
        self.assertIn("- Overall: 0.900", markdown)
        self.assertIn("- cost_usd: 0.0012", markdown)

    def test_literal_asterisks_stay_asterisks(self):
        markdown = self.render(score("p*star", {"a*b": 0.5}))

        self.assertEqual(heading_lines(markdown), ["## Prompt: p\\*star"])
        self.assertIn("- a\\*b: 0.500", markdown)
        # One prompt, one item per metric: `*` did not start emphasis or a list.
        self.assertEqual(len(heading_lines(markdown)), 1)
        self.assertEqual(markdown.count("- a\\*b: 0.500"), 1)

    def test_a_trailing_hash_stays_visible(self):
        markdown = self.render(score("notes ##"))

        self.assertEqual(heading_lines(markdown), ["## Prompt: notes \\#\\#"])

    def test_backticks_stay_visible(self):
        markdown = self.render(score("`code`", {"`metric`": 0.75}))

        self.assertEqual(heading_lines(markdown), ["## Prompt: \\`code\\`"])
        self.assertIn("- \\`metric\\`: 0.750", markdown)

    def test_a_line_break_stays_inside_its_heading_and_item(self):
        markdown = self.render(score("line1\nline2", {"first\nsecond": 0.25}))

        # A line break becomes one space, so the heading and the item each stay
        # on one line instead of splitting the report structure.
        self.assertEqual(heading_lines(markdown), ["## Prompt: line1 line2"])
        self.assertIn("- first second: 0.250", markdown)

    def test_numeric_ids_and_labels_are_kept(self):
        markdown = self.render(score(42, {7: 0.5}, {"cost_usd": 1.5}))

        self.assertEqual(heading_lines(markdown), ["## Prompt: 42"])
        self.assertIn("- 7: 0.500", markdown)
        self.assertIn("- cost_usd: 1.5000", markdown)

    def test_a_label_of_only_spaces_does_not_break_the_line(self):
        markdown = self.render(score("   ", {"  ": 0.5}))

        self.assertEqual(heading_lines(markdown), ["## Prompt: "])
        self.assertIn("- : 0.500", markdown)

    def test_scores_costs_and_order_are_unchanged(self):
        markdown = self.render(
            score("second", {"z": 0.1, "a": 0.2}),
            score("first", {"b": 0.3}),
        )

        self.assertEqual(heading_lines(markdown), ["## Prompt: second", "## Prompt: first"])
        second = markdown.split("## Prompt: second", 1)[1].split("## Prompt: first", 1)[0]
        # Components keep the sorted order the renderer already used.
        self.assertLess(second.index("- a: 0.200"), second.index("- z: 0.100"))

    def test_html_and_json_reports_are_not_affected(self):
        entries = [score("p*star", {"a*b": 0.5})]

        html = HtmlReport().render(entries)
        self.assertIn("p*star", html)

        json_text = JsonReport().render(entries) if hasattr(JsonReport, "render") else None
        if json_text is not None:
            self.assertIn("p*star", json_text)


if __name__ == "__main__":
    unittest.main()
