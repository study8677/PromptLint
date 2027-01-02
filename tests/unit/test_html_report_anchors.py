import re
import unittest

from promptlint.core.types import AggregateScore
from promptlint.reporting.html_report import HtmlReport
from promptlint.reporting.json_report import JsonReport
from promptlint.reporting.markdown import MarkdownReport


def score(prompt_id, components=None, details=None) -> AggregateScore:
    return AggregateScore(
        prompt_id=prompt_id,
        overall=0.75,
        components=components if components is not None else {"accuracy": 0.75},
        details=details if details is not None else {"method": "weighted_geometric_mean", "cost_usd": 0.0021},
    )


LINKS = re.compile(r"<a href='#([^']+)'>([^<]*)</a>")
SECTION_IDS = re.compile(r"<section class='prompt' id='([^']+)'>")


class HtmlReportAnchorTests(unittest.TestCase):
    def render(self, *scores) -> str:
        return HtmlReport().render(list(scores))

    def test_every_summary_row_links_to_its_own_section(self):
        html = self.render(score("first"), score("second"))

        links = LINKS.findall(html)
        section_ids = SECTION_IDS.findall(html)

        self.assertEqual([target for target, _ in links], section_ids)
        self.assertEqual([text for _, text in links], ["first", "second"])
        # Each anchor is used by exactly one section.
        self.assertEqual(len(set(section_ids)), len(section_ids))

    def test_a_duplicated_displayed_id_still_gets_two_anchors(self):
        html = self.render(score("same"), score("same"))

        targets = [target for target, _ in LINKS.findall(html)]
        section_ids = SECTION_IDS.findall(html)

        self.assertEqual(targets, ["prompt-1", "prompt-2"])
        self.assertEqual(section_ids, ["prompt-1", "prompt-2"])
        self.assertEqual(html.count("<a href='#prompt-1'>same</a>"), 1)
        self.assertEqual(html.count("<a href='#prompt-2'>same</a>"), 1)

    def test_ids_with_spaces_slashes_and_non_ascii_keep_their_anchor(self):
        ids = ["a b", "dir/name", "预算", "über"]
        html = self.render(*[score(prompt_id) for prompt_id in ids])

        targets = [target for target, _ in LINKS.findall(html)]
        section_ids = SECTION_IDS.findall(html)

        self.assertEqual(targets, ["prompt-1", "prompt-2", "prompt-3", "prompt-4"])
        self.assertEqual(section_ids, targets)
        for prompt_id in ids:
            self.assertIn(prompt_id, html, "the displayed identifier is unchanged")
        for target in targets:
            self.assertRegex(target, r"^prompt-\d+$")

    def test_numeric_and_string_ids_are_linked_the_same_way(self):
        html = self.render(score(42), score("42"))

        targets = [target for target, _ in LINKS.findall(html)]
        texts = [text for _, text in LINKS.findall(html)]

        self.assertEqual(targets, ["prompt-1", "prompt-2"])
        self.assertEqual(texts, ["42", "42"])

    def test_an_empty_report_has_no_links_and_no_sections(self):
        html = self.render()

        self.assertEqual(LINKS.findall(html), [])
        self.assertEqual(SECTION_IDS.findall(html), [])
        self.assertIn("PromptLint Report", html)

    def test_scores_costs_and_order_are_unchanged(self):
        html = self.render(score("b"), score("a"))

        self.assertLess(html.index(">b</a>"), html.index(">a</a>"), "row order follows the input")
        self.assertEqual(html.count("<td>0.750</td>"), 2)
        self.assertEqual(html.count("<td>0.0021</td>"), 2)

    def test_the_other_renderers_do_not_gain_anchors(self):
        entries = [score("p 1/2")]

        self.assertNotIn("<a href=", MarkdownReport().render(entries))
        self.assertEqual("\"#prompt-" in JsonReport().render(entries), False)


if __name__ == "__main__":
    unittest.main()
