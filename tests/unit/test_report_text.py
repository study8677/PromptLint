import unittest
from html.parser import HTMLParser

from promptlint.core.types import AggregateScore
from promptlint.reporting.html_report import HtmlReport


class ReportText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.fragments = []

    def handle_data(self, data):
        self.fragments.append(data)


class ReportTextTests(unittest.TestCase):
    def test_summary_and_details_preserve_literal_labels(self):
        prompt = "compare <draft> & 'final'"
        component = "format <table> & spacing"
        key = "source <tag>"
        value = 'A &amp; B <item> "quoted"'
        score = AggregateScore(prompt, 0.5, {component: 0.5}, {key: value})

        reader = ReportText()
        reader.feed(HtmlReport().render([score]))
        reader.close()
        self.assertEqual(reader.fragments.count(prompt), 2)
        self.assertIn(component, reader.fragments)
        self.assertIn(key, reader.fragments)
        self.assertIn(": " + value, reader.fragments)
