import re
import unittest
from pathlib import Path

import yaml


class TestReadmeExamples(unittest.TestCase):
    def _extract_yaml_example(self, readme_path: Path) -> dict:
        text = readme_path.read_text(encoding="utf-8")
        # Extract the first ```yaml ... ``` block that contains "ladder"
        match = re.search(r"```yaml\n(.*?)```", text, re.DOTALL)
        self.assertIsNotNone(match, f"No YAML example found in {readme_path}")
        return yaml.safe_load(match.group(1))

    def test_english_readme_ladder(self):
        data = self._extract_yaml_example(Path("README.md"))
        models = data["ladder"]["models"]
        self.assertEqual(len(models), 2)
        self.assertEqual(models[0]["name"], "gpt-4o")
        self.assertEqual(models[1]["name"], "gpt-3.5-turbo")

    def test_chinese_readme_ladder(self):
        data = self._extract_yaml_example(Path("README_zh.md"))
        models = data["ladder"]["models"]
        self.assertEqual(len(models), 2)
        self.assertEqual(models[0]["name"], "gpt-4o")
        self.assertEqual(models[1]["name"], "gpt-3.5-turbo")


if __name__ == "__main__":
    unittest.main()
