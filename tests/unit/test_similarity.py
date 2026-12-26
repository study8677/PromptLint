import unittest
from types import SimpleNamespace

from itertools import permutations

from promptlint.evaluators.robustness import RobustnessEvaluator, _has_numbered_list
from promptlint.utils.similarity import average_pairwise_similarity, combined_similarity


class SimilarityTests(unittest.TestCase):
    def test_average_pairwise_similarity_single(self) -> None:
        result = average_pairwise_similarity(["hello"])
        self.assertAlmostEqual(result["combined"], 1.0)

    def test_average_pairwise_similarity_pair(self) -> None:
        result = average_pairwise_similarity(["hello", "hello"])
        self.assertAlmostEqual(result["combined"], 1.0)

    def test_combined_similarity_order_independent(self) -> None:
        a, b = combined_similarity("tide", "diet"), combined_similarity("diet", "tide")
        self.assertAlmostEqual(a["sequence"], b["sequence"])
        self.assertAlmostEqual(a["combined"], b["combined"])

    def test_average_pairwise_permutation_invariant(self) -> None:
        outs = ["tide", "diet", "edit time"]
        vals = [average_pairwise_similarity(list(p))["combined"] for p in permutations(outs)]
        for v in vals:
            self.assertAlmostEqual(v, vals[0])

    def test_numbered_list_detection(self) -> None:
        for ok in ("1. Install", "10. Install", "  11. Test", "intro\n12. Step"):
            self.assertTrue(_has_numbered_list(ok), ok)
        for bad in ("3.14 is pi", "1.", "1.   ", "plain prose"):
            self.assertFalse(_has_numbered_list(bad), bad)

    def test_task_alignment_numbered_list_two_digits(self):
        prompt = SimpleNamespace(metadata={"expected_format": "numbered_list"}, constraints=[])
        runs = [SimpleNamespace(output=SimpleNamespace(text="10. Install\n11. Test"))]
        score, _ = RobustnessEvaluator()._task_alignment(prompt, runs, 0.0)
        self.assertEqual(score, 1.0)


if __name__ == "__main__":
    unittest.main()
