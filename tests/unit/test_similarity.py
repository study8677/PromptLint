import unittest
from itertools import permutations

from promptlint.utils.similarity import average_pairwise_similarity, combined_similarity


class SimilarityTests(unittest.TestCase):
    def test_directional_ratios_are_averaged(self) -> None:
        forward = combined_similarity("tide", "diet")
        self.assertEqual(forward, combined_similarity("diet", "tide"))
        self.assertAlmostEqual(forward["sequence"], 0.375)
        self.assertAlmostEqual(forward["combined"], 0.3875)

    def test_pairwise_scores_are_independent_of_order(self) -> None:
        texts = ["tide", "diet", "edit"]
        expected = average_pairwise_similarity(texts)
        for order in permutations(texts):
            with self.subTest(order=order):
                scores = average_pairwise_similarity(list(order))
                for key in expected:
                    self.assertAlmostEqual(scores[key], expected[key])

    def test_average_pairwise_similarity_single(self) -> None:
        result = average_pairwise_similarity(["hello"])
        self.assertAlmostEqual(result["combined"], 1.0)

    def test_average_pairwise_similarity_pair(self) -> None:
        result = average_pairwise_similarity(["hello", "hello"])
        self.assertAlmostEqual(result["combined"], 1.0)


if __name__ == "__main__":
    unittest.main()
