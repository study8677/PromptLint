import unittest

from promptlint.utils.embeddings import average_pairwise_cosine, cosine_similarity
from promptlint.utils.similarity import average_pairwise_similarity


class SimilarityTests(unittest.TestCase):
    def test_mixed_dimensions_cannot_contribute_to_a_pairwise_average(self) -> None:
        with self.assertRaisesRegex(ValueError, "dimensions.*2.*3"):
            average_pairwise_cosine([[1, 0], [1, 0], [1, 0, 0]])

    def test_orthogonal_vectors_still_contribute_zero(self) -> None:
        self.assertEqual(cosine_similarity([1, 0], [0, 1]), 0.0)
        self.assertAlmostEqual(average_pairwise_cosine([[1, 0], [1, 0], [0, 1]]), 1 / 3)

    def test_average_pairwise_similarity_single(self) -> None:
        result = average_pairwise_similarity(["hello"])
        self.assertAlmostEqual(result["combined"], 1.0)

    def test_average_pairwise_similarity_pair(self) -> None:
        result = average_pairwise_similarity(["hello", "hello"])
        self.assertAlmostEqual(result["combined"], 1.0)


if __name__ == "__main__":
    unittest.main()
