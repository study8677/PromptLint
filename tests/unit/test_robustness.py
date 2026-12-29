import unittest
from typing import Dict, Optional, Sequence

from promptlint.core.types import Measure, ModelOutput, ModelSpec, Prompt, RunResult, SamplingConfig
from promptlint.evaluators.robustness import RobustnessEvaluator
from promptlint.utils.similarity import combined_similarity


class RobustnessTests(unittest.TestCase):
    def run_output(self, model: str, seed: Optional[int], text: str) -> RunResult:
        return RunResult(
            prompt_id="seed-test",
            model=ModelSpec(provider="test", name=model, tier=0),
            sampling=SamplingConfig(seed=seed),
            output=ModelOutput(text=text),
        )

    def measures(self, runs: Sequence[RunResult]) -> Dict[str, Measure]:
        prompt = Prompt(id="seed-test", text="Test prompt")
        return {measure.name: measure for measure in RobustnessEvaluator().evaluate(prompt, runs)}

    def test_cross_model_consistency_groups_by_seed(self) -> None:
        runs = [
            self.run_output("a", 1, "alpha"),
            self.run_output("b", 1, "alpha"),
            self.run_output("a", 2, "unrelated"),
            self.run_output("b", 2, "unrelated"),
        ]
        measures = self.measures(runs)
        consistency = measures["cross_model_consistency"]
        self.assertEqual(consistency.details["groups"], 2)
        self.assertAlmostEqual(consistency.value, 1.0)
        self.assertAlmostEqual(consistency.details["text_similarity"], 1.0)
        self.assertEqual(consistency.details["weight"], 0.3)
        stability = measures["cross_temperature_stability"]
        self.assertEqual(stability.details["models"], 2)
        self.assertAlmostEqual(stability.value, combined_similarity("alpha", "unrelated")["combined"])
        self.assertEqual(stability.details["weight"], 0.2)

    def test_default_and_single_seed_keep_existing_behavior(self) -> None:
        expected = combined_similarity("alpha", "unrelated")["combined"]
        for seed in (None, 1):
            with self.subTest(seed=seed):
                runs = [self.run_output("a", seed, "alpha"), self.run_output("b", seed, "unrelated")]
                consistency = self.measures(runs)["cross_model_consistency"]
                self.assertEqual(consistency.details["groups"], 1)
                self.assertAlmostEqual(consistency.value, expected)

    def test_seed_zero_is_not_the_default(self) -> None:
        runs = [
            self.run_output("a", None, "alpha"),
            self.run_output("b", None, "alpha"),
            self.run_output("a", 0, "unrelated"),
            self.run_output("b", 0, "unrelated"),
        ]
        consistency = self.measures(runs)["cross_model_consistency"]
        self.assertEqual(consistency.details["groups"], 2)
        self.assertAlmostEqual(consistency.value, 1.0)


if __name__ == "__main__":
    unittest.main()
