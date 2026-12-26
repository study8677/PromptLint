"""Core data structures and types."""

from typing import TYPE_CHECKING

from promptlint.core.types import (
    AggregateScore,
    Constraint,
    EmbeddingConfig,
    EvaluationResult,
    Measure,
    ModelOutput,
    ModelSpec,
    Prompt,
    ProviderConfig,
    RunConfig,
    RunResult,
    SamplingConfig,
)

if TYPE_CHECKING:
    from promptlint.core.runner import PromptResult, SuiteResult, SuiteRunner

__all__ = [
    "AggregateScore",
    "Constraint",
    "EmbeddingConfig",
    "EvaluationResult",
    "Measure",
    "ModelOutput",
    "ModelSpec",
    "Prompt",
    "ProviderConfig",
    "RunConfig",
    "RunResult",
    "SamplingConfig",
    "PromptResult",
    "SuiteResult",
    "SuiteRunner",
]


def __getattr__(name: str):
    # Aggregators import core.types before the runner can import Aggregator.
    if name in {"PromptResult", "SuiteResult", "SuiteRunner"}:
        from promptlint.core import runner

        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
