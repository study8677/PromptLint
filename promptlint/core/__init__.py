"""Core data structures and types."""

from typing import TYPE_CHECKING, Any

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


def __getattr__(name: str) -> Any:
    if name in {"PromptResult", "SuiteResult", "SuiteRunner"}:
        from promptlint.core import runner

        return getattr(runner, name)
    raise AttributeError(name)


__all__ = [
    "AggregateScore",
    "Constraint",
    "EmbeddingConfig",
    "EvaluationResult",
    "Measure",
    "ModelOutput",
    "ModelSpec",
    "Prompt",
    "PromptResult",
    "ProviderConfig",
    "RunConfig",
    "RunResult",
    "SamplingConfig",
    "SuiteResult",
    "SuiteRunner",
]
