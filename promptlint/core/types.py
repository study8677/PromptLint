from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Constraint:
    """A prompt-level constraint to evaluate adherence against."""

    name: str
    description: str
    kind: str = "semantic"
    weight: float = 1.0
    rules: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Prompt:
    """Prompt spec with optional structured constraints."""

    id: str
    text: str
    constraints: Sequence[Constraint] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SamplingConfig:
    """Sampling parameters for a model run."""

    temperature: float = 0.2
    top_p: float = 1.0
    max_tokens: int = 512
    seed: int | None = None


@dataclass(frozen=True)
class ProviderConfig:
    """Provider API configuration loaded from suite files."""

    name: str
    kind: str = "openai_compatible"
    api_base: str | None = None
    api_key_env: str | None = None
    timeout_s: float | None = None
    max_retries: int = 4
    price_per_1k_prompt: float | None = None
    price_per_1k_completion: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EmbeddingConfig:
    """Embedding model configuration for semantic similarity."""

    provider: str
    model: str
    batch_size: int = 16


@dataclass(frozen=True)
class RunConfig:
    """Runtime execution settings."""

    concurrency: int = 8
    cache_path: str | None = ".promptlint/cache.sqlite"
    use_cache: bool = True
    embeddings: EmbeddingConfig | None = None


@dataclass(frozen=True)
class ModelSpec:
    """Model identity and ladder placement."""

    provider: str
    name: str
    tier: int
    context_window: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelOutput:
    """Raw model output payload."""

    text: str
    raw: Any | None = None
    usage: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class RunResult:
    """Single model run for a prompt at a sampling config."""

    prompt_id: str
    model: ModelSpec
    sampling: SamplingConfig
    output: ModelOutput
    duration_ms: int | None = None
    success: bool = True
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Measure:
    """Metric value emitted by an evaluator."""

    name: str
    value: float
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationResult:
    """Set of measures for a prompt and run group."""

    prompt_id: str
    model: ModelSpec
    sampling: SamplingConfig
    measures: Sequence[Measure]


@dataclass(frozen=True)
class AggregateScore:
    """Aggregated score across measures for a prompt."""

    prompt_id: str
    overall: float
    components: dict[str, float]
    details: dict[str, Any] = field(default_factory=dict)
