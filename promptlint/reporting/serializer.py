from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from promptlint.core.types import AggregateScore, Measure, Prompt, ProviderConfig, RunResult
from promptlint.utils.data import dumps, jsonable, public_url, redact

if TYPE_CHECKING:
    from promptlint.core.runner import PromptResult, SuiteResult


def run_result_to_dict(
    run: RunResult, include_raw: bool = False, include_embeddings: bool = True
) -> dict[str, Any]:
    output: dict[str, Any] = {"text": run.output.text}
    if include_raw:
        output["raw"] = redact(run.output.raw)
    if run.output.usage:
        output["usage"] = run.output.usage

    return {
        "prompt_id": run.prompt_id,
        "model": asdict(run.model),
        "sampling": asdict(run.sampling),
        "output": output,
        "duration_ms": run.duration_ms,
        "success": run.success,
        "prompt_tokens": run.prompt_tokens,
        "completion_tokens": run.completion_tokens,
        "total_tokens": run.total_tokens,
        "cost_usd": run.cost_usd,
        "metadata": redact(
            {k: v for k, v in run.metadata.items() if include_embeddings or k != "embedding"}
        ),
    }


def measure_to_dict(measure: Measure) -> dict[str, Any]:
    return {
        "name": measure.name,
        "value": measure.value,
        "details": measure.details,
    }


def aggregate_to_dict(score: AggregateScore) -> dict[str, Any]:
    return {
        "prompt_id": score.prompt_id,
        "overall": score.overall,
        "components": score.components,
        "details": score.details,
    }


def prompt_to_dict(prompt: Prompt) -> dict[str, Any]:
    return {
        "id": prompt.id,
        "text": prompt.text,
        "constraints": [asdict(constraint) for constraint in prompt.constraints],
        "metadata": prompt.metadata,
    }


def prompt_result_to_dict(
    result: PromptResult, include_raw: bool = False, include_embeddings: bool = True
) -> dict[str, Any]:
    return {
        "prompt": prompt_to_dict(result.prompt),
        "runs": [
            run_result_to_dict(
                run, include_raw=include_raw, include_embeddings=include_embeddings
            )
            for run in result.runs
        ],
        "measures": [measure_to_dict(measure) for measure in result.measures],
        "score": aggregate_to_dict(result.score),
    }


def suite_result_to_dict(
    result: SuiteResult, include_raw: bool = False, include_embeddings: bool = True
) -> dict[str, Any]:
    return jsonable(
        {
            "suite": {
                "name": result.suite.name,
                "ladder": result.suite.ladder.name,
                "models": [asdict(model) for model in result.suite.ladder.ordered()],
                "sampling": [asdict(sampling) for sampling in result.suite.sampling],
                "providers": [
                    provider_config_to_safe_dict(config)
                    for config in result.suite.providers.values()
                ],
                "run": asdict(result.suite.run),
            },
            "prompts": [
                prompt_result_to_dict(
                    prompt_result,
                    include_raw=include_raw,
                    include_embeddings=include_embeddings,
                )
                for prompt_result in result.prompt_results
            ],
        }
    )


def suite_result_to_json(
    result: SuiteResult, include_raw: bool = False, include_embeddings: bool = True
) -> str:
    payload = suite_result_to_dict(
        result, include_raw=include_raw, include_embeddings=include_embeddings
    )
    return dumps(payload)


def provider_config_to_safe_dict(config: ProviderConfig) -> dict[str, Any]:
    data = asdict(config)
    if config.api_base:
        data["api_base"] = public_url(config.api_base)
    data["metadata"] = redact(data["metadata"])
    for field in ("endpoint", "embedding_endpoint"):
        if isinstance(data["metadata"].get(field), str):
            data["metadata"][field] = public_url(config.metadata[field])
    return data
