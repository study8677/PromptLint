from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

from promptlint.core.types import (
    Constraint,
    EmbeddingConfig,
    ModelSpec,
    Prompt,
    ProviderConfig,
    RunConfig,
    SamplingConfig,
)
from promptlint.evaluators.constraints import validate_rules
from promptlint.evaluators.robustness import FORMATS
from promptlint.ladder.ladder import ModelLadder
from promptlint.providers.http import ProviderError, custom_headers, endpoint_url
from promptlint.utils.data import finite


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    prompts: Sequence[Prompt]
    ladder: ModelLadder
    sampling: Sequence[SamplingConfig]
    providers: dict[str, ProviderConfig]
    run: RunConfig


MAX_BYTES = 5 * 1024 * 1024


class ConfigError(ValueError):
    """Suite input cannot be safely loaded or executed."""


class _Loader(yaml.SafeLoader):
    depth = 0
    nodes = 0
    expanded_chars = 0

    def compose_node(self, parent: Node | None, index: Node | int | None) -> Node:
        self.depth += 1
        if self.depth > 64:
            raise ConfigError("YAML nesting exceeds 64 levels")
        if self.check_event(yaml.AliasEvent):
            node = super().compose_node(parent, index)
            self._charge_alias(node, self.depth)
        else:
            self._charge()
            node = super().compose_node(parent, index)
            if isinstance(node, ScalarNode):
                node.value.encode("utf-8")
            self.completed.add(node)
        self.depth -= 1
        return node

    def _charge(self) -> None:
        self.nodes += 1
        if self.nodes > 20000:
            raise ConfigError("YAML expanded node limit exceeded")

    def _charge_alias(self, node: Node, depth: int) -> None:
        # Walk each referenced subtree before PyYAML constructs or merges it.
        if depth > 64 or node not in self.completed:
            raise ConfigError("Recursive or deeply nested YAML alias")
        self._charge()
        if isinstance(node, ScalarNode):
            self.expanded_chars += len(node.value)
            if self.expanded_chars > MAX_BYTES:
                raise ConfigError("YAML alias size limit exceeded")
        elif isinstance(node, MappingNode):
            for key, value in node.value:
                self._charge_alias(key, depth + 1)
                self._charge_alias(value, depth + 1)
        elif isinstance(node, SequenceNode):
            for child in node.value:
                self._charge_alias(child, depth + 1)

    def __init__(self, stream: str) -> None:
        super().__init__(stream)
        self.completed: set[Node] = set()


def _read(path: Path) -> dict[str, Any]:
    try:
        if not path.is_file():
            raise ConfigError("expected a regular file")
        with path.open("rb") as handle:
            data = handle.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ConfigError("suite exceeds 5 MiB")
        return _mapping(yaml.load(data.decode("utf-8"), Loader=_Loader), "suite")
    except ConfigError:
        raise
    except UnicodeError:
        raise ConfigError("invalid UTF-8 encoding") from None
    except (
        yaml.YAMLError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        RecursionError,
        OverflowError,
    ) as exc:
        mark = getattr(exc, "problem_mark", None)
        location = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        raise ConfigError(f"invalid YAML{location}") from None


def _mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise ConfigError(f"{path}: expected mapping with string keys")
    return value


def _items(
    value: Any, path: str, required: bool = False
) -> Iterator[tuple[str, dict[str, Any]]]:
    if not isinstance(value, list) or (required and not value):
        raise ConfigError(f"{path}: expected {'non-empty ' if required else ''}list")
    for i, item in enumerate(value):
        field = f"{path}[{i}]"
        yield field, _mapping(item, field)


def _string(value: Any, path: str, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()) or "\x00" in value:
        raise ConfigError(f"{path}: expected a non-empty string")
    return value


def _integer(value: Any, path: str, minimum: int = 1) -> int:
    if type(value) is not int or not minimum <= value <= 2**63 - 1:
        raise ConfigError(f"{path}: expected integer >= {minimum} within signed 64-bit range")
    return value


def _number(
    value: Any, path: str, upper: float = float("inf"), positive: bool = False
) -> float:
    if not finite(value) or not 0 <= value <= upper or (positive and value == 0):
        raise ConfigError(
            f"{path}: expected finite number in {'(' if positive else '['}0, {upper}]"
        )
    return float(value)


def _prices(data: dict[str, Any], path: str) -> None:
    for key in ("price_per_1k_prompt", "price_per_1k_completion"):
        if data.get(key) is not None:
            _number(data[key], f"{path}.{key}")


def _providers(data: dict[str, Any]) -> dict[str, ProviderConfig]:
    providers = {}
    for path, item in _items(data.get("providers"), "providers", True):
        name = _string(item.get("name"), path + ".name")
        if name in providers:
            raise ConfigError(f"{path}.name: duplicate provider")
        meta = _mapping(item.get("metadata", {}), path + ".metadata")
        _mapping(meta.get("params", {}), path + ".metadata.params")
        headers = _mapping(meta.get("headers", {}), path + ".metadata.headers")
        try:
            custom_headers(headers)
        except ProviderError as exc:
            raise ConfigError(f"{path}.metadata.headers: invalid header") from exc
        for key in ("endpoint", "embedding_endpoint"):
            if key in meta:
                _string(meta[key], f"{path}.metadata.{key}")
        for key in ("api_base", "api_key_env"):
            if item.get(key) is not None:
                _string(item[key], f"{path}.{key}")
        _prices(item, path)
        timeout = item.get("timeout_s")
        config = ProviderConfig(
            name=name,
            kind=_string(item.get("kind", "openai_compatible"), path + ".kind"),
            api_base=item.get("api_base"),
            api_key_env=item.get("api_key_env"),
            timeout_s=None
            if timeout is None
            else _number(timeout, path + ".timeout_s", positive=True),
            max_retries=_integer(item.get("max_retries", 4), path + ".max_retries", 0),
            price_per_1k_prompt=item.get("price_per_1k_prompt"),
            price_per_1k_completion=item.get("price_per_1k_completion"),
            metadata=meta,
        )
        if config.api_base or name == "openai":
            try:
                endpoint_url(config)
                endpoint_url(config, True)
            except ProviderError as exc:
                raise ConfigError(f"{path}: {exc}") from exc
        providers[name] = config
    return providers


def _reference(item: dict[str, Any], path: str, providers: dict[str, ProviderConfig]) -> str:
    name = _string(item.get("provider"), path + ".provider")
    if name not in providers:
        raise ConfigError(f"{path}.provider: unknown provider {name}")
    return name


def _ladder(value: Any, providers: dict[str, ProviderConfig]) -> ModelLadder:
    short = isinstance(value, list)
    config = {"models": value} if short else _mapping(value, "ladder")
    models = []
    seen = set()
    for path, item in _items(
        config.get("models"), "ladder" if short else "ladder.models", True
    ):
        provider = _reference(item, path, providers)
        name = _string(item.get("name"), path + ".name")
        if (provider, name) in seen:
            raise ConfigError(f"{path}.name: duplicate model")
        seen.add((provider, name))
        meta = _mapping(item.get("metadata", {}), path + ".metadata")
        _prices(meta, path + ".metadata")
        window = item.get("context_window")
        if window is not None:
            _integer(window, path + ".context_window")
        models.append(
            ModelSpec(
                provider, name, _integer(item.get("tier", 1), path + ".tier"), window, meta
            )
        )
    return ModelLadder(_string(config.get("name", "default"), "ladder.name"), models)


def _prompts(data: dict[str, Any]) -> list[Prompt]:
    prompts = []
    ids = set()
    for path, item in _items(data.get("prompts"), "prompts", True):
        pid = _string(item.get("id"), path + ".id")
        if pid in ids:
            raise ConfigError(f"{path}.id: duplicate prompt id")
        ids.add(pid)
        meta = _mapping(item.get("metadata", {}), path + ".metadata")
        if (
            "expected_format" in meta
            and _string(meta["expected_format"], path + ".metadata.expected_format").lower()
            not in FORMATS
        ):
            raise ConfigError(f"{path}.metadata.expected_format: unknown format")
        constraints = []
        names = set()
        for field, entry in _items(item.get("constraints", []), path + ".constraints"):
            name = _string(entry.get("name"), field + ".name")
            if name in names:
                raise ConfigError(f"{field}.name: duplicate constraint")
            names.add(name)
            rules = _mapping(entry.get("rules", {}), field + ".rules")
            try:
                validate_rules(rules)
            except ValueError as exc:
                raise ConfigError(f"{field}.rules: {exc}") from exc
            constraints.append(
                Constraint(
                    name,
                    _string(entry.get("description", ""), field + ".description", True),
                    _string(entry.get("kind", "semantic"), field + ".kind"),
                    _number(entry.get("weight", 1), field + ".weight"),
                    rules,
                )
            )
        prompts.append(
            Prompt(pid, _string(item.get("text"), path + ".text"), constraints, meta)
        )
    return prompts


def _run(value: Any, base: Path, providers: dict[str, ProviderConfig]) -> RunConfig:
    run = _mapping(value, "run")
    embeddings = None
    if run.get("embeddings") is not None:
        cfg = _mapping(run["embeddings"], "run.embeddings")
        embeddings = EmbeddingConfig(
            _reference(cfg, "run.embeddings", providers),
            _string(cfg.get("model"), "run.embeddings.model"),
            _integer(cfg.get("batch_size", 16), "run.embeddings.batch_size"),
        )
    use = run.get("use_cache", True)
    if isinstance(use, str) and use.lower() in ("true", "false"):
        use = use.lower() == "true"
    if not isinstance(use, bool):
        raise ConfigError("run.use_cache: expected true or false")
    cache = run.get("cache_path", RunConfig.cache_path)
    if cache is not None and cache != ":memory:":
        path = Path(_string(cache, "run.cache_path"))
        resolved = (base / path).resolve()
        if not path.is_absolute() and not resolved.is_relative_to(base):
            raise ConfigError("run.cache_path: relative path escapes suite directory")
        cache = str(resolved)
    return RunConfig(
        _integer(run.get("concurrency", 8), "run.concurrency"), cache, use, embeddings
    )


def load_suite(path: str | Path) -> SuiteSpec:
    file = Path(path)
    try:
        data = _read(file)
        providers = _providers(data)
        ladder = _ladder(data.get("ladder"), providers)
        prompts = _prompts(data)
        sampling = []
        for field, item in _items(data.get("sampling", []), "sampling"):
            seed = item.get("seed")
            if seed is not None:
                _integer(seed, field + ".seed", -(2**63))
            sampling.append(
                SamplingConfig(
                    _number(item.get("temperature", 0.2), field + ".temperature", 2),
                    _number(item.get("top_p", 1.0), field + ".top_p", 1, positive=True),
                    _integer(item.get("max_tokens", 512), field + ".max_tokens"),
                    seed,
                )
            )
        return SuiteSpec(
            _string(data.get("name", "unnamed-suite"), "name"),
            prompts,
            ladder,
            sampling or [SamplingConfig()],
            providers,
            _run(data.get("run", {}), file.resolve().parent, providers),
        )
    except (ValueError, OSError, RuntimeError) as exc:
        raise ConfigError(f"{file}: {exc}") from exc
