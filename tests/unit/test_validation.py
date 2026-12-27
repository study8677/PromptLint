import copy
import json
import os
import re
from pathlib import Path

import pytest

from promptlint.config import ConfigError, load_suite, loader

BASE = {
    "providers": [{"name": "openai"}],
    "prompts": [
        {
            "id": "test",
            "text": "hello",
            "constraints": [{"name": "c", "rules": {"type": "regex", "pattern": "x"}}],
        }
    ],
    "ladder": [{"provider": "openai", "name": "a", "tier": 2}],
    "sampling": [{}],
    "run": {"embeddings": {"provider": "openai", "model": "m"}},
}


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("name", 3),
        ("providers", None),
        ("providers", ["x"]),
        ("providers.0.name", " "),
        ("providers.0.price_per_1k_prompt", -1),
        ("providers.0.api_base", "file:///test"),
        ("providers.0.max_retries", -1),
        ("providers.0.timeout_s", 0),
        ("providers.0.timeout_s", False),
        ("providers.0.metadata", {"headers": {"name": ["x"]}}),
        ("providers.0.metadata", {"endpoint": None}),
        ("providers.0.metadata", {"params": False}),
        ("providers.0.metadata", {"headers": None}),
        ("providers.0.metadata", {"headers": {"Bad": "hello\n"}}),
        ("providers.0.metadata", {"headers": {"bad name": "x"}}),
        ("ladder", []),
        ("ladder", None),
        ("ladder", {"models": []}),
        ("ladder.0.name", []),
        ("ladder.0.provider", "absent"),
        ("ladder.0.tier", 0),
        ("ladder.0.tier", True),
        ("ladder.0.context_window", -4),
        ("ladder.0.metadata", {"price_per_1k_completion": -1}),
        ("prompts", []),
        ("prompts", None),
        ("prompts.0.id", 123),
        ("prompts.0.text", ""),
        ("prompts.0.metadata", {"expected_format": 1}),
        ("prompts.0.metadata", {"expected_format": "xml"}),
        ("prompts.0.constraints", None),
        ("prompts.0.constraints.0.weight", -1),
        ("prompts.0.constraints.0.rules", []),
        ("prompts.0.constraints.0.rules.pattern", "["),
        ("prompts.0.constraints.0.rules.pattern", "^(a+)+$"),
        ("sampling", None),
        ("sampling.0.temperature", 2.1),
        ("sampling.0.temperature", -1),
        ("sampling.0.top_p", 0),
        ("sampling.0.top_p", 1.1),
        ("sampling.0.max_tokens", 0),
        ("sampling.0.seed", 1.2),
        ("run", None),
        ("run.concurrency", 0),
        ("run.use_cache", "maybe"),
        ("run.cache_path", "../escape"),
        ("run.embeddings", "bad"),
        ("run.embeddings.batch_size", 0),
        ("run.embeddings.provider", "missing"),
        ("run.embeddings.model", None),
    ],
)
def test_bad_fields(tmp_path, field, bad):
    config = copy.deepcopy(BASE)
    keys = [int(k) if k.isdigit() else k for k in field.split(".")]
    item = config
    for key in keys[:-1]:
        item = item[key]
    item[keys[-1]] = bad
    path = tmp_path / "suite"
    path.write_text(json.dumps(config))
    with pytest.raises(ConfigError) as err:
        load_suite(path)
    assert str(path) in str(err.value)
    assert keys[0] in str(err.value)


@pytest.mark.parametrize("field", ["prompts", "providers", "ladder", "constraints"])
def test_duplicates(tmp_path, field):
    data = copy.deepcopy(BASE)
    items = data["prompts"][0][field] if field == "constraints" else data[field]
    items.append(items[0])
    file = tmp_path / "suite"
    file.write_text(json.dumps(data))
    with pytest.raises(ConfigError, match="duplicate"):
        load_suite(file)


@pytest.mark.parametrize(
    "data",
    [
        b"\xff",
        b"\x00",
        b"bad: [",
        b"[]",
        b"",
        b"bad: &a [*a]",
        b"[" * 70 + b"]" * 70,
        b"x: !!python/object:builtins.str {}",
        b"providers: [{name: test, timeout_s: .inf}]",
        b"providers: [{name: test, price_per_1k_prompt: .nan}]",
        b"x: &a [a,b]\n"
        + b"\n".join(
            f"v{i}: &a{i} [*{a},*{a}]".encode()
            for i in range(18)
            for a in ["a" + str(i - 1) if i else "a"]
        ),
    ],
)
def test_bad_document(tmp_path, data):
    path = tmp_path / "file"
    path.write_bytes(data)
    with pytest.raises(ConfigError):
        load_suite(path)


def test_files_and_expansion_limits(tmp_path, monkeypatch):
    with pytest.raises(ConfigError, match="regular"):
        load_suite(tmp_path)
    path = tmp_path / "suite"
    if hasattr(os, "mkfifo"):
        os.mkfifo(path)
        with pytest.raises(ConfigError, match="regular"):
            load_suite(path)
        path.unlink()
    monkeypatch.setattr(loader, "MAX_BYTES", 100)
    path.write_text("x" * 101)
    with pytest.raises(ConfigError, match="5 MiB"):
        load_suite(path)
    path.write_text("x: &a " + "x" * 55 + "\ny: [*a,*a]")
    with pytest.raises(ConfigError, match="alias size"):
        load_suite(path)


def test_aliases_and_defaults(tmp_path):
    path = tmp_path / "suite"
    path.write_text("""providers: [{name: openai}]
ladder:
 - &base {name: a, provider: openai, tier: 2, context_window: 32}
 - {<<: *base, name: b}
 - {<<: *base, name: c, tier: 3}
prompts: [{id: p, text: text}]
sampling: [{seed: -4}]
run: {use_cache: "false"}
""")
    suite = load_suite(path)
    assert [m.name for m in suite.ladder.ordered()] == ["c", "a", "b"]
    assert not suite.run.use_cache
    assert suite.run.cache_path == str(tmp_path / ".promptlint/cache.sqlite")
    assert suite.sampling[0].seed == -4


@pytest.mark.parametrize("readme", ["README.md", "README_zh.md"])
def test_documented_suites(tmp_path, readme):
    path = tmp_path / "suite"
    path.write_text(
        re.search(r"```yaml\n(.*?)```", Path(readme).read_text(encoding="utf-8"), re.S)[1]
    )
    assert load_suite(path).ladder.ordered()[0].name == "gpt-4o"
    assert load_suite("examples/suite.yaml").ladder.ordered()[0].tier == 5


@pytest.mark.parametrize("cache", ["null", "':memory:'"])
def test_optional_cache_and_headers(tmp_path, cache):
    file = tmp_path / "suite"
    file.write_text(f"""providers: [{{name: openai, metadata: {{headers: {{X-A: 1}}}}}}]
ladder: [{{name: m, provider: openai}}]
prompts: [{{id: p, text: text}}]
run: {{cache_path: {cache}}}
""")
    assert load_suite(file).run.cache_path in (None, ":memory:")


def test_yaml_invalid_tags_and_escaped_unicode(tmp_path):
    path = tmp_path / "file"
    for text in ["bad: !!bool unknown", 'bad: "\\uD800"']:
        path.write_text(text)
        with pytest.raises(ConfigError):
            load_suite(path)
