import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from promptlint import __version__, core
from promptlint.cli import main as cli
from promptlint.core import ModelOutput
from promptlint.providers import OpenAICompatibleProvider


@pytest.fixture
def suite(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "suite.yaml"
    path.write_text("""name: test
providers: [{name: openai}]
ladder: [{name: test, provider: openai}]
prompts: [{id: p, text: hello, metadata: {expected_format: json}}]
run: {use_cache: false, cache_path: db}
""")
    return path


@pytest.mark.parametrize(
    "options",
    [
        ["--report", "suite.yaml"],
        ["--runs-output", "./suite.yaml"],
        ["--report", "r", "--runs-output", "r"],
        ["--report", "db"],
        ["--report", "db-wal"],
        ["--runs-output", "db-shm"],
        ["--report", "db-journal"],
        ["--runs-output", "db"],
        ["--report", "."],
        ["--runs-output", "."],
        ["--report", "alias"],
        ["--report", "link"],
        ["--report", "dir", "--runs-output", "dir/r"],
        ["--report", "suite.yaml/r"],
        ["--fail-under", "nan"],
        ["--fail-under", "2"],
        ["--report-format", "bad"],
    ],
)
def test_preflight(suite, options, monkeypatch):
    os.link(suite, "alias")
    Path("link").symlink_to(suite)
    original = suite.read_bytes()
    monkeypatch.setattr(cli, "build_providers", lambda *_: pytest.fail("ran before validation"))
    assert cli.main(["--suite", str(suite), *options]) == 1
    assert suite.read_bytes() == original


def test_missing_config(suite, monkeypatch, capsys):
    for args in [[], ["--suite", "."], ["--suite", "missing"]]:
        assert cli.main(args) == 1
    monkeypatch.delenv("TEST_MISSING", raising=False)
    suite.write_text(
        suite.read_text().replace("name: openai", "name: openai, api_key_env: TEST_MISSING")
    )
    assert cli.main(["--suite", str(suite)]) == 1
    assert "TEST_MISSING" in capsys.readouterr().err


def test_preflight_does_not_create_output_parents(suite, monkeypatch):
    monkeypatch.delenv("UNSET_TEST_KEY", raising=False)
    suite.write_text(
        suite.read_text().replace("name: openai", "name: openai, api_key_env: UNSET_TEST_KEY")
    )
    args = ["--suite", str(suite), "--report", "new/report.md", "--runs-output", "other/r.json"]
    assert cli.main(args) == 1
    assert not Path("new").exists() and not Path("other").exists()
    Path("file").touch()
    assert cli.main(["--suite", str(suite), "--report", "file/child/report.md"]) == 1


@pytest.mark.parametrize(
    ("fmt", "report", "marker"),
    [
        ("html", "report.html", "Content-Security-Policy"),
        ("markdown", "report.md", "## Prompt"),
        ("json", "report.json", '"overall"'),
    ],
)
def test_reports(suite, fmt, report, marker, monkeypatch, capsys):
    suite.write_text(
        suite.read_text().replace("name: test", "name: Basic Prompt Evaluation", 1)
    )
    message = {"content": "A basic overview of token limits"}
    raw = {"token": "sensitive", "choices": [{"message": message}]}
    generate = AsyncMock(return_value=ModelOutput("{}", raw=raw))
    monkeypatch.setattr(OpenAICompatibleProvider, "generate_async", generate)
    assert (
        cli.main(
            [
                "--suite",
                str(suite),
                "--report-format",
                fmt,
                "--no-progress",
                "--runs-output",
                "dir/run.json",
                "--include-raw",
            ]
        )
        == 0
    )
    assert marker in Path(report).read_text()
    run = json.loads(Path("dir/run.json").read_text())["prompts"][0]["runs"][0]
    assert run["output"]["raw"]["token"] == "[REDACTED]"
    assert run["output"]["raw"]["choices"][0]["message"] == message
    captured = capsys.readouterr()
    assert "Completed suite: Basic Prompt Evaluation" in captured.out
    assert captured.err == ""
    generate.assert_awaited_once()


def test_with_embedding_and_cache(suite, monkeypatch):
    suite.write_text(
        suite.read_text().replace(
            "use_cache: false", "use_cache: true, embeddings: {provider: openai, model: v}"
        )
    )
    embedder = AsyncMock(
        config=core.EmbeddingConfig("openai", "v"), provider=core.ProviderConfig("openai")
    )
    embedder.embed.return_value = [[1.0]]
    monkeypatch.setattr(cli, "build_embedder", lambda *_: embedder)
    monkeypatch.setattr(
        OpenAICompatibleProvider, "generate_async", AsyncMock(return_value=ModelOutput("{}"))
    )
    assert (
        cli.main(["--suite", str(suite), "--runs-output", "runs.json", "--omit-embeddings"])
        == 0
    )
    assert Path("db").is_file()
    run = json.loads(Path("runs.json").read_text())["prompts"][0]["runs"][0]
    assert "embedding" not in run["metadata"] and "raw" not in run["output"]
    embedder.aclose.assert_awaited_once()


def test_failures(suite, monkeypatch, capsys):
    args = ["--suite", str(suite), "--no-progress"]
    monkeypatch.setattr(
        OpenAICompatibleProvider,
        "generate_async",
        AsyncMock(side_effect=RuntimeError("Bearer secret")),
    )
    assert cli.main(args + ["--runs-output", "details"]) == 2
    assert "secret" not in Path("details").read_text() + capsys.readouterr().err
    monkeypatch.setattr(
        OpenAICompatibleProvider,
        "generate_async",
        AsyncMock(return_value=ModelOutput("not json")),
    )
    assert cli.main(args + ["--fail-under", "0.9"]) == 2
    monkeypatch.setattr(
        cli, "atomic_write_text", lambda *args: (_ for _ in ()).throw(OSError("Disk full"))
    )
    assert cli.main(args) == 2
    assert "Disk full" in capsys.readouterr().err
    monkeypatch.setattr(cli, "_run_async", AsyncMock(side_effect=KeyboardInterrupt))
    assert cli.main(args) == 130
    assert "Interrupted" in capsys.readouterr().err


def test_atomic_output(suite, monkeypatch):
    target = Path("out")
    target.write_text("prior")

    def fail(source, dest):
        assert source.parent == Path.cwd()
        assert source.read_text() == "next"
        raise OSError("cannot replace")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="cannot replace"):
        cli.atomic_write_text(target, "next")
    assert target.read_text() == "prior"
    assert set(Path.cwd().iterdir()) == {suite, target.resolve()}


@pytest.mark.parametrize(
    "module",
    sorted(
        ".".join(p.with_suffix("").parts).removesuffix(".__init__")
        for p in Path("promptlint").rglob("*.py")
    ),
)
def test_fresh_imports(module):
    subprocess.run([sys.executable, "-W", "error", "-c", f"import {module}"], check=True)


def test_cli_smoke():
    assert core.SuiteRunner is cli.SuiteRunner
    with pytest.raises(AttributeError):
        _ = core.unknown
    for option, expected in [("--help", "--no-progress"), ("--version", __version__)]:
        result = subprocess.run(
            [sys.executable, "-m", "promptlint.cli.main", option],
            check=True,
            capture_output=True,
            text=True,
        )
        assert expected in result.stdout
