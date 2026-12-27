from __future__ import annotations

import argparse
import asyncio
import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NoReturn

from promptlint import __version__
from promptlint.aggregators.robustness import RobustnessAggregator
from promptlint.cache.sqlite_cache import CacheStore
from promptlint.config import ConfigError, SuiteSpec, load_suite
from promptlint.core.runner import SuiteRunner
from promptlint.embeddings.registry import build_embedder
from promptlint.evaluators import RobustnessEvaluator
from promptlint.providers.http import ProviderError, endpoint_url, request_headers
from promptlint.providers.registry import build_providers, close_providers
from promptlint.reporting import HtmlReport, JsonReport, MarkdownReport, suite_result_to_json
from promptlint.reporting.base import ReportRenderer
from promptlint.utils.data import safe_error


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        raise ConfigError(message)


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="promptlint",
        description="Evaluate prompt robustness across model ladders.",
        epilog="Exit codes: 0 success (including partial failures), 1 usage/configuration, 2 runtime error, all runs failed or below threshold, 130 interrupted.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--suite", required=True, help="Path to a regular YAML suite file")
    parser.add_argument(
        "--report", help="Report path (default report.md, report.json or report.html)"
    )
    parser.add_argument(
        "--report-format", default="markdown", choices=["markdown", "json", "html"]
    )
    parser.add_argument("--runs-output", help="Optional path to write full run details as JSON")
    parser.add_argument(
        "--include-raw", action="store_true", help="Include redacted raw provider payloads"
    )
    parser.add_argument(
        "--omit-embeddings", action="store_true", help="Omit vectors from run details"
    )
    parser.add_argument("--no-progress", action="store_true", help="Hide the progress bar")
    parser.add_argument(
        "--fail-under", type=float, help="Fail if any prompt scores below this value (0..1)"
    )
    return parser


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with temp as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(Path(temp.name), path)
    except BaseException:
        Path(temp.name).unlink(missing_ok=True)
        raise


def _validate_paths(args: argparse.Namespace, suite: SuiteSpec) -> None:
    if args.report is None:
        args.report = "report." + (
            "md" if args.report_format == "markdown" else args.report_format
        )
    paths = {"--suite": Path(args.suite), "--report": Path(args.report)}
    if args.runs_output is not None:
        paths["--runs-output"] = Path(args.runs_output)
    cache = suite.run.cache_path
    if cache and cache != ":memory:":
        paths["run.cache_path"] = Path(cache)
        # SQLite may create, truncate and delete these alongside the database.
        for suffix in ("-wal", "-shm", "-journal"):
            paths["SQLite " + suffix] = Path(cache + suffix)

    seen: dict[Path, str] = {}
    for label, path in paths.items():
        target = path.resolve()
        if target.exists() and not target.is_file():
            raise ConfigError(f"{label} must be a regular file: {path}")
        for other, field in seen.items():
            if (
                target == other
                or target in other.parents
                or other in target.parents
                or (target.exists() and other.exists() and target.samefile(other))
            ):
                raise ConfigError(f"{label} conflicts with {field}")
        seen[target] = label

    for label, path in paths.items():
        if label in ("--report", "--runs-output"):
            parent = path.parent
            while not parent.exists() and not parent.is_symlink() and parent != parent.parent:
                parent = parent.parent
            if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
                raise ConfigError(f"{label} needs a writable directory: {parent}")


def main(argv: list[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
        return asyncio.run(_run_async(args))
    except ConfigError as exc:
        print(f"Configuration error: {safe_error(exc)}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Failed: {safe_error(exc)}", file=sys.stderr)
        return 2


async def _run_async(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite)
    if args.fail_under is not None and not 0 <= args.fail_under <= 1:
        raise ConfigError("--fail-under must be between 0 and 1")
    try:
        _validate_paths(args, suite)
        active = {model.provider for model in suite.ladder.models}
        if suite.run.embeddings:
            active.add(suite.run.embeddings.provider)
        for name in active:
            config = suite.providers[name]
            endpoint_url(config)
            request_headers(config)
        providers = build_providers(suite.providers)
    except (OSError, ValueError, RuntimeError, ProviderError) as exc:
        raise ConfigError(str(exc)) from exc

    async with AsyncExitStack() as stack:
        stack.push_async_callback(close_providers, providers)
        cache = None
        if suite.run.cache_path and suite.run.use_cache:
            cache = CacheStore(suite.run.cache_path)
            stack.callback(cache.close)
        embedder = build_embedder(suite.providers, suite.run.embeddings)
        if embedder:
            stack.push_async_callback(embedder.aclose)
        runner = SuiteRunner(
            providers,
            RobustnessEvaluator(),
            RobustnessAggregator(),
            cache,
            embedder,
            suite.run.concurrency,
            show_progress=not args.no_progress,
        )
        result = await runner.run(suite)

    scores = [p.score for p in result.prompt_results]
    renderer: ReportRenderer
    if args.report_format == "html":
        renderer = HtmlReport()
    elif args.report_format == "json":
        renderer = JsonReport()
    else:
        renderer = MarkdownReport()
    atomic_write_text(Path(args.report), renderer.render(scores))
    print(f"Report written to: {args.report}")
    if args.runs_output:
        atomic_write_text(
            Path(args.runs_output),
            suite_result_to_json(
                result,
                include_raw=args.include_raw,
                include_embeddings=not args.omit_embeddings,
            ),
        )
        print(f"Run details written to: {args.runs_output}")
    runs = [run for p in result.prompt_results for run in p.runs]
    successes = sum(run.success for run in runs)
    if not successes:
        print(
            "All runs failed: "
            + safe_error(runs[0].metadata.get("error", "unknown error") if runs else "no runs"),
            file=sys.stderr,
        )
        return 2
    if args.fail_under is not None and any(s.overall < args.fail_under for s in scores):
        print(f"Score below {args.fail_under}", file=sys.stderr)
        return 2
    print(f"Completed suite: {safe_error(suite.name)} ({successes}/{len(runs)} runs succeeded)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
