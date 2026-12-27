# Contributing

Thanks for helping improve PromptLint. Keep changes small, clear, and testable.

## Development setup
```bash
python -m pip install -e '.[dev]'
```

## Running a suite locally
```bash
# Adapt examples/suite.yaml and configure TOGETHER_API_KEY and LOCAL_API_KEY too.
export OPENAI_API_KEY=your_key
promptlint --suite examples/suite.yaml --report report.md --report-format markdown
```

## Tests

Use pytest to run the full suite, including unittest cases, as in CI. HTTP tests use mock responses and a local loopback server.

```bash
python -m pytest -W error --cov=promptlint --cov-branch --cov-report=term
```

## Guidelines
- Keep interfaces stable (`providers`, `evaluators`, `aggregators`).
- Avoid heavy dependencies unless necessary.
- Include a small example or update `examples/suite.yaml` if you add new config options.
- Prefer clear docs over clever abstractions.
