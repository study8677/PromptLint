# Suite Configuration

`promptlint` runs from a single YAML suite file. The file contains providers, a model ladder, sampling configs, and prompts.

## Top-level fields
- `name`: suite name
- `providers`: provider API configuration list
- `ladder`: model ladder definition
- `sampling`: list of sampling configs
- `prompts`: prompt definitions and constraints

## Providers
```yaml
providers:
  - name: "openai"
    kind: "openai_compatible"
    api_base: "https://api.openai.com/v1"
    api_key_env: "OPENAI_API_KEY"
    timeout_s: 60
    max_retries: 4
    price_per_1k_prompt: 0.0
    price_per_1k_completion: 0.0
```

Fields:
- `name`: provider identifier used by models
- `kind`: provider implementation key (default `openai_compatible`)
- `api_base`: base URL for API requests
- `api_key_env`: environment variable name with API key
- `timeout_s`: request timeout
- `max_retries`: retry attempts for transient failures
- `price_per_1k_prompt`: optional pricing for prompt tokens (USD)
- `price_per_1k_completion`: optional pricing for completion tokens (USD)
- `metadata`: optional dict for extra headers or settings (`headers`, `params` are supported)

## Model ladder
```yaml
ladder:
  name: "default"
  models:
    - provider: "openai"
      name: "gpt-5"
      tier: 5
```

Fields:
- `provider`: must match a `providers[].name`
- `name`: model name passed to the API
- `tier`: larger number = larger model
- `context_window`: optional context length
- `metadata`: optional per-model overrides (e.g. `price_per_1k_prompt`)

## Sampling
```yaml
sampling:
  - temperature: 0.0
    top_p: 1.0
    max_tokens: 256
```

## Run settings
```yaml
run:
  concurrency: 8
  cache_path: ".promptlint/cache.sqlite"
  use_cache: true
  embeddings:
    provider: "openai"
    model: "text-embedding-3-small"
    batch_size: 16
```

Fields:
- `concurrency`: number of concurrent API calls
- `cache_path`: SQLite cache file path
- `use_cache`: enable/disable caching
- `embeddings`: optional embedding model config for semantic similarity

Embedding requests use the provider listed in `run.embeddings.provider`. The provider must be
configured under `providers`. You can override the embeddings endpoint via provider metadata:
```yaml
providers:
  - name: "openai"
    metadata:
      embedding_endpoint: "embeddings"
```

## Prompts and constraints
```yaml
prompts:
  - id: "summarize-bullets"
    text: |
      Summarize the text in 4 bullets.
    metadata:
      expected_format: "bullets"
    constraints:
      - name: "format-bullets"
        description: "Output exactly 4 bullets"
        kind: "format"
        weight: 1.0
        rules:
          type: "count"
          pattern: "^\\s*[-*]\\s+"
          exact: 4
```

Supported `expected_format` values: `bullets`, `numbered_list`, `json`, `code`, `table`.

Constraint rule types:
- `count`: counts regex matches (supports `exact`, `min`, `max`)
- `all_lines_match`: every non-empty line matches regex
- `regex`: regex must match at least once
- `json`: must be valid JSON (`expect: object|array`)
- `length`: length check (`unit: chars|words|lines`)
- `contains` / `not_contains`: substring checks

## Validation and defaults

Use a regular UTF-8 file up to 5 MiB. YAML is limited to 64 nested levels, 20,000 expanded nodes and 5,242,880 additional scalar characters from aliases. Cyclic aliases are rejected. Only run trusted suites. A suite selects network destinations, credential environment variables and local cache files.

- Providers, models and prompts are required non-empty lists. The ladder also accepts a bare list of models as in the README. Higher tiers come first, with ties in declaration order. All eligible pairs contribute to [consistency](METRICS.md).
- Names, prompt IDs and prompt text must be non-empty strings. Quote numeric IDs. Provider names, prompt IDs, provider/model pairs and constraint names within each prompt must be unique. Prompt text is sent literally.
- The CLI supports `openai_compatible`. Only a provider named `openai` has an implicit base URL. Use HTTP(S) and relative `metadata.endpoint` and `metadata.embedding_endpoint` paths. Base and endpoint queries are preserved. Headers are shared. `metadata.params` overrides chat request fields.
- Timeout defaults to 60 seconds per HTTP operation. Set a positive finite value. `max_retries` defaults to 4 retries after the initial attempt, with 0 disabling retries. Network errors, HTTP 429 and 5xx are retried. Retry-After delays are capped at 60 seconds. Custom headers override defaults case-insensitively. Clients request identity encoding by default and also accept deflate and gzip (including x-gzip and up to 1,024 concatenated members). Both the wire body and decoded response are limited to 10 MiB across all members. Duplicate or malformed Content-Length fields are rejected.
- Sampling defaults to one run with temperature 0.2, top_p 1 and max_tokens 512 when omitted or empty. Temperature is in [0, 2], top_p in (0, 1]. Seed is an optional signed 64-bit integer. Use positive integers for max_tokens, context_window, tier (default 1), concurrency (8) and embedding batch_size (16). Prices and weights must be finite and non-negative.
- `run.use_cache` defaults to true and accepts booleans or quoted true/false. False disables both caches. Relative cache paths resolve inside the suite file's directory, including the default `.promptlint/cache.sqlite`. Use an absolute path for a shared cache, `:memory:` for transient SQLite or null to skip persistent caching. Corrupt cache entries count as misses. Prices are reapplied on cache hits.
- Cache and run details can contain sensitive model output. Run details also include literal prompts. Common credentials in provider settings and raw responses are masked, but arbitrary text can still contain secrets. Review files before sharing.

## Rule semantics

Use explicit rules for reproducible checks. With no rules, English description keywords trigger basic JSON object, numbered list or bullet heuristics. The default heuristic score is 0.5.

- `regex` searches the whole output with DOTALL. `count` counts non-overlapping matches separately on each non-empty line. `all_lines_match` returns the fraction of matching non-empty lines, or zero for empty output.
- All three require a non-empty `pattern` up to 512 characters. Use Python re syntax, escape literal opening braces outside character classes, and avoid nested POSIX character classes. The product of nested repeat bounds is limited to 1,000. The separate expansion budget of 2,000 counts character class contents and charges up to one extra copy per repeat. Open-ended repeats use their mandatory count, with a minimum factor of one for the product. Nested unbounded repetitions are rejected before compilation. Repeated alternatives may share a prefix. Matching has a 100 ms budget and a 65,536-character input limit. Invalid configurations fail before generation. Timeouts and oversized inputs score zero with error details.
- `length` and `count` require at least one of `min`, `max` or `exact` as a non-negative integer. Length defaults to characters. Lines exclude blank lines. Words use Unicode word runs, so adjacent Chinese characters may count as a single word.
- `contains` accepts a single `term` or non-empty string list `terms`. Matching is case-sensitive. `match: any` is the default, and `match: all` requires every term. `not_contains` negates that result.
- JSON checks reject non-finite numbers. The optional `expect` checks the top-level type. Format aliases include `json_object`, `bullet`, `list`, `numbered` and `steps`.

## CLI and outputs

```bash
promptlint --version
promptlint --suite suite.yaml --report-format json --runs-output runs.json --omit-embeddings --no-progress --fail-under 0.75
```

Reports default to `report.md`, `report.html` or `report.json` in the working directory. Use `--report` to override. Inputs, cache (including SQLite sidecar files) and both output paths must be distinct. Each output is replaced atomically. The constraint adherence measure stores the total in `details.constraint_count` and individual scores by name in `details.constraints`. Run details include vectors unless omitted and exclude raw payloads unless `--include-raw` is set.

| Exit | Meaning |
| --- | --- |
| 0 | At least one generation succeeded and all prompts met the optional threshold. |
| 1 | Invalid usage, paths or configuration, including missing configured keys. |
| 2 | Runtime failure, no successful generations, or a prompt below `--fail-under` (0 through 1). |
| 130 | Keyboard interrupt. |

Reports are written even for all-failed or below-threshold suites when rendering and writing succeed.
