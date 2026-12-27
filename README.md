# PromptLint
> **The CI/CD for Prompts.**
> Ship robust prompts with confidence by stress-testing them across model ladders and temperature ranges.

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![](https://img.shields.io/badge/docs-中文-red.svg)](README_zh.md)

**PromptLint** helps you engineer prompts that are not just "good enough" for one model, but **robust** across many. It evaluates consistency, stability, and format adherence, ensuring your prompts transfer well between models and don't break under sampling variations.

---

## 🚀 Why PromptLint?

- **📉 The Model Ladder**: Don't just test on GPT-4. Verify your prompt works on cheaper/faster models (e.g., GPT-3.5, small OSS models) to save costs without sacrificing reliability.
- **🧬 Semantic Consistency**: Beyond exact matches. Uses embedding similarity to check if different models mean the same thing, even if the words differ.
- **🛡 Constraint Guards**: Automatically enforce JSON syntax and top-level object or array types, bullet counts, regex patterns, and more.
- **⚡️ Async & Cached**: built for speed. Run massive suites concurrently with automatic caching to save API costs.

## 🪜 Model ladder

Higher `tier` values mean larger models. Results use descending tiers with configuration order preserved for ties. In the example below, GPT-4o is tier 2 and GPT-3.5 Turbo is tier 1.

Consistency compares successful outputs from distinct models pairwise at identical sampling settings. Agreement alone cannot establish factual correctness. See [metrics](docs/METRICS.md).

---

## 🛠 How it Works

```mermaid
flowchart LR
    A[Suite Config] --> B(Runner)
    B --> C{Provider Pool}
    C -->|GPT-4| D[Output 1]
    C -->|GPT-3.5| E[Output 2]
    C -->|Claude| F[Output 3]
    D & E & F --> G(Evaluator)
    G --> H[Aggregator]
    H --> I[Report .md/.json/.html]
```

1.  **Define a Suite**: Configure your prompt, constraints, and the "ladder" of models to test.
2.  **Run**: PromptLint executes prompts across all defined models and temperatures (e.g., T=0.0 to 1.0).
3.  **Score**: Outputs are scored for **Format Adherence** (Does it look right?) and **Consistency** (Is it stable?).
4.  **Report**: Get a detailed report highlighting where your prompt becomes unstable.

---

## ⚡️ Quick Start

### Installation

```bash
pip install -e .
```

### Run Your First Suite

Save the YAML below as `suite.yaml` and choose models available to your account. Running a suite sends prompt text to providers and can incur charges.

```bash
export OPENAI_API_KEY=sk-...
promptlint --suite suite.yaml --report-format html --no-progress
```

Open `report.html` to inspect results. The [multi-provider example](examples/suite.yaml) also requires Together and local endpoints, model names and environment variables. Relative cache paths resolve against the suite directory. See [configuration](docs/CONFIG.md).

`--runs-output runs.json` includes prompts and model responses. Review these before sharing. Use `--omit-embeddings` to skip vectors. Exit code 0 requires at least one success and passing the optional `--fail-under` threshold. Code 1 means invalid usage or configuration, 2 means runtime failure, all runs failed or a score below threshold, and 130 means interrupted.

---

## 🧩 Configuration

The core of PromptLint is the `suite.yaml`. Here is a conceptual example:

```yaml
# 1. Define Providers
providers:
  - name: "openai"
    kind: "openai_compatible"
    api_key_env: "OPENAI_API_KEY"

# 2. Define the Model Ladder (Tiers)
ladder:
  - name: "gpt-4o"
    provider: "openai"
    tier: 2  # Larger model
  - name: "gpt-3.5-turbo"
    provider: "openai"
    tier: 1  # Cheaper alternative

# 3. Sampling Strategy
sampling:
  - temperature: 0.0
  - temperature: 0.7  # Test stability under noise

# 4. Prompts & Constraints
prompts:
  - id: "summarize_email"
    text: "Summarize this email in 3 bullet points: Meeting moved to Friday at 10. Bring the draft. Confirm by Thursday."
    constraints:
      - name: "format_check"
        description: "Must be a list"
        rules:
           type: "count"
           pattern: "^\\s*[-*]"
           exact: 3
```

---

## 📊 Metrics

PromptLint focuses on structural and semantic robustness, not just "is this fact true?".

Aggregation uses a weighted geometric mean plus a stability penalty to avoid hiding weak components.

| Metric | What it measures |
| :--- | :--- |
| **Constraint Adherence** | Do outputs satisfy explicit rules (Regex, JSON, Length)? |
| **Cross-Model Consistency** | do `GPT-4` and `GPT-3.5` say the same thing? (Text + Embedding Similarity) |
| **Temperature Stability** | Does the output change drastically when Temperature increases? |
| **Task Alignment** | Does the output format match the `expected_format` metadata? |
| **Success Rate** | How many runs succeeded without provider errors? |

---

## 🧪 Offline tests

Use pytest to run the full suite, including unittest cases, as in CI. HTTP tests use mock responses and a local loopback server.

```bash
python -m pip install -e '.[dev]'
python -m pytest -W error --cov=promptlint --cov-branch --cov-report=term
```

## License

MIT
