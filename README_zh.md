# PromptLint
> **Prompt 的 CI/CD 工具。**
> 通过在模型阶梯和不同温度范围内进行压力测试，充满自信地交付鲁棒的 Prompt。

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**PromptLint** 帮助您设计不仅仅在单个模型上表现良好，而是在多个模型上都**鲁棒 (Robust)** 的 Prompt。它评估一致性、稳定性和格式依从性，确保您的 Prompt 可以在不同模型之间迁移，并且不会因为采样参数的变化而崩溃。

---

## 🚀 为什么选择 PromptLint?

- **📉 模型阶梯 (The Model Ladder)**: 不要只在 GPT-4 上测试。验证您的 Prompt 是否能在更便宜/更快的模型（如 GPT-3.5, 小型开源模型）上工作，从而在不牺牲可靠性的前提下节省成本。
- **🧬 语义一致性 (Semantic Consistency)**: 超越精确匹配。使用嵌入相似度 (Embedding Similarity) 来检查不同模型是否表达了相同的意思，即使它们的用词不同。
- **🛡 约束守卫 (Constraint Guards)**: 自动强制执行 JSON 语法与顶层对象或数组类型、项目符号计数、正则表达式模式等。
- **⚡️ 异步与缓存**: 专为速度而生。支持并发运行大型测试套件，并自动缓存以节省 API 成本。

## 🪜 模型阶梯

`tier` 越大表示模型越大。结果按 tier 降序排列，同一 tier 内保留配置顺序。示例中 GPT-4o 为第 2 阶，GPT-3.5 Turbo 为第 1 阶。

跨模型一致性在完全相同的采样参数下，两两比较不同模型的成功输出。分数反映相似程度，不能证明事实正确。详见[评分说明](docs/METRICS.md)。

---

## 🛠 工作原理

```mermaid
flowchart LR
    A[测试套件配置] --> B(运行器 Runner)
    B --> C{模型池 Provider Pool}
    C -->|GPT-4| D[输出 1]
    C -->|GPT-3.5| E[输出 2]
    C -->|Claude| F[输出 3]
    D & E & F --> G(评估器 Evaluator)
    G --> H[聚合器 Aggregator]
    H --> I[报告 Report .md/.json/.html]
```

1.  **定义套件 (Define a Suite)**: 配置您的 Prompt、约束条件以及要测试的模型“阶梯”。
2.  **运行 (Run)**: PromptLint 在所有定义的模型和温度（例如 T=0.0 到 1.0）上执行 Prompt。
3.  **评分 (Score)**: 对输出进行**格式依从性**（看起来对吗？）和**一致性**（稳定吗？）评分。
4.  **报告 (Report)**: 获取详细报告，高亮显示 Prompt 在何处变得不稳定。

---

## ⚡️ 快速开始

### 安装

```bash
pip install -e .
```

### 运行您的第一个测试套件

将下方 YAML 保存为 `suite.yaml`，根据实际可用模型调整名称。运行会向提供商发送提示词并可能产生费用。

```bash
export OPENAI_API_KEY=sk-...
promptlint --suite suite.yaml --report-format html --no-progress
```

打开 `report.html` 查看结果。[多提供商示例](examples/suite.yaml) 还需要配置 Together 和本地服务、对应的模型名及环境变量。相对缓存路径以套件目录为基准。详见[配置文档](docs/CONFIG.md)。

`--runs-output runs.json` 会保存提示词与模型输出，分享前请检查敏感内容。`--omit-embeddings` 可省略向量。退出码 0 表示至少一次成功且通过可选的 `--fail-under` 门槛，1 表示配置或用法错误，2 表示运行错误、全部失败或分数过低，130 表示用户中断。

---

## 🧩 配置

PromptLint 的核心是 `suite.yaml`。这是一个概念示例：

```yaml
# 1. 定义提供商 (Providers)
providers:
  - name: "openai"
    kind: "openai_compatible"
    api_key_env: "OPENAI_API_KEY"

# 2. 定义模型阶梯 (Tiers)
ladder:
  - name: "gpt-4o"
    provider: "openai"
    tier: 2  # 更大的模型
  - name: "gpt-3.5-turbo"
    provider: "openai"
    tier: 1  # 更便宜的替代方案

# 3. 采样策略 (Sampling Strategy)
sampling:
  - temperature: 0.0
  - temperature: 0.7  # 测试噪音下的稳定性

# 4. Prompts & 约束 (Constraints)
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

## 📊 指标 (Metrics)

PromptLint 关注结构和语义的鲁棒性，而不仅仅是“事实是否正确”。

聚合使用加权几何平均并加入稳定性惩罚，避免弱指标被掩盖。

| 指标 (Metric) | 测量内容 |
| :--- | :--- |
| **约束依从性 (Constraint Adherence)** | 输出是否满足显式规则 (Regex, JSON, 长度)? |
| **跨模型一致性 (Cross-Model Consistency)** | `GPT-4` 和 `GPT-3.5` 说的内容是否一致? (文本 + 嵌入相似度) |
| **温度稳定性 (Temperature Stability)** | 当温度升高时，输出是否发生剧烈变化? |
| **任务对齐 (Task Alignment)** | 输出格式是否匹配 `expected_format` 元数据? |
| **成功率 (Success Rate)** | 有多少运行没有出现 provider 错误? |

---

## 🧪 离线测试

与 CI 一样，用 pytest 运行全部测试，包括 unittest 用例。HTTP 测试使用模拟响应和本机回环服务器。

```bash
python -m pip install -e '.[dev]'
python -m pytest -W error --cov=promptlint --cov-branch --cov-report=term
```

## 许可证 (License)

MIT
