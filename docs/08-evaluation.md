# 08 · 评测：可复现、可审计、可定制

## 1. 核心诉求

评测的核心诉求是**可复现、可审计、可定制**。CMU SEI 的 ELM 库是一个可参考的框架：

**设计原则**
- **推理与评测解耦**：推理引擎生成 JSON 结果，评测引擎独立打分，可在不同环境运行
- **配置驱动**：用 JSON 配置文件定义模型、prompt、指标的组合
- **全量记录**：每次运行存储 config、seed、模型版本、指标代码，确保可复现

**基本流程**
1. 推理配置：指定模型、prompt 文件、输出目录
2. 评估配置：指定指标类（如 ROUGE、准确率）和 prompt 路径
3. 运行后生成 `evaluation_report.json`，包含 run metadata 和逐条评估结果

## 2. 本仓库实现

### Python：`python/llm_stack/evaluation.py`

| 组件 | 说明 |
| --- | --- |
| `exact_match` | 归一化（去首尾空白、小写、空白折叠）后比较 |
| `token_f1` | 词袋多重集合重叠的 P/R/F1（`"a b c"` vs `"a b"` → 0.8） |
| `rouge_l` | 词级 LCS 的 P/R/F1；`"the cat was found under the bed"` vs `"the cat was under the bed"` → `P=6/7, R=1, F1=12/13` |
| `accuracy` | 批量 exact match 平均 |
| `EvalConfig` | `run_name / metric / seed / model_version / prompt_template / extra`，支持 `from_json` |
| `run_evaluation(predict_fn, dataset, config)` | 逐条 `predict_fn(prompt) -> str`，打分并生成报告 |
| `save_report` | 写 `evaluation_report.json` |

报告结构：

```json
{
  "run_name": "toy-math",
  "timestamp_utc": "...",
  "config": {"metric": "exact_match", "seed": 42, "model_version": "tiny-gpt-v0", "prompt_template": "{prompt}\nAnswer:", "extra": {}},
  "num_examples": 3,
  "metrics": {"exact_match": 0.6667},
  "results": [{"index": 0, "prompt": "1+1=", "prediction": "2", "reference": "2", "score": 1.0, "exact_match": 1.0}, ...]
}
```

### TypeScript：`typescript/src/metrics.ts`

与 Python 版指标等价的 TS 实现（`exactMatch / tokenF1 / rougeL / lcsLength / accuracy / buildReport`），
`buildReport` 输出可 `JSON.stringify` 的报告（无时间戳，便于快照测试逐字段 `deepEqual` 断言可复现性）。

测试：`python/tests/test_evaluation.py`（7 个用例）、`typescript/test/metrics.test.ts`（6 个用例，`node --test`）。

## 3. 工程提示与踩坑

- **中文/分词**：本实现的 `token_f1` / `rouge_l` 按空白切词，对中文需要先接入分词器（可用 `python/llm_stack/tokenizer.py`）；`normalize_text` 对中文标点做 NFKC 会折叠全角符号，评测前要确认与参考集一致
- **seed 固定在哪一侧**：评测侧可能包含采样（如 pass@k、自助法置信区间），`run_evaluation` 里显式 `random.seed(config.seed)`，保证评测行为可复现
- **报告不要只存均值**：逐条结果 + 指标代码版本 + config 才能复现；本仓库的 `results` 数组与 `config` 都在报告里
- **推理与评测解耦**：CI 里 demo 的贪心解码是内联的 `greedy_complete(prompt)`，真实评测应把推理结果先落盘 JSON 再打分
- **缺口**：7 个上游仓库里 `llm-from-scratch` 有 loss 验证和加法准确率检查、`llm-foundry` 有 benchmark 表格，但都没有独立评测框架 —— 本仓库补上了这一环节

## 4. 可操作入口

```bash
# Python
cd python && pytest -q tests/test_evaluation.py -v
python scripts/demo.py   # 会写出 artifacts/evaluation_report.json

# TypeScript
cd typescript && npm ci && npm run build && npm test
```