# llm-stack-from-primitives

从零构建大语言模型的完整技术栈：**分词器 → Transformer → FlashAttention → DDP → Scaling Law → 数据清洗 → GRPO → 评测**。

本仓库把这条学习路径整理为可运行、可审计的工程：

- `docs/`：每个环节的中文技术文档（核心要点、公式、踩坑、可操作入口）
- `python/`：纯 NumPy / 标准库参考实现 + pytest 单元测试（梯度检查、数值等价性验证）
- `cpp/`、`c/`、`rust/`、`go/`、`typescript/`、`java/`、`csharp/`：同一批核心算法的 7 种语言工程实现与测试
- `scripts/build_<lang>.sh` 与 `Makefile`：统一构建脚本（`make all` / `make <lang>`）
- `.github/workflows/`：GitHub Actions 自动编译 + 运行（CPU 任务全部启用；**需要 GPU 的任务已暂停**）
- `third_party/`：7 个公开参考仓库作为 git submodule（见下方对照表）

## 学习路径与文档索引

| 序号 | 环节 | 文档 | Python 参考实现 | 多语言实现 |
| --- | --- | --- | --- | --- |
| 1 | 分词器（Byte-level BPE） | [docs/01-tokenizer.md](docs/01-tokenizer.md) | `python/llm_stack/tokenizer.py` | `rust/src/lib.rs`、`java/`（BPE tokenizer） |
| 2 | Transformer（手写反向传播） | [docs/02-transformer.md](docs/02-transformer.md) | `python/llm_stack/transformer.py` | — |
| 3 | FlashAttention（分块 + 在线 softmax） | [docs/03-flash-attention.md](docs/03-flash-attention.md) | `python/llm_stack/attention.py` | `cpp/`、`c/`（CPU 参考实现；Triton/GPU 版已暂停） |
| 4 | DDP（梯度 all-reduce） | [docs/04-ddp.md](docs/04-ddp.md) | `python/llm_stack/ddp.py` | — |
| 5 | Scaling Law 拟合 | [docs/05-scaling-law.md](docs/05-scaling-law.md) | `python/llm_stack/scaling_law.py` | `csharp/`（.NET 8 幂律拟合） |
| 6 | 数据清洗（去重 / 脱敏） | [docs/06-data-cleaning.md](docs/06-data-cleaning.md) | `python/llm_stack/cleaning.py` | `go/cleaner`（Go） |
| 7 | GRPO 对齐 | [docs/07-grpo.md](docs/07-grpo.md) | `python/llm_stack/grpo.py` | — |
| 8 | 评测（可复现 / 可审计） | [docs/08-evaluation.md](docs/08-evaluation.md) | `python/llm_stack/evaluation.py` | `typescript/src/metrics.ts`（TypeScript） |
| 9 | 应用层：RAG + Agent（工具调用） | [docs/10-rag-agent.md](docs/10-rag-agent.md) | `python/llm_stack/rag_agent.py` | —（真实模型 `OpenAIChatModel` / `OpenAIEmbedder` + 离线 `RuleBasedChatModel` 替身） |
| 10 | 应用层生态：Dify / LangChain(LangGraph) / MCP | [docs/11-dify-langchain-mcp.md](docs/11-dify-langchain-mcp.md) | `python/llm_stack/dify_client.py`、`mcp_stdio.py` | `scripts/langgraph_demo.py`、`scripts/mcp_rag_server.py` |

其他文档：
- [docs/00-overview.md](docs/00-overview.md)：总览、仓库结构、学习顺序、submodule 对照表
- [docs/09-ci-and-gpu-paused.md](docs/09-ci-and-gpu-paused.md)：CI 工作流说明与「GPU 任务暂停」清单
- [docs/10-rag-agent.md](docs/10-rag-agent.md)：RAG（分块 / Embedding / 混合检索 / 重排 / 证据 Prompt）+ Agent（工具注册 / tool_calls / 回灌 / max_steps 刹车）
- [docs/11-dify-langchain-mcp.md](docs/11-dify-langchain-mcp.md)：Dify 知识库/工作流与 API、LangGraph 状态机编排、MCP stdio 协议实现与接入
- [docs/12-industrial-hardening.md](docs/12-industrial-hardening.md)：Python 参考实现的工业级增强（KV Cache 推理、FlashAttention 反向、批量分词、MinHash LSH 流式去重、GRPO mask、评测置信区间与容错、不等长 DDP、RAG 过滤/持久化、工具超时与模型重试）

## 多语言工程与 CI

统一构建脚本：`scripts/build_<lang>.sh`（`python / cpp / rust / go / typescript / c / java / csharp`），
根目录 `Makefile` 提供 `make all` 与 `make <lang>` 入口：

| 语言 | 目录 | 实现内容 | 构建脚本 | CI Job |
| --- | --- | --- | --- | --- |
| Python | `python/` | 8 大环节全部参考实现 + demo | `scripts/build_python.sh` | `python` |
| C++17 | `cpp/` | FlashAttention CPU 分块/在线 softmax 实现（CMake） | `scripts/build_cpp.sh` | `cpp` |
| Rust | `rust/` | 字节级 BPE 分词器（零第三方依赖，cargo） | `scripts/build_rust.sh` | `rust` |
| Go | `go/` | 数据清洗流水线（标准化 / 脱敏 / 精确+模糊去重） | `scripts/build_go.sh` | `go` |
| TypeScript | `typescript/` | 评测指标（EM / token-F1 / ROUGE-L）+ 可复现报告 | `scripts/build_typescript.sh` | `typescript` |
| C99 | `c/` | FlashAttention CPU 参考实现（Makefile，零依赖） | `scripts/build_c.sh` | `c` |
| Java 17 | `java/` | 字节级 BPE 分词器（Maven + JUnit 5） | `scripts/build_java.sh` | `java` |
| C# (.NET 8) | `csharp/` | Scaling Law 幂律拟合 + 自检入口 | `scripts/build_csharp.sh` | `csharp` |
| Python 编排 | `python/` | LangGraph 状态机（plan → weather(条件) → retrieve → answer）+ MCP stdio server 冒烟 | —（`pip install "langgraph>=0.2"`） | `langchain` |

工作流：
- `.github/workflows/ci.yml`：push / PR / 手动触发，8 个语言 job + 1 个 `langchain` 编排 job，全部为 CPU 任务，必须全绿
- `.github/workflows/rag-live.yml`：手动触发，用仓库 Secret `OPENAI_API_KEY`（+ 可选 Variable `OPENAI_BASE_URL`）跑真实模型的 RAG + Agent 闭环（`--mode live`）；未配置 Secret 时自动跳过
- `.github/workflows/gpu-paused.yml`：需要 GPU 的任务（Triton FlashAttention、多卡 DDP、GRPO 训练、真实模型评测）**当前暂停**（所有 job `if: false`，仅保留 `workflow_dispatch` 入口，详见 docs/09）

## 参考仓库（git submodule）

`third_party/` 下的 7 个公开仓库覆盖了 8 个环节中的 6 项（缺口：通用数据清洗、独立评测框架）：

| 子模块 | 覆盖环节 | 说明 |
| --- | --- | --- |
| `tao-hpu/llm-from-scratch` | 分词器、Transformer、FlashAttention、Scaling Law、GRPO | 中文教程，手写 BPE、Triton FlashAttention、21 个训练点拟合 L(N,D)、RLVR/GRPO |
| `Pearblossom-M/MiniDDP-from-Scratch` | DDP | naive → hook → bucket 三阶段，支持多卡和纯 CPU |
| `upul/grpo-from-scratch` | GRPO | 不依赖 TRL，手写分组采样、组相对优势、裁剪代理目标、KL 惩罚 |
| `kalyani-25/Reimplementation_flash-attention-from-scratch` | FlashAttention | 16 步 CUDA 优化，A100 |
| `adithya-prabhu-22/Domain-Specific-BPE-Tokenizer` | 分词器（含数据清洗） | 字节级 BPE 从零实现，含语料收集、清洗、加权训练、评估 |
| `paperwave/modern-llm-notebook` | 分词器、Transformer、FlashAttention、GRPO/RLHF | 23 个 Jupyter Notebook |
| `aaronzhfeng/llm-foundry` | Scaling Law、数据（SlimPajama） | FLOPs 预算分析、Chinchilla/Besiroglu 缩放律、数据管线 |

克隆（含 submodule）：

```bash
git clone --recurse-submodules https://github.com/edidada/llm-stack-from-primitives.git
# 已克隆过则：
git submodule update --init --recursive --depth 1
```

## 快速开始（统一构建脚本）

```bash
make all                  # 依次执行 8 种语言的 scripts/build_<lang>.sh
make java                 # 只跑某一种语言：python/cpp/rust/go/typescript/c/java/csharp
make clean                # 清理各语言构建产物
```

只跑 Python：

```bash
cd python
python -m pip install -e ".[dev]"
pytest -q                 # 123 个用例：8 大环节 + RAG/Agent + Dify 客户端 + MCP 协议等
python scripts/demo.py    # BPE -> MiniGPT 训练 -> 评测报告（CPU 几秒完成）
python scripts/rag_agent_demo.py --mode offline   # RAG（分块/混合检索/重排） + Agent 工具调用离线闭环
OPENAI_API_KEY=... OPENAI_MODEL=... python scripts/rag_agent_demo.py --mode live   # 真实模型闭环（OpenAI 兼容接口）
```

## License

MIT