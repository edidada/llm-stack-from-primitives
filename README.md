# llm-stack-from-primitives

从零构建大语言模型的完整技术栈：**分词器 → Transformer → FlashAttention → DDP → Scaling Law → 数据清洗 → GRPO → 评测**。

本仓库把这条学习路径整理为可运行、可审计的工程：

- `docs/`：每个环节的中文技术文档（核心要点、公式、踩坑、可操作入口）
- `python/`：纯 NumPy / 标准库参考实现 + pytest 单元测试（梯度检查、数值等价性验证）
- `cpp/`、`rust/`、`go/`、`typescript/`：同一批核心算法的多语言工程实现与测试
- `.github/workflows/`：GitHub Actions 自动编译 + 运行（CPU 任务全部启用；**需要 GPU 的任务已暂停**）
- `third_party/`：7 个公开参考仓库作为 git submodule（见下方对照表）

## 学习路径与文档索引

| 序号 | 环节 | 文档 | Python 参考实现 | 多语言实现 |
| --- | --- | --- | --- | --- |
| 1 | 分词器（Byte-level BPE） | [docs/01-tokenizer.md](docs/01-tokenizer.md) | `python/llm_stack/tokenizer.py` | `rust/src/lib.rs`（BPE tokenizer） |
| 2 | Transformer（手写反向传播） | [docs/02-transformer.md](docs/02-transformer.md) | `python/llm_stack/transformer.py` | — |
| 3 | FlashAttention（分块 + 在线 softmax） | [docs/03-flash-attention.md](docs/03-flash-attention.md) | `python/llm_stack/attention.py` | `cpp/`（CPU 参考实现；Triton/GPU 版已暂停） |
| 4 | DDP（梯度 all-reduce） | [docs/04-ddp.md](docs/04-ddp.md) | `python/llm_stack/ddp.py` | — |
| 5 | Scaling Law 拟合 | [docs/05-scaling-law.md](docs/05-scaling-law.md) | `python/llm_stack/scaling_law.py` | — |
| 6 | 数据清洗（去重 / 脱敏） | [docs/06-data-cleaning.md](docs/06-data-cleaning.md) | `python/llm_stack/cleaning.py` | `go/cleaner`（Go） |
| 7 | GRPO 对齐 | [docs/07-grpo.md](docs/07-grpo.md) | `python/llm_stack/grpo.py` | — |
| 8 | 评测（可复现 / 可审计） | [docs/08-evaluation.md](docs/08-evaluation.md) | `python/llm_stack/evaluation.py` | `typescript/src/metrics.ts`（TypeScript） |

其他文档：
- [docs/00-overview.md](docs/00-overview.md)：总览、仓库结构、学习顺序、submodule 对照表
- [docs/09-ci-and-gpu-paused.md](docs/09-ci-and-gpu-paused.md)：CI 工作流说明与「GPU 任务暂停」清单

## 多语言工程与 CI

| 语言 | 目录 | 实现内容 | 本地命令 | CI Job |
| --- | --- | --- | --- | --- |
| Python | `python/` | 8 大环节全部参考实现 + demo | `cd python && pip install -e ".[dev]" && pytest -q && python scripts/demo.py` | `python` |
| C++17 | `cpp/` | FlashAttention CPU 分块/在线 softmax 实现 | `cmake -S cpp -B cpp/build && cmake --build cpp/build && ctest --test-dir cpp/build --output-on-failure` | `cpp` |
| Rust | `rust/` | 字节级 BPE 分词器（零第三方依赖） | `cd rust && cargo test` | `rust` |
| Go | `go/` | 数据清洗流水线（标准化 / 脱敏 / 精确+模糊去重） | `cd go && go vet ./... && go test ./... -v` | `go` |
| TypeScript | `typescript/` | 评测指标（EM / token-F1 / ROUGE-L）+ 可复现报告 | `cd typescript && npm ci && npm run build && npm test` | `typescript` |

工作流：
- `.github/workflows/ci.yml`：push / PR / 手动触发，5 个语言 job 全部为 CPU 任务，必须全绿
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

## 快速开始（Python）

```bash
cd python
python -m pip install -e ".[dev]"
pytest -q                 # 64 个用例：梯度检查、FlashAttention 与朴素实现数值等价、ring all-reduce 等
python scripts/demo.py    # BPE -> MiniGPT 训练 -> 评测报告（CPU 几秒完成）
```

## License

MIT