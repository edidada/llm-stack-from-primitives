# 00 · 总览：从零构建大语言模型的完整技术路径

本文档是整套学习路径的入口，按 **数据准备 → 模型架构 → 训练加速 → 对齐 → 评测** 的顺序组织 8 个环节，
每个环节对应一份专题文档、一份可运行的参考实现和一组单元测试。

## 1. 环节地图

```
数据准备                 模型架构                     训练加速              对齐              评测
───────────            ─────────────────────        ──────────────       ──────────       ──────────
06 数据清洗   ──▶   01 分词器(BPE) ──▶ 02 Transformer  ──▶ 04 DDP        ──▶ 07 GRPO   ──▶ 08 评测
                    03 FlashAttention(加速注意力)       05 Scaling Law
```

| 环节 | 核心问题 | 一句话结论 | 文档 |
| --- | --- | --- | --- |
| 01 分词器 | 文本如何变成 token？ | 字节级 BPE + 特殊 token 固定 ID，任何输入都不产生 unknown token | [01-tokenizer.md](01-tokenizer.md) |
| 02 Transformer | 模型长什么样？ | Embedding + 位置编码 + 多头因果自注意力 + FFN + 残差/LayerNorm 堆叠 | [02-transformer.md](02-transformer.md) |
| 03 FlashAttention | 注意力如何更省显存/更快？ | IO 感知的分块计算 + 在线 softmax，不把 N×N 矩阵写入 HBM | [03-flash-attention.md](03-flash-attention.md) |
| 04 DDP | 多卡如何同步梯度？ | 每进程一份副本，反向时 hook 触发 all-reduce，所有进程同步更新 | [04-ddp.md](04-ddp.md) |
| 05 Scaling Law | 小实验如何外推大模型？ | 明确记录拟合方程与配置，幂律拟合对方法细节高度敏感 | [05-scaling-law.md](05-scaling-law.md) |
| 06 数据清洗 | 预训练数据怎么洗？ | 去重（精确+模糊 0.8-0.85）+ 质量过滤 + PII 脱敏 + 格式标准化，JSONL 流式处理 | [06-data-cleaning.md](06-data-cleaning.md) |
| 07 GRPO | 如何做 RL 对齐？ | 不训练 critic，组内奖励归一化得到优势，裁剪代理目标 + k3 KL | [07-grpo.md](07-grpo.md) |
| 08 评测 | 如何证明模型变好了？ | 推理与评测解耦、配置驱动、全量记录 config/seed/指标 | [08-evaluation.md](08-evaluation.md) |
| 10 RAG + Agent（应用层） | 如何把模型接到知识库与外部工具？ | 分块+Embedding+混合检索+重排拼证据 Prompt；工具注册→tool_calls→执行→回灌，max_steps 刹车 | [10-rag-agent.md](10-rag-agent.md) |

## 2. 建议的学习顺序

1. 先跑通一个最小 Transformer（本仓库 `python/llm_stack/transformer.py`，手写前向 + 反向传播）
2. 替换成自己的 BPE 分词器（`python/llm_stack/tokenizer.py` 或 `rust/` 的 Rust 版）
3. 用 DDP 包装训练循环（`python/llm_stack/ddp.py` 模拟梯度 all-reduce；上游 `MiniDDP-from-Scratch`）
4. 在注意力层替换为 FlashAttention（`cpp/` 的 CPU 参考实现验证数学等价 → 再上 Triton / CUDA）
5. 用清洗后的小数据集做 Scaling Law 拟合练习（`python/llm_stack/scaling_law.py`）
6. 用 GRPO 对一个小模型做简单任务对齐（`python/llm_stack/grpo.py` 里的 bandit 示例先行验证）
7. 最后用 ELM 或自定义脚本做评测（`python/llm_stack/evaluation.py` 与 `typescript/src/metrics.ts`）

每个环节都有可运行的参考实现，不必从空白文件开始；但**先自己判断、再用测试对答案**效果最好。

## 3. 仓库结构

```
llm-stack-from-primitives/
├── docs/                         # 本目录：8 个专题 + RAG/Agent 应用层 + Dify/LangGraph/MCP 生态 + 总览 + CI 说明
├── python/                       # 参考实现（纯 NumPy/标准库）与 pytest
│   ├── llm_stack/                # tokenizer / attention / transformer / ddp / scaling_law / cleaning / grpo / evaluation / rag_agent / mcp_stdio / dify_client
│   ├── scripts/demo.py           # 端到端冒烟：BPE -> 训练 -> 评测
│   ├── scripts/rag_agent_demo.py # RAG + Agent 闭环（--mode offline 离线替身 / --mode live 真实模型）
│   ├── scripts/langgraph_demo.py # LangGraph 状态机版 RAG + Agent（条件边 + 节点路径）
│   ├── scripts/mcp_rag_server.py # MCP stdio server：把工具暴露给任意 MCP 客户端
│   └── tests/                    # 123 个单元测试
├── cpp/                          # FlashAttention CPU 参考实现（CMake + CTest）
├── c/                            # FlashAttention CPU 参考实现（C99 + Makefile，零依赖）
├── rust/                         # 字节级 BPE 分词器（cargo test）
├── go/                           # 数据清洗流水线（go test）
├── typescript/                   # 评测指标与报告（tsc + node --test）
├── java/                         # 字节级 BPE 分词器（Maven + JUnit 5）
├── csharp/                       # Scaling Law 幂律拟合（.NET 8 控制台自检）
├── scripts/                      # 各语言构建脚本 build_<lang>.sh
├── Makefile                      # 统一入口：make all / make <lang> / make clean
├── third_party/                  # 7 个参考仓库的 git submodule
└── .github/workflows/            # ci.yml（8 个 CPU job） + gpu-paused.yml（GPU 任务暂停）
```

## 4. 语言 × 环节映射（8 种语言）

| 语言 | 承载的环节 | 选择理由 |
| --- | --- | --- |
| Python / NumPy | 全部 8 个环节的参考实现 | 教学清晰、验证数学正确性（梯度检查、数值等价）最快 |
| C++ | FlashAttention | 贴近 CUDA kernel 的显式循环 / 内存访问思维，CPU 版即可验证分块与在线 softmax |
| C | FlashAttention（Makefile 版） | 最贴近硬件的 C99 零依赖实现，验证纯 C + libm 的工程构建方式 |
| Rust | BPE 分词器 | 零依赖、强类型、可复现的 tokenizer 工程实现 |
| Go | 数据清洗 | 并发友好的数据管线语言，标准库即可完成去重 / 正则脱敏 |
| TypeScript | 评测指标 | 评测报告要进前端/看板，V8 下计算指标并直接产出 JSON |
| Java | BPE 分词器（Maven + JUnit 5） | 企业后端主流工程栈：Maven 标准构建 + JUnit 5 测试 |
| C# (.NET 8) | Scaling Law 幂律拟合 | .NET 生态的数值计算与自检入口，`dotnet build/run` 一条龙 |

## 5. 参考仓库（git submodule）

目前**没有一个仓库同时完整覆盖全部 8 项**。最接近的是 `tao-hpu/llm-from-scratch`（5 项 + 部分评测），
缺口是独立的 DDP、通用数据清洗与独立评测框架。7 个上游仓库已作为 submodule 挂在 `third_party/`：

| 子模块（third_party/…） | 覆盖 | 上游 |
| --- | --- | --- |
| `llm-from-scratch` | 分词器、Transformer、FlashAttention、Scaling Law、GRPO | <https://github.com/tao-hpu/llm-from-scratch> |
| `MiniDDP-from-Scratch` | DDP | <https://github.com/Pearblossom-M/MiniDDP-from-Scratch> |
| `grpo-from-scratch` | GRPO | <https://github.com/upul/grpo-from-scratch> |
| `Reimplementation_flash-attention-from-scratch` | FlashAttention | <https://github.com/kalyani-25/Reimplementation_flash-attention-from-scratch> |
| `Domain-Specific-BPE-Tokenizer` | 分词器（含数据清洗） | <https://github.com/adithya-prabhu-22/Domain-Specific-BPE-Tokenizer> |
| `modern-llm-notebook` | 分词器、Transformer、FlashAttention、GRPO/RLHF | <https://github.com/paperwave/modern-llm-notebook> |
| `llm-foundry` | Scaling Law、数据（SlimPajama） | <https://github.com/aaronzhfeng/llm-foundry> |

缺口说明：
- **数据清洗**：仅 `Domain-Specific-BPE-Tokenizer` 含语料清洗步骤，且面向医学领域，不是通用管线 → 本仓库 `python/llm_stack/cleaning.py` 与 `go/cleaner` 补上
- **评测**：上游仓库有 loss 验证 / benchmark 表格，但没有独立评测框架 → 本仓库 `python/llm_stack/evaluation.py` 与 `typescript/src/metrics.ts` 补上

## 6. CI 与 GPU 任务

详见 [09-ci-and-gpu-paused.md](09-ci-and-gpu-paused.md)。一句话：**所有 CPU 任务在 GitHub Actions 上编译并运行；需要 GPU 的任务当前暂停（`if: false`）**。