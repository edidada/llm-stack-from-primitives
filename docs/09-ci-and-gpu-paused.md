# 09 · CI 工作流与「GPU 任务暂停」说明

## 1. 总览

| 工作流文件 | 触发方式 | 内容 | 状态 |
| --- | --- | --- | --- |
| `.github/workflows/ci.yml` | `push`（main）/ `pull_request` / `workflow_dispatch` | `python`、`cpp`、`rust`、`go`、`typescript`、`c`、`java`、`csharp`、`langchain` 9 个 CPU job | **全部启用，须全绿** |
| `.github/workflows/rag-live.yml` | 仅 `workflow_dispatch` | `rag-live`：真实模型（OpenAI 兼容接口）跑 RAG + Agent `--mode live` | 需配置 Secret `OPENAI_API_KEY`；未配置时自动跳过 |
| `.github/workflows/gpu-paused.yml` | 仅 `workflow_dispatch` | `triton-flash-attention`、`multigpu-ddp`、`grpo-training`、`real-model-eval` 4 个 GPU job | **已暂停（`if: false`）** |

## 2. ci.yml 各 job 做什么

### python（ubuntu-latest，Python 3.15）

```bash
pip install -e ".[dev]"            # numpy + pytest
python -m compileall -q llm_stack scripts tests
pytest -q                          # 124 个用例（含 Dify 客户端 / MCP 协议 / MCP stdio 子进程往返）
python scripts/demo.py             # 端到端冒烟：BPE -> MiniGPT 训练 -> evaluation_report.json
python scripts/rag_agent_demo.py --mode offline   # RAG + Agent 离线闭环：分块/混合检索/重排 -> 工具调用 -> rag_agent_report.json
```

### langchain（ubuntu-latest，Python 3.15 + langgraph）

```bash
pip install -e ".[dev]" "langgraph>=1.3"
python scripts/langgraph_demo.py --out-dir artifacts         # 状态机：plan -> weather(条件边) -> retrieve -> answer
printf '%s\n' '<initialize>' '<tools/list>' '<tools/call>' | python scripts/mcp_rag_server.py   # MCP stdio 冒烟
```

### rag-live（ubuntu-latest，Python 3.15 + openai SDK，`workflow_dispatch`）

```bash
pip install -e ".[dev]" openai
python scripts/rag_agent_demo.py --mode live --out-dir artifacts   # 真实模型：OpenAIChatModel + tool calling
```

- Secret：`OPENAI_API_KEY`；Variable：`OPENAI_BASE_URL`、`OPENAI_EXTRA_HEADERS`（可选）；输入：`model`、`embedding_model`（留空=检索仍用特征哈希）
- 未配置 `OPENAI_API_KEY` 时 job 跳过并输出 notice，不报错；`rag_agent_report.json` 通过 artifact 上传

### cpp（ubuntu-latest，g++ / CMake）

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build --parallel
ctest --test-dir cpp/build --output-on-failure
```

### rust（ubuntu-latest，stable toolchain）

```bash
cargo build --release
cargo test                         # 2 个单元测试 + 7 个集成测试
```

### go（ubuntu-latest，Go 1.27）

```bash
go vet ./...
go build ./...
go test ./... -v
```

### typescript（ubuntu-latest，Node 26）

```bash
npm ci
npm run build                      # tsc 编译 src/ 与 test/ 到 dist/
npm test                           # node --test dist/test/metrics.test.js
```

### c（ubuntu-latest，gcc / make，构建脚本 `scripts/build_c.sh`）

```bash
bash scripts/build_c.sh            # make clean && make test（C99 + libm，零第三方依赖）
```

### java（ubuntu-latest，Temurin 17 / Maven，构建脚本 `scripts/build_java.sh`）

```bash
bash scripts/build_java.sh         # mvn -B -ntp clean test（JUnit 5：ByteBpeTokenizerTest 9 个用例）
```

### csharp（ubuntu-latest，.NET 8，构建脚本 `scripts/build_csharp.sh`）

```bash
bash scripts/build_csharp.sh       # dotnet build -c Release + dotnet run --no-build（Scaling Law 自检）
```

> 根目录 `Makefile` 提供统一入口：`make all` 依次执行 8 个 `scripts/build_<lang>.sh`，`make <lang>` 只跑一种语言。

> 说明：所有 job **不检出 submodule**（`third_party/` 里的上游仓库只作阅读参考，不参与编译），
> 因此 CI 速度不受上游仓库体积影响（最大的 `llm-foundry` 约 15 MB）。

## 3. 需要 GPU 的任务：为什么暂停、怎么恢复

以下任务依赖 GPU / CUDA / Triton / 多卡 NCCL，**在 GitHub 托管 runner（无 GPU）上无法运行**，因此当前明确暂停：

| Job（gpu-paused.yml） | 计划内容 | 需要的资源 |
| --- | --- | --- |
| `triton-flash-attention` | Triton 版 FlashAttention kernel（Stage 2/3）与 CUDA 版（参考 `third_party/Reimplementation_flash-attention-from-scratch`） | NVIDIA GPU + CUDA + Triton |
| `multigpu-ddp` | `torchrun --nproc_per_node=2` 的真实 NCCL DDP 训练（参考 `third_party/MiniDDP-from-Scratch`） | ≥ 2 GPU 或单机多进程 Gloo |
| `grpo-training` | TRL / Unsloth + LoRA 在小模型上做 GRPO（参考 `third_party/grpo-from-scratch`） | ≥ 1 GPU（24GB 级） |
| `real-model-eval` | 真实 LLM 推理 + 本仓库 evaluation 指标打分 | GPU（或量化后 CPU 推理） |

暂停方式：
- 该工作流**不再由 push 自动触发**，仅保留 `workflow_dispatch` 手动入口
- 所有 job 带 `if: false`，即使手动触发也会被跳过（不会报错失败，也不会占用 runner）
- 这与 **CPU 侧已经完整验证过数学正确性** 的参考实现（Python/NumPy、C++ CPU）互补：GPU 版只是把同一算法映射到硬件

恢复步骤（接入 GPU runner 后）：
1. 准备带 GPU 的自托管 runner（`runs-on: [self-hosted, gpu]`）
2. 把目标 job 的 `if: false` 改为 `if: true`（或删除该行）
3. 把 `runs-on` 换成 GPU runner 标签，按需设置 `timeout-minutes`
4. 先单独 `workflow_dispatch` 验证一个 job，再考虑加回 push 触发

## 4. 本地复现 CI

```bash
# Python
cd python && pip install -e ".[dev]" && pytest -q && python scripts/demo.py && python scripts/rag_agent_demo.py --mode offline

# LangGraph + MCP（离线）
cd python && pip install "langgraph>=0.2" && python scripts/langgraph_demo.py

# C++
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build --parallel && ctest --test-dir cpp/build --output-on-failure

# Rust
cd rust && cargo test

# Go
cd go && go vet ./... && go test ./... -v

# TypeScript
cd typescript && npm ci && npm run build && npm test
```

## 5. 排查命令（gh）

```bash
gh run list  -R edidada/llm-stack-from-primitives --limit 10
gh run view  <run-id> -R edidada/llm-stack-from-primitives
gh run watch <run-id> --exit-status
gh run view  <run-id> --log-failed          # 只看失败 job 的日志
```