# 11 · Dify + LangChain/LangGraph + MCP：把 RAG / Agent 接入生态

> 前置：[docs/10-rag-agent.md](10-rag-agent.md) 用纯标准库手写了一遍 RAG + Agent 的底层机制。
> 本文回答“真实项目里怎么用生态工具落地”：**Dify（低代码平台）**、**LangChain / LangGraph（代码编排）**、**MCP（工具协议标准化）**。

| 工具 | 定位 | 解决什么问题 | 本仓库对应 |
| --- | --- | --- | --- |
| **Dify** | 开源 LLMOps 平台（可 Docker 私有化） | 可视化搭知识库（RAG）、工作流、Agent，分钟级验证业务想法，内置模型/向量库/观测 | 见第 1 节；`python/llm_stack/dify_client.py` 对齐其 Service API |
| **LangChain / LangGraph** | Python 代码编排框架 | LangChain 统一模型 / 检索 / 工具接口；LangGraph 把多步骤流程显式建模为状态机（节点 + 条件边 + 检查点） | `python/scripts/langgraph_demo.py`（离线状态机版 RAG + Agent） |
| **MCP**（Model Context Protocol） | 开放工具协议（JSON-RPC 2.0） | 工具/数据源“一次封装，多端复用”：Claude Desktop、Cursor、Dify、自研 Agent 都能接入同一套工具 | `python/llm_stack/mcp_stdio.py` + `python/scripts/mcp_rag_server.py` |

推荐落地顺序：**Dify 快速验证业务流程 → LangGraph 做可控编排 → MCP 把工具标准化对外暴露**。

---

## 1. Dify（低代码 / 可视化）

### 1.1 本地 Docker 一键部署

```bash
git clone https://github.com/langgenius/dify.git
cd dify/docker
cp .env.example .env          # 按需修改端口、向量库（默认 Weaviate）、Embedding/Rerank 模型配置
docker compose up -d          # 首次启动拉镜像较久；建议 ≥ 4GB 内存
# 浏览器打开 http://localhost/install 创建管理员账号
```

生产可把向量库换成 Milvus / Qdrant / PGVector，模型供应商在「设置 → 模型供应商」里配置
（OpenAI / DeepSeek / 通义千问 / Ollama / Xinference / OpenAI 兼容网关等）。

### 1.2 在 Dify 上配 RAG 知识库

| Dify 配置项 | 建议 | 与手写 RAG 的对应（docs/10） |
| --- | --- | --- |
| 分段模式 | 通用分段（按 `\n\n` 或自定义标识）或父子分段（子块检索、父块送模型） | `chunk_text(chunk_size, overlap)` |
| 最大分段长度 / 重叠 | 300~500 字 / 50 字左右；表格类文档先解析为 Markdown 再入库 | 同左 |
| 索引方式 | 高质量：Embedding 向量；经济：离线关键词倒排 | `embed_text` / `BM25Index` |
| Embedding 模型 | `bge-m3`、`text-embedding-3-small` 等 | `OpenAIEmbedder` / `embed_text` |
| 检索设置 | 混合检索（向量 + 全文），开启 Rerank，TopK 3~5，Score 阈值 ≥ 0.6，必要时加元数据过滤 | `KnowledgeBase.retrieve(..., use_hybrid=True, use_rerank=True)` |
| 引用与归属 | 开启“显示引用”，方便审计回答依据 | `RetrievedChunk.as_dict()` |

### 1.3 工作流 / Agent 编排

典型工作流：`开始 → 知识检索（知识库节点）→ LLM（仅根据检索结果回答）→ 条件分支（是否需要工具）→ HTTP 请求 / 工具节点（天气 API / 自研 SQL 接口）→ 回复`。

- **工具**：Dify 支持 OpenAPI/Swagger 自定义工具与 MCP 工具插件；把本仓库 `python/scripts/mcp_rag_server.py` 作为 stdio MCP server 接入即可复用 `get_weather` / `search_agri_rag`。
- **Agent 节点**：选择 Function Calling 策略并挂载工具，等价于 docs/10 的 `AgentLoop`。
- **版本管理**：应用可导出 DSL（YAML），放进 Git 与代码一起评审。

### 1.4 用代码调用 Dify（Service API）

在应用「访问 API」页面创建密钥，然后：

```bash
# 对话型应用（Chatflow / Agent / 聊天助手）
curl -X POST http://localhost/v1/chat-messages \
  -H "Authorization: Bearer app-xxxxxxxx" -H "Content-Type: application/json" \
  -d '{"inputs":{},"query":"明天石家庄能喷除草剂吗？","response_mode":"blocking","user":"llm-stack"}'

# 工作流型应用
curl -X POST http://localhost/v1/workflows/run \
  -H "Authorization: Bearer app-xxxxxxxx" -H "Content-Type: application/json" \
  -d '{"inputs":{"query":"小麦除草剂规范"},"response_mode":"blocking","user":"llm-stack"}'
```

本仓库封装了等价的最小客户端（纯标准库，传输层可注入，离线单测）：

```python
from llm_stack.dify_client import DifyClient

client = DifyClient(base_url="http://localhost/v1", api_key="app-xxxxxxxx")
print(client.chat_answer("明天石家庄能喷除草剂吗？"))
print(client.run_workflow(inputs={"query": "小麦除草剂规范"}))
```

### 1.5 什么时候不用 Dify

需要深度定制权限/计费、复杂状态机、自建工具协议或对每个环节做算法级优化时，直接代码编排（第 2、3 节）更可控；Dify 仍然可以作为业务人员配置 Prompt / 知识库的前台，通过 API 被自研系统调用。

---

## 2. LangChain / LangGraph（代码级编排）

### 2.1 LangChain 组件与本仓库概念对照

| LangChain | 本仓库（docs/10） |
| --- | --- |
| `ChatOpenAI(base_url=..., model=...)` | `OpenAIChatModel` |
| `OpenAIEmbeddings` | `OpenAIEmbedder` |
| `ChatPromptTemplate` + `StrOutputParser` | `build_rag_prompt` |
| `VectorStoreRetriever`（Chroma / FAISS） | `KnowledgeBase.retrieve` |
| `@tool` / `StructuredTool.from_function` | `ToolRegistry.register` |
| `create_react_agent` / `AgentExecutor` | `AgentLoop` |
| `langchain-mcp-adapters`（`MultiServerMCPClient`） | `McpStdioClient.register_into` |

安装：`pip install langchain langchain-openai langgraph`（本仓库可选依赖 `pip install -e ".[rag]"`）。

### 2.2 LangGraph 状态机

LangGraph 把 Agent 循环显式画成一张图：

```text
START -> plan --(需要天气且有城市?)--> weather -> retrieve -> answer -> END
             \--(否则)--------------------> retrieve -> answer -> END
```

核心概念：

| 概念 | 说明 |
| --- | --- |
| State（`TypedDict`） | 全图共享的可序列化状态；每个节点读取部分字段并返回增量更新 |
| Node | 普通 Python 函数（同步/异步）；真实项目里就是“调 LLM / 调检索 / 调工具” |
| Edge / `add_conditional_edges` | 固定边与条件边；条件函数返回下一个节点名 |
| `compile()` / `invoke()` | 编译成可执行图；`invoke(state)` 跑完整个流程 |
| Checkpointer（`MemorySaver` 等） | 按 `thread_id` 持久化状态，支持多轮记忆、失败恢复、`interrupt` 人工审批 |

可离线运行的最小示例：`python/scripts/langgraph_demo.py`（不调用外部模型，节点内用与 docs/10 相同的规则函数，CI 的 `langchain` job 会执行）：

```bash
pip install -e ".[dev]" "langgraph>=0.2"
python scripts/langgraph_demo.py --out-dir artifacts   # 产出 artifacts/langgraph_report.json
```

关键代码骨架：

```python
from typing import TypedDict
from langgraph.graph import START, END, StateGraph

class RagAgentState(TypedDict, total=False):
    query: str; need_weather: bool; city: str; weather: str; refs: list[str]; answer: str

def plan_node(state): return {"need_weather": "除草剂" in state["query"], "city": extract_city(state["query"])}
def route(state): return "weather" if state["need_weather"] and state["city"] else "retrieve"
def weather_node(state): return {"weather": WEATHER_DB.get(state["city"], "无数据")}
def retrieve_node(state): return {"refs": [h.chunk.text for h in kb.retrieve(state["query"], top_k=2)]}
def answer_node(state): return {"answer": compose(state)}

g = StateGraph(RagAgentState)
g.add_node("plan", plan_node); g.add_node("weather", weather_node)
g.add_node("retrieve", retrieve_node); g.add_node("answer", answer_node)
g.add_edge(START, "plan")
g.add_conditional_edges("plan", route, {"weather": "weather", "retrieve": "retrieve"})
g.add_edge("weather", "retrieve"); g.add_edge("retrieve", "answer"); g.add_edge("answer", END)
app = g.compile()
print(app.invoke({"query": "明天我在石家庄能给小麦喷除草剂吗？"})["answer"])
```

真实项目把节点里的规则换成 `ChatOpenAI(...).bind_tools(tools)` 的调用即可；工具可直接来自 MCP（见第 3 节）。

---

## 3. MCP（Model Context Protocol）

### 3.1 协议要点

- **消息格式**：JSON-RPC 2.0。请求 `{"jsonrpc":"2.0","id":1,"method":"...","params":{...}}`，通知没有 `id`，响应带 `result` 或 `error`。
- **传输**：本地工具用 **stdio**（每行一条 JSON 消息，进程 stdin/stdout 通信）；远程服务用 **Streamable HTTP**。
- **生命周期**：客户端先 `initialize`（协商 `protocolVersion`、`capabilities`、`clientInfo`），再发通知 `notifications/initialized`，之后可调用：
  - `tools/list` → `{"tools":[{"name","description","inputSchema"}]}`
  - `tools/call` → `{"content":[{"type":"text","text":"..."}],"isError":false}`
  - 另有 `ping`，以及 resources / prompts / sampling 等能力（本仓库最小实现只覆盖 tools 子集）。

报文示例（`python scripts/mcp_rag_server.py` 实测）：

```json
// 请求
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"ci","version":"0"}}}
// 响应
{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-03-26","capabilities":{"tools":{"listChanged":false}},"serverInfo":{"name":"llm-stack-rag-mcp","version":"0.1.0"}}}

// 请求
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"search_agri_rag","arguments":{"query":"石家庄明天能喷除草剂吗"}}}
// 响应
{"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"[1] 《农技手册·小麦除草剂使用规范》：风力大于3级或未来6小时内有雨时，严禁喷施除草剂与杀菌剂……"}],"isError":false}}
```

### 3.2 本仓库实现（纯标准库）

| 文件 | 作用 |
| --- | --- |
| `python/llm_stack/mcp_stdio.py` | `McpServer`（`initialize` / `ping` / `tools/list` / `tools/call` 消息处理）、`serve_stdio`（stdin/stdout 循环）、`McpStdioClient`（子进程客户端：`initialize` → `list_tools` → `call_tool` → `register_into(ToolRegistry)`） |
| `python/scripts/mcp_rag_server.py` | 把 `get_weather`、`search_agri_rag` 暴露为 MCP stdio server |
| `python/tests/test_mcp_stdio.py` | 协议单测 + 子进程往返 + `McpStdioClient` 驱动 `AgentLoop` 的端到端测试 |

把 MCP server 接入 AgentLoop（远端工具当本地工具用）：

```python
import sys
from llm_stack.mcp_stdio import McpStdioClient
from llm_stack.rag_agent import AgentLoop, OpenAIChatModel, ToolRegistry

with McpStdioClient([sys.executable, "scripts/mcp_rag_server.py"]) as client:
    client.initialize()
    registry = ToolRegistry()
    client.register_into(registry)          # 自动把 tools/list 的工具包装成 ToolRegistry 工具
    result = AgentLoop(OpenAIChatModel.from_env(), registry, max_steps=6).run("明天石家庄能喷除草剂吗？")
    print(result.answer)
```

在 Claude Desktop / Cursor 等 MCP 客户端中配置（示例，路径换成本机绝对路径）：

```json
{
  "mcpServers": {
    "llm-stack-rag": {
      "command": "python",
      "args": ["D:/develops/git/github/llm/llm-stack-from-primitives/python/scripts/mcp_rag_server.py"]
    }
  }
}
```

在 Dify 中：安装 MCP 工具插件（或使用支持 MCP 的工具节点），把上述 server 作为 stdio 工具源接入，知识检索与天气查询工具即可在可视化工作流里直接拖拽使用。

---

## 4. 运行与 CI

```bash
cd python
python -m pip install -e ".[dev]"

# Dify 客户端单测（注入假 transport，不联网）
pytest -q tests/test_dify_client.py

# MCP 协议单测 + stdio 子进程往返 + 接入 AgentLoop
pytest -q tests/test_mcp_stdio.py

# LangGraph 状态机 demo（需要 langgraph）
pip install "langgraph>=0.2"
python scripts/langgraph_demo.py --out-dir artifacts
```

CI（`.github/workflows/ci.yml`）：

| Job | 内容 |
| --- | --- |
| `python` | `pytest -q` 包含 `test_dify_client.py`、`test_mcp_stdio.py`（离线） |
| `langchain` | 安装 `langgraph>=0.2`，运行 `scripts/langgraph_demo.py`（校验条件边路径与三种结论），并用管道对 `scripts/mcp_rag_server.py` 做 `initialize → tools/list → tools/call` 冒烟 |

> 生产环境建议直接使用官方 `mcp` Python SDK / `langchain-mcp-adapters`；本仓库的手写实现用于理解协议细节，接口语义与官方一致（initialize → notifications/initialized → tools/list → tools/call）。