# 10 · RAG + Agent 实战：把大模型当“大脑”，数据库当“参考书”，工具当“手脚”

> 定位：前 8 个环节解决“模型怎么造出来”，本文解决“模型造出来/调 API 之后怎么接入真实业务”。
> 一句话分工：**大模型 = 只会思考和说话的大脑；数据库/向量库 = 参考书（RAG）；代码/API = 手脚（Agent Tools）**。

参考实现：`python/llm_stack/rag_agent.py`（纯标准库，无外网依赖）
端到端 demo：`python/scripts/rag_agent_demo.py`
单元测试：`python/tests/test_rag_agent.py`（CI `python` job 自动运行）

---

## 1. 两条实操路径怎么选

| 路径 | 推荐工具 | 上手周期 | 适合场景 |
| --- | --- | --- | --- |
| 路径 A：低代码 / 可视化（推荐新手） | Dify（开源可私有化）、Coze（扣子） | 1~2 天 | 快速验证业务想法、给企业搭内部知识库、可视化拖拉拽工作流 |
| 路径 B：代码级开发（推荐工程落地） | Python + LangChain / LangGraph / LlamaIndex（或本仓库原生实现） | 1~2 周 | 深度定制、复杂权限控制、对接私有风控/气象/SQL 接口、生产级上线 |

建议顺序：先用 Dify 拖一个“知识库问答 + 天气插件”跑通直觉 → 再跑一遍原生 Function Calling 代码看清 `tool_calls` 往返机制 → 最后上 LangGraph（多步骤状态机）+ MCP（标准化接入外部数据源）。

---

## 2. 第一步：RAG（外挂知识库）

RAG 的本质只有 3 个动作：**存（Indexing）→ 查（Retrieval）→ 答（Generation）**。

### 2.1 存：离线构建知识库

| 步骤 | 做什么 | 关键参数 / 选型 | 本仓库对应 |
| --- | --- | --- | --- |
| 文档加载与清洗 | 读入 PDF / Word / Excel，去页眉页脚与乱码 | 复用 `docs/06` 的清洗管线 | `llm_stack/cleaning.py` |
| 文本分块（Chunking） | 切成小段，保留重叠防止切断上下文 | 每段 300~500 字，重叠 50 字左右 | `chunk_text(text, chunk_size, overlap)` |
| 向量化（Embedding） | 把每段文字变成语义向量 | `bge-m3`、`text-embedding-3-small` | `embed_text(text, dim)`（特征哈希，离线可复现） |
| 存入向量库 | 建索引供相似度检索 | 学习：Chroma / FAISS；生产：Milvus / Qdrant | `VectorStore`（暴力余弦）+ `BM25Index` |

> 说明：本仓库不下载 Embedding 模型，用 **signed hashing trick（特征哈希）** 把 token 映射到固定维度并 L2 归一化，
> 词面重叠越多内积越大——数学结构与真实 Embedding 一致（都是“语义相近 → 向量夹角小”），可离线、确定性地验证检索链路。
> 线上换成 `bge-m3` 只需替换 `embed_text` 一个函数。

### 2.2 查 + 答：在线检索与生成

1. 用户提问 → 同样变成向量 → 向量库算相似度 → 召回 Top 8 候选。
2. **混合检索（Hybrid Search）**：向量检索（懂语义）+ BM25 关键词检索（精准匹配“产品编号 / 农药名称 / 代码”），
   两路结果用 **RRF（Reciprocal Rank Fusion）** 融合：`score(d) = Σ 1 / (k + rank_i(d))`，`k=60`，只看名次，不看原始分数量纲。
3. **重排序（Rerank）**：用更精细的 cross-encoder（如 `bge-reranker`）对候选逐条打分，挑最准的 3 条。
   本仓库用 `lexical_rerank_score`（0.6×词覆盖率 + 0.4×中文二元组覆盖率）模拟这一步，接口名与真实重排器对齐。
4. **拼 Prompt**：把“问题 + 编号资料”拼进 Prompt，并强制约束：

   ```text
   你是一个严谨的检索增强助手。请仅根据以下参考资料回答用户问题，不要编造。
   如果参考资料不足以回答，请明确说明“资料不足”。回答末尾用 [编号] 标注引用来源。

   参考资料：
   [1] ...
   [2] ...
   ```

   对应 `build_rag_prompt(query, retrieved)`；`RetrievedChunk.as_dict()` 保留 `chunk_id / doc_id / score / rerank_score / retriever` 便于审计。

---

## 3. 第二步：Agent（接上手脚）

光有 RAG 还查不了“今天某只股票多少钱”或“明天下不下雨”，这就需要 Agent 的工具调用（Function Calling / Tool Use）。

### 3.1 四步循环

| 步骤 | 做什么 | 本仓库对应 |
| --- | --- | --- |
| 1. 注册工具 | 写原子函数 + 自然语言描述（docstring）+ JSON Schema 参数说明 | `ToolRegistry.register(name, description, parameters, func)` |
| 2. 模型决策 | 模型判断需要外部信息，返回 JSON 指令 `{"name": "get_weather", "arguments": {"city": "石家庄"}}` | `chat(messages, tools)` → `ModelReply(tool_calls=[ToolCall...])` |
| 3. 程序执行 | 代码捕获指令，真正调用气象 API / 向量库 / SQL；异常转为 `TOOL_ERROR` 观察结果 | `ToolRegistry.execute(call)`；`AgentLoop` 捕获异常继续循环 |
| 4. 回灌生成 | 工具结果以 `role=tool` 消息塞回，模型结合 RAG 知识给出最终答案 | `AgentLoop.run(user_message)` → `AgentResult` |

以“明天我在石家庄能给小麦喷除草剂吗？”为例：

```text
用户提问
  └─▶ 模型决策：tool_calls = [get_weather(city="石家庄"), search_agri_rag(query="...喷除草剂吗？")]
        └─▶ 程序执行：get_weather -> "石家庄明天：中雨，风力6级，温度18℃"
                      search_agri_rag -> "[1] 风力大于3级或未来6小时内有雨时，严禁喷施除草剂与杀菌剂..."
              └─▶ 回灌生成："结论：不建议明天喷施除草剂——有降雨或6级大风，药液易漂移、易产生药害。"
```

### 3.2 离线替身与真实模型适配器

| 模型类 | 用途 | 说明 |
| --- | --- | --- |
| `RuleBasedChatModel` | CI / 单元测试 / 本地无 Key 复现 | 确定性“模型替身”：按关键词决定调哪些工具，再依据工具返回拼结论；不解析自然语言语义 |
| `OpenAIChatModel` | **真实模型**：OpenAI 兼容 `chat.completions`（OpenAI / DeepSeek / 通义千问 / 模型网关等），支持 `tool_calls` | 需要 `pip install openai` 与 `OPENAI_API_KEY`（可选 `OPENAI_BASE_URL`、`OPENAI_MODEL`、`OPENAI_EXTRA_HEADERS`） |
| `OpenAIEmbedder` | 真实 Embedding：OpenAI 兼容 `/embeddings`（`text-embedding-3-small`、`bge-m3` 等） | 通过 `KnowledgeBase(embed_fn=OpenAIEmbedder.from_env())` 替换离线特征哈希；`OPENAI_EMBEDDING_MODEL` 指定模型 |

`scripts/rag_agent_demo.py` 的 `--mode`：

| 模式 | 行为 |
| --- | --- |
| `auto`（默认） | 检测到 `OPENAI_API_KEY` → `live`，否则 `offline` |
| `live` | **真实模型** `OpenAIChatModel.from_env()`；若设置 `OPENAI_EMBEDDING_MODEL` 则同时启用真实 Embedding，否则检索仍用特征哈希（`hash-128`） |
| `offline` | `RuleBasedChatModel` + 特征哈希，CI 主工作流使用 |

真实模型环境变量：

| 变量 | 必填 | 说明 |
| --- | --- | --- |
| `OPENAI_API_KEY` | 是 | API Key |
| `OPENAI_BASE_URL` | 否 | 默认 OpenAI 官方；可指向 DeepSeek / 通义千问 / 任意 OpenAI 兼容网关 |
| `OPENAI_MODEL` | 否 | 默认 `gpt-4o-mini`；示例：`deepseek-chat`、`qwen-plus` |
| `OPENAI_EMBEDDING_MODEL` | 否 | 留空 = 检索继续用特征哈希；填写后走 `/embeddings` |
| `OPENAI_EXTRA_HEADERS` | 否 | JSON 对象字符串，附加到每个请求的 HTTP 头（如网关要求的 `x-opencode-session`） |

真实模型最小闭环（复用本仓库工具层）：

```python
import os
from llm_stack.rag_agent import AgentLoop, KnowledgeBase, OpenAIEmbedder, OpenAIChatModel, ToolRegistry

kb = KnowledgeBase(chunk_size=60, overlap=10)   # 检索（hashing 或 embed_fn=OpenAIEmbedder.from_env()）
tools = ToolRegistry()
tools.register(
    "get_weather",
    "查询指定城市明天的实时天气预报",
    {"type": "object", "properties": {"city": {"type": "string", "description": "城市名"}}, "required": ["city"]},
    get_weather,          # 真实场景：requests.get(气象 API)，返回字符串
)
tools.register(
    "search_agri_rag",
    "检索农业种植、病虫害防治与打药规范知识库",
    {"type": "object", "properties": {"query": {"type": "string", "description": "检索关键词"}}, "required": ["query"]},
    lambda query: "\n".join(f"[{i}] {h.chunk.text}" for i, h in enumerate(kb.retrieve(query, top_k=3), 1)),
)

os.environ.setdefault("OPENAI_MODEL", "deepseek-chat")
os.environ.setdefault("OPENAI_BASE_URL", "https://api.deepseek.com")
model = OpenAIChatModel.from_env()
result = AgentLoop(model, tools, max_steps=6).run("明天我在石家庄能给小麦喷除草剂吗？")
print(result.answer, result.stop_reason, result.steps)
```

真实模型在 GitHub Actions 上的运行方式（`.github/workflows/rag-live.yml`，仅 `workflow_dispatch` 手动触发）：

1. 仓库 Settings → Secrets and variables → Actions 中配置 Secret `OPENAI_API_KEY`（可选 Variable `OPENAI_BASE_URL`、`OPENAI_EXTRA_HEADERS`）；
2. `gh workflow run rag-live.yml -R edidada/llm-stack-from-primitives -f model=gpt-4o-mini`；
3. 未配置 `OPENAI_API_KEY` 时该工作流跳过执行并输出 notice，不影响主 CI。

原始 `openai` SDK 写法（只看底层机制）就是文章里的版本：`client.chat.completions.create(model, messages, tools)` →
`msg.tool_calls` → 执行函数 → 追加 `{"role": "tool", "tool_call_id": tc.id, "content": result}` → 再次调用拿最终回答。
`OpenAIChatModel.chat` 做的正是这层协议转换（`ToolCall` ↔ `function.arguments` JSON 字符串），单元测试通过注入假 client 验证，不联网。

---

## 4. 新手实操的 3 条避坑铁律

1. **工具粒度要小**：不要写大而全的 `query_all(params)`，拆成 `get_stock_price(code)`、`get_weather(city)` 这类原子函数，
   并把 `description` 与参数说明写清楚，模型命中率会高很多。
2. **给循环加“刹车”**：Agent 可能陷入死循环（反复调同一个工具）。`AgentLoop(max_steps=5)` 达到上限后停止并返回
   `stop_reason="max_steps"`；工具抛异常不会打断循环，而是作为 `TOOL_ERROR: ...` 观察结果回灌给模型降级处理。
3. **不要只看模型，先调数据**：RAG 回答不准时，80% 的问题出在分块没切好、表格没解析对、或者没加 Rerank 重排序，
   而不是模型本身太笨。先用 `RetrievedChunk.as_dict()` 检查召回与重排分数，再考虑换模型。

---

## 5. 运行方式

```bash
cd python
python -m pip install -e ".[dev]"
pytest -q tests/test_rag_agent.py          # RAG / Agent / 真实模型适配器（注入假 client）单元测试

# 离线：无外网、无 API Key（CI 主工作流使用）
python scripts/rag_agent_demo.py --mode offline --out-dir artifacts

# 真实模型：OpenAI 兼容接口（本地或 Actions）
pip install openai
OPENAI_API_KEY=sk-... OPENAI_BASE_URL=https://api.deepseek.com OPENAI_MODEL=deepseek-chat \
  python scripts/rag_agent_demo.py --mode live --out-dir artifacts
# 产出 artifacts/rag_agent_report.json：mode / chat_model / embedding / 索引参数 / 检索对比 / 工具调用轨迹与最终答案
```

CI：
- `.github/workflows/ci.yml` 的 `python` job 执行 `pytest -q` 与 `python scripts/rag_agent_demo.py --mode offline --out-dir artifacts`（无需 GPU、无需外网、无需 API Key）
- `.github/workflows/rag-live.yml` 手动触发、使用仓库 Secret `OPENAI_API_KEY` 跑 `--mode live` 真实模型闭环

后续进阶路线：
1. 把 `embed_text` 换成 `OpenAIEmbedder`（或 `bge-m3`），`VectorStore` 换成 Chroma / Milvus / Qdrant，`lexical_rerank_score` 换成 `bge-reranker`；
2. 把 `get_weather` 换成真实气象 API，`OPENAI_BASE_URL` / `OPENAI_MODEL` 指向业务使用的真实模型服务；
3. 用 LangGraph 把“检索 → 工具 → 校验 → 回答”编排成多步骤状态机，用 MCP 把外部数据源标准化成工具服务。