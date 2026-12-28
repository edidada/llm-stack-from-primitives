"""MCP stdio server：把 RAG + Agent 工具暴露成标准 MCP 工具，供任意 MCP 客户端调用。

启动（客户端负责拉起本进程，通过 stdin/stdout 交换 newline-delimited JSON-RPC 2.0）:
    python scripts/mcp_rag_server.py

支持的 MCP 方法：
    initialize / notifications/initialized / ping / tools/list / tools/call
暴露的工具：
    get_weather(city)        查询城市明天的天气预报（示例数据）
    search_agri_rag(query)   检索农技知识库（分块 + 特征哈希 Embedding + BM25 + RRF + 词面重排）

在 Claude Desktop / Cursor / 支持 MCP 的 Agent 平台中配置（示例）：
    command: python
    args: ["<repo>/python/scripts/mcp_rag_server.py"]
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_stack.mcp_stdio import McpServer, serve_stdio  # noqa: E402
from llm_stack.rag_agent import Document, KnowledgeBase, ToolRegistry  # noqa: E402

CORPUS = [
    Document(
        doc_id="agri-spray",
        text="《农技手册·小麦除草剂使用规范》：风力大于3级或未来6小时内有雨时，严禁喷施除草剂与杀菌剂，以免产生药害或漂移。适宜作业条件为晴天、风力1-2级、气温10-25℃。",
        metadata={"source": "农技手册"},
    ),
    Document(
        doc_id="wheat-fert",
        text="《小麦施肥指南》：返青期每亩追施尿素10-15公斤，结合浇水进行；拔节期视苗情补施氮肥。",
        metadata={"source": "施肥指南"},
    ),
    Document(
        doc_id="pesticide-mix",
        text="《农药混配注意》：除草剂与有机磷类杀虫剂不可随意混配，混配前需查询兼容性表并小范围试喷。",
        metadata={"source": "植保手册"},
    ),
]

WEATHER_DB = {
    "石家庄": "石家庄明天：中雨，风力6级，温度18℃",
    "合肥": "合肥明天：晴，风力2级，温度22℃",
}

WEATHER_PARAMS = {
    "type": "object",
    "properties": {"city": {"type": "string", "description": "城市名"}},
    "required": ["city"],
}

RAG_PARAMS = {
    "type": "object",
    "properties": {"query": {"type": "string", "description": "检索关键词"}},
    "required": ["query"],
}


def build_registry() -> ToolRegistry:
    kb = KnowledgeBase(embed_dim=128, chunk_size=60, overlap=10)
    kb.add_documents(CORPUS)

    def get_weather(city: str) -> str:
        return WEATHER_DB.get(city, f"未查询到{city}的天气数据")

    def search_agri_rag(query: str) -> str:
        hits = kb.retrieve(query, top_k=2)
        if not hits:
            return "未检索到相关资料"
        return " ".join(f"[{i}] {h.chunk.text}" for i, h in enumerate(hits, start=1))

    reg = ToolRegistry()
    reg.register("get_weather", "查询指定城市明天的实时天气预报", WEATHER_PARAMS, get_weather)
    reg.register("search_agri_rag", "检索农业种植、病虫害防治与打药规范知识库", RAG_PARAMS, search_agri_rag)
    return reg


def main() -> int:
    serve_stdio(McpServer(build_registry()), sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())