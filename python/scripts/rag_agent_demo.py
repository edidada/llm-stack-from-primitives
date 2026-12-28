"""RAG + Agent 端到端 demo（支持真实模型 / 离线替身两种模式）。

模式（--mode）:
    auto     默认：检测到 OPENAI_API_KEY 走 live（真实模型），否则走 offline（离线替身）
    live     真实模型：OpenAIChatModel（OpenAI 兼容 chat.completions + tool calling）
             可选真实 Embedding：设置 OPENAI_EMBEDDING_MODEL 后使用 OpenAIEmbedder（/embeddings）
    offline  离线替身：RuleBasedChatModel + 特征哈希 Embedding，无外网 / 无 API Key，CI 使用

环境变量（live）:
    OPENAI_API_KEY         API Key
    OPENAI_BASE_URL        可选，如 https://api.openai.com/v1 或任意 OpenAI 兼容网关
    OPENAI_MODEL           可选，默认 gpt-4o-mini
    OPENAI_EMBEDDING_MODEL 可选，留空则检索仍用特征哈希 Embedding
    OPENAI_EXTRA_HEADERS   可选，JSON 对象字符串，附加 HTTP 头

流程与 docs/10-rag-agent.md 一一对应：
    1. 存：农技手册语料分块（chunk_size=60, overlap=10）-> Embedding + BM25 索引
    2. 查：向量检索 vs 混合检索（RRF）+ 词面重排，打印 Top-k 命中
    3. 答：拼接“仅根据参考资料回答”的 Prompt
    4. Agent：注册 get_weather / search_agri_rag 两个工具，跑通
       tool_calls -> 程序执行 -> 结果回灌 -> 最终回答
    5. 产出 artifacts/rag_agent_report.json 供审计

用法:
    python scripts/rag_agent_demo.py --mode offline --out-dir artifacts
    OPENAI_API_KEY=... OPENAI_MODEL=deepseek-chat python scripts/rag_agent_demo.py --mode live
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_stack.rag_agent import (  # noqa: E402
    AgentLoop,
    Document,
    KnowledgeBase,
    OpenAIChatModel,
    OpenAIEmbedder,
    RuleBasedChatModel,
    ToolRegistry,
    build_rag_prompt,
)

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
    Document(
        doc_id="bank-wealth",
        text="《银行理财产品风险提示》：理财产品不等于存款，收益与风险由投资者承担，购买前请阅读产品说明书。",
        metadata={"source": "理财手册"},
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

QUERIES = ("明天我在石家庄能给小麦喷除草剂吗？", "明天合肥能给小麦喷除草剂吗？")


def build_tools(kb: KnowledgeBase) -> ToolRegistry:
    reg = ToolRegistry()

    def get_weather(city: str) -> str:
        # 真实场景替换为 requests.get(气象 API)；此处为可离线复现的固定数据
        return WEATHER_DB.get(city, f"未查询到{city}的天气数据")

    def search_agri_rag(query: str) -> str:
        hits = kb.retrieve(query, top_k=2)
        if not hits:
            return "未检索到相关资料"
        return " ".join(f"[{i}] {h.chunk.text}" for i, h in enumerate(hits, start=1))

    reg.register("get_weather", "查询指定城市明天的实时天气预报", WEATHER_PARAMS, get_weather)
    reg.register("search_agri_rag", "检索农业种植、病虫害防治与打药规范知识库", RAG_PARAMS, search_agri_rag)
    return reg


def resolve_mode(requested: str) -> str:
    if requested not in ("auto", "offline", "live"):
        raise SystemExit(f"unknown --mode: {requested} (expected auto|offline|live)")
    if requested == "auto":
        return "live" if os.environ.get("OPENAI_API_KEY") else "offline"
    return requested


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("auto", "offline", "live"), default="auto")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "artifacts"))
    args = parser.parse_args()

    mode = resolve_mode(args.mode)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 选择模型与 Embedding
    if mode == "live":
        model = OpenAIChatModel.from_env()
        model_desc = f"openai-compatible:{model.model}"
        if os.environ.get("OPENAI_EMBEDDING_MODEL"):
            embedder = OpenAIEmbedder.from_env()
            kb = KnowledgeBase(chunk_size=60, overlap=10, embed_fn=embedder)
            embed_desc = f"openai-compatible:{embedder.model}"
        else:
            kb = KnowledgeBase(embed_dim=128, chunk_size=60, overlap=10)
            embed_desc = "hash-128"
    else:
        model = RuleBasedChatModel()
        model_desc = "rule-based-mock"
        kb = KnowledgeBase(embed_dim=128, chunk_size=60, overlap=10)
        embed_desc = "hash-128"
    print(f"[mode] {mode} chat_model={model_desc} embedding={embed_desc}")

    # 1. 存：分块 + Embedding + BM25
    n_chunks = kb.add_documents(CORPUS)
    print(
        f"[index] docs={len(CORPUS)} chunks={n_chunks} embed_dim={kb.embed_dim} "
        f"chunk_size={kb.chunk_size} overlap={kb.overlap}"
    )

    # 2. 查：向量检索 vs 混合检索 + 重排
    query = QUERIES[0]
    baseline = kb.retrieve(query, top_k=3, use_hybrid=False, use_rerank=False)
    hits = kb.retrieve(query, top_k=3, use_hybrid=True, use_rerank=True)
    print(f"[retrieve] vector-only top1={baseline[0].chunk.chunk_id if baseline else None}")
    for h in hits:
        rr = "n/a" if h.rerank_score is None else f"{h.rerank_score:.4f}"
        print(f"  - {h.chunk.chunk_id} rrf={h.score:.4f} rerank={rr} source={h.source}")

    # 3. 答：编号证据 + “仅根据参考资料回答”约束
    prompt = build_rag_prompt(query, hits[:2])
    print(f"[prompt] system_chars={len(prompt[0]['content'])} user={prompt[1]['content']}")

    # 4. Agent：工具注册 -> 模型决策 -> 程序执行 -> 结果回灌 -> 最终回答
    tools = build_tools(kb)
    print(f"[tools] {tools.names()}")
    max_steps = 6 if mode == "live" else 5
    runs = []
    for q in QUERIES:
        result = AgentLoop(model, tools, max_steps=max_steps).run(q)
        called = [r["name"] for step in result.trace for r in step.results]
        print(f"[agent] q={q}")
        print(f"  steps={result.steps} stop_reason={result.stop_reason} tools={called}")
        print(f"  answer={result.answer}")
        assert result.stop_reason == "final", f"agent did not finish: {result.stop_reason}"
        assert called, "agent did not call any tool"
        assert result.answer.strip(), "agent returned an empty answer"
        if mode == "offline":
            # 离线替身输出确定，可直接断言结论方向
            expected = "不建议" if q == QUERIES[0] else "可以"
            assert expected in result.answer, f"unexpected offline answer: {result.answer}"
        runs.append(
            {
                "query": q,
                "steps": result.steps,
                "stop_reason": result.stop_reason,
                "tool_calls": [
                    {
                        "step": s.step,
                        "calls": [
                            {"id": c.id, "name": c.name, "arguments": c.arguments} for c in s.tool_calls
                        ],
                        "results": s.results,
                    }
                    for s in result.trace
                ],
                "answer": result.answer,
            }
        )

    # 5. 落盘可审计报告
    report = {
        "mode": mode,
        "chat_model": model_desc,
        "embedding": embed_desc,
        "index": {
            "docs": len(CORPUS),
            "chunks": n_chunks,
            "embed_dim": kb.embed_dim,
            "chunk_size": kb.chunk_size,
            "overlap": kb.overlap,
        },
        "retrieval": {
            "query": query,
            "vector_only_top1": baseline[0].chunk.chunk_id if baseline else None,
            "hybrid_rerank_top_k": [h.as_dict() for h in hits],
        },
        "agent_runs": runs,
    }
    report_path = out_dir / "rag_agent_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[report] {report_path}")


if __name__ == "__main__":
    main()