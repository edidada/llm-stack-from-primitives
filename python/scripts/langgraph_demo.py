"""LangGraph (LangChain) 状态机版 RAG + Agent demo（离线、无需 API Key）。

与 rag_agent.AgentLoop 的对比：AgentLoop 是“模型返回 tool_calls”驱动的 while 循环；
LangGraph 把流程显式建模为有向图（StateGraph）：

    START -> plan --(需要天气且有城市?)--> weather -> retrieve -> answer -> END
                 \\--(否则)--------------------> retrieve -> answer -> END

节点只是普通 Python 函数（读 state、返回增量），边（含条件边）描述控制流，
便于可视化、审计、加 checkpointer / human-in-the-loop。真实项目把节点里的规则换成
LLM 调用（如 ChatOpenAI + bind_tools）即可复用同一张图。

依赖：pip install "langgraph>=0.2"
用法：python scripts/langgraph_demo.py [--out-dir artifacts]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, TypedDict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langgraph.graph import END, START, StateGraph  # noqa: E402

from llm_stack.rag_agent import Document, KnowledgeBase  # noqa: E402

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

WEATHER_KEYWORDS = ("天气", "下雨", "降雨", "气温", "温度", "风力", "大风", "打药", "喷药", "喷施", "除草剂")
CITIES = ("石家庄", "北京", "上海", "合肥", "广州", "深圳", "成都")
WIND_RE = re.compile(r"风力\s*(\d+)\s*级")

QUERIES = (
    ("明天我在石家庄能给小麦喷除草剂吗？", "不建议"),
    ("明天合肥能给小麦喷除草剂吗？", "可以"),
    ("小麦除草剂喷施有哪些规范？", "未获取到实时天气信息"),
)


class RagAgentState(TypedDict, total=False):
    query: str
    need_weather: bool
    city: str
    weather: str
    refs: list[str]
    answer: str
    path: list[str]


def build_graph(kb: KnowledgeBase) -> Any:
    def plan_node(state: RagAgentState) -> dict[str, Any]:
        q = state["query"]
        return {
            "need_weather": any(k in q for k in WEATHER_KEYWORDS),
            "city": next((c for c in CITIES if c in q), ""),
            "path": state.get("path", []) + ["plan"],
        }

    def route_after_plan(state: RagAgentState) -> str:
        return "weather" if state.get("need_weather") and state.get("city") else "retrieve"

    def weather_node(state: RagAgentState) -> dict[str, Any]:
        city = state.get("city", "")
        return {
            "weather": WEATHER_DB.get(city, f"未查询到{city}的天气数据"),
            "path": state.get("path", []) + ["weather"],
        }

    def retrieve_node(state: RagAgentState) -> dict[str, Any]:
        hits = kb.retrieve(state["query"], top_k=2)
        return {
            "refs": [f"[{i}] {h.chunk.text}" for i, h in enumerate(hits, start=1)],
            "path": state.get("path", []) + ["retrieve"],
        }

    def answer_node(state: RagAgentState) -> dict[str, Any]:
        weather = state.get("weather", "")
        refs = state.get("refs", [])
        winds = [int(x) for x in WIND_RE.findall(weather)]
        has_weather = bool(weather) and any(k in weather for k in ("℃", "风力", "天气"))
        rainy = any(k in weather for k in ("雨", "雪", "大风"))
        if has_weather and (rainy or any(w >= 4 for w in winds)):
            conclusion = "不建议明天喷施除草剂——预计有降雨或较大风力，药液易漂移、易产生药害。"
        elif has_weather:
            conclusion = "天气条件基本满足，可以按规范喷施，注意避开高温和大风时段。"
        else:
            conclusion = "未获取到实时天气信息，仅根据参考资料作答，建议补充天气查询后再决定是否作业。"
        parts: list[str] = []
        if weather:
            parts.append(f"天气：{weather}")
        if refs:
            parts.append("参考资料：" + " ".join(refs))
        parts.append("结论：" + conclusion)
        return {"answer": "\n".join(parts), "path": state.get("path", []) + ["answer"]}

    graph: StateGraph = StateGraph(RagAgentState)
    graph.add_node("plan", plan_node)
    graph.add_node("weather", weather_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("answer", answer_node)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", route_after_plan, {"weather": "weather", "retrieve": "retrieve"})
    graph.add_edge("weather", "retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", END)
    return graph.compile()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "artifacts"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    kb = KnowledgeBase(embed_dim=128, chunk_size=60, overlap=10)
    kb.add_documents(CORPUS)
    app = build_graph(kb)

    runs = []
    for query, expected in QUERIES:
        result = app.invoke({"query": query, "path": []})
        answer = str(result["answer"])
        path = list(result["path"])
        print(f"[graph] q={query}")
        print(f"  path={' -> '.join(path)}")
        print(f"  conclusion={answer.splitlines()[-1]}")
        assert path[0] == "plan" and path[-1] == "answer", f"unexpected path: {path}"
        assert expected in answer, f"expected {expected!r} in answer: {answer}"
        runs.append(
            {
                "query": query,
                "path": path,
                "weather": result.get("weather", ""),
                "refs": result.get("refs", []),
                "answer": answer,
            }
        )

    assert runs[0]["path"] == ["plan", "weather", "retrieve", "answer"]
    assert runs[2]["path"] == ["plan", "retrieve", "answer"]  # 条件边：无需天气时跳过 weather 节点

    report = {"framework": "langgraph", "nodes": ["plan", "weather", "retrieve", "answer"], "runs": runs}
    report_path = out_dir / "langgraph_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[report] {report_path}")


if __name__ == "__main__":
    main()