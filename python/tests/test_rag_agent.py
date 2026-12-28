from types import SimpleNamespace

import pytest

from llm_stack.rag_agent import (
    AgentLoop,
    Document,
    KnowledgeBase,
    ModelReply,
    OpenAIChatModel,
    OpenAIEmbedder,
    RuleBasedChatModel,
    ToolCall,
    ToolRegistry,
    build_rag_prompt,
    chunk_text,
    cosine_similarity,
    embed_text,
    lexical_rerank_score,
    reciprocal_rank_fusion,
    tokenize,
)

DOCS = [
    Document(
        doc_id="agri-spray",
        text="《农技手册·小麦除草剂使用规范》：风力大于3级或未来6小时内有雨时，严禁喷施除草剂与杀菌剂，以免产生药害或漂移。",
        metadata={"source": "农技手册"},
    ),
    Document(
        doc_id="wheat-fert",
        text="《小麦施肥指南》：返青期每亩追施尿素10-15公斤，结合浇水进行。",
        metadata={"source": "施肥指南"},
    ),
    Document(
        doc_id="bank",
        text="《银行理财产品风险提示》：理财产品不等于存款，收益与风险由投资者承担。",
        metadata={"source": "理财手册"},
    ),
]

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


def _kb() -> KnowledgeBase:
    kb = KnowledgeBase(embed_dim=128, chunk_size=60, overlap=10)
    kb.add_documents(DOCS)
    return kb


class ScriptedModel:
    """按脚本依次返回回复的假模型，用于精确控制 Agent 循环的每一步。"""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen_tools = []

    def chat(self, messages, tools=None):
        self.seen_tools.append([t["function"]["name"] for t in (tools or [])])
        if not self.replies:
            raise AssertionError("scripted model exhausted")
        return self.replies.pop(0)


# ----------------------------- RAG 部分 -----------------------------


def test_chunk_text_covers_and_overlaps():
    text = "".join(str(i % 10) for i in range(50))
    chunks = chunk_text(text, chunk_size=20, overlap=5)
    assert chunks[0] == (0, 20, text[0:20])
    assert chunks[1][0] == 15
    assert chunks[-1][1] == 50
    assert all(end - start <= 20 for start, end, _ in chunks)


def test_chunk_text_invalid_and_empty():
    assert chunk_text("   ") == []
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, overlap=10)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, overlap=-1)


def test_tokenize_mixes_words_and_cjk_bigrams():
    toks = tokenize("GPT-4 小麦除草剂 BPE!")
    assert "gpt" in toks and "4" in toks and "bpe" in toks
    assert "小" in toks and "小麦" in toks and "除草" in toks


def test_embed_text_deterministic_and_normalized():
    a = embed_text("小麦除草剂规范", dim=128)
    b = embed_text("小麦除草剂规范", dim=128)
    assert a == b and len(a) == 128
    assert sum(x * x for x in a) == pytest.approx(1.0)
    assert cosine_similarity(a, b) == pytest.approx(1.0)
    c = embed_text("银行理财产品", dim=128)
    assert cosine_similarity(a, c) < 0.5
    with pytest.raises(ValueError):
        embed_text("x", dim=0)


def test_knowledge_base_retrieves_relevant_chunk_with_rerank():
    kb = _kb()
    assert len(kb) == 3
    hits = kb.retrieve("风力大于3级能喷除草剂吗", top_k=2, use_hybrid=True, use_rerank=True)
    assert hits and hits[0].chunk.doc_id == "agri-spray"
    assert hits[0].source == "hybrid+rerank"
    assert hits[0].rerank_score is not None
    assert "chunk_id" in hits[0].as_dict()


def test_bm25_finds_exact_keyword_and_hybrid_fuses():
    kb = _kb()
    vector_only = kb.retrieve("尿素", top_k=2, use_hybrid=False, use_rerank=False)
    assert vector_only and vector_only[0].source == "vector"
    hybrid = kb.retrieve("尿素", top_k=2, use_hybrid=True, use_rerank=False)
    assert hybrid[0].chunk.doc_id == "wheat-fert"
    assert hybrid[0].source == "hybrid"
    assert kb.retrieve("", top_k=1) or True  # 空查询不报错
    assert KnowledgeBase().retrieve("任意问题") == []


def test_reciprocal_rank_fusion_rewards_consensus():
    kb = _kb()
    a, b, c = kb.vector_store.chunks
    fused = reciprocal_rank_fusion([[(a, 0.9), (b, 0.5)], [(b, 3.0), (c, 1.0)]], k=60)
    scores = {ch.chunk_id: s for ch, s in fused}
    assert fused[0][0].chunk_id == b.chunk_id
    assert scores[b.chunk_id] == pytest.approx(1 / 62 + 1 / 61)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], k=0)


def test_lexical_rerank_prefers_phrase_overlap():
    hi = lexical_rerank_score("喷除草剂", "严禁喷施除草剂与杀菌剂")
    lo = lexical_rerank_score("喷除草剂", "理财产品不等于存款")
    assert hi > lo
    assert lexical_rerank_score("", "任意文本") == 0.0


def test_build_rag_prompt_contains_numbered_context_and_guardrail():
    kb = _kb()
    hits = kb.retrieve("除草剂 风力", top_k=2)
    messages = build_rag_prompt("风力大能打药吗", hits)
    assert messages[0]["role"] == "system" and messages[1]["role"] == "user"
    assert "仅根据" in messages[0]["content"]
    assert "[1]" in messages[0]["content"]
    empty = build_rag_prompt("q", [])
    assert "未检索到相关资料" in empty[0]["content"]


# ----------------------------- Agent 部分 -----------------------------


def test_tool_registry_schema_and_validation():
    reg = ToolRegistry()
    reg.register("get_weather", "查询指定城市明天的实时天气预报", WEATHER_PARAMS, lambda city: f"{city}:晴")
    schema = reg.openai_tools()[0]
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "get_weather"
    assert schema["function"]["parameters"]["required"] == ["city"]
    assert "get_weather" in reg and len(reg) == 1
    assert reg.execute(ToolCall(id="c1", name="get_weather", arguments={"city": "合肥"})) == "合肥:晴"
    with pytest.raises(ValueError):
        reg.register("get_weather", "重复注册", WEATHER_PARAMS, lambda city: city)
    with pytest.raises(ValueError):
        reg.register("bad", "bad schema", {"type": "array"}, lambda: "x")
    with pytest.raises(ValueError):
        reg.register("", "空名字", WEATHER_PARAMS, lambda city: city)
    with pytest.raises(ValueError):
        reg.execute(ToolCall(id="c2", name="get_weather", arguments={}))
    with pytest.raises(KeyError):
        reg.execute(ToolCall(id="c3", name="unknown_tool", arguments={}))


def test_agent_loop_runs_tool_then_final_answer():
    calls = []

    def get_weather(city: str) -> str:
        calls.append(city)
        return f"{city}明天：中雨，风力6级，温度18℃"

    reg = ToolRegistry()
    reg.register("get_weather", "查询指定城市明天的实时天气预报", WEATHER_PARAMS, get_weather)
    model = ScriptedModel(
        [
            ModelReply(tool_calls=[ToolCall(id="call_1", name="get_weather", arguments={"city": "石家庄"})]),
            ModelReply(content="不建议打药：有中雨、风力6级。"),
        ]
    )
    result = AgentLoop(model, reg, max_steps=5).run("明天石家庄能打除草剂吗？")
    assert result.stop_reason == "final" and result.steps == 2
    assert calls == ["石家庄"]
    assert result.trace[0].results[0]["ok"] is True and "中雨" in result.trace[0].results[0]["content"]
    assert result.answer.startswith("不建议")
    tool_msgs = [m for m in result.messages if m["role"] == "tool"]
    assert tool_msgs[0]["tool_call_id"] == "call_1" and tool_msgs[0]["name"] == "get_weather"
    assert model.seen_tools[0] == ["get_weather"]


def test_agent_loop_stops_at_max_steps():
    calls = []

    def get_weather(city: str) -> str:
        calls.append(city)
        return f"{city}明天：晴"

    reg = ToolRegistry()
    reg.register("get_weather", "天气", WEATHER_PARAMS, get_weather)
    looping = ModelReply(tool_calls=[ToolCall(id="c", name="get_weather", arguments={"city": "合肥"})])
    model = ScriptedModel([looping, looping])
    result = AgentLoop(model, reg, max_steps=2).run("一直查天气")
    assert result.stop_reason == "max_steps" and result.steps == 2
    assert len(calls) == 2
    assert "max_steps" in result.answer
    assert len(result.trace) == 2


def test_agent_loop_turns_tool_error_into_observation():
    def boom(city: str) -> str:
        raise RuntimeError("weather api down")

    reg = ToolRegistry()
    reg.register("get_weather", "天气", WEATHER_PARAMS, boom)
    model = ScriptedModel(
        [
            ModelReply(tool_calls=[ToolCall(id="c1", name="get_weather", arguments={"city": "北京"})]),
            ModelReply(content="天气服务暂不可用，请稍后再试。"),
        ]
    )
    result = AgentLoop(model, reg, max_steps=3).run("北京明天天气？")
    assert result.stop_reason == "final"
    obs = result.trace[0].results[0]
    assert obs["ok"] is False and "TOOL_ERROR" in obs["content"] and "weather api down" in obs["content"]


def test_agent_loop_argument_validation():
    reg = ToolRegistry()
    reg.register("get_weather", "天气", WEATHER_PARAMS, lambda city: city)
    with pytest.raises(ValueError):
        AgentLoop(RuleBasedChatModel(), reg, max_steps=0)
    with pytest.raises(ValueError):
        AgentLoop(RuleBasedChatModel(), ToolRegistry())


def _demo_registry(kb: KnowledgeBase, weather_line: str) -> ToolRegistry:
    reg = ToolRegistry()

    def get_weather(city: str) -> str:
        return weather_line.format(city=city)

    def search_agri_rag(query: str) -> str:
        hits = kb.retrieve(query, top_k=2)
        if not hits:
            return "未检索到相关资料"
        return " ".join(f"[{i}] {h.chunk.text}" for i, h in enumerate(hits, start=1))

    reg.register("get_weather", "查询指定城市明天的实时天气预报", WEATHER_PARAMS, get_weather)
    reg.register("search_agri_rag", "检索农业种植、病虫害防治与打药规范知识库", RAG_PARAMS, search_agri_rag)
    return reg


def test_rule_based_model_end_to_end_offline_blocks_spraying():
    kb = _kb()
    reg = _demo_registry(kb, "{city}明天：中雨，风力6级，温度18℃")
    result = AgentLoop(RuleBasedChatModel(), reg, max_steps=5).run("明天我在石家庄能给小麦喷除草剂吗？")
    assert result.stop_reason == "final"
    names = [r["name"] for r in result.trace[0].results]
    assert names == ["get_weather", "search_agri_rag"]
    assert all(r["ok"] for r in result.trace[0].results)
    assert "不建议" in result.answer and "中雨" in result.answer


def test_rule_based_model_end_to_end_offline_allows_good_weather():
    kb = _kb()
    reg = _demo_registry(kb, "{city}明天：晴，风力2级，温度22℃")
    result = AgentLoop(RuleBasedChatModel(), reg, max_steps=5).run("明天石家庄能喷除草剂吗？")
    assert result.stop_reason == "final"
    assert "可以" in result.answer


def test_rule_based_model_without_weather_does_not_guess():
    kb = _kb()
    reg = _demo_registry(kb, "{city}明天：数据缺失")
    result = AgentLoop(RuleBasedChatModel(), reg, max_steps=5).run("小麦什么时候施肥？")
    assert result.stop_reason == "final"
    assert "未获取到实时天气信息" in result.answer


def test_openai_adapter_rejects_empty_key():
    with pytest.raises(ValueError):
        OpenAIChatModel(api_key="")


# ----------------------------- 真实模型适配器（注入假客户端，不联网） -----------------------------


class _FakeEmbeddingsClient:
    """模拟 openai SDK 的 embeddings.create，不发起网络请求。"""

    def __init__(self):
        self.calls = []
        self.embeddings = SimpleNamespace(create=self._create)

    def _create(self, model, input):
        self.calls.append((model, input))
        vec = [1.0, 0.2] if ("除草剂" in input or "小麦" in input) else [0.1, 1.0]
        return SimpleNamespace(data=[SimpleNamespace(embedding=vec)])


class _FakeChatClient:
    """模拟 openai SDK 的 chat.completions.create。"""

    def __init__(self, message):
        self.kwargs = None
        self._message = message
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(choices=[SimpleNamespace(message=self._message)])


def test_openai_embedder_normalizes_and_caches():
    client = _FakeEmbeddingsClient()
    emb = OpenAIEmbedder(client=client, model="text-embedding-3-small")
    v1 = emb.embed("小麦除草剂")
    v2 = emb.embed("小麦除草剂")
    assert v1 == v2 and len(client.calls) == 1  # 第二次命中缓存
    assert sum(x * x for x in v1) == pytest.approx(1.0)
    v3 = emb("银行理财")
    assert cosine_similarity(v1, v3) < 0.9
    with pytest.raises(ValueError):
        OpenAIEmbedder(api_key="")


def test_knowledge_base_with_custom_embed_fn():
    client = _FakeEmbeddingsClient()
    embedder = OpenAIEmbedder(client=client)
    kb = KnowledgeBase(chunk_size=60, overlap=10, embed_fn=embedder.embed)
    kb.add_documents(DOCS)
    assert kb.embed_dim == 2  # 由真实 Embedding 维度自动推断
    hits = kb.retrieve("小麦除草剂", top_k=2, use_hybrid=False, use_rerank=False)
    assert hits[0].chunk.doc_id == "agri-spray"
    with pytest.raises(ValueError):
        KnowledgeBase(embed_dim=3, embed_fn=embedder.embed).add_document(DOCS[0])


def test_openai_chat_model_converts_tool_calls():
    msg = SimpleNamespace(
        content=None,
        tool_calls=[
            SimpleNamespace(
                id="call_9", function=SimpleNamespace(name="get_weather", arguments='{"city": "合肥"}')
            )
        ],
    )
    client = _FakeChatClient(msg)
    model = OpenAIChatModel(client=client, model="gpt-test")
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "d", "parameters": WEATHER_PARAMS}}]
    reply = model.chat([{"role": "user", "content": "合肥天气"}], tools=tools)
    assert reply.content is None and len(reply.tool_calls) == 1
    tc = reply.tool_calls[0]
    assert (tc.id, tc.name, tc.arguments) == ("call_9", "get_weather", {"city": "合肥"})
    assert client.kwargs["model"] == "gpt-test" and client.kwargs["tools"] == tools


def test_openai_chat_model_handles_bad_arguments_json():
    msg = SimpleNamespace(
        content="hello",
        tool_calls=[SimpleNamespace(id="c1", function=SimpleNamespace(name="get_weather", arguments="not json"))],
    )
    model = OpenAIChatModel(client=_FakeChatClient(msg))
    reply = model.chat([{"role": "user", "content": "x"}])
    assert reply.content == "hello" and reply.tool_calls[0].arguments == {}