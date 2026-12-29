"""RAG (Retrieval-Augmented Generation) + Agent (tool calling) reference implementation.

对应 docs/10-rag-agent.md。纯标准库实现，不依赖外网与 API Key，可在 CI 中完整运行：

    RAG 三段式（存 -> 查 -> 答）:
        1. 存: chunk_text 分块（带重叠） -> embed_text 特征哈希 Embedding -> VectorStore / BM25Index
        2. 查: 向量检索 + BM25 关键词检索 -> reciprocal_rank_fusion(RRF) 混合融合
              -> lexical_rerank_score 词面重排（模拟 bge-reranker 这类 cross-encoder 的候选精排）
        3. 答: build_rag_prompt 拼接带编号的证据与“仅根据参考资料回答”的约束

    Agent 四步循环:
        1. ToolRegistry.register 用 JSON Schema 写清工具说明书（docstring / 参数）
        2. 模型决策: chat(messages, tools) 返回 ModelReply(tool_calls=[...])
        3. 程序执行: ToolRegistry.execute 真正调用本地函数 / API，异常转为观察结果回灌
        4. 回灌生成: 工具结果以 role=tool 消息追加，模型给出最终答案；max_steps 为“刹车”

离线与在线:
    - RuleBasedChatModel: 确定性离线替身（无外网 / 无 API Key 时冒烟与单测使用）
    - OpenAIChatModel:    真实模型适配器（OpenAI 兼容 chat.completions，支持 tool calling）
    - OpenAIEmbedder:     真实 Embedding 适配器（OpenAI 兼容 /embeddings），传给 KnowledgeBase(embed_fn=...)
    scripts/rag_agent_demo.py --mode live 走真实模型；--mode offline 走离线替身（CI 默认）
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

# ---------------------------------------------------------------------------
# 文本特征与 Embedding（特征哈希，无外网模型）
# ---------------------------------------------------------------------------

_ASCII_WORD_RE = re.compile(r"[a-z0-9]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_WIND_RE = re.compile(r"风力\s*(\d+)\s*级")


def tokenize(text: str) -> list[str]:
    """轻量分词：英文/数字按单词小写，中文按单字 + 相邻二元组（bigram）。

    bigram 让“除草”“草剂”这类词面片段可以被 BM25 与重排器命中，
    弥补没有中文词典分词器的不足。
    """
    lowered = text.lower()
    tokens: list[str] = _ASCII_WORD_RE.findall(lowered)
    for run in _CJK_RUN_RE.findall(lowered):
        tokens.extend(run)
        tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


def cjk_bigrams(text: str) -> set[str]:
    """只取中文二元组，用于重排器的短语匹配分。"""
    out: set[str] = set()
    for run in _CJK_RUN_RE.findall(text):
        out.update(run[i : i + 2] for i in range(len(run) - 1))
    return out


def embed_text(text: str, dim: int = 256) -> list[float]:
    """特征哈希 Embedding（signed hashing trick），输出 L2 归一化向量。

    每个 token 用 blake2b 哈希到 [0, dim) 的一个桶，最高位决定符号，
    因此语义相近（词面重叠多）的文本内积更大；完全确定、无随机性。
    生产环境请换成 bge-m3 / text-embedding-3-small 等真实 Embedding 模型。
    """
    if dim <= 0:
        raise ValueError("dim must be positive")
    vec = [0.0] * dim
    for tok in tokenize(text):
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = h % dim
        sign = 1.0 if (h >> 63) & 1 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        vec = [v / norm for v in vec]
    return vec


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vectors must have the same length")
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


# ---------------------------------------------------------------------------
# RAG：分块 -> 索引 -> 混合检索 -> 重排 -> Prompt
# ---------------------------------------------------------------------------


@dataclass
class Document:
    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def chunk_text(text: str, chunk_size: int = 120, overlap: int = 24) -> list[tuple[int, int, str]]:
    """滑动窗口分块，返回 [(start, end, piece), ...]。

    经验值：每块 300~500 字、重叠 50 字左右，避免把关键上下文从中间切断。
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")
    text = text.strip()
    if not text:
        return []
    step = chunk_size - overlap
    n = len(text)
    out: list[tuple[int, int, str]] = []
    start = 0
    while start < n:
        end = min(start + chunk_size, n)
        piece = text[start:end].strip()
        if piece:
            out.append((start, end, piece))
        if end == n:
            break
        start += step
    return out


@dataclass
class IndexedChunk:
    chunk_id: str
    doc_id: str
    text: str
    start: int
    end: int
    metadata: dict[str, Any]
    embedding: list[float]
    tokens: list[str]


@dataclass
class RetrievedChunk:
    chunk: IndexedChunk
    score: float
    source: str
    rerank_score: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "source": self.chunk.metadata.get("source", ""),
            "score": round(self.score, 6),
            "rerank_score": None if self.rerank_score is None else round(self.rerank_score, 6),
            "retriever": self.source,
            "text": self.chunk.text,
        }


class VectorStore:
    """暴力余弦检索的向量库（学习中等价于 FAISS/Chroma 的最小实现）。"""

    def __init__(self) -> None:
        self.chunks: list[IndexedChunk] = []

    def add(self, chunks: Iterable[IndexedChunk]) -> None:
        self.chunks.extend(chunks)

    def __len__(self) -> int:
        return len(self.chunks)

    def search(
        self, query_embedding: Sequence[float], top_k: int = 5, filter_fn: Callable[[IndexedChunk], bool] | None = None
    ) -> list[tuple[IndexedChunk, float]]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        candidates = self.chunks if filter_fn is None else [c for c in self.chunks if filter_fn(c)]
        scored = [(c, cosine_similarity(query_embedding, c.embedding)) for c in candidates]
        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return scored[:top_k]


class BM25Index:
    """BM25 关键词检索（k1=1.5, b=0.75），擅长精确匹配产品编号、农药名称这类词。"""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be in [0, 1]")
        self.k1 = k1
        self.b = b
        self.docs: list[IndexedChunk] = []
        self._df: Counter[str] = Counter()
        self._avgdl = 0.0

    def add(self, chunks: Iterable[IndexedChunk]) -> None:
        for chunk in chunks:
            self.docs.append(chunk)
            for term in set(chunk.tokens):
                self._df[term] += 1
        total = sum(len(c.tokens) for c in self.docs)
        self._avgdl = total / len(self.docs) if self.docs else 0.0

    def __len__(self) -> int:
        return len(self.docs)

    def idf(self, term: str) -> float:
        n = len(self.docs)
        df = self._df.get(term, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def _score(self, query_tokens: Sequence[str], chunk: IndexedChunk) -> float:
        tf = Counter(chunk.tokens)
        dl = len(chunk.tokens)
        avgdl = self._avgdl if self._avgdl > 0 else 1.0
        total = 0.0
        for term in query_tokens:
            f = tf.get(term, 0)
            if f == 0:
                continue
            denom = f + self.k1 * (1.0 - self.b + self.b * dl / avgdl)
            total += self.idf(term) * f * (self.k1 + 1.0) / denom
        return total

    def search(
        self, query: str, top_k: int = 5, filter_fn: Callable[[IndexedChunk], bool] | None = None
    ) -> list[tuple[IndexedChunk, float]]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        q_tokens = tokenize(query)
        candidates = self.docs if filter_fn is None else [c for c in self.docs if filter_fn(c)]
        scored = [(c, self._score(q_tokens, c)) for c in candidates]
        scored = [item for item in scored if item[1] > 0.0]
        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return scored[:top_k]


def _build_metadata_filter(
    metadata_filter: dict[str, Any] | Callable[[dict[str, Any]], bool] | None,
) -> Callable[[IndexedChunk], bool] | None:
    """把元数据过滤条件转为 chunk 谓词：dict 表示元数据键值全等匹配，callable 接收 metadata。"""
    if metadata_filter is None:
        return None
    if callable(metadata_filter):
        return lambda chunk: bool(metadata_filter(chunk.metadata))
    if isinstance(metadata_filter, dict):
        expected = dict(metadata_filter)

        def predicate(chunk: IndexedChunk) -> bool:
            md = chunk.metadata or {}
            return all(k in md and md[k] == v for k, v in expected.items())

        return predicate
    raise ValueError("metadata_filter must be a dict or a callable or None")


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[tuple[IndexedChunk, float]]], k: int = 60
) -> list[tuple[IndexedChunk, float]]:
    """RRF 混合融合：score(d) = Σ 1 / (k + rank_i(d))，只看名次不看原始分数量纲。"""
    if k <= 0:
        raise ValueError("k must be positive")
    scores: dict[str, float] = {}
    by_id: dict[str, IndexedChunk] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, (chunk, _score) in enumerate(ranking, start=1):
            cid = chunk.chunk_id
            if cid in seen:
                continue
            seen.add(cid)
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            by_id[cid] = chunk
    fused = [(by_id[cid], s) for cid, s in scores.items()]
    fused.sort(key=lambda item: (-item[1], item[0].chunk_id))
    return fused


def lexical_rerank_score(query: str, text: str) -> float:
    """词面重排分（0~1）：0.6 × 单字/词覆盖率 + 0.4 × 中文二元组覆盖率。

    模拟 bge-reranker 这类 cross-encoder 的“候选精排”阶段：
    混合检索先召回一批候选，重排器再逐条与 query 细粒度比对。
    """
    q_tokens = set(tokenize(query))
    if not q_tokens:
        return 0.0
    d_tokens = set(tokenize(text))
    unigram_cov = len(q_tokens & d_tokens) / len(q_tokens)
    q_bi = cjk_bigrams(query)
    if q_bi:
        bigram_cov = len(q_bi & cjk_bigrams(text)) / len(q_bi)
    else:
        bigram_cov = unigram_cov
    return 0.6 * unigram_cov + 0.4 * bigram_cov


SYSTEM_PROMPT_RAG = (
    "你是一个严谨的检索增强助手。请仅根据以下参考资料回答用户问题，不要编造。"
    "如果参考资料不足以回答，请明确说明“资料不足”。回答末尾用 [编号] 标注引用来源。"
)


def build_rag_prompt(
    query: str, retrieved: Sequence[RetrievedChunk], system_prompt: str = SYSTEM_PROMPT_RAG
) -> list[dict[str, str]]:
    """把“问题 + 编号资料”拼进 Prompt，并强制“仅根据参考资料回答，不要编造”。"""
    blocks = [f"[{i}] {r.chunk.text}" for i, r in enumerate(retrieved, start=1)]
    context = "\n".join(blocks) if blocks else "（未检索到相关资料）"
    return [
        {"role": "system", "content": system_prompt + "\n\n参考资料：\n" + context},
        {"role": "user", "content": query},
    ]


class KnowledgeBase:
    """一站式 RAG 知识库：存（分块 + Embedding + BM25）与查（混合检索 + 重排）。

    embed_fn 可替换为真实 Embedding 模型（如 OpenAIEmbedder / bge-m3）；
    不传则使用离线的特征哈希 embed_text。
    """

    def __init__(
        self,
        embed_dim: int | None = None,
        chunk_size: int = 120,
        overlap: int = 24,
        embed_fn: Callable[[str], Sequence[float]] | None = None,
    ) -> None:
        if embed_dim is not None and embed_dim <= 0:
            raise ValueError("embed_dim must be positive")
        if embed_fn is None and embed_dim is None:
            embed_dim = 256
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be in [0, chunk_size)")
        self.embed_dim = embed_dim
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.embed_fn = embed_fn
        self.vector_store = VectorStore()
        self.bm25 = BM25Index()

    def __len__(self) -> int:
        return len(self.vector_store)

    def _embed(self, text: str) -> list[float]:
        if self.embed_fn is None:
            return embed_text(text, self.embed_dim or 256)
        vec = [float(v) for v in self.embed_fn(text)]
        if not vec:
            raise ValueError("embed_fn returned an empty vector")
        if self.embed_dim is None:
            self.embed_dim = len(vec)
        elif len(vec) != self.embed_dim:
            raise ValueError(f"embedding dim mismatch: expected {self.embed_dim}, got {len(vec)}")
        return vec

    def add_document(self, doc: Document) -> int:
        pieces = chunk_text(doc.text, self.chunk_size, self.overlap)
        indexed = [
            IndexedChunk(
                chunk_id=f"{doc.doc_id}#{i}",
                doc_id=doc.doc_id,
                text=piece,
                start=start,
                end=end,
                metadata=dict(doc.metadata),
                embedding=self._embed(piece),
                tokens=tokenize(piece),
            )
            for i, (start, end, piece) in enumerate(pieces)
        ]
        self.vector_store.add(indexed)
        self.bm25.add(indexed)
        return len(indexed)

    def add_documents(self, docs: Iterable[Document]) -> int:
        return sum(self.add_document(d) for d in docs)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        candidate_k: int = 8,
        use_hybrid: bool = True,
        use_rerank: bool = True,
        metadata_filter: dict[str, Any] | Callable[[dict[str, Any]], bool] | None = None,
    ) -> list[RetrievedChunk]:
        """查：元数据过滤 + 向量召回 + BM25 召回 -> RRF 融合 -> 词面重排 -> Top-k。"""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if len(self.vector_store) == 0:
            return []
        k = max(candidate_k, top_k)
        filter_fn = _build_metadata_filter(metadata_filter)
        q_emb = self._embed(query)
        vector_hits = self.vector_store.search(q_emb, top_k=k, filter_fn=filter_fn)
        if use_hybrid:
            keyword_hits = self.bm25.search(query, top_k=k, filter_fn=filter_fn)
            fused: list[tuple[IndexedChunk, float]] = reciprocal_rank_fusion([vector_hits, keyword_hits])
            source = "hybrid"
        else:
            fused = vector_hits
            source = "vector"
        candidates = [RetrievedChunk(chunk=c, score=s, source=source) for c, s in fused[:k]]
        if use_rerank:
            for cand in candidates:
                cand.rerank_score = lexical_rerank_score(query, cand.chunk.text)
                cand.source = source + "+rerank"
            candidates.sort(key=lambda r: (-(r.rerank_score or 0.0), r.chunk.chunk_id))
        return candidates[:top_k]

    # ------------------------------------------------------------------ #
    # 索引持久化（生产可替换为 FAISS/Milvus/Qdrant 等）
    # ------------------------------------------------------------------ #
    def save_index(self, path: str | Path) -> int:
        """把全部已索引 chunk（含 embedding/tokens/metadata）按 JSONL 落盘，返回写出条数。"""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with out_path.open("w", encoding="utf-8") as f:
            for chunk in self.vector_store.chunks:
                rec = {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "text": chunk.text,
                    "start": chunk.start,
                    "end": chunk.end,
                    "metadata": chunk.metadata,
                    "embedding": chunk.embedding,
                    "tokens": chunk.tokens,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
        return n

    @classmethod
    def load_index(
        cls,
        path: str | Path,
        embed_fn: Callable[[str], Sequence[float]] | None = None,
        chunk_size: int = 120,
        overlap: int = 24,
    ) -> "KnowledgeBase":
        """从 save_index 写出的 JSONL 恢复索引（不重新计算 embedding）。"""
        chunks: list[IndexedChunk] = []
        with Path(path).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                emb = [float(v) for v in rec["embedding"]]
                chunks.append(
                    IndexedChunk(
                        chunk_id=str(rec["chunk_id"]),
                        doc_id=str(rec["doc_id"]),
                        text=str(rec["text"]),
                        start=int(rec["start"]),
                        end=int(rec["end"]),
                        metadata=dict(rec.get("metadata") or {}),
                        embedding=emb,
                        tokens=list(rec.get("tokens") or tokenize(str(rec["text"]))),
                    )
                )
        embed_dim = len(chunks[0].embedding) if chunks else None
        kb = cls(embed_dim=embed_dim, chunk_size=chunk_size, overlap=overlap, embed_fn=embed_fn)
        kb.vector_store.add(chunks)
        kb.bm25.add(chunks)
        return kb


# ---------------------------------------------------------------------------
# Agent：工具注册 -> 模型决策 -> 程序执行 -> 回灌生成
# ---------------------------------------------------------------------------


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelReply:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., Any]

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """工具注册表：每个工具 = 原子函数 + 自然语言描述 + JSON Schema 参数说明。"""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        func: Callable[..., Any],
    ) -> None:
        if not name:
            raise ValueError("tool name must not be empty")
        if not callable(func):
            raise ValueError("func must be callable")
        if name in self._tools:
            raise ValueError(f"duplicate tool: {name}")
        if parameters.get("type") != "object":
            raise ValueError("parameters must be a JSON Schema with type=object")
        self._tools[name] = Tool(name=name, description=description, parameters=parameters, func=func)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def names(self) -> list[str]:
        return list(self._tools)

    def openai_tools(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]

    def execute(self, call: ToolCall) -> str:
        if call.name not in self._tools:
            raise KeyError(f"unknown tool: {call.name}")
        tool = self._tools[call.name]
        missing = [k for k in tool.parameters.get("required", []) if k not in call.arguments]
        if missing:
            raise ValueError(f"missing required arguments for {call.name}: {missing}")
        result = tool.func(**call.arguments)
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)


class RuleBasedChatModel:
    """离线确定性“模型”替身：按关键词决定调用哪些工具，再依据工具结果拼装结论。

    仅用于 CI / 单元测试（无外网、无 API Key）验证 Agent 循环与刹车机制；
    真实在线使用请替换为 OpenAIChatModel。本类不解析自然语言语义，只做关键词规则。
    """

    WEATHER_KEYWORDS = ("天气", "下雨", "降雨", "气温", "温度", "风力", "大风", "打药", "喷药", "喷施", "除草剂", "作业")
    CITY_CANDIDATES = ("石家庄", "北京", "上海", "合肥", "广州", "深圳", "成都")

    def __init__(self) -> None:
        self.name = "rule-based-mock"

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> ModelReply:
        user_text = next((str(m.get("content", "")) for m in reversed(messages) if m.get("role") == "user"), "")
        tool_names = [t["function"]["name"] for t in (tools or [])]
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        if tool_msgs:
            return ModelReply(content=self._compose(tool_msgs))

        calls: list[ToolCall] = []
        want_weather = any(k in user_text for k in self.WEATHER_KEYWORDS)
        for name in tool_names:
            if "weather" in name and want_weather:
                city = next((c for c in self.CITY_CANDIDATES if c in user_text), "石家庄")
                calls.append(
                    ToolCall(
                        id=f"call_{len(calls) + 1}_weather",
                        name=name,
                        arguments={"city": city},
                    )
                )
            elif "rag" in name:
                calls.append(
                    ToolCall(
                        id=f"call_{len(calls) + 1}_rag",
                        name=name,
                        arguments={"query": user_text},
                    )
                )
        if not calls:
            return ModelReply(content=f"（离线模型）未匹配到可用工具，原样返回问题：{user_text}")
        return ModelReply(content=None, tool_calls=calls)

    @staticmethod
    def _compose(tool_msgs: list[dict[str, Any]]) -> str:
        weather_blob = "\n".join(str(m.get("content", "")) for m in tool_msgs if "weather" in str(m.get("name", "")))
        other_blob = "\n".join(str(m.get("content", "")) for m in tool_msgs if "weather" not in str(m.get("name", "")))
        lines = ["结合查询结果："]
        for i, m in enumerate(tool_msgs, start=1):
            lines.append(f"{i}. {m.get('content', '')}")
        has_weather = bool(weather_blob) and any(k in weather_blob for k in ("℃", "风力", "天气"))
        winds = [int(x) for x in _WIND_RE.findall(weather_blob)]
        rainy = any(k in weather_blob for k in ("雨", "雪", "大风"))
        if has_weather and (rainy or any(w >= 4 for w in winds)):
            lines.append("结论：不建议明天喷施除草剂——预计有降雨或较大风力，药液易漂移、易产生药害，请等天气转好后再作业。")
        elif has_weather:
            lines.append("结论：天气条件基本满足，可以按规范喷施，注意避开高温和大风时段。")
        else:
            lines.append("结论：未获取到实时天气信息，仅根据参考资料作答，建议补充天气查询后再决定是否作业。")
        if "TOOL_ERROR" in (weather_blob + other_blob):
            lines.append("提示：部分工具调用失败，已按错误信息降级回答。")
        return "\n".join(lines)


def _parse_extra_headers(raw: str | None) -> dict[str, str]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("OPENAI_EXTRA_HEADERS must be a JSON object string") from exc
    if not isinstance(parsed, dict):
        raise ValueError("OPENAI_EXTRA_HEADERS must be a JSON object string")
    return {str(k): str(v) for k, v in parsed.items()}


def _build_openai_client(
    api_key: str,
    base_url: str | None,
    extra_headers: dict[str, str] | None,
    timeout: float | None = None,
) -> Any:
    if not api_key:
        raise ValueError("api_key must not be empty")
    try:
        from openai import OpenAI  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - CI 未安装 openai
        raise RuntimeError("pip install openai to use real model adapters") from exc
    kwargs: dict[str, Any] = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    if extra_headers:
        kwargs["default_headers"] = dict(extra_headers)
    if timeout is not None:
        kwargs["timeout"] = float(timeout)
    return OpenAI(**kwargs)


class OpenAIChatModel:
    """真实模型适配器：OpenAI 兼容 chat.completions 接口（OpenAI / DeepSeek / 通义千问 / 模型网关等）。

    需要 `pip install openai` 并配置环境变量：
        OPENAI_API_KEY        必填
        OPENAI_BASE_URL       选填，默认官方 https://api.openai.com/v1
        OPENAI_MODEL          选填，默认 gpt-4o-mini
        OPENAI_EXTRA_HEADERS  选填，JSON 对象字符串，附加到每个请求的 HTTP 头
    单元测试通过 client=... 注入假客户端，不发起网络请求。
    """

    def __init__(
        self,
        api_key: str = "",
        base_url: str | None = None,
        model: str = "gpt-4o-mini",
        extra_headers: dict[str, str] | None = None,
        client: Any | None = None,
        max_retries: int = 0,
        retry_backoff: float = 0.5,
        timeout: float | None = None,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if retry_backoff < 0:
            raise ValueError("retry_backoff must be non-negative")
        if client is not None:
            self._client = client
        else:
            self._client = _build_openai_client(api_key, base_url, extra_headers, timeout=timeout)
        self.model = model
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff

    @classmethod
    def from_env(cls) -> "OpenAIChatModel":
        return cls(
            api_key=os.environ.get("OPENAI_API_KEY", ""),
            base_url=os.environ.get("OPENAI_BASE_URL") or None,
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            extra_headers=_parse_extra_headers(os.environ.get("OPENAI_EXTRA_HEADERS")),
            max_retries=int(os.environ.get("OPENAI_MAX_RETRIES", "0")),
            timeout=float(os.environ["OPENAI_TIMEOUT"]) if os.environ.get("OPENAI_TIMEOUT") else None,
        )

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> ModelReply:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
        attempts = self.max_retries + 1
        last_exc: Exception | None = None
        resp = None
        for attempt in range(attempts):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                break
            except Exception as exc:  # noqa: BLE001 - 重试后仍失败则原样抛出最后一次异常
                last_exc = exc
                if attempt + 1 < attempts:
                    time.sleep(self.retry_backoff * (2**attempt))
        if resp is None:
            assert last_exc is not None
            raise last_exc
        msg = resp.choices[0].message
        calls: list[ToolCall] = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            if not isinstance(args, dict):
                args = {}
            calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))
        return ModelReply(content=msg.content, tool_calls=calls)


class OpenAIEmbedder:
    """真实 Embedding 适配器：OpenAI 兼容 /embeddings 接口（text-embedding-3-small / bge-m3 等）。

    环境变量：OPENAI_API_KEY、OPENAI_BASE_URL、OPENAI_EMBEDDING_MODEL、OPENAI_EXTRA_HEADERS。
    输出做 L2 归一化并带文本级缓存。单元测试通过 client=... 注入假客户端。
    """

    def __init__(
        self,
        api_key: str = "",
        base_url: str | None = None,
        model: str = "text-embedding-3-small",
        extra_headers: dict[str, str] | None = None,
        client: Any | None = None,
    ) -> None:
        if client is not None:
            self._client = client
        else:
            self._client = _build_openai_client(api_key, base_url, extra_headers)
        self.model = model
        self._cache: dict[str, list[float]] = {}

    @classmethod
    def from_env(cls) -> "OpenAIEmbedder":
        return cls(
            api_key=os.environ.get("OPENAI_API_KEY", ""),
            base_url=os.environ.get("OPENAI_BASE_URL") or None,
            model=os.environ.get("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small",
            extra_headers=_parse_extra_headers(os.environ.get("OPENAI_EXTRA_HEADERS")),
        )

    def embed(self, text: str) -> list[float]:
        if text in self._cache:
            return self._cache[text]
        resp = self._client.embeddings.create(model=self.model, input=text)
        vec = [float(v) for v in resp.data[0].embedding]
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        self._cache[text] = vec
        return vec

    def __call__(self, text: str) -> list[float]:
        return self.embed(text)


@dataclass
class AgentStep:
    step: int
    tool_calls: list[ToolCall]
    results: list[dict[str, Any]]


@dataclass
class AgentResult:
    answer: str
    steps: int
    stop_reason: str  # "final" 正常回答 | "max_steps" 触发刹车
    trace: list[AgentStep]
    messages: list[dict[str, Any]]


class AgentLoop:
    """Agent 循环：模型决策 -> 程序执行 -> 结果回灌 -> 最终回答，带 max_steps 刹车。"""

    def __init__(
        self,
        model: Any,
        tools: ToolRegistry,
        max_steps: int = 5,
        system_prompt: str | None = None,
        tool_timeout: float | None = None,
    ) -> None:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if len(tools) == 0:
            raise ValueError("tools must not be empty")
        if tool_timeout is not None and tool_timeout <= 0:
            raise ValueError("tool_timeout must be positive")
        self.model = model
        self.tools = tools
        self.max_steps = max_steps
        self.system_prompt = system_prompt or "你是一个会调用工具的助手：需要外部信息时先调用工具，再依据工具结果回答。"
        self.tool_timeout = tool_timeout

    def _execute_tool(self, call: ToolCall) -> str:
        if self.tool_timeout is None:
            return self.tools.execute(call)
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(self.tools.execute, call)
        try:
            result = future.result(timeout=self.tool_timeout)
        except FutureTimeoutError as exc:
            executor.shutdown(wait=False)
            raise TimeoutError(f"tool {call.name} timed out after {self.tool_timeout}s") from exc
        executor.shutdown(wait=False)
        return result

    def run(self, user_message: str) -> AgentResult:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_message},
        ]
        trace: list[AgentStep] = []
        for step in range(1, self.max_steps + 1):
            reply: ModelReply = self.model.chat(messages, tools=self.tools.openai_tools())
            if not reply.tool_calls:
                content = reply.content or ""
                messages.append({"role": "assistant", "content": content})
                return AgentResult(
                    answer=content, steps=step, stop_reason="final", trace=trace, messages=messages
                )
            messages.append(
                {
                    "role": "assistant",
                    "content": reply.content,
                    "tool_calls": [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {
                                "name": c.name,
                                "arguments": json.dumps(c.arguments, ensure_ascii=False),
                            },
                        }
                        for c in reply.tool_calls
                    ],
                }
            )
            step_results: list[dict[str, Any]] = []
            for call in reply.tool_calls:
                try:
                    content = self._execute_tool(call)
                    ok = True
                except Exception as exc:  # 工具异常不中断循环，作为观察结果回灌给模型
                    content = f"TOOL_ERROR: {type(exc).__name__}: {exc}"
                    ok = False
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "name": call.name, "content": content}
                )
                step_results.append(
                    {"tool_call_id": call.id, "name": call.name, "content": content, "ok": ok}
                )
            trace.append(AgentStep(step=step, tool_calls=list(reply.tool_calls), results=step_results))

        fallback = f"已达到最大工具调用步数（max_steps={self.max_steps}），停止继续调用工具。"
        messages.append({"role": "assistant", "content": fallback})
        return AgentResult(
            answer=fallback, steps=self.max_steps, stop_reason="max_steps", trace=trace, messages=messages
        )