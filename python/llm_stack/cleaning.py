"""Pretraining data cleaning pipeline (stdlib only).

对应 docs/06-data-cleaning.md。核心变换：
    1. 格式标准化: NFKC、去 HTML 标签/导航栏残留、空白折叠
    2. 精确去重: SHA-256 hash
    3. 模糊去重: 字符 k-gram shingle + Jaccard 相似度贪心聚类，阈值经验值 0.8-0.85
       （低于 0.7 容易误杀“不同媒体报道同一事件”这类相似但不同的文本）
    4. PII 检测与脱敏: 手机号（允许空格/横线/带 +86）、邮箱
    5. JSONL 流式读写
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?86[-\s]?)?1[3-9]\d(?:[-\s]?\d{4}){2}(?!\d)")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

PII_TOKEN = "[REDACTED]"


def normalize_text(text: str) -> str:
    """NFKC 归一化 + 去 HTML 标签 + 空白折叠。"""
    out = unicodedata.normalize("NFKC", text)
    out = TAG_RE.sub(" ", out)
    out = WS_RE.sub(" ", out)
    return out.strip()


def redact_pii(text: str, mask: str = PII_TOKEN) -> tuple[str, dict[str, int]]:
    """替换手机号与邮箱，返回 (脱敏文本, 命中计数)。"""
    text, n_phone = PHONE_RE.subn(mask, text)
    text, n_email = EMAIL_RE.subn(mask, text)
    return text, {"phone": n_phone, "email": n_email}


def exact_dedup(docs: Iterable[str]) -> tuple[list[str], int]:
    """按规范化文本的 SHA-256 精确去重，保持首次出现顺序。返回 (保留文档, 去重条数)。"""
    docs = list(docs)
    seen: set[str] = set()
    kept: list[str] = []
    for doc in docs:
        h = hashlib.sha256(doc.encode("utf-8")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        kept.append(doc)
    return kept, len(docs) - len(kept)


def shingles(text: str, k: int = 5) -> set[str]:
    if k <= 0:
        raise ValueError("k must be positive")
    if len(text) <= k:
        return {text} if text else set()
    return {text[i : i + k] for i in range(len(text) - k + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def near_dedup(
    docs: list[str], k: int = 5, threshold: float = 0.8
) -> tuple[list[str], list[tuple[int, int, float]]]:
    """贪心模糊去重：若与任一已保留文档的 Jaccard 相似度 >= threshold，则丢弃。

    返回 (保留文档列表, [(被丢弃下标, 相似的最早保留下标, 相似度), ...])。
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    shingle_sets = [shingles(d, k) for d in docs]
    kept_idx: list[int] = []
    kept_sets: list[set[str]] = []
    dropped: list[tuple[int, int, float]] = []
    for i, s in enumerate(shingle_sets):
        duplicate_of: tuple[int, float] | None = None
        for pos, ks in zip(kept_idx, kept_sets):
            sim = jaccard(s, ks)
            if sim >= threshold:
                duplicate_of = (pos, sim)
                break
        if duplicate_of is None:
            kept_idx.append(i)
            kept_sets.append(s)
        else:
            dropped.append((i, duplicate_of[0], duplicate_of[1]))
    return [docs[i] for i in kept_idx], dropped


@dataclass
class CleaningStats:
    input_docs: int = 0
    empty_after_normalize: int = 0
    exact_duplicates: int = 0
    near_duplicates: int = 0
    pii_phone: int = 0
    pii_email: int = 0
    output_docs: int = 0
    dropped: list[tuple[int, int, float]] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "input_docs": self.input_docs,
            "empty_after_normalize": self.empty_after_normalize,
            "exact_duplicates": self.exact_duplicates,
            "near_duplicates": self.near_duplicates,
            "pii_phone": self.pii_phone,
            "pii_email": self.pii_email,
            "output_docs": self.output_docs,
        }


def clean_documents(
    docs: Iterable[str], k: int = 5, threshold: float = 0.8, redact: bool = True
) -> tuple[list[str], CleaningStats]:
    docs = list(docs)
    stats = CleaningStats(input_docs=len(docs))

    normalized: list[str] = []
    for d in docs:
        nd = normalize_text(d)
        if not nd:
            stats.empty_after_normalize += 1
            continue
        if redact:
            nd, hits = redact_pii(nd)
            stats.pii_phone += hits["phone"]
            stats.pii_email += hits["email"]
        normalized.append(nd)

    # 精确去重
    seen: set[str] = set()
    unique: list[str] = []
    for d in normalized:
        h = hashlib.sha256(d.encode("utf-8")).hexdigest()
        if h in seen:
            stats.exact_duplicates += 1
            continue
        seen.add(h)
        unique.append(d)

    kept, dropped = near_dedup(unique, k=k, threshold=threshold)
    stats.near_duplicates = len(dropped)
    stats.dropped = dropped
    stats.output_docs = len(kept)
    return kept, stats


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(records: Iterable[dict], path: str | Path) -> int:
    n = 0
    with Path(path).open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n