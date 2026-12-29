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
import random
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?86[-\s]?)?1[3-9]\d(?:[-\s]?\d{4}){2}(?!\d)")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# 18 位居民身份证号（含出生日期结构约束，降低误杀）
ID_CARD_RE = re.compile(
    r"(?<![0-9A-Za-z])(?:[1-9]\d{5}(?:18|19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx])(?![0-9A-Za-z])"
)

PII_TOKEN = "[REDACTED]"


def normalize_text(text: str) -> str:
    """NFKC 归一化 + 去 HTML 标签 + 空白折叠。"""
    out = unicodedata.normalize("NFKC", text)
    out = TAG_RE.sub(" ", out)
    out = WS_RE.sub(" ", out)
    return out.strip()


def redact_pii(text: str, mask: str = PII_TOKEN) -> tuple[str, dict[str, int]]:
    """替换身份证号、手机号与邮箱，返回 (脱敏文本, 命中计数)。"""
    text, n_id = ID_CARD_RE.subn(mask, text)
    text, n_phone = PHONE_RE.subn(mask, text)
    text, n_email = EMAIL_RE.subn(mask, text)
    return text, {"phone": n_phone, "email": n_email, "id_card": n_id}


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
    pii_id_card: int = 0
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
            "pii_id_card": self.pii_id_card,
            "output_docs": self.output_docs,
        }


def clean_documents(
    docs: Iterable[str],
    k: int = 5,
    threshold: float = 0.8,
    redact: bool = True,
    near_dedup_algo: str = "greedy",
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
            stats.pii_id_card += hits["id_card"]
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

    if near_dedup_algo == "greedy":
        kept, dropped = near_dedup(unique, k=k, threshold=threshold)
    elif near_dedup_algo == "lsh":
        kept, dropped = near_dedup_lsh(unique, k=k, threshold=threshold)
    else:
        raise ValueError("near_dedup_algo must be 'greedy' or 'lsh'")
    stats.near_duplicates = len(dropped)
    stats.dropped = dropped
    stats.output_docs = len(kept)
    return kept, stats


# --------------------------------------------------------------------------- #
# 大规模去重：MinHash + LSH 分桶（候选集检索从 O(N^2) 降到近似 O(N)）
# --------------------------------------------------------------------------- #
_MINHASH_MOD = (1 << 61) - 1


def _stable_hash64(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big") % _MINHASH_MOD


class MinHashLSH:
    """MinHash + 分带 LSH：把 Jaccard 相似度 >= threshold 的文档映射到同一桶。

    rows_per_band * bands = num_perm；collision 概率 ≈ 1 - (1 - s^rows)^bands。
    默认按 threshold 自动挑选使碰撞概率最大的因数分解。
    """

    def __init__(self, threshold: float = 0.8, num_perm: int = 64, seed: int = 0) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        if num_perm < 2:
            raise ValueError("num_perm must be >= 2")
        self.threshold = threshold
        self.num_perm = num_perm
        divs = [b for b in range(1, num_perm + 1) if num_perm % b == 0]
        self.bands = max(divs, key=lambda b: (1.0 - (1.0 - threshold ** (num_perm // b)) ** b, -b))
        self.rows = num_perm // self.bands
        rng = random.Random(seed)
        self._params = [(rng.randrange(1, _MINHASH_MOD), rng.randrange(0, _MINHASH_MOD)) for _ in range(num_perm)]
        self.buckets: list[dict[tuple[int, ...], list[int]]] = [dict() for _ in range(self.bands)]
        self._signatures: dict[int, list[int]] = {}

    def signature(self, shingle_set: set[str]) -> list[int]:
        if not shingle_set:
            return [0] * self.num_perm
        hashes = [_stable_hash64(s) for s in shingle_set]
        return [min((a * h + b) % _MINHASH_MOD for h in hashes) for a, b in self._params]

    def _band_keys(self, sig: list[int]) -> list[tuple[int, ...]]:
        return [tuple(sig[b * self.rows : (b + 1) * self.rows]) for b in range(self.bands)]

    def add(self, index: int, shingle_set: set[str]) -> None:
        sig = self.signature(shingle_set)
        self._signatures[index] = sig
        for band, key in zip(self.buckets, self._band_keys(sig)):
            band.setdefault(key, []).append(index)

    def query(self, shingle_set: set[str]) -> set[int]:
        sig = self.signature(shingle_set)
        candidates: set[int] = set()
        for band, key in zip(self.buckets, self._band_keys(sig)):
            candidates.update(band.get(key, ()))
        return candidates

    def __len__(self) -> int:
        return len(self._signatures)


def near_dedup_lsh(
    docs: list[str], k: int = 5, threshold: float = 0.8, num_perm: int = 64, seed: int = 0
) -> tuple[list[str], list[tuple[int, int, float]]]:
    """可扩展的模糊去重：用 MinHashLSH 召回候选，再对候选做精确 Jaccard 校验。

    返回格式与 ``near_dedup`` 相同：(保留文档列表, [(被丢弃下标, 相似的最早保留下标, 相似度), ...])。
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm, seed=seed)
    shingle_sets = [shingles(d, k) for d in docs]
    kept_idx: list[int] = []
    dropped: list[tuple[int, int, float]] = []
    for i, s in enumerate(shingle_sets):
        duplicate_of: tuple[int, float] | None = None
        for cand in sorted(lsh.query(s)):
            sim = jaccard(s, shingle_sets[cand])
            if sim >= threshold:
                duplicate_of = (cand, sim)
                break
        if duplicate_of is None:
            kept_idx.append(i)
            lsh.add(i, s)
        else:
            dropped.append((i, duplicate_of[0], duplicate_of[1]))
    return [docs[i] for i in kept_idx], dropped


def clean_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    text_field: str = "text",
    k: int = 5,
    threshold: float = 0.8,
    redact: bool = True,
    near_dedup_algo: str = "lsh",
    num_perm: int = 64,
    seed: int = 0,
) -> CleaningStats:
    """流式 JSONL 清洗管线：逐行读、标准化/脱敏/去重、逐行写，不在内存中保留全文。

    精确去重只保留 64-bit 哈希，模糊去重使用 MinHashLSH（默认）或 greedy。
    保留记录中的其他字段，仅把 text_field 替换为清洗后的文本。
    """
    stats = CleaningStats()
    seen_hashes: set[bytes] = set()
    if near_dedup_algo == "lsh":
        lsh: MinHashLSH | None = MinHashLSH(threshold=threshold, num_perm=num_perm, seed=seed)
        kept_shingles: list[set[str]] = []
    elif near_dedup_algo == "greedy":
        lsh = None
        kept_shingles = []
    else:
        raise ValueError("near_dedup_algo must be 'greedy' or 'lsh'")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Path(input_path).open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            stats.input_docs += 1
            raw_text = rec.get(text_field, "")
            if not isinstance(raw_text, str):
                stats.empty_after_normalize += 1
                continue
            nd = normalize_text(raw_text)
            if not nd:
                stats.empty_after_normalize += 1
                continue
            if redact:
                nd, hits = redact_pii(nd)
                stats.pii_phone += hits["phone"]
                stats.pii_email += hits["email"]
                stats.pii_id_card += hits["id_card"]
            digest = hashlib.blake2b(nd.encode("utf-8"), digest_size=8).digest()
            if digest in seen_hashes:
                stats.exact_duplicates += 1
                continue
            seen_hashes.add(digest)

            sh = shingles(nd, k)
            dup_idx: int | None = None
            dup_sim = 0.0
            if lsh is not None:
                for cand in sorted(lsh.query(sh)):
                    sim = jaccard(sh, kept_shingles[cand])
                    if sim >= threshold:
                        dup_idx, dup_sim = cand, sim
                        break
            else:
                for pos, ks in enumerate(kept_shingles):
                    sim = jaccard(sh, ks)
                    if sim >= threshold:
                        dup_idx, dup_sim = pos, sim
                        break
            if dup_idx is not None:
                stats.near_duplicates += 1
                stats.dropped.append((stats.input_docs - 1, dup_idx, dup_sim))
                continue
            kept_pos = len(kept_shingles)
            kept_shingles.append(sh)
            if lsh is not None:
                lsh.add(kept_pos, sh)
            rec[text_field] = nd
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats.output_docs += 1
    if lsh is not None:
        lsh._signatures.clear()  # 释放签名内存
    return stats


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