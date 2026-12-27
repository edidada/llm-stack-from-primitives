"""Byte-level BPE tokenizer implemented from scratch (standard library only).

核心流程（对应 docs/01-tokenizer.md）:
    1. 归一化（NFKC / 小写化 / 去重音，可选）
    2. 预分词（GPT-2 风格正则，防止 BPE 跨词边界合并）
    3. 从 256 个字节基础词表出发，迭代合并最高频相邻 pair
    4. 特殊 token（<BOS> / <EOS> / <PAD>）固定 ID，不参与 BPE 合并

字节级回退保证任何输入（emoji、CJK、二进制）都不会产生 unknown token。
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

# GPT-2 的预分词正则。Python 的 re 不支持 \p{L}，这里使用等价的 ASCII 近似；
# 非 ASCII 字符（CJK、emoji 等）会落入 `` ?[^\sA-Za-z0-9]+`` 分支被整块切出。
GPT2_PRETOKENIZE_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)

BASE_VOCAB_SIZE = 256


class ByteBPETokenizer:
    """A minimal, dependency-free byte-level BPE tokenizer."""

    def __init__(
        self,
        vocab_size: int = 320,
        special_tokens: Sequence[str] = ("<BOS>", "<EOS>", "<PAD>"),
    ) -> None:
        self.special_tokens: tuple[str, ...] = tuple(special_tokens)
        self.vocab_size = vocab_size
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(BASE_VOCAB_SIZE)}
        self.special_to_id: dict[str, int] = {}
        self._init_specials()

    # ------------------------------------------------------------------ #
    # 词表管理
    # ------------------------------------------------------------------ #
    def _init_specials(self) -> None:
        for offset, tok in enumerate(self.special_tokens):
            tid = BASE_VOCAB_SIZE + offset
            self.special_to_id[tok] = tid
            self.vocab[tid] = tok.encode("utf-8")

    @property
    def n_base_tokens(self) -> int:
        return BASE_VOCAB_SIZE + len(self.special_tokens)

    @property
    def bos_id(self) -> int:
        return self.special_to_id.get("<BOS>", -1)

    @property
    def eos_id(self) -> int:
        return self.special_to_id.get("<EOS>", -1)

    @property
    def pad_id(self) -> int:
        return self.special_to_id.get("<PAD>", -1)

    # ------------------------------------------------------------------ #
    # 训练
    # ------------------------------------------------------------------ #
    def train(self, texts: str | Iterable[str], vocab_size: int | None = None) -> "ByteBPETokenizer":
        target = vocab_size if vocab_size is not None else self.vocab_size
        if isinstance(texts, str):
            texts = [texts]

        word_freqs: Counter[tuple[int, ...]] = Counter()
        for text in texts:
            for piece in GPT2_PRETOKENIZE_PATTERN.findall(text):
                ids = tuple(piece.encode("utf-8"))  # 字节值 0..255 即基础 token id
                word_freqs[ids] += 1

        words: list[tuple[tuple[int, ...], int]] = list(word_freqs.items())
        num_merges = max(0, target - self.n_base_tokens)

        for _ in range(num_merges):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for word, freq in words:
                for a, b in zip(word, word[1:]):
                    pair_counts[(a, b)] += freq
            if not pair_counts:
                break
            # 频率最高者优先；并列时按 (a, b) 字典序取较小者，保证确定性
            best_pair, best_count = max(
                pair_counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1])
            )
            if best_count < 2:
                break  # 没有可复用的 pair，停止合并
            new_id = self.n_base_tokens + len(self.merges)
            a, b = best_pair
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
            words = [(self._apply_merge(word, best_pair, new_id), freq) for word, freq in words]
            # 合并后可能出现相同的新词，压缩去重以加速后续统计
            merged: dict[tuple[int, ...], int] = {}
            for word, freq in words:
                merged[word] = merged.get(word, 0) + freq
            words = list(merged.items())

        self.vocab_size = len(self.vocab)
        return self

    @staticmethod
    def _apply_merge(word: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
        out: list[int] = []
        i = 0
        n = len(word)
        while i < n:
            if i + 1 < n and word[i] == pair[0] and word[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(word[i])
                i += 1
        return tuple(out)

    # ------------------------------------------------------------------ #
    # 编解码
    # ------------------------------------------------------------------ #
    def _merge_ranks(self) -> dict[tuple[int, int], tuple[int, int]]:
        """pair -> (rank, new_id)，rank 越小越先合并。"""
        return {pair: (rank, new_id) for rank, (pair, new_id) in enumerate(self.merges.items())}

    def _encode_piece(self, piece: str, ranks: dict[tuple[int, int], tuple[int, int]]) -> list[int]:
        if not piece:
            return []
        ids = list(piece.encode("utf-8"))
        while len(ids) >= 2:
            best: tuple[int, int] | None = None
            best_rank = 1 << 62
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                hit = ranks.get(pair)
                if hit is not None and hit[0] < best_rank:
                    best_rank = hit[0]
                    best = (i, hit[1])
            if best is None:
                break
            pos, new_id = best
            ids = ids[:pos] + [new_id] + ids[pos + 2 :]
        return ids

    def _split_specials(self, text: str) -> list[tuple[str, bool]]:
        """把文本切成 (片段, 是否为特殊 token) 列表。"""
        if not self.special_tokens:
            return [(text, False)]
        pattern = re.compile("|".join(re.escape(t) for t in self.special_tokens))
        out: list[tuple[str, bool]] = []
        pos = 0
        for m in pattern.finditer(text):
            if m.start() > pos:
                out.append((text[pos : m.start()], False))
            out.append((m.group(0), True))
            pos = m.end()
        if pos < len(text):
            out.append((text[pos:], False))
        return out

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ranks = self._merge_ranks()
        ids: list[int] = []
        for seg, is_special in self._split_specials(text):
            if is_special:
                ids.append(self.special_to_id[seg])
                continue
            for piece in GPT2_PRETOKENIZE_PATTERN.findall(seg):
                ids.extend(self._encode_piece(piece, ranks))
        if add_bos and self.bos_id >= 0:
            ids.insert(0, self.bos_id)
        if add_eos and self.eos_id >= 0:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        chunks: list[bytes] = []
        for tid in ids:
            chunk = self.vocab.get(int(tid))
            if chunk is None:
                continue  # 跳过未知 id，保持字节级容错
            chunks.append(chunk)
        return b"".join(chunks).decode("utf-8", errors="replace")

    # ------------------------------------------------------------------ #
    # 序列化
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict:
        return {
            "vocab_size": self.vocab_size,
            "special_tokens": list(self.special_tokens),
            "merges": [[a, b, new_id] for (a, b), new_id in self.merges.items()],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ByteBPETokenizer":
        tok = cls(
            vocab_size=int(data.get("vocab_size", 0)),
            special_tokens=tuple(data.get("special_tokens", ())),
        )
        for a, b, new_id in data.get("merges", []):
            a, b, new_id = int(a), int(b), int(new_id)
            tok.merges[(a, b)] = new_id
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        tok.vocab_size = len(tok.vocab)
        return tok

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def normalize_text(text: str, lowercase: bool = False, strip_accents: bool = False) -> str:
    """可选的预处理：NFKC 归一化（全角→半角等）+ 小写化 + 去重音。"""
    out = unicodedata.normalize("NFKC", text)
    if strip_accents:
        out = "".join(
            ch for ch in unicodedata.normalize("NFD", out) if unicodedata.category(ch) != "Mn"
        )
    if lowercase:
        out = out.lower()
    return out