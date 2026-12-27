from llm_stack.cleaning import (
    clean_documents,
    exact_dedup,
    jaccard,
    near_dedup,
    normalize_text,
    redact_pii,
    shingles,
)
from llm_stack.cleaning import iter_jsonl, write_jsonl


def test_normalize_text_strips_html_and_normalizes_width():
    raw = "  <div class='nav'>首页</div>\n\n  ＡＢＣ　１２３\t hello   world  "
    out = normalize_text(raw)
    assert "首页" in out and "<div" not in out
    assert "ABC 123" in out
    assert "  " not in out
    assert out == out.strip()


def test_redact_pii_phone_and_email_variants():
    text = "联系我 138-1234-5678 或 +86 139 8888 7777，邮箱 foo.bar@example.com。"
    out, hits = redact_pii(text)
    assert hits["phone"] == 2
    assert hits["email"] == 1
    assert "138-1234-5678" not in out
    assert "139 8888 7777" not in out
    assert "foo.bar@example.com" not in out
    assert out.count("[REDACTED]") == 3


def test_exact_dedup():
    docs = ["a", "b", "a", "c", "b"]
    kept, removed = exact_dedup(docs)
    assert kept == ["a", "b", "c"]
    assert removed == 2


def test_shingles_and_jaccard():
    assert shingles("abcde", k=2) == {"ab", "bc", "cd", "de"}
    assert jaccard({"a", "b"}, {"a", "b"}) == 1.0
    assert jaccard(set(), set()) == 1.0
    assert jaccard({"a"}, {"b"}) == 0.0


def test_near_dedup_removes_similar_but_keeps_distinct():
    base = "the quick brown fox jumps over the lazy dog near the river bank in spring"
    near = base.replace("spring", "summer")  # 仅一词之差，Jaccard 很高
    distinct = "completely different sentence about databases, indexes and query planners"
    kept, dropped = near_dedup([base, near, distinct], k=5, threshold=0.8)
    assert base in kept and distinct in kept
    assert near not in kept
    assert len(dropped) == 1
    assert dropped[0][0] == 1 and dropped[0][1] == 0
    assert dropped[0][2] >= 0.8


def test_clean_documents_reports_stats():
    docs = [
        "<p>same</p> text of the corpus",
        "same text of the corpus",
        "same text of the corpus!!!",
        "另一段完全不同的中文文本，用来测试去重与统计。",
        "   ",
        "call 13812345678 or me@example.org for the same text of the corpus",
    ]
    kept, stats = clean_documents(docs, k=5, threshold=0.9)
    assert stats.input_docs == 6
    assert stats.empty_after_normalize == 1
    assert stats.exact_duplicates == 1
    assert stats.pii_phone == 1 and stats.pii_email == 1
    assert stats.output_docs == len(kept)
    assert all("[REDACTED]" in d or "138" not in d for d in kept)
    # NFKC 会把全角逗号“，”规范化为半角 ","
    assert "另一段完全不同的中文文本,用来测试去重与统计。" in kept


def test_jsonl_roundtrip(tmp_path):
    recs = [{"text": "第一条", "id": 1}, {"text": "second", "id": 2}]
    p = tmp_path / "data.jsonl"
    assert write_jsonl(recs, p) == 2
    assert list(iter_jsonl(p)) == recs