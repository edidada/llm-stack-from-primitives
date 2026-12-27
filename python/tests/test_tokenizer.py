from pathlib import Path

from llm_stack.tokenizer import ByteBPETokenizer, normalize_text

CORPUS = [
    "hello world, hello llm stack!",
    "the quick brown fox jumps over the lazy dog",
    "大语言模型从零构建：分词器、Transformer、FlashAttention、DDP、Scaling Law、数据清洗、GRPO、评测",
    "emoji test 😀🚀✨ and mixed 中文 English 123",
    "low lower lowest new newer newest",
]


def test_train_and_roundtrip():
    tok = ByteBPETokenizer(vocab_size=330).train(CORPUS)
    assert tok.vocab_size == len(tok.vocab)
    assert tok.vocab_size > tok.n_base_tokens  # 至少发生了若干次合并
    for text in CORPUS:
        ids = tok.encode(text)
        assert ids, "encode should not be empty"
        assert tok.decode(ids) == text
        # 字节级回退：不会出现 unknown token / 越界 id
        assert all(0 <= i < tok.vocab_size for i in ids)


def test_merges_reduce_token_count():
    tok = ByteBPETokenizer(vocab_size=330).train(CORPUS)
    raw_bytes = len("hello world, hello llm stack!".encode("utf-8"))
    ids = tok.encode("hello world, hello llm stack!")
    assert len(ids) < raw_bytes


def test_special_tokens_are_fixed_ids():
    tok = ByteBPETokenizer(vocab_size=330).train(CORPUS)
    assert tok.bos_id == 256 and tok.eos_id == 257 and tok.pad_id == 258
    ids = tok.encode("<BOS> hi <EOS>", add_bos=False)
    assert ids[0] == tok.bos_id
    assert tok.eos_id in ids
    # 特殊 token 不参与 BPE 合并
    for (a, b), new_id in tok.merges.items():
        assert a < 256 or a >= tok.n_base_tokens
        assert b < 256 or b >= tok.n_base_tokens
        assert new_id >= tok.n_base_tokens
    assert tok.decode([tok.bos_id, tok.pad_id, tok.eos_id]) == "<BOS><PAD><EOS>"


def test_add_bos_eos():
    tok = ByteBPETokenizer(vocab_size=300).train(CORPUS)
    ids = tok.encode("hi", add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id


def test_binary_and_emoji_no_unknown_token():
    tok = ByteBPETokenizer(vocab_size=300).train(CORPUS)
    weird = "😀\x00\xff\xfe binary \u200b zero-width"
    ids = tok.encode(weird)
    assert all(0 <= i < tok.vocab_size for i in ids)
    # 非法字节序列 decode 不抛异常（errors="replace"）
    assert isinstance(tok.decode([0xFF, 0xFE, 0x80]), str)


def test_save_load_roundtrip(tmp_path: Path):
    tok = ByteBPETokenizer(vocab_size=320).train(CORPUS)
    p = tmp_path / "tokenizer.json"
    tok.save(p)
    loaded = ByteBPETokenizer.load(p)
    assert loaded.merges == tok.merges
    for text in CORPUS:
        assert loaded.encode(text) == tok.encode(text)


def test_normalize_text():
    assert normalize_text("ＡＢＣ１２３", lowercase=True) == "abc123"
    assert normalize_text("café", strip_accents=True) == "cafe"