"""工业级增强的单元测试：KV Cache、FlashAttention 反向、批量分词、LSH 去重、
GRPO 掩码、评测 CI/容错、不等长 DDP、Scaling 诊断、RAG 过滤/持久化/重试。"""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from llm_stack.attention import (
    flash_attention,
    flash_attention_backward,
    naive_attention,
)
from llm_stack.cleaning import (
    MinHashLSH,
    clean_documents,
    clean_jsonl,
    iter_jsonl,
    near_dedup_lsh,
    redact_pii,
    write_jsonl,
)
from llm_stack.ddp import average_gradients, data_parallel_gradients
from llm_stack.evaluation import (
    EvalConfig,
    bootstrap_ci,
    load_jsonl_dataset,
    run_evaluation,
)
from llm_stack.grpo import grpo_loss, grpo_loss_and_grad
from llm_stack.rag_agent import (
    AgentLoop,
    Document,
    KnowledgeBase,
    ModelReply,
    OpenAIChatModel,
    ToolCall,
    ToolRegistry,
)
from llm_stack.scaling_law import PowerLawFit, diagnostics, fit_power_law, load_fit, save_fit
from llm_stack.tokenizer import ByteBPETokenizer
from llm_stack.transformer import Adam, GPTConfig, MiniGPT, clip_grad_norm_


# --------------------------------------------------------------------------- #
# Transformer: KV Cache / generate / checkpoint / AdamW / grad clip
# --------------------------------------------------------------------------- #
def _tiny_cfg(**overrides):
    cfg = dict(vocab_size=17, d_model=8, n_head=2, n_layer=2, d_ff=16, max_seq_len=16)
    cfg.update(overrides)
    return GPTConfig(**cfg)


def test_kv_cache_matches_full_forward():
    model = MiniGPT(_tiny_cfg(), seed=5)
    idx = np.random.default_rng(0).integers(0, 17, size=(2, 7))
    full = model.forward(idx)
    logits_all, _ = model._forward_cached(idx, None)
    np.testing.assert_allclose(logits_all, full, atol=1e-12)

    prefix = idx[:, :4]
    logits_pref, kv = model._forward_cached(prefix, None)
    np.testing.assert_allclose(logits_pref, full[:, :4], atol=1e-12)
    steps = []
    for t in range(4, 7):
        logits_t, kv = model._forward_cached(idx[:, t : t + 1], kv)
        steps.append(logits_t[:, 0])
    np.testing.assert_allclose(np.stack(steps, axis=1), full[:, 4:], atol=1e-10)

    with pytest.raises(ValueError):
        model._forward_cached(np.zeros((1, 17), dtype=np.int64), None)


def test_generate_greedy_sampling_and_stop_ids():
    model = MiniGPT(_tiny_cfg(), seed=6)
    idx = np.array([[1, 2, 3]])
    greedy = model.generate(idx, max_new_tokens=5, temperature=0.0)
    assert greedy.shape == (1, 8)
    np.testing.assert_array_equal(greedy[:, :3], idx)
    # 贪心每一步都应等于“当前前缀前向的 argmax”
    for k in range(5):
        prefix = greedy[:, : 3 + k]
        expected = int(np.argmax(model.forward(prefix)[0, -1]))
        assert int(greedy[0, 3 + k]) == expected
    # KV Cache 生成与逐步全量前向 argmax 一致由上一断言覆盖
    again = model.generate(idx, max_new_tokens=5, temperature=0.0)
    np.testing.assert_array_equal(greedy, again)

    a = model.generate(idx, max_new_tokens=4, temperature=1.0, seed=42)
    b = model.generate(idx, max_new_tokens=4, temperature=1.0, seed=42)
    np.testing.assert_array_equal(a, b)
    c = model.generate(idx, max_new_tokens=4, temperature=1.0, seed=43)
    assert not np.array_equal(a, c)

    topk1 = model.generate(idx, max_new_tokens=4, temperature=1.0, top_k=1, seed=0)
    np.testing.assert_array_equal(topk1, model.generate(idx, max_new_tokens=4, temperature=0.0))
    topp = model.generate(idx, max_new_tokens=4, temperature=1.0, top_p=0.9, seed=42)
    assert topp.shape == (1, 7)
    # stop token 出现后停止：贪心第一个新 token 即为 stop
    stopped = model.generate(idx, max_new_tokens=5, temperature=0.0, stop_ids={int(greedy[0, 3])})
    assert stopped.shape == (1, 4)


def test_checkpoint_roundtrip(tmp_path):
    model = MiniGPT(_tiny_cfg(), seed=9)
    idx = np.random.default_rng(3).integers(0, 17, size=(2, 6))
    path = tmp_path / "ckpt.npz"
    model.save(path)
    loaded = MiniGPT.load(path)
    assert loaded.config == model.config
    assert set(loaded.params) == set(model.params)
    np.testing.assert_allclose(loaded.forward(idx), model.forward(idx), atol=1e-12)
    # dtype 以 float32 保存也能往返
    m32 = MiniGPT(_tiny_cfg(), seed=1, dtype=np.float32)
    p32 = tmp_path / "ckpt32.npz"
    m32.save(p32)
    l32 = MiniGPT.load(p32)
    assert l32.dtype == np.float32


def test_adamw_weight_decay_and_grad_clip():
    params = {"w": np.ones((3, 2)), "b": np.ones((2,))}
    opt = Adam(params, lr=0.1, weight_decay=0.1)
    opt.step({"w": np.zeros((3, 2)), "b": np.zeros((2,))})
    np.testing.assert_allclose(params["w"], 0.99)  # 仅 2-D 权重受 decoupled weight decay
    np.testing.assert_allclose(params["b"], 1.0)

    grads = {"a": np.array([3.0, 4.0])}
    norm = clip_grad_norm_(grads, 2.5)
    assert norm == pytest.approx(5.0)
    np.testing.assert_allclose(grads["a"], [1.5, 2.0])
    unchanged = {"a": np.array([0.3, 0.4])}
    assert clip_grad_norm_(unchanged, 2.5) == pytest.approx(0.5)
    np.testing.assert_allclose(unchanged["a"], [0.3, 0.4])
    with pytest.raises(ValueError):
        clip_grad_norm_(unchanged, 0.0)


# --------------------------------------------------------------------------- #
# FlashAttention backward
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("causal", [False, True])
def test_flash_attention_backward_matches_numeric(causal):
    rng = np.random.default_rng(11)
    q = rng.normal(size=(1, 2, 4, 3))
    k = rng.normal(size=(1, 2, 4, 3))
    v = rng.normal(size=(1, 2, 4, 3))
    out, lse = flash_attention(q, k, v, block_size=2, causal=causal, return_lse=True)
    grad_out = rng.normal(size=out.shape)
    dq, dk, dv = flash_attention_backward(q, k, v, out, grad_out, lse, block_size=3, causal=causal)

    eps = 1e-6
    for name, arr, analytic in (("q", q, dq), ("k", k, dk), ("v", v, dv)):
        numeric = np.zeros_like(arr)
        flat = arr.ravel()
        for i in range(flat.size):
            orig = flat[i]
            flat[i] = orig + eps
            lp = float(np.sum(naive_attention(q, k, v, causal=causal) * grad_out))
            flat[i] = orig - eps
            lm = float(np.sum(naive_attention(q, k, v, causal=causal) * grad_out))
            flat[i] = orig
            numeric.ravel()[i] = (lp - lm) / (2 * eps)
        np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-7, err_msg=f"grad mismatch on {name}")


def test_flash_attention_backward_supports_3d_and_errors():
    rng = np.random.default_rng(12)
    q, k, v = (rng.normal(size=(2, 6, 4)) for _ in range(3))
    out, lse = flash_attention(q, k, v, block_size=2, causal=True, return_lse=True)
    go = rng.normal(size=out.shape)
    dq, dk, dv = flash_attention_backward(q, k, v, out, go, lse, block_size=2, causal=True)
    assert dq.shape == q.shape and dk.shape == k.shape and dv.shape == v.shape
    with pytest.raises(ValueError):
        flash_attention_backward(q, k, v, out, go, lse, block_size=0, causal=True)
    with pytest.raises(ValueError):
        flash_attention_backward(q, k, v, out, go, lse[:-1], block_size=2, causal=True)


# --------------------------------------------------------------------------- #
# Tokenizer: 批量编码 / skip special / 校验
# --------------------------------------------------------------------------- #
CORPUS = [
    "hello world, hello llm stack!",
    "the quick brown fox jumps over the lazy dog",
    "大语言模型从零构建：分词器与注意力",
]


def test_tokenizer_batch_encode_padding_truncation():
    tok = ByteBPETokenizer(vocab_size=330).train(CORPUS)
    batch = tok.encode_batch(["hi", "hello world"], add_bos=True, add_eos=True, padding=True)
    ids, mask = batch["input_ids"], batch["attention_mask"]
    assert len(ids) == 2 and len(ids[0]) == len(ids[1]) == max(len(x) for x in ids)
    real0 = ids[0][: sum(mask[0])]
    assert real0[0] == tok.bos_id and real0[-1] == tok.eos_id
    assert ids[0][sum(mask[0]) :] == [tok.pad_id] * (len(ids[0]) - sum(mask[0]))
    assert sum(mask[1]) == len(tok.encode("hello world", add_bos=True, add_eos=True))
    assert ids[1][sum(mask[1]) :] == [tok.pad_id] * (len(ids[1]) - sum(mask[1]))

    trunc = tok.encode_batch(["hello world hello world"], add_bos=True, add_eos=True, truncation=6)
    assert len(trunc["input_ids"][0]) == 6
    assert trunc["input_ids"][0][0] == tok.bos_id and trunc["input_ids"][0][-1] == tok.eos_id

    no_mask = tok.encode_batch(["hi"], return_attention_mask=False)
    assert list(no_mask) == ["input_ids"]

    with pytest.raises(ValueError):
        tok.encode_batch(["hi"], padding=True, truncation=1, add_bos=True, add_eos=True)
    tok_no_pad = ByteBPETokenizer(vocab_size=300, special_tokens=("<BOS>",)).train(CORPUS)
    with pytest.raises(ValueError):
        tok_no_pad.encode_batch(["hi"], padding=True)
    with pytest.raises(ValueError):
        ByteBPETokenizer(vocab_size=100)


def test_tokenizer_decode_skip_specials_and_vocab():
    tok = ByteBPETokenizer(vocab_size=330).train(CORPUS)
    ids = tok.encode("hi", add_bos=True, add_eos=True)
    assert tok.decode(ids, skip_special_tokens=True) == "hi"
    assert tok.decode(ids) == "<BOS>hi<EOS>"
    assert len(tok) == len(tok.vocab) == tok.vocab_size
    vocab = tok.get_vocab()
    assert vocab["<BOS>"] == tok.bos_id and vocab["a"] == ord("a")


# --------------------------------------------------------------------------- #
# Cleaning: LSH 去重 / 流式 JSONL / 身份证脱敏
# --------------------------------------------------------------------------- #
def test_minhash_lsh_near_dedup_and_clean_documents():
    base = "the quick brown fox jumps over the lazy dog near the river bank in spring"
    near = base.replace("spring", "summer")
    distinct = "completely different sentence about databases, indexes and query planners"
    kept, dropped = near_dedup_lsh([base, near, distinct], k=5, threshold=0.8)
    assert base in kept and distinct in kept and near not in kept
    assert len(dropped) == 1 and dropped[0][0] == 1 and dropped[0][1] == 0
    assert dropped[0][2] >= 0.8

    lsh = MinHashLSH(threshold=0.8, num_perm=64)
    sig = lsh.signature({"abc", "bcd"})
    assert len(sig) == 64 and sig == lsh.signature({"abc", "bcd"})
    lsh.add(0, {"abc", "bcd", "cde"})
    assert 0 in lsh.query({"abc", "bcd", "cde"})
    assert 0 not in lsh.query({"xyz", "uvw"})

    docs = [base, near, distinct]
    kept_lsh, stats_lsh = clean_documents(docs, k=5, threshold=0.8, near_dedup_algo="lsh")
    assert base in kept_lsh and distinct in kept_lsh and near not in kept_lsh
    assert stats_lsh.near_duplicates == 1
    with pytest.raises(ValueError):
        clean_documents(docs, near_dedup_algo="unknown")


def test_redact_id_card_and_streaming_clean_jsonl(tmp_path):
    text, hits = redact_pii("身份证 11010519491231002X，手机 13812345678")
    assert hits["id_card"] == 1 and hits["phone"] == 1
    assert "11010519491231002X" not in text

    recs = [
        {"id": 1, "text": "<p>Hello   world</p> contact 13812345678"},
        {"id": 2, "text": "Hello world contact 13812345678"},
        {"id": 3, "text": "一个完全不同的话题：数据库索引与查询计划"},
        {"id": 4, "text": "   "},
    ]
    src = tmp_path / "in.jsonl"
    dst = tmp_path / "out.jsonl"
    write_jsonl(recs, src)
    stats = clean_jsonl(src, dst, near_dedup_algo="lsh")
    assert stats.input_docs == 4
    assert stats.exact_duplicates == 1
    assert stats.empty_after_normalize == 1
    assert stats.output_docs == 2
    out = list(iter_jsonl(dst))
    assert [r["id"] for r in out] == [1, 3]
    assert "[REDACTED]" in out[0]["text"] and "13812345678" not in out[0]["text"]


# --------------------------------------------------------------------------- #
# GRPO: mask / sequence_normalize / 非对称裁剪
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("sequence_normalize", [False, True])
@pytest.mark.parametrize("clip_eps_high", [None, 0.28])
def test_grpo_masked_loss_and_grad_matches_numeric(sequence_normalize, clip_eps_high):
    rng = np.random.default_rng(1)
    shape = (2, 4)
    logps = rng.normal(size=shape) * 0.2
    old_logps = logps + rng.normal(scale=0.05, size=shape)
    ref_logps = logps + rng.normal(scale=0.1, size=shape)
    adv = rng.normal(size=shape)
    mask = np.array([[1, 1, 1, 0], [1, 0, 0, 0]], dtype=np.float64)

    def _loss(x):
        return grpo_loss(
            x, old_logps, ref_logps, adv, 0.2, 0.04,
            mask=mask, clip_eps_high=clip_eps_high, sequence_normalize=sequence_normalize,
        )

    loss, grad = grpo_loss_and_grad(
        logps, old_logps, ref_logps, adv, clip_eps=0.2, beta=0.04,
        mask=mask, clip_eps_high=clip_eps_high, sequence_normalize=sequence_normalize,
    )
    assert loss == pytest.approx(_loss(logps))
    eps = 1e-6
    numeric = np.zeros_like(logps)
    for idx in np.ndindex(shape):
        plus, minus = logps.copy(), logps.copy()
        plus[idx] += eps
        minus[idx] -= eps
        numeric[idx] = (_loss(plus) - _loss(minus)) / (2 * eps)
    np.testing.assert_allclose(grad, numeric, rtol=1e-5, atol=1e-7)
    assert np.all(grad[mask == 0] == 0.0)


def test_grpo_mask_validation_and_clip_higher_bounds():
    with pytest.raises(ValueError):
        grpo_loss(np.zeros(4), np.zeros(4), np.zeros(4), np.ones(4), mask=np.zeros(4))
    with pytest.raises(ValueError):
        grpo_loss(np.zeros((2, 3)), np.zeros((2, 3)), np.zeros((2, 3)), np.ones((2, 3)), mask=np.ones((3, 2)))
    with pytest.raises(ValueError):
        grpo_loss(np.zeros(4), np.zeros(4), np.zeros(4), np.ones(4), mask=np.array([0, 1, 2, 1], dtype=float))
    with pytest.raises(ValueError):
        grpo_loss(np.zeros(4), np.zeros(4), np.zeros(4), np.ones(4), sequence_normalize=True)
    # ratio=1.25 在 clip_eps_high=0.3 下未被裁剪，在默认 0.2 下被裁剪
    logps = np.log(np.array([1.25] * 3))
    old = np.zeros(3)
    adv = np.ones(3)
    l_default, g_default = grpo_loss_and_grad(logps, old, old, adv, beta=0.0)
    l_higher, g_higher = grpo_loss_and_grad(logps, old, old, adv, beta=0.0, clip_eps_high=0.3)
    assert g_default[0] == 0.0
    assert g_higher[0] < 0.0 and l_higher != l_default


# --------------------------------------------------------------------------- #
# Evaluation: 多指标 / bootstrap CI / 错误隔离 / JSONL 数据集
# --------------------------------------------------------------------------- #
def test_evaluation_multi_metric_bootstrap_latency_and_errors(tmp_path):
    dataset = [
        {"prompt": "q0", "reference": "alpha beta"},
        {"prompt": "q1", "reference": "gamma delta"},
        {"prompt": "q2", "reference": "epsilon"},
    ]

    def predict(prompt: str) -> str:
        if prompt.startswith("q1"):
            raise RuntimeError("boom")
        if prompt.startswith("q0"):
            return "alpha beta"
        return "epsilon zeta"

    cfg = EvalConfig(metric="token_f1,rouge_l", seed=3, on_error="record", n_bootstrap=50)
    report = run_evaluation(predict, dataset, cfg)
    assert report["schema_version"] == 1
    assert report["num_examples"] == 3
    assert set(report["metrics"]) >= {"token_f1", "rouge_l", "exact_match"}
    assert "metrics_ci95" in report
    assert set(report["metrics_ci95"]) >= {"token_f1", "rouge_l", "exact_match"}
    assert all(len(ci) == 2 for ci in report["metrics_ci95"].values())
    assert report["results"][1]["error"].startswith("RuntimeError")
    assert report["results"][1]["prediction"] == ""
    assert report["metrics"]["exact_match"] == pytest.approx(1 / 3)
    assert report["latency_ms"]["total"] >= 0 and report["latency_ms"]["p95"] >= 0
    json.dumps(report)

    with pytest.raises(RuntimeError):
        run_evaluation(predict, dataset, EvalConfig(metric="token_f1", on_error="raise"))

    path = tmp_path / "dataset.jsonl"
    write_jsonl(dataset, path)
    assert load_jsonl_dataset(path) == dataset
    report2 = run_evaluation(lambda p: "alpha beta", path, EvalConfig(metric="exact_match", n_bootstrap=10))
    assert report2["num_examples"] == 3

    assert bootstrap_ci([1.0, 0.0, 1.0], n_boot=50, seed=3) == bootstrap_ci([1.0, 0.0, 1.0], n_boot=50, seed=3)
    assert bootstrap_ci([], n_boot=10) == [0.0, 0.0]
    with pytest.raises(ValueError):
        bootstrap_ci([1.0], n_boot=0)


# --------------------------------------------------------------------------- #
# DDP: 不等长 shard 加权平均 / 梯度累积
# --------------------------------------------------------------------------- #
def _model_factory(seed=7):
    cfg = GPTConfig(vocab_size=12, d_model=8, n_head=2, n_layer=1, d_ff=16, max_seq_len=8)
    return lambda: MiniGPT(cfg, seed=seed)


@pytest.mark.parametrize("batch_size,world_size", [(5, 2), (7, 3), (8, 3)])
def test_ddp_uneven_shards_weighted_average_matches_full_batch(batch_size, world_size):
    rng = np.random.default_rng(17)
    idx = rng.integers(0, 12, size=(batch_size, 6))
    targets = rng.integers(0, 12, size=(batch_size, 6))
    ref_grads, ddp_grads = data_parallel_gradients(
        _model_factory(), idx, targets, world_size=world_size, allow_uneven=True
    )
    assert set(ref_grads) == set(ddp_grads)
    for key in ref_grads:
        np.testing.assert_allclose(ddp_grads[key], ref_grads[key], rtol=1e-10, atol=1e-12)


def test_average_gradients_weighted_and_validation():
    g1 = {"a": np.array([1.0, 2.0])}
    g2 = {"a": np.array([3.0, 4.0])}
    np.testing.assert_allclose(average_gradients([g1, g2])["a"], [2.0, 3.0])
    np.testing.assert_allclose(average_gradients([g1, g2], weights=[1, 3])["a"], [2.5, 3.5])
    with pytest.raises(ValueError):
        average_gradients([])
    with pytest.raises(ValueError):
        average_gradients([g1, g2], weights=[1])
    with pytest.raises(ValueError):
        average_gradients([g1, g2], weights=[0, 0])
    with pytest.raises(ValueError):
        average_gradients([g1, {"b": np.array([1.0, 2.0])}])


# --------------------------------------------------------------------------- #
# Scaling Law: 诊断指标与序列化
# --------------------------------------------------------------------------- #
def test_scaling_fit_diagnostics_and_serialization(tmp_path):
    n = np.geomspace(1e6, 1e8, 8)
    loss = 1.5 + 400.0 * n ** (-0.34)
    fit = fit_power_law(n, loss)
    assert isinstance(fit, PowerLawFit)
    assert fit.n_points == 8
    info = diagnostics(fit, loss, fit.predict(n))
    assert info["r2"] > 0.999
    assert info["rmse"] < 1e-2 and info["max_rel_error"] < 1e-2
    assert fit.r2 == pytest.approx(info["r2"])

    path = tmp_path / "fit.json"
    save_fit(fit, path)
    loaded = load_fit(path)
    assert isinstance(loaded, PowerLawFit)
    assert loaded.alpha == pytest.approx(fit.alpha)
    assert loaded.a == pytest.approx(fit.a)
    assert loaded.c == pytest.approx(fit.c)
    (tmp_path / "bad.json").write_text(json.dumps({"kind": "unknown", "fit": {}}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_fit(tmp_path / "bad.json")


# --------------------------------------------------------------------------- #
# RAG / Agent: 元数据过滤 / 索引持久化 / 工具超时 / 模型重试
# --------------------------------------------------------------------------- #
DOCS = [
    Document("agri-spray", "《农技手册》：风力大于3级时严禁喷施除草剂。", {"source": "农技手册", "year": 2025}),
    Document("wheat-fert", "《小麦施肥指南》：返青期每亩追施尿素10-15公斤。", {"source": "施肥指南", "year": 2024}),
    Document("bank", "《银行理财风险提示》：理财产品不等于存款。", {"source": "理财手册", "year": 2025}),
]


def test_knowledge_base_metadata_filter_and_index_persistence(tmp_path):
    kb = KnowledgeBase(embed_dim=128, chunk_size=60, overlap=10)
    kb.add_documents(DOCS)
    hits = kb.retrieve("尿素施肥", top_k=2, metadata_filter={"source": "施肥指南"})
    assert hits and all(h.chunk.doc_id == "wheat-fert" for h in hits)
    hits_callable = kb.retrieve("理财产品", top_k=3, metadata_filter=lambda md: md.get("year") == 2026)
    assert hits_callable == []
    with pytest.raises(ValueError):
        kb.retrieve("尿素", metadata_filter="bad")  # type: ignore[arg-type]

    p = tmp_path / "index.jsonl"
    assert kb.save_index(p) == len(kb) == 3
    loaded = KnowledgeBase.load_index(p)
    assert len(loaded) == 3 and loaded.embed_dim == 128
    hits2 = loaded.retrieve("风力大于3级能喷除草剂吗", top_k=2)
    assert hits2 and hits2[0].chunk.doc_id == "agri-spray"
    assert hits2[0].source == "hybrid+rerank"


class _ScriptedModel:
    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, tools=None):
        return self.replies.pop(0)


def test_agent_loop_tool_timeout_is_observation():
    slow_params = {"type": "object", "properties": {}, "required": []}

    def slow_tool():
        time.sleep(0.3)
        return "late"

    tools = ToolRegistry()
    tools.register("slow_tool", "slow tool", slow_params, slow_tool)
    call = ToolCall(id="c1", name="slow_tool", arguments={})
    model = _ScriptedModel([ModelReply(tool_calls=[call]), ModelReply(content="done")])
    loop = AgentLoop(model, tools, max_steps=3, tool_timeout=0.05)
    result = loop.run("hi")
    assert result.stop_reason == "final" and result.answer == "done"
    tool_msg = next(m for m in result.messages if m.get("role") == "tool")
    assert "TOOL_ERROR" in tool_msg["content"] and "timed out" in tool_msg["content"]
    with pytest.raises(ValueError):
        AgentLoop(model, tools, tool_timeout=0)


class _FlakyChatClient:
    def __init__(self, fail_times):
        self.fail_times = fail_times
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("transient")
        msg = type("M", (), {"content": "ok", "tool_calls": None})()
        choice = type("C", (), {"message": msg})()
        return type("R", (), {"choices": [choice]})()


def test_openai_chat_model_retries_then_succeeds():
    fake = _FlakyChatClient(fail_times=2)
    client = type("Client", (), {"chat": type("Chat", (), {"completions": fake})()})()
    model = OpenAIChatModel(client=client, max_retries=2, retry_backoff=0.0)
    reply = model.chat([{"role": "user", "content": "hi"}])
    assert reply.content == "ok" and fake.calls == 3
    fake_always = _FlakyChatClient(fail_times=10)
    client2 = type("Client", (), {"chat": type("Chat", (), {"completions": fake_always})()})()
    model2 = OpenAIChatModel(client=client2, max_retries=1, retry_backoff=0.0)
    with pytest.raises(RuntimeError):
        model2.chat([{"role": "user", "content": "hi"}])
    assert fake_always.calls == 2