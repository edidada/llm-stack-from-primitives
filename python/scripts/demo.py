"""End-to-end tiny demo: BPE -> MiniGPT training -> evaluation report.

只在 CPU 上运行，几秒内完成，用于 CI 冒烟验证整条“从零构建”链路：
    1. 在极小语料上训练字节级 BPE 分词器，验证 encode/decode 往返
    2. 用分词结果构造 next-token 预测任务，训练 MiniGPT，打印 loss 下降
    3. 用 evaluation 模块生成带 metadata 的 evaluation_report.json

用法:  python scripts/demo.py [--steps 120] [--out-dir artifacts]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_stack.cleaning import clean_documents  # noqa: E402
from llm_stack.evaluation import EvalConfig, run_evaluation, save_report  # noqa: E402
from llm_stack.tokenizer import ByteBPETokenizer  # noqa: E402
from llm_stack.transformer import Adam, GPTConfig, MiniGPT  # noqa: E402

CORPUS = [
    "the quick brown fox jumps over the lazy dog. ",
    "the lazy dog sleeps under the old tree. ",
    "a small language model learns to predict the next token. ",
    "from zero we build a tokenizer, a transformer and a training loop. ",
    "大语言模型从零构建：分词器、注意力、训练与评测。 ",
]

QA_PAIRS = [
    ("the quick brown fox jumps over the lazy", "dog"),
    ("a small language model learns to predict the next", "token"),
    ("from zero we build a tokenizer, a transformer and a training", "loop"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "artifacts"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 0. 数据清洗
    cleaned, stats = clean_documents(CORPUS + [CORPUS[0]])  # 故意重复一条以触发去重
    print(f"[cleaning] {stats.as_dict()}")
    assert stats.exact_duplicates == 1 and stats.output_docs == len(CORPUS)

    # 1. 分词器
    tok = ByteBPETokenizer(vocab_size=360).train(cleaned)
    sample = "the quick brown fox" if "the quick brown fox" in " ".join(cleaned) else cleaned[0].strip()
    ids = tok.encode(sample)
    assert tok.decode(ids) == sample
    print(f"[tokenizer] vocab_size={tok.vocab_size} merges={len(tok.merges)} 'the quick brown fox' -> {len(ids)} tokens")

    # 2. 训练 MiniGPT
    text = " ".join(cleaned)
    stream = tok.encode(text, add_bos=True, add_eos=True)
    stream = np.asarray(stream, dtype=np.int64)
    cfg = GPTConfig(
        vocab_size=tok.vocab_size, d_model=32, n_head=4, n_layer=2, d_ff=64, max_seq_len=32
    )
    model = MiniGPT(cfg, seed=0)
    opt = Adam(model.params, lr=3e-3)

    block = min(24, len(stream) - 1)
    inputs = stream[None, :block]
    targets = stream[None, 1 : block + 1]
    first_loss, grads = model.loss_and_grads(inputs, targets)
    opt.step(grads)
    last_loss = first_loss
    for step in range(1, args.steps + 1):
        last_loss, grads = model.loss_and_grads(inputs, targets)
        opt.step(grads)
        if step % 30 == 0 or step == args.steps:
            print(f"[train] step={step:3d} loss={last_loss:.4f}")
    print(f"[train] loss {first_loss:.4f} -> {last_loss:.4f}")
    assert last_loss < first_loss, "training should reduce the loss"

    # 3. 评测：用训练好的模型做贪心 next-token 续写，与参考答案对比 token_f1
    def greedy_complete(prompt: str, max_new_tokens: int = 8) -> str:
        ctx = tok.encode(prompt)[-(cfg.max_seq_len - max_new_tokens) :]
        for _ in range(max_new_tokens):
            logits = model.forward(np.asarray([ctx]))[0, -1]
            ctx = ctx + [int(np.argmax(logits))]
        return tok.decode(ctx[len(tok.encode(prompt)) :]).strip()

    dataset = [{"prompt": p, "reference": r} for p, r in QA_PAIRS]
    config = EvalConfig(run_name="demo-tiny-gpt", metric="token_f1", seed=0, model_version="minigpt-numpy-0.1")
    report = run_evaluation(greedy_complete, dataset, config)
    report_path = out_dir / "evaluation_report.json"
    save_report(report, report_path)
    print(f"[eval] metrics={json.dumps(report['metrics'])} report={report_path}")
    print("DEMO OK")


if __name__ == "__main__":
    main()