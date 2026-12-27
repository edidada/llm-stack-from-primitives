"""Evaluation harness primitives: metrics + reproducible JSON reports.

对应 docs/08-evaluation.md。设计原则：
    - 推理与评测解耦：模型只负责产出 predictions，评测只负责打分
    - 配置驱动：用 JSON 配置文件定义模型、prompt、指标组合
    - 全量记录：报告保存 config / seed / model_version / 逐条结果，保证可复现可审计
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence


def _normalize(text: str) -> str:
    return " ".join(text.strip().lower().split())


def exact_match(pred: str, ref: str) -> float:
    return 1.0 if _normalize(pred) == _normalize(ref) else 0.0


def token_f1(pred: str, ref: str) -> float:
    """词级 F1（按词袋多重集合重叠计算）。"""
    p_tokens = _normalize(pred).split()
    r_tokens = _normalize(ref).split()
    if not p_tokens and not r_tokens:
        return 1.0
    if not p_tokens or not r_tokens:
        return 0.0
    common: dict[str, int] = {}
    for t in p_tokens:
        common[t] = common.get(t, 0) + 1
    overlap = 0
    for t in r_tokens:
        if common.get(t, 0) > 0:
            overlap += 1
            common[t] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(p_tokens)
    recall = overlap / len(r_tokens)
    return 2 * precision * recall / (precision + recall)


def lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """最长公共子序列长度（O(len(a) * len(b)) 动态规划）。"""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, start=1):
            if x == y:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def rouge_l(pred: str, ref: str) -> dict[str, float]:
    """ROUGE-L：基于词级 LCS 的 Precision / Recall / F1。"""
    p = _normalize(pred).split()
    r = _normalize(ref).split()
    if not p or not r:
        f = 1.0 if p == r else 0.0
        return {"precision": f, "recall": f, "f1": f}
    lcs = lcs_length(p, r)
    if lcs == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    precision = lcs / len(p)
    recall = lcs / len(r)
    f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def accuracy(preds: Sequence[str], refs: Sequence[str]) -> float:
    if len(preds) != len(refs):
        raise ValueError("preds and refs must have the same length")
    if not preds:
        return 0.0
    return sum(exact_match(p, r) for p, r in zip(preds, refs)) / len(preds)


METRICS: dict[str, Callable[[str, str], float]] = {
    "exact_match": exact_match,
    "token_f1": token_f1,
    "rouge_l": lambda p, r: rouge_l(p, r)["f1"],
}


@dataclass
class EvalConfig:
    run_name: str = "baseline"
    metric: str = "token_f1"
    seed: int = 0
    model_version: str = "tiny-gpt-untrained"
    prompt_template: str = "{prompt}\nAnswer:"
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: str | Path) -> "EvalConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {k: v for k, v in data.items() if k in {f for f in cls.__dataclass_fields__}}
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(extra=extra, **known)


def run_evaluation(
    predict_fn: Callable[[str], str],
    dataset: Iterable[dict],
    config: EvalConfig,
) -> dict:
    """对 dataset（[{prompt, reference}, ...]）逐条推理+打分，返回可 JSON 序列化的报告。"""
    if config.metric not in METRICS:
        raise ValueError(f"unknown metric {config.metric!r}; available: {sorted(METRICS)}")
    metric_fn = METRICS[config.metric]
    random.seed(config.seed)  # 评测侧任何随机性都由 seed 固定

    examples = list(dataset)
    results = []
    for i, ex in enumerate(examples):
        prompt = config.prompt_template.format(prompt=ex["prompt"])
        prediction = predict_fn(prompt)
        reference = ex["reference"]
        score = float(metric_fn(prediction, reference))
        results.append(
            {
                "index": i,
                "prompt": ex["prompt"],
                "prediction": prediction,
                "reference": reference,
                "score": score,
                "exact_match": exact_match(prediction, reference),
            }
        )

    mean_score = sum(r["score"] for r in results) / len(results) if results else 0.0
    report = {
        "run_name": config.run_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "metric": config.metric,
            "seed": config.seed,
            "model_version": config.model_version,
            "prompt_template": config.prompt_template,
            "extra": config.extra,
        },
        "num_examples": len(results),
        "metrics": {
            config.metric: mean_score,
            "exact_match": sum(r["exact_match"] for r in results) / len(results) if results else 0.0,
        },
        "results": results,
    }
    return report


def save_report(report: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")