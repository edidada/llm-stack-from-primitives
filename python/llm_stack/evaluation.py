"""Evaluation harness primitives: metrics + reproducible JSON reports.

对应 docs/08-evaluation.md。设计原则：
    - 推理与评测解耦：模型只负责产出 predictions，评测只负责打分
    - 配置驱动：用 JSON 配置文件定义模型、prompt、指标组合
    - 全量记录：报告保存 config / seed / model_version / 逐条结果，保证可复现可审计
"""

from __future__ import annotations

import json
import random
import time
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


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 200, confidence: float = 0.95, seed: int = 0
) -> list[float]:
    """非参数 bootstrap 置信区间（百分位法），返回 [lo, hi]。"""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")
    n = len(values)
    if n == 0:
        return [0.0, 0.0]
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_idx = max(0, min(n_boot - 1, int(alpha * n_boot)))
    hi_idx = max(0, min(n_boot - 1, int((1.0 - alpha) * n_boot) - 1))
    return [float(means[lo_idx]), float(means[hi_idx])]


def load_jsonl_dataset(path: str | Path) -> list[dict]:
    """从 JSONL 读取评测集，每行一个 {"prompt": ..., "reference": ...}。"""
    rows: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{lineno}") from exc
            if not isinstance(rec, dict) or "prompt" not in rec or "reference" not in rec:
                raise ValueError(f"record at {path}:{lineno} must contain prompt and reference")
            rows.append(rec)
    return rows


@dataclass
class EvalConfig:
    run_name: str = "baseline"
    metric: str = "token_f1"
    seed: int = 0
    model_version: str = "tiny-gpt-untrained"
    prompt_template: str = "{prompt}\nAnswer:"
    extra: dict = field(default_factory=dict)
    on_error: str = "raise"
    n_bootstrap: int = 200
    confidence: float = 0.95

    @classmethod
    def from_json(cls, path: str | Path) -> "EvalConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {k: v for k, v in data.items() if k in {f for f in cls.__dataclass_fields__}}
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(extra=extra, **known)


def run_evaluation(
    predict_fn: Callable[[str], str],
    dataset: Iterable[dict] | str | Path,
    config: EvalConfig,
) -> dict:
    """对 dataset（[{prompt, reference}, ...] 或 JSONL 路径）逐条推理+打分，返回可 JSON 序列化的报告。

    - config.metric 支持逗号分隔多个指标，如 "token_f1,rouge_l,exact_match"
    - 报告含每个指标均值、bootstrap 95% 置信区间、逐条延迟与汇总延迟
    - config.on_error="record" 时单条推理异常记入结果并计 0 分，不中断整批评测
    """
    metric_names = [m.strip() for m in config.metric.split(",") if m.strip()]
    if not metric_names:
        raise ValueError("metric must not be empty")
    for name in metric_names:
        if name not in METRICS:
            raise ValueError(f"unknown metric {name!r}; available: {sorted(METRICS)}")
    if config.on_error not in ("raise", "record"):
        raise ValueError("on_error must be 'raise' or 'record'")
    examples = load_jsonl_dataset(dataset) if isinstance(dataset, (str, Path)) else list(dataset)

    results = []
    per_metric_scores: dict[str, list[float]] = {name: [] for name in metric_names}
    latencies_ms: list[float] = []
    t_start = time.perf_counter()
    for i, ex in enumerate(examples):
        prompt = config.prompt_template.format(prompt=ex["prompt"])
        error: str | None = None
        t0 = time.perf_counter()
        try:
            prediction = predict_fn(prompt)
        except Exception as exc:  # noqa: BLE001 - 由 on_error 决定是否吞掉
            if config.on_error == "raise":
                raise
            prediction = ""
            error = f"{type(exc).__name__}: {exc}"
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(latency_ms)
        reference = ex["reference"]
        scores = {name: float(METRICS[name](prediction, reference)) for name in metric_names}
        for name in metric_names:
            per_metric_scores[name].append(scores[name])
        row = {
            "index": i,
            "prompt": ex["prompt"],
            "prediction": prediction,
            "reference": reference,
            "score": scores[metric_names[0]],
            "scores": scores,
            "exact_match": exact_match(prediction, reference),
            "latency_ms": round(latency_ms, 4),
        }
        if error is not None:
            row["error"] = error
        results.append(row)

    n = len(results)
    metrics_summary: dict[str, float] = {
        name: (sum(per_metric_scores[name]) / n if n else 0.0) for name in metric_names
    }
    # exact_match 始终作为辅助指标输出（即使没有显式指定）
    em_scores = [r["exact_match"] for r in results]
    metrics_summary["exact_match"] = sum(em_scores) / n if n else 0.0
    ci_summary: dict[str, list[float]] = {}
    for name in metric_names:
        ci_summary[name] = bootstrap_ci(
            per_metric_scores[name], n_boot=config.n_bootstrap, confidence=config.confidence, seed=config.seed
        )
    ci_summary["exact_match"] = bootstrap_ci(
        em_scores, n_boot=config.n_bootstrap, confidence=config.confidence, seed=config.seed
    )
    total_ms = (time.perf_counter() - t_start) * 1000.0
    sorted_lat = sorted(latencies_ms)
    p95_ms = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))] if sorted_lat else 0.0

    report = {
        "schema_version": 1,
        "run_name": config.run_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "metric": config.metric,
            "seed": config.seed,
            "model_version": config.model_version,
            "prompt_template": config.prompt_template,
            "on_error": config.on_error,
            "n_bootstrap": config.n_bootstrap,
            "confidence": config.confidence,
            "extra": config.extra,
        },
        "num_examples": n,
        "metrics": metrics_summary,
        f"metrics_ci{int(round(config.confidence * 100))}": ci_summary,
        "latency_ms": {
            "total": round(total_ms, 4),
            "mean": round(sum(latencies_ms) / len(latencies_ms), 4) if latencies_ms else 0.0,
            "p95": round(p95_ms, 4),
        },
        "results": results,
    }
    return report


def save_report(report: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")