import json
from pathlib import Path

import pytest

from llm_stack.evaluation import (
    EvalConfig,
    accuracy,
    exact_match,
    lcs_length,
    rouge_l,
    run_evaluation,
    save_report,
    token_f1,
)


def test_exact_match_normalizes_case_and_space():
    assert exact_match("  The Cat ", "the   cat") == 1.0
    assert exact_match("cat", "dog") == 0.0


def test_token_f1_known_values():
    assert token_f1("a b c", "a b") == pytest.approx(0.8)  # P=2/3, R=1
    assert token_f1("a b c", "a b c") == 1.0
    assert token_f1("", "") == 1.0
    assert token_f1("x", "y") == 0.0


def test_lcs_and_rouge_l_known_values():
    pred = "the cat was found under the bed"
    ref = "the cat was under the bed"
    assert lcs_length(pred.split(), ref.split()) == 6
    r = rouge_l(pred, ref)
    assert r["precision"] == pytest.approx(6 / 7)
    assert r["recall"] == pytest.approx(1.0)
    assert r["f1"] == pytest.approx(12 / 13)
    assert rouge_l("", "")["f1"] == 1.0
    assert rouge_l("a", "b")["f1"] == 0.0


def test_accuracy():
    assert accuracy(["a", "B", "c"], ["a", "b", "x"]) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        accuracy(["a"], ["a", "b"])


def test_run_evaluation_report_is_reproducible_and_auditable(tmp_path: Path):
    dataset = [
        {"prompt": "1+1=", "reference": "2"},
        {"prompt": "2+2=", "reference": "4"},
        {"prompt": "3+3=", "reference": "6"},
    ]

    def predict(prompt: str) -> str:
        return {"1+1=\nAnswer:": "2", "2+2=\nAnswer:": "4", "3+3=\nAnswer:": "5"}[prompt]

    cfg = EvalConfig(run_name="toy-math", metric="exact_match", seed=42, model_version="tiny-gpt-v0")
    report = run_evaluation(predict, dataset, cfg)
    assert report["num_examples"] == 3
    assert report["metrics"]["exact_match"] == pytest.approx(2 / 3)
    assert report["config"]["seed"] == 42
    assert report["config"]["model_version"] == "tiny-gpt-v0"
    assert [r["score"] for r in report["results"]] == [1.0, 1.0, 0.0]

    out = tmp_path / "evaluation_report.json"
    save_report(report, out)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["metrics"] == report["metrics"]
    assert loaded["config"] == report["config"]


def test_run_evaluation_rejects_unknown_metric():
    cfg = EvalConfig(metric="nonexistent")
    with pytest.raises(ValueError):
        run_evaluation(lambda p: p, [{"prompt": "a", "reference": "a"}], cfg)


def test_config_from_json(tmp_path: Path):
    p = tmp_path / "eval_config.json"
    p.write_text(
        json.dumps({"run_name": "r1", "metric": "token_f1", "seed": 7, "model_version": "m", "temperature": 0.0}),
        encoding="utf-8",
    )
    cfg = EvalConfig.from_json(p)
    assert cfg.run_name == "r1" and cfg.metric == "token_f1" and cfg.seed == 7
    assert cfg.extra == {"temperature": 0.0}