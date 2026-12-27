import test from "node:test";
import assert from "node:assert/strict";

import {
  accuracy,
  buildReport,
  exactMatch,
  lcsLength,
  rougeL,
  tokenF1,
} from "../src/metrics.js";

test("exactMatch normalizes case and whitespace", () => {
  assert.equal(exactMatch("  The Cat ", "the   cat"), 1);
  assert.equal(exactMatch("cat", "dog"), 0);
});

test("tokenF1 known values", () => {
  assert.ok(Math.abs(tokenF1("a b c", "a b") - 0.8) < 1e-12);
  assert.equal(tokenF1("a b c", "a b c"), 1);
  assert.equal(tokenF1("", ""), 1);
  assert.equal(tokenF1("x", "y"), 0);
});

test("lcs and rougeL known values", () => {
  const pred = "the cat was found under the bed";
  const ref = "the cat was under the bed";
  assert.equal(lcsLength(pred.split(" "), ref.split(" ")), 6);
  const r = rougeL(pred, ref);
  assert.ok(Math.abs(r.precision - 6 / 7) < 1e-12);
  assert.ok(Math.abs(r.recall - 1) < 1e-12);
  assert.ok(Math.abs(r.f1 - 12 / 13) < 1e-12);
  assert.equal(rougeL("", "").f1, 1);
  assert.equal(rougeL("a", "b").f1, 0);
});

test("accuracy", () => {
  assert.ok(Math.abs(accuracy(["a", "B", "c"], ["a", "b", "x"]) - 2 / 3) < 1e-12);
  assert.throws(() => accuracy(["a"], ["a", "b"]));
});

test("buildReport produces auditable, deterministic report", () => {
  const dataset = [
    { prompt: "1+1=", reference: "2" },
    { prompt: "2+2=", reference: "4" },
    { prompt: "3+3=", reference: "6" },
  ];
  const answers: Record<string, string> = {
    "1+1=\nAnswer:": "2",
    "2+2=\nAnswer:": "4",
    "3+3=\nAnswer:": "5",
  };
  const config = {
    runName: "toy-math",
    metric: "exact_match" as const,
    seed: 42,
    modelVersion: "tiny-gpt-v0",
  };
  const report = buildReport((p) => answers[p], dataset, config);
  assert.equal(report.numExamples, 3);
  assert.ok(Math.abs(report.metrics["exact_match"] - 2 / 3) < 1e-12);
  assert.equal(report.config.seed, 42);
  assert.equal(report.config.modelVersion, "tiny-gpt-v0");
  assert.deepEqual(
    report.results.map((r) => r.score),
    [1, 1, 0],
  );

  const again = buildReport((p) => answers[p], dataset, config);
  assert.deepEqual(again, report);
  assert.doesNotThrow(() => JSON.stringify(report));
});

test("buildReport rejects unknown metric", () => {
  assert.throws(() =>
    buildReport(
      (p) => p,
      [{ prompt: "a", reference: "a" }],
      { runName: "x", metric: "bleu" as never, seed: 0, modelVersion: "m" },
    ),
  );
});