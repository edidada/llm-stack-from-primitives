/**
 * Evaluation metrics + reproducible JSON report builder.
 *
 * 对应 docs/08-evaluation.md 与 python/llm_stack/evaluation.py：
 *   - 推理与评测解耦：predict 回调只负责产生预测字符串
 *   - 配置驱动：EvalConfig 定义 run 名 / 指标 / seed / 模型版本
 *   - 全量记录：报告包含每条样本的 prediction、reference、score
 */

export function normalizeText(text: string): string {
  return text.trim().toLowerCase().split(/\s+/).filter(Boolean).join(" ");
}

export function exactMatch(prediction: string, reference: string): number {
  return normalizeText(prediction) === normalizeText(reference) ? 1 : 0;
}

/** 词级 F1（词袋多重集合重叠）。 */
export function tokenF1(prediction: string, reference: string): number {
  const p = normalizeText(prediction).split(" ").filter(Boolean);
  const r = normalizeText(reference).split(" ").filter(Boolean);
  if (p.length === 0 && r.length === 0) return 1;
  if (p.length === 0 || r.length === 0) return 0;

  const counts = new Map<string, number>();
  for (const t of p) counts.set(t, (counts.get(t) ?? 0) + 1);

  let overlap = 0;
  for (const t of r) {
    const c = counts.get(t) ?? 0;
    if (c > 0) {
      overlap += 1;
      counts.set(t, c - 1);
    }
  }
  if (overlap === 0) return 0;
  const precision = overlap / p.length;
  const recall = overlap / r.length;
  return (2 * precision * recall) / (precision + recall);
}

/** 最长公共子序列长度（动态规划）。 */
export function lcsLength(a: string[], b: string[]): number {
  if (a.length === 0 || b.length === 0) return 0;
  let prev = new Array<number>(b.length + 1).fill(0);
  for (const x of a) {
    const cur = new Array<number>(b.length + 1).fill(0);
    for (let j = 1; j <= b.length; j += 1) {
      cur[j] = x === b[j - 1] ? prev[j - 1] + 1 : Math.max(prev[j], cur[j - 1]);
    }
    prev = cur;
  }
  return prev[b.length];
}

export interface RougeLScore {
  precision: number;
  recall: number;
  f1: number;
}

/** ROUGE-L：基于词级 LCS 的 Precision / Recall / F1。 */
export function rougeL(prediction: string, reference: string): RougeLScore {
  const p = normalizeText(prediction).split(" ").filter(Boolean);
  const r = normalizeText(reference).split(" ").filter(Boolean);
  if (p.length === 0 || r.length === 0) {
    const same = p.length === r.length;
    return { precision: same ? 1 : 0, recall: same ? 1 : 0, f1: same ? 1 : 0 };
  }
  const lcs = lcsLength(p, r);
  if (lcs === 0) return { precision: 0, recall: 0, f1: 0 };
  const precision = lcs / p.length;
  const recall = lcs / r.length;
  return { precision, recall, f1: (2 * precision * recall) / (precision + recall) };
}

export type MetricName = "exact_match" | "token_f1" | "rouge_l";

export const METRICS: Record<MetricName, (prediction: string, reference: string) => number> = {
  exact_match: exactMatch,
  token_f1: tokenF1,
  rouge_l: (p, r) => rougeL(p, r).f1,
};

export function accuracy(preds: string[], refs: string[]): number {
  if (preds.length !== refs.length) {
    throw new Error("preds and refs must have the same length");
  }
  if (preds.length === 0) return 0;
  let total = 0;
  for (let i = 0; i < preds.length; i += 1) total += exactMatch(preds[i], refs[i]);
  return total / preds.length;
}

export interface EvalExample {
  prompt: string;
  reference: string;
}

export interface EvalConfig {
  runName: string;
  metric: MetricName;
  seed: number;
  modelVersion: string;
  promptTemplate?: string;
}

export interface EvalResultRow {
  index: number;
  prompt: string;
  prediction: string;
  reference: string;
  score: number;
  exactMatch: number;
}

export interface EvalReport {
  runName: string;
  config: Required<EvalConfig>;
  numExamples: number;
  metrics: Record<string, number>;
  results: EvalResultRow[];
}

/** 逐条推理 + 打分，返回可 JSON 序列化的报告。 */
export function buildReport(
  predict: (prompt: string) => string,
  dataset: EvalExample[],
  config: EvalConfig,
): EvalReport {
  const metricFn = METRICS[config.metric];
  if (!metricFn) {
    throw new Error(`unknown metric: ${String(config.metric)}`);
  }
  const fullConfig: Required<EvalConfig> = {
    ...config,
    promptTemplate: config.promptTemplate ?? "{prompt}\nAnswer:",
  };

  const results: EvalResultRow[] = dataset.map((example, index) => {
    const prompt = fullConfig.promptTemplate.replace("{prompt}", example.prompt);
    const prediction = predict(prompt);
    return {
      index,
      prompt: example.prompt,
      prediction,
      reference: example.reference,
      score: metricFn(prediction, example.reference),
      exactMatch: exactMatch(prediction, example.reference),
    };
  });

  const mean = (xs: number[]): number => (xs.length === 0 ? 0 : xs.reduce((a, b) => a + b, 0) / xs.length);
  return {
    runName: config.runName,
    config: fullConfig,
    numExamples: results.length,
    metrics: {
      [config.metric]: mean(results.map((r) => r.score)),
      exact_match: mean(results.map((r) => r.exactMatch)),
    },
    results,
  };
}