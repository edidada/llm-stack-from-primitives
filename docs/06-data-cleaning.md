# 06 · 预训练数据清洗

## 1. 目标

预训练数据清洗的目标是**去除噪声、去重、脱敏、格式标准化**。

**JSONL 是大模型数据工程的事实标准** —— 既有结构（可存 metadata），又能流式逐行处理，内存友好。

## 2. 核心变换步骤（参考 data-prep-kit 教程）

| 步骤 | 要点 |
| --- | --- |
| **去重** | 精确去重（SHA-256）+ 模糊去重（字符 k-gram shingle + Jaccard）。模糊去重阈值经验值 **0.8-0.85**，低于 0.7 会误杀“相似但内容不同的文本”（如不同媒体报道同一事件） |
| **质量过滤** | 定义代码/文本质量指标（乱码比例、平均行长度、停用词占比、困惑度等），过滤低质内容 |
| **PII 检测与脱敏** | 用多正则覆盖不同格式（手机号带空格/横线、带 `+86`、邮箱等），并**人工抽样验证** |
| **格式标准化** | 统一编码（UTF-8）、NFKC 归一化、清除 HTML 残留 / 导航栏文字 / JS 代码、空白折叠 |

一个常见教训：某团队用 10GB 未清洗爬虫数据预训练，模型输出总带“点击查看更多”“广告赞助商链接”等噪声；
**重新清洗后输出质量直接提升一个档次**。

## 3. 本仓库实现

### Python：`python/llm_stack/cleaning.py`

- `normalize_text`：NFKC + 去 HTML 标签 + 空白折叠（`<p>same</p> text` → `same text`；全角逗号“，”→ `,`）
- `redact_pii`：手机号（`138-1234-5678`、`+86 139 8888 7777` 等格式）+ 邮箱 → `[REDACTED]`，返回命中计数
- `exact_dedup`：SHA-256 去重，保持首次出现顺序
- `shingles / jaccard / near_dedup`：字符 k-gram + Jaccard 贪心聚类，返回 `(保留文档, [(被丢弃下标, 相似文档下标, 相似度)])`
- `clean_documents(docs, k=5, threshold=0.8, redact=True) -> (kept, CleaningStats)` 完整流水线
- `iter_jsonl / write_jsonl`：JSONL 流式读写

### Go：`go/cleaner/cleaner.go`（零第三方依赖）

- `NormalizeText`：去 HTML 标签 + 空白折叠 + TrimSpace
- `RedactPII`：正则 + **数字边界检查**（`91381234567890123` 这类长数字串中的 `138...` 不会被误脱敏）
- `ExactDedup`：SHA-256；`Shingles`：rune 级 k-gram；`Jaccard`；`NearDedup`：贪心聚类
- `Clean(docs, Options{ShingleSize, Threshold, Redact}) -> (kept, Stats, Dropped)`
- `DefaultOptions()`：`k=5, threshold=0.8, redact=true`

测试：`python/tests/test_cleaning.py`（8 个用例）、`go/cleaner/cleaner_test.go`（8 个用例，含 `go vet` 零警告）。

## 4. 工程提示与踩坑

- **中文标点在 NFKC 下会被折叠**：`，` → `,`，这是规范里预期的行为，下游若需要中文标点应在归一化后保留原文本或配置化
- **顺序很重要**：先标准化/脱敏，再去重；否则同一条含 PII 的样本会绕过精确去重且脱敏后被重复保留
- **模糊去重阈值不要低于 0.7**：本仓库测试里 `same text of the corpus` vs `same text of the corpus!!!` 相似度约 0.86（阈值 0.9 时都保留，阈值 0.8 时会去重），阈值选择会直接改变保留量
- **手机号正则要做边界检查**：否则订单号、身份证号、长数字 ID 会被误脱敏
- **流式处理**：真实管线用 `iter_jsonl` 逐行读 + 生产者/消费者写入新 JSONL，避免把 TB 级数据一次性读进内存
- **审计**：保留 `CleaningStats` 与 `dropped` 明细（丢弃下标、相似对象、相似度），这是数据版本可复现的一部分

## 5. 可操作入口

```bash
# Python
cd python && pytest -q tests/test_cleaning.py -v

# Go
cd go && go vet ./... && go test ./... -v
```

上游参考：`third_party/Domain-Specific-BPE-Tokenizer`（医学领域语料收集 + 清洗 + 加权训练，是本路径中唯一含清洗步骤的上游仓库）、
`third_party/llm-foundry`（SlimPajama 数据管线与 token 数统计）。