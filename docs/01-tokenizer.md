# 01 · 分词器（Tokenizer）：字节级 BPE

## 1. 核心结论

从零写分词器的核心是 **BPE（Byte Pair Encoding）**，且必须包含**字节级回退（byte-level fallback）**，
以保证任何输入（emoji、CJK、二进制）都不会产生 unknown token。

## 2. 关键步骤

1. **归一化**：NFKC Unicode 规范化（全角→半角等），可选小写化、去重音
2. **预分词**：用正则（GPT-2 pattern）把文本切成块，防止 BPE 跨词边界合并
   ```text
   's|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+
   ```
3. **BPE 合并**：从 256 个字节基础词表出发，统计相邻 pair 频率，迭代合并最高频 pair，分配新 ID
4. **特殊 token 处理**：`<BOS>`、`<EOS>`、`<PAD>` 及 chat template 标记固定 ID，**不参与** BPE 合并

编码时：按 merge rank 从小到大依次合并当前序列中最早出现的可合并 pair，直到没有可合并 pair。

## 3. 词表布局

| ID 范围 | 内容 | 数量 |
| --- | --- | --- |
| `0..255` | 单字节 token（字节级回退的根基） | 256 |
| `256 .. 256+S-1` | 特殊 token（`<BOS>=256`, `<EOS>=257`, `<PAD>=258`） | S = 3 |
| `256+S .. ` | BPE 合并产生的新 token | 由 `vocab_size` 决定 |

因为所有文本先被编码为 UTF-8 字节，而 256 个字节都有对应 ID，所以**永远不会出现 unknown token**；
decode 时按字节拼接，再用 `errors="replace"` 解码，非法字节序列也不会抛异常。

## 4. 本仓库实现

- Python：`python/llm_stack/tokenizer.py`（`ByteBPETokenizer`：`train / encode / decode / save / load`）
- Rust：`rust/src/lib.rs`（零依赖实现，`pretokenize` 近似 GPT-2 规则：字母串/数字串/空白串/符号串，单前导空格附着到后续词）
- Java 17：`java/src/main/java/com/llmstack/tokenizer/ByteBpeTokenizer.java`（Maven + JUnit 5，`java/src/test/.../ByteBpeTokenizerTest.java`）
- 上游参考：`third_party/Domain-Specific-BPE-Tokenizer`、`third_party/llm-from-scratch`、`third_party/modern-llm-notebook`

测试覆盖（`python/tests/test_tokenizer.py`、`rust/tests/bpe_test.rs`）：

- encode → decode 对中英文、emoji、控制字符、`\x00\xff` 二进制级输入**无损往返**
- 合并后 token 数严格少于原始字节数（说明 BPE 生效）
- 特殊 token 固定 ID，合并产生的新 ID 一定 `>= n_base_tokens`
- 词表达到目标前若没有出现次数 ≥ 2 的 pair 则提前停止（小语料行为可预期）

## 5. 工程提示与踩坑

- **训练速度**：朴素的每轮全量重扫 `Counter(pair)` 是 O(V·N)，教学够用；工业上常用优先队列 + 增量更新
- **确定性**：频率并列时必须指定确定的 tie-break 规则（本实现取 pair 字典序较小者），否则不同机器训练出的词表不一致
- **特殊 token 要先切分再 BPE**：否则 `<BOS>` 可能被拆成 `<`, `B`, `O`, `S`, `>` 的字节组合
- **HuggingFace Tokenizers** 提供了模块化的 `normalizers` / `pre_tokenizers` / `trainers`，可以像搭积木一样组合出 BERT（WordPiece）或 GPT-2（BPE）风格分词器 —— 生产可用它，但理解原理必须手写一遍
- 用 tiktoken 的 GPT-2 pattern 时注意 Python `re` 不支持 `\p{L}`，本实现用 ` ?[^\sA-Za-z0-9]+` 分支兜底非 ASCII 字符（CJK、emoji 整块切出）

## 6. 可操作入口

```bash
# Python
cd python && python -c "
from llm_stack.tokenizer import ByteBPETokenizer
tok = ByteBPETokenizer(vocab_size=360).train(['hello world', '大语言模型 😀'])
ids = tok.encode('hello world 大语言模型 😀', add_bos=True, add_eos=True)
print(ids, tok.decode(ids))"

# Rust
cd rust && cargo test
```