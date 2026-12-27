# 02 · Transformer：从零实现与手写反向传播

## 1. 核心模块

从零实现 Transformer（decoder-only，GPT 风格）需要覆盖：

| 模块 | 公式 / 说明 |
| --- | --- |
| Embedding 层 | `X = wte[token_id] + wpe[position]` |
| 位置编码 | 正弦/余弦函数或可学习位置嵌入（本仓库用可学习 `wpe`） |
| 多头自注意力 | `Q = X W_Q`，`K = X W_K`，`V = X W_V`，`Attention = softmax(Q K^T / sqrt(d_head)) V` |
| 因果掩码 | 上三角位置置为 `-inf`，保证位置 `t` 只能看到 `0..t` |
| 前馈网络 | `Linear → GELU → Linear`（GPT-2 的 tanh 近似 GELU） |
| 残差 + LayerNorm | Pre-LN：`x = x + Attn(LN(x))`，`x = x + MLP(LN(x))` |
| Encoder/Decoder 堆叠 | Decoder 额外包含交叉注意力（cross-attention），GPT 只保留因果自注意力 |

参考：Alpaca Transformer 项目（PyTorch 实现了完整 tokenizer/embedding/multi-head attention/positional encoding/训练管线）；
TensorFlow/Keras 官方教程的超参数可缩小（如 `num_layers=4, d_model=128, dff=512, num_heads=8`）便于本地调试。

## 2. 本仓库实现：NumPy 手写前向 + 反向

`python/llm_stack/transformer.py` 不依赖 PyTorch，全部手写：

```text
Embedding(wte + wpe)
  -> [ LayerNorm -> Multi-Head Causal Self-Attention -> Residual
       LayerNorm -> MLP(GELU)                        -> Residual ] × n_layer
  -> LayerNorm -> lm_head -> logits
```

关键反向公式（代码中逐条实现）：

- **交叉熵**：`dlogits = (softmax(logits) - one_hot(target)) / (B·T)`
- **LayerNorm**：`dx = (1/σ) · g · (dxhat - mean(dxhat) - xhat · mean(dxhat·xhat))`
- **GELU(tanh 近似)**：`y = 0.5x(1 + tanh(u))`，`u = c(x + 0.044715x³)`，`c = sqrt(2/π)`
- **softmax 反向**：`ds = p · (dp - Σ(dp·p))`，再除以 `sqrt(d_head)`
- **Embedding**：`np.add.at(dwte, idx, dx)`（同一 token 多次出现要累加）

## 3. 正确性验证（`python/tests/test_transformer.py`）

1. **因果性**：只改动未来 token，过去位置的 logits 必须逐元素不变
2. **梯度检查**：把 LayerNorm 的 gain/bias 和 bias 项设成非零初值，用中心差分 `(L(θ+ε) - L(θ-ε)) / 2ε`
   对所有参数张量抽样坐标逐项比对，相对误差 `< 1e-5`
3. **可训练性**：在极小序列上跑 120 步 Adam，loss 从初始值下降 50% 以上（实际 `5.7 → 0.03`，见 `scripts/demo.py`）

## 4. 工程提示与踩坑

- **float64 做梯度检查**：float32 下有限差分的截断误差会掩盖真实 bug
- **mask 用 `-1e30` 而不是 `-inf`**：避免 `softmax` 里 `-inf - (-inf)` 产生 NaN；FlashAttention 分块里若整块被屏蔽也要单独兜底
- **Pre-LN 更稳**：Post-LN 对小模型学习率敏感，本实现采用 Pre-LN（残差路径上不做归一化）
- **参数量估算**：`≈ 12 · n_layer · d_model²`（含 attention 4 个 C×C 投影与 MLP 2 个 C×d_ff），加上 embedding `V·C`
- **真正要上规模时**：换 PyTorch/FlashAttention/RoPE/SwiGLU/RMSNorm，但先在小规模手写版上把反向传播推到每个参数都对，这是理解训练问题的最快路径

## 5. 上游参考

- `third_party/llm-from-scratch`：Transformer 中文教程
- `third_party/modern-llm-notebook`：Multi-Head Attention 等 notebook
- `third_party/happy-llm` / `third_party/diy-llm`：同作者其他学习仓库中的 Transformer 章节（不在本仓库 submodule 列表内，仅作延伸阅读）

## 6. 可操作入口

```bash
cd python
pytest -q tests/test_transformer.py -v
python scripts/demo.py --steps 120
```