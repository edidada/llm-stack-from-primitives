# 12 · Python 参考实现的工业级增强

`python/llm_stack` 原本侧重「数学正确、可运行」；本轮按工业界实际工程要求做了一轮加固：
**推理性能（KV Cache）、训练必需能力（注意力反向 / AdamW / 梯度裁剪）、大规模数据处理（流式 +
MinHash LSH 去重）、评测可信度（置信区间 / 容错 / 延迟）、服务健壮性（超时 / 重试 / 持久化）**。
所有接口保持向后兼容，原有 98 个用例语义不变，合计 123 个用例。

## 1. 模块 → 增强点对照

| 模块 | 工业界缺口 | 本轮增强 |
| --- | --- | --- |
| `transformer.py` | 推理每步重算整段 prefix；无法保存/复现权重；无 weight decay / 梯度裁剪 | `_forward_cached` + `generate`（KV Cache 增量解码，支持 temperature / top_k / top_p / seed / stop_ids）；`save`/`load`（单 .npz 含配置与 dtype）；`Adam` 支持 decoupled weight decay（AdamW）；`clip_grad_norm_` 全局 L2 裁剪；`count_params` |
| `attention.py` | 只有前向，无法训练 | `flash_attention_backward`（FlashAttention-2 思路：用 LSE 重算 P，不落盘 N×N 矩阵），支持 causal / 非 causal、3D/4D 输入，与前向同分块语义；数值梯度逐项校验 |
| `tokenizer.py` | 只有单句 encode/decode；每次调用重建 ranks/正则 | `encode_batch`（padding / truncation / attention_mask / add_bos/add_eos）；`decode(skip_special_tokens=)`；`get_vocab` / `__len__`；合并 rank 与特殊 token 正则缓存；构造参数校验 |
| `cleaning.py` | 近重复去重 O(N²) 无法扩展；整批读入内存；PII 只覆盖手机/邮箱 | `MinHashLSH` + `near_dedup_lsh`（分带 LSH 候选召回 + 精确 Jaccard 校验）；`clean_jsonl` 流式 JSONL 管线（逐行读/写、只保留哈希与签名）；`redact_pii` 增加 18 位身份证号；`clean_documents(..., near_dedup_algo="lsh")` |
| `grpo.py` | 只支持定长、全 token 均值；不支持 completion mask / 非对称裁剪 | `grpo_loss` / `grpo_loss_and_grad` 增加 `mask`（0/1 掩码，padding/prompt 不计入损失与梯度）、`sequence_normalize`（先序列内平均再 batch 平均）、`clip_eps_high`（DAPO clip-higher）；解析梯度与数值梯度校验 |
| `evaluation.py` | 单指标；无置信区间；单条异常中断整批评测；无延迟观测 | `metric` 支持逗号分隔多指标；`bootstrap_ci` 非参数置信区间写入 `metrics_ci95`；`on_error="record"` 错误隔离并记录；逐条/汇总延迟；`load_jsonl_dataset`；输出 `schema_version` |
| `ddp.py` | 只支持整除 batch；无梯度累积 | `allow_uneven=True` 支持不等长 shard 按样本数加权平均（与整 batch 梯度完全等价）；`average_gradients` 加权合并 micro-batch 梯度；`ring_all_reduce_sum` 形状校验 |
| `scaling_law.py` | 只返回点估计参数，无拟合质量指标与持久化 | `PowerLawFit`/`JointScalingFit` 增加 `r2`、`n_points`；`diagnostics`（RMSE/MAE/最大相对误差/R²）；`save_fit`/`load_fit` JSON 序列化 |
| `rag_agent.py` | 检索无元数据过滤；索引无法落盘；工具调用无超时；模型调用无重试 | `retrieve(..., metadata_filter=dict|callable)`（向量与 BM25 同步过滤）；`save_index`/`load_index` JSONL 持久化；`AgentLoop(tool_timeout=)` 超时转为 `TOOL_ERROR` 观察；`OpenAIChatModel(max_retries, retry_backoff, timeout)` 指数退避重试与超时配置 |

## 2. 关键设计说明

### KV Cache 与全量前向等价
`_forward_cached(idx, past_kv)` 每层只计算新 token 的 Q，K/V 与历史缓存拼接；位置编码按 `past_len`
偏移；`t_new > 1`（prefill）时构造因果掩码，`t_new == 1`（decode）时无需掩码。
`test_kv_cache_matches_full_forward` 校验 prefill 与逐 token 增量 logits 均与 `forward` 逐位一致（atol 1e-10）。

### FlashAttention 反向
不保存 N×N 的 P 矩阵，利用前向返回的 `lse` 重算 `P_ij = exp(S_ij - LSE_i)`，并利用恒等式
`D_i = rowsum(dO_i ∘ dP_ij) = dO_i · O_i` 避免额外 O(N²) 归约：

```
dV_j += P_ij^T dO_i
dS_ij = P_ij * (dP_ij - D_i) * scale        dP_ij = dO_i V_j^T
dQ_i += dS_ij K_j                            dK_j += dS_ij^T Q_i
```

### MinHash LSH 参数
`bands * rows = num_perm`，碰撞概率 `1 - (1 - s^rows)^bands`；默认 `num_perm=64` 时按 threshold
在因数分解中自动选碰撞概率最大的 `(bands, rows)`。LSH 只召回候选，最终是否判重仍用精确 Jaccard 校验，
且候选按索引升序遍历，保证与贪心版一样保留最早出现的文档。

### GRPO 掩码与归一化
记 `w` 为归一化权重（总和为 1）：
- 无 mask：`w = 1/N`（与旧实现一致）
- 有 mask：`w = mask / sum(mask)`
- `sequence_normalize=True`（要求 2-D `(B, T)`）：`w[b,t] = mask[b,t] / (count_b * B)`

损失 `-sum(w * min(r·A, clip(r)·A)) + beta * sum(w * k3)`，梯度 `w * (-dobj + beta * dk3)`，掩码位置恒为 0。

## 3. 新增测试

`python/tests/test_industrial_hardening.py` 共 25 个新用例（参数化展开后），覆盖：
KV Cache 等价性与生成、checkpoint 往返、AdamW/裁剪、FlashAttention 反向数值梯度（causal/非 causal）、
批量分词 padding/truncation、LSH 去重与流式 JSONL、身份证脱敏、GRPO mask/序列归一化/非对称裁剪的数值梯度、
多指标评测/CI/错误隔离/JSONL 数据集、不等长 DDP 加权等价、梯度累积、Scaling 诊断与序列化、
RAG 元数据过滤/索引往返、Agent 工具超时、OpenAI 重试。

本地或 CI 运行：

```bash
cd python && pip install -e ".[dev]" && pytest -q
```