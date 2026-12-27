# 07 · GRPO 对齐：组相对策略优化

## 1. 核心结论

GRPO（Group Relative Policy Optimization）是 DeepSeek-R1 / DeepSeekMath 背后的 RL 算法。
与 PPO 的核心区别：**不训练独立的 critic（价值网络）**，而是对每个 prompt 采样 G 个响应，
用组内奖励的均值和标准差作为 baseline 来计算优势。

## 2. 算法要点

- 对每个 prompt，生成 `G` 个响应（如 `G=8`），计算各自奖励 `r_1..r_G`
- 优势归一化：
  `A_i = (r_i - mean(r)) / (std(r) + ε)`（population std，ddof=0）
- 损失函数：
  `L = -E[ min(ratio · A, clip(ratio, 1-ε, 1+ε) · A) ] + β · KL(π_θ || π_ref)`
  其中 `ratio = exp(log π_θ - log π_old)`
- KL 用无偏非负的 **k3 估计器**：`r = π_ref/π_θ`，`k3 = r - log r - 1`
- 如果组内所有响应奖励相同（如全 0 或全 1），`std = 0`，所有优势坍缩为 0，无梯度信号
  —— 这是正常行为，说明该 prompt 对当前策略没有区分度

## 3. 本仓库实现（`python/llm_stack/grpo.py`，纯 NumPy）

| 函数 | 说明 |
| --- | --- |
| `group_relative_advantages(rewards, eps=1e-8)` | 按行做组内标准化，输出 `(num_prompts, group_size)` |
| `k3_kl(logps, ref_logps)` | `r - log r - 1`，测试验证恒 ≥ 0 且与 ref 相同分布时为 0 |
| `clipped_surrogate_objective(...)` | `min(ratio·A, clip(ratio, 1-ε, 1+ε)·A)` |
| `grpo_loss(...)` | `-mean(surrogate) + β·mean(k3_kl)` |
| `grpo_loss_and_grad(...)` | 返回 `(loss, d loss / d logps)` —— **手写解析梯度**，与中心差分逐项比对（`rtol=1e-5`） |
| `train_bandit_grpo(arm_rewards, ...)` | 可运行的端到端 bandit 示例：softmax 策略 + 采样 G 个动作 + 组内优势 + GRPO 损失更新 |

### 解析梯度推导（实现里的注释）

- surrogate 逐元素 `obj = min(u, c)`，`u = r·A`，`c = clip(r, 1-ε, 1+ε)·A`，`r = exp(logp - old)`
  - `d obj / d logp = r·A`，若 `u <= c`（未被裁剪的一侧，含裁剪区间内部 `u == c`）
  - `d obj / d logp = 0`，若 `u > c`（ratio 越界且 advantage 会把目标继续推远，梯度被裁剪截断）
- k3 对 logp 的导数：`1 - r_ref`

测试专门验证：`ratio = e ≈ 2.72` 且 A>0 时梯度为 0；`ratio = e^-1` 且 A>0 时梯度为 `-r·A/N`。

### bandit 示例（端到端学习信号验证）

策略 `π_θ(a) = softmax(θ)_a`，奖励表 `[0, 0.1, 0.2, 1.0]`：
每步采样 `G=32` 个动作 → 取奖励 → 组内优势 → GRPO loss（ratio/clip/k3）→ score-function 梯度 `e_a - p` 更新 θ。
测试断言：120 步后期望奖励提升 > 0.4、最优臂概率 `> 0.8`；带 KL 惩罚（β=0.02）的版本仍能学到最优臂。

## 4. 实操入口

- 本仓库：`python/llm_stack/grpo.py` + `python/tests/test_grpo.py`
- 上游参考：
  - `third_party/grpo-from-scratch`（`upul/grpo-from-scratch`）：不依赖 TRL，手写分组采样、组相对优势、裁剪代理目标、KL 惩罚，在 Qwen2.5-1.5B 上 GSM8K 从 80.0% → 83.0%
  - `third_party/llm-from-scratch`：RLVR/GRPO 教 124M 模型做两位数加法
  - `third_party/modern-llm-notebook`：RLHF/PPO/DPO notebook
- 用 TRL 的 `GRPOTrainer` / Unsloth + LoRA 的实际训练（Azure Databricks 的 Gemma 解 Sudoku notebook 路径）需要 GPU
  → 对应 CI 任务 `grpo-training` 在 `.github/workflows/gpu-paused.yml` 中**已暂停**

## 5. 工程提示与踩坑

- **权重都 0 时检查 std 定义**：ddof=0 与 ddof=1 只差常数因子，优势会整体缩放，但 `eps` 的位置要与参考实现保持一致
- **token 级 logp**：真实实现里 logps 是 `(group_size, seq_len)` 的序列 log 概率，损失按 token 数平均后再乘 KL 系数 β
- **off-policy 多步更新**：`π_old` 只在每次采样后快照一次（PPO 式多 epoch）；本实现单步更新时 `π_old == π_θ`，ratio 恒为 1
- **KL 方向**：k3 估计的是 `KL(π_θ || π_ref)`，代码里 `r = exp(ref - θ)`，符号写反会让惩罚方向相反
- **奖励设计**：二值奖励（0/1）在 G=8 时约有 1/2^G 概率全同（无梯度），增大 G 或引入 shaping reward 可缓解

## 6. 可操作入口

```bash
cd python && pytest -q tests/test_grpo.py -v
python -c "
from llm_stack.grpo import train_bandit_grpo
r = train_bandit_grpo([0,0.1,0.2,1.0], steps=120, group_size=32, lr=0.3, beta=0.0)
print(r.initial_expected_reward, '->', r.final_expected_reward, r.probs)"
```