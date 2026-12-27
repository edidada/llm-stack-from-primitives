"""GRPO (Group Relative Policy Optimization) core math, implemented from scratch in NumPy.

对应 docs/07-grpo.md。与 PPO 的核心区别：不训练独立 critic（价值网络），而是对每个 prompt
采样 G 个响应，用组内奖励的均值/标准差归一化得到优势（组内 baseline）：

    A_i = (r_i - mean(r)) / (std(r) + eps)
    ratio_i = exp(log π_θ(y_i) - log π_old(y_i))
    L_surr = -E[ min(ratio * A, clip(ratio, 1-eps, 1+eps) * A) ] + beta * KL(π_θ || π_ref)

KL 使用无偏、非负的 k3 估计器：  k3 = r - log r - 1,  r = π_ref / π_θ

注意：如果组内所有响应奖励完全相同（全 0 或全 1），std=0、A_i 全部坍缩为 0，没有梯度信号。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Array = np.ndarray


def group_relative_advantages(rewards: Array, eps: float = 1e-8) -> Array:
    """按行（每个 prompt 一组）做组内标准化优势。rewards: (num_prompts, group_size)。"""
    rewards = np.asarray(rewards, dtype=np.float64)
    if rewards.ndim != 2:
        raise ValueError("rewards must be shaped (num_prompts, group_size)")
    mean = rewards.mean(axis=-1, keepdims=True)
    std = rewards.std(axis=-1, keepdims=True)  # population std (ddof=0)，与 GRPO 论文一致
    adv = (rewards - mean) / (std + eps)
    # 组内奖励完全相同时 (rewards - mean) 为 0，优势自然坍缩为 0（无梯度信号，属正常行为）
    return adv


def k3_kl(logps: Array, ref_logps: Array) -> Array:
    """k3 KL estimator: r - log r - 1, r = π_ref / π_θ = exp(ref_logps - logps)."""
    r = np.exp(np.asarray(ref_logps) - np.asarray(logps))
    return r - np.log(r) - 1.0


def clipped_surrogate_objective(
    logps: Array, old_logps: Array, advantages: Array, clip_eps: float = 0.2
) -> Array:
    """逐元素的目标值（需要被最大化）：min(ratio * A, clip(ratio, 1-eps, 1+eps) * A)。"""
    ratio = np.exp(np.asarray(logps) - np.asarray(old_logps))
    unclipped = ratio * advantages
    clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    return np.minimum(unclipped, clipped)


def grpo_loss(
    logps: Array,
    old_logps: Array,
    ref_logps: Array,
    advantages: Array,
    clip_eps: float = 0.2,
    beta: float = 0.04,
) -> float:
    """GRPO 标量损失（最小化）：-mean(surrogate) + beta * mean(k3_kl)."""
    obj = clipped_surrogate_objective(logps, old_logps, advantages, clip_eps).mean()
    kl = k3_kl(logps, ref_logps).mean()
    return float(-obj + beta * kl)


def grpo_loss_and_grad(
    logps: Array,
    old_logps: Array,
    ref_logps: Array,
    advantages: Array,
    clip_eps: float = 0.2,
    beta: float = 0.04,
) -> tuple[float, Array]:
    """返回 (loss, d loss / d logps)，梯度为解析手写，测试中与数值梯度逐项比对。

    推导：
        surrogate 逐元素 obj = min(u, c)，其中 u = r * A, c = clip(r, 1-eps, 1+eps) * A, r = exp(logp - old)
        d obj / d logp = r * A  若 u <= c（未被裁剪一侧，含裁剪区间内部 u == c）
                       = 0      若 u > c（被裁剪一侧：ratio 越界且 advantage 会把目标推得更远）
        k3 对 logp 的导数: d/dlogp [r_ref - log r_ref - 1] = 1 - r_ref
    """
    logps = np.asarray(logps, dtype=np.float64)
    old_logps = np.asarray(old_logps, dtype=np.float64)
    ref_logps = np.asarray(ref_logps, dtype=np.float64)
    advantages = np.asarray(advantages, dtype=np.float64)
    n = logps.size

    ratio = np.exp(logps - old_logps)
    unclipped = ratio * advantages
    clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    use_unclipped = unclipped <= clipped

    obj = np.minimum(unclipped, clipped).mean()
    r_ref = np.exp(ref_logps - logps)
    kl = (r_ref - np.log(r_ref) - 1.0).mean()
    loss = float(-obj + beta * kl)

    dobj = np.where(use_unclipped, unclipped, 0.0)  # d obj / d logp
    dkl = 1.0 - r_ref  # d k3 / d logp
    grad = -dobj / n + beta * dkl / n
    return loss, grad


# --------------------------------------------------------------------------- #
# 一个可运行的最小示例：K 臂 bandit 上的 GRPO
# --------------------------------------------------------------------------- #
@dataclass
class BanditGRPOResult:
    theta: Array
    probs: Array
    initial_expected_reward: float
    final_expected_reward: float
    losses: list[float]


def train_bandit_grpo(
    arm_rewards: Array,
    steps: int = 150,
    group_size: int = 16,
    lr: float = 0.2,
    clip_eps: float = 0.2,
    beta: float = 0.02,
    seed: int = 0,
) -> BanditGRPOResult:
    """单状态 K 臂 bandit：策略 π_θ(a) = softmax(θ)_a。

    每个 step：从当前策略采样 G 个动作 → 取奖励 → 组内归一化优势 → 用 GRPO 损失
    （ratio / clip / k3 KL）对 θ 做一步梯度更新。策略梯度部分用 score function:
        d log π_θ(a) / d θ = e_a - softmax(θ)
    """
    arm_rewards = np.asarray(arm_rewards, dtype=np.float64)
    k = arm_rewards.size
    rng = np.random.default_rng(seed)

    def softmax(z: Array) -> Array:
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    theta = np.zeros(k, dtype=np.float64)
    ref_theta = theta.copy()  # π_ref 固定为初始策略
    initial = float((softmax(theta) * arm_rewards).sum())
    losses: list[float] = []

    for _ in range(steps):
        p = softmax(theta)
        actions = rng.choice(k, size=group_size, p=p)
        rewards = arm_rewards[actions].reshape(1, group_size)
        adv = group_relative_advantages(rewards)[0]  # (G,)

        logps = np.log(p[actions])
        old_logps = logps.copy()  # 单步更新：π_old == 当前采样策略
        ref_logps = np.log(softmax(ref_theta)[actions])

        loss, dlogps = grpo_loss_and_grad(logps, old_logps, ref_logps, adv, clip_eps=clip_eps, beta=beta)
        losses.append(loss)

        # score-function: d logp_i / d theta = onehot(a_i) - p
        onehot = np.zeros((group_size, k), dtype=np.float64)
        onehot[np.arange(group_size), actions] = 1.0
        dtheta = ((onehot - p[None, :]) * dlogps[:, None]).sum(axis=0)
        theta = theta - lr * dtheta

    final_probs = softmax(theta)
    return BanditGRPOResult(
        theta=theta,
        probs=final_probs,
        initial_expected_reward=initial,
        final_expected_reward=float((final_probs * arm_rewards).sum()),
        losses=losses,
    )