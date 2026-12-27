import numpy as np
import pytest

from llm_stack.grpo import (
    clipped_surrogate_objective,
    grpo_loss,
    grpo_loss_and_grad,
    group_relative_advantages,
    k3_kl,
    train_bandit_grpo,
)


def test_group_relative_advantages_normalized():
    rewards = np.array([[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 5.0, 5.0]])
    adv = group_relative_advantages(rewards)
    np.testing.assert_allclose(adv.mean(axis=-1), [0.0, 0.0], atol=1e-12)
    # 组内全相同奖励 -> 优势全 0（无梯度信号）
    same = group_relative_advantages(np.array([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]]))
    np.testing.assert_array_equal(same, np.zeros((2, 4)))


def test_k3_kl_nonnegative_and_zero_when_equal():
    logps = np.log(np.array([0.2, 0.5, 0.3]))
    assert np.all(k3_kl(logps, logps) == 0.0)
    ref = np.log(np.array([0.4, 0.4, 0.2]))
    kl = k3_kl(logps, ref)
    assert np.all(kl >= 0)
    assert kl.sum() > 0


def test_clipping_disables_gradient_when_ratio_too_large():
    # ratio = exp(1.0) >> 1.2，正优势：min 选 clipped 分支 -> 梯度为 0
    old = np.zeros(3)
    new = np.array([1.0, 0.0, -1.0])
    adv = np.array([1.0, 1.0, 1.0])
    loss, grad = grpo_loss_and_grad(new, old, old, adv, clip_eps=0.2, beta=0.0)
    assert grad[0] == 0.0  # ratio=2.718 > 1.2, A>0 -> clipped, no gradient
    assert grad[1] < 0.0  # 正常区域
    # ratio = exp(-1.0) < 0.8, 正优势：min 选 unclipped，梯度为 r*A
    assert grad[2] == pytest.approx(-np.exp(-1.0) / 3.0)


def test_grpo_loss_and_grad_matches_finite_difference():
    rng = np.random.default_rng(0)
    for beta in (0.0, 0.04, 0.2):
        logps = rng.normal(size=12) * 0.3
        old_logps = logps + rng.normal(scale=0.05, size=12)
        ref_logps = logps + rng.normal(scale=0.1, size=12)
        adv = rng.normal(size=12)
        loss, grad = grpo_loss_and_grad(logps, old_logps, ref_logps, adv, clip_eps=0.2, beta=beta)
        assert loss == pytest.approx(grpo_loss(logps, old_logps, ref_logps, adv, clip_eps=0.2, beta=beta))
        eps = 1e-6
        numeric = np.zeros_like(logps)
        for i in range(logps.size):
            plus = logps.copy()
            plus[i] += eps
            minus = logps.copy()
            minus[i] -= eps
            numeric[i] = (
                grpo_loss(plus, old_logps, ref_logps, adv, 0.2, beta)
                - grpo_loss(minus, old_logps, ref_logps, adv, 0.2, beta)
            ) / (2 * eps)
        np.testing.assert_allclose(grad, numeric, rtol=1e-5, atol=1e-7)


def test_clipped_surrogate_bounds():
    ratio = np.array([0.5, 1.0, 2.0])
    logps = np.log(ratio)
    adv = np.array([1.0, 1.0, 1.0])
    obj = clipped_surrogate_objective(logps, np.zeros(3), adv, clip_eps=0.2)
    np.testing.assert_allclose(obj, [0.5, 1.0, 1.2])


def test_bandit_grpo_improves_expected_reward():
    arm_rewards = np.array([0.0, 0.1, 0.2, 1.0])
    res = train_bandit_grpo(arm_rewards, steps=120, group_size=32, lr=0.3, clip_eps=0.2, beta=0.0, seed=0)
    assert res.final_expected_reward > res.initial_expected_reward + 0.4
    assert res.probs.argmax() == 3
    assert res.probs[3] > 0.8


def test_bandit_grpo_with_kl_penalty_still_learns():
    arm_rewards = np.array([0.0, 0.0, 1.0])
    res = train_bandit_grpo(arm_rewards, steps=150, group_size=32, lr=0.3, clip_eps=0.2, beta=0.02, seed=1)
    assert res.final_expected_reward > res.initial_expected_reward + 0.2
    assert res.probs.argmax() == 2