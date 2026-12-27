import numpy as np

from llm_stack.scaling_law import fit_joint_scaling, fit_power_law, optimal_n_d_allocation


def test_fit_power_law_recovers_known_parameters():
    a_true, alpha_true, c_true = 400.0, 0.34, 1.69
    n = np.logspace(7, 11, 12)
    loss = a_true * n ** (-alpha_true) + c_true

    fit = fit_power_law(n, loss)
    assert fit.rmse < 1e-4
    assert abs(fit.alpha - alpha_true) < 0.01
    assert abs(fit.a - a_true) / a_true < 0.05
    assert abs(fit.c - c_true) < 0.05
    # 外推单调下降并趋近不可约损失 c
    bigger = n[-1] * 10
    assert fit.predict(bigger) < fit.predict(n[-1])
    assert fit.predict(1e15) > c_true * 0.5


def test_fit_power_law_is_robust_to_small_noise():
    a_true, alpha_true, c_true = 100.0, 0.28, 2.0
    rng = np.random.default_rng(0)
    n = np.logspace(6, 10, 20)
    loss = a_true * n ** (-alpha_true) + c_true + rng.normal(scale=1e-3, size=n.size)

    fit = fit_power_law(n, loss)
    assert abs(fit.alpha - alpha_true) < 0.03
    assert fit.rmse < 5e-3


def test_fit_joint_scaling_recovers_parameters():
    e_true, a_true, alpha_true, b_true, beta_true = 1.69, 406.4, 0.34, 410.7, 0.28
    rng = np.random.default_rng(1)
    n = np.logspace(7, 9, 5)
    d = np.logspace(8, 10, 5)
    nn, dd = np.meshgrid(n, d)
    n_flat, d_flat = nn.ravel(), dd.ravel()
    loss = e_true + a_true * n_flat ** (-alpha_true) + b_true * d_flat ** (-beta_true)

    fit = fit_joint_scaling(n_flat, d_flat, loss, coarse_points=25)
    assert fit.rmse < 1e-2
    assert abs(fit.alpha - alpha_true) < 0.05
    assert abs(fit.beta - beta_true) < 0.05
    assert abs(fit.e - e_true) < 0.3


def test_optimal_allocation_balances_marginal_returns():
    e_true, a_true, alpha_true, b_true, beta_true = 1.69, 406.4, 0.34, 410.7, 0.28
    nn, dd = np.meshgrid(np.logspace(7, 9, 5), np.logspace(8, 10, 5))
    n_flat, d_flat = nn.ravel(), dd.ravel()
    loss = e_true + a_true * n_flat ** (-alpha_true) + b_true * d_flat ** (-beta_true)
    fit = fit_joint_scaling(n_flat, d_flat, loss, coarse_points=25)

    c = 1e21
    n_star, d_star = optimal_n_d_allocation(c, fit)
    assert n_star > 0 and d_star > 0
    # 约束 6ND = C 满足
    assert np.isclose(6 * n_star * d_star, c, rtol=1e-3)
    # 最优分配下 token/参数 比应在合理区间（Chinchilla 约 20）
    assert 5 < d_star / n_star < 100