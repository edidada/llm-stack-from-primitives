"""Scaling Law fitting: L(N) = a * N^(-alpha) + c and the joint L(N, D) form.

对应 docs/05-scaling-law.md。要点：
    - 明确记录拟合方程、数据范围与拟合方法，否则结论不可复现
    - 单变量：给定 alpha，模型对 (a, c) 是线性的，可直接最小二乘；对 alpha 做一维网格搜索
    - 联合 Zhang et al. (2022) 形式: L(N, D) = E + A / N^alpha + B / D^beta
      （给定 alpha, beta 后对 E, A, B 线性最小二乘，再对 alpha, beta 做二维粗网格 + 局部细化）
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Array = np.ndarray


@dataclass
class PowerLawFit:
    a: float
    alpha: float
    c: float
    rmse: float

    def predict(self, n: Array | float) -> Array | float:
        return self.a * np.power(n, -self.alpha) + self.c


@dataclass
class JointScalingFit:
    e: float
    a: float
    alpha: float
    b: float
    beta: float
    rmse: float

    def predict(self, n: Array | float, d: Array | float) -> Array | float:
        return self.e + self.a * np.power(n, -self.alpha) + self.b * np.power(d, -self.beta)


def _rmse(residual: Array) -> float:
    return float(np.sqrt(np.mean(residual**2)))


def fit_power_law(n: Array, loss: Array, alpha_grid: Array | None = None) -> PowerLawFit:
    """Fit L(N) = a * N^(-alpha) + c via profile least squares + grid search over alpha."""
    n = np.asarray(n, dtype=np.float64)
    loss = np.asarray(loss, dtype=np.float64)
    if n.shape != loss.shape or n.ndim != 1 or n.size < 3:
        raise ValueError("need at least 3 (N, L) pairs")
    if np.any(n <= 0):
        raise ValueError("N must be positive")

    if alpha_grid is None:
        alpha_grid = np.linspace(0.01, 1.5, 1500)
    alpha_grid = np.asarray(alpha_grid, dtype=np.float64)

    best: PowerLawFit | None = None
    for alpha in alpha_grid:
        x = np.power(n, -alpha)
        design = np.stack([x, np.ones_like(x)], axis=1)  # L = a*x + c
        coef, *_ = np.linalg.lstsq(design, loss, rcond=None)
        a, c = float(coef[0]), float(coef[1])
        if a <= 0 or c < 0:
            continue  # 物理上 loss 随规模下降且存在不可约下界
        resid = loss - design @ coef
        rmse = _rmse(resid)
        if best is None or rmse < best.rmse:
            best = PowerLawFit(a=a, alpha=float(alpha), c=c, rmse=rmse)
    if best is None:
        raise RuntimeError("no valid (a>0, c>=0) fit found; check the data or widen alpha_grid")

    # 局部细化 alpha（在最优解附近再搜一次）
    step = float(alpha_grid[1] - alpha_grid[0]) if alpha_grid.size > 1 else 1e-3
    fine = np.linspace(max(1e-4, best.alpha - 10 * step), best.alpha + 10 * step, 401)
    for alpha in fine:
        x = np.power(n, -alpha)
        design = np.stack([x, np.ones_like(x)], axis=1)
        coef, *_ = np.linalg.lstsq(design, loss, rcond=None)
        a, c = float(coef[0]), float(coef[1])
        if a <= 0 or c < 0:
            continue
        rmse = _rmse(loss - design @ coef)
        if rmse < best.rmse:
            best = PowerLawFit(a=a, alpha=float(alpha), c=c, rmse=rmse)
    return best


def fit_joint_scaling(
    n: Array, d: Array, loss: Array, coarse_points: int = 40
) -> JointScalingFit:
    """Fit L(N, D) = E + A*N^(-alpha) + B*D^(-beta) via coarse 2-D grid + local refinement."""
    n = np.asarray(n, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    loss = np.asarray(loss, dtype=np.float64)
    if not (n.shape == d.shape == loss.shape) or n.ndim != 1 or n.size < 4:
        raise ValueError("need at least 4 (N, D, L) triples")
    if np.any(n <= 0) or np.any(d <= 0):
        raise ValueError("N and D must be positive")

    ones = np.ones_like(n)

    def eval_ab(alpha: float, beta: float) -> tuple[float, float, float, float] | None:
        design = np.stack([np.power(n, -alpha), np.power(d, -beta), ones], axis=1)
        coef, *_ = np.linalg.lstsq(design, loss, rcond=None)
        e, a, b = float(coef[2]), float(coef[0]), float(coef[1])
        if a <= 0 or b <= 0 or e < 0:
            return None
        rmse = _rmse(loss - design @ coef)
        return e, a, b, rmse

    alphas = np.linspace(0.05, 1.0, coarse_points)
    betas = np.linspace(0.05, 1.0, coarse_points)
    best: JointScalingFit | None = None
    for alpha in alphas:
        for beta in betas:
            res = eval_ab(float(alpha), float(beta))
            if res is None:
                continue
            e, a, b, rmse = res
            if best is None or rmse < best.rmse:
                best = JointScalingFit(e=e, a=a, alpha=float(alpha), b=b, beta=float(beta), rmse=rmse)
    if best is None:
        raise RuntimeError("no valid joint fit found")

    # 局部细化
    da = float(alphas[1] - alphas[0]) if coarse_points > 1 else 0.02
    db = float(betas[1] - betas[0]) if coarse_points > 1 else 0.02
    for alpha in np.linspace(max(1e-4, best.alpha - 3 * da), best.alpha + 3 * da, 25):
        for beta in np.linspace(max(1e-4, best.beta - 3 * db), best.beta + 3 * db, 25):
            res = eval_ab(float(alpha), float(beta))
            if res is None:
                continue
            e, a, b, rmse = res
            if rmse < best.rmse:
                best = JointScalingFit(e=e, a=a, alpha=float(alpha), b=b, beta=float(beta), rmse=rmse)
    return best


def optimal_n_d_allocation(compute_flops: float, fit: JointScalingFit) -> tuple[float, float]:
    """(极简示意) 给定算力预算 C ≈ 6ND，在联合拟合下给出 (N*, D*) 的近似最优分配
    （D* / N* 即最优 token 与参数比）。

    对 L = E + A/N^alpha + B/D^beta，约束 6ND = C 下拉格朗日条件：
        alpha*A*N^(-alpha) = beta*B*D^(-beta)
    与 6ND = C 联立数值求解（对 log N 做二分）。
    """
    if compute_flops <= 0:
        raise ValueError("compute_flops must be positive")

    def f(log_n: float) -> float:
        n = np.exp(log_n)
        d = compute_flops / (6.0 * n)
        return fit.alpha * fit.a * n ** (-fit.alpha) - fit.beta * fit.b * d ** (-fit.beta)

    lo, hi = np.log(1e3), np.log(compute_flops / 6.0 / 1e3)
    f_lo, f_hi = f(lo), f(hi)
    if f_lo * f_hi > 0:  # 边界内无根时返回边界点，避免死循环
        return float(np.exp(lo)), float(compute_flops / (6.0 * np.exp(lo)))
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    n_star = float(np.exp(0.5 * (lo + hi)))
    d_star = float(compute_flops / (6.0 * n_star))
    return n_star, d_star