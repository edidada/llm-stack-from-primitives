"""Scaled dot-product attention: naive O(N^2) HBM materialisation vs tiled online-softmax.

对应 docs/03-flash-attention.md 的 Stage 1（纯 Python / NumPy 版本）：
    - naive_attention: 先把完整 S = QK^T 物化，再 softmax，再乘 V
    - flash_attention: 分块 + 在线 softmax，维护 (m_i, l_i, O_i) 三个状态，不落盘 N x N 矩阵
    - lse_reference: log-sum-exp 的参考实现，用于校验在线 softmax 的数值正确性

注意力矩阵的数学定义与 PyTorch SDPA 一致：
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d) + mask) V
输入支持 (H, T, D) 或 (B, H, T, D)，输出与输入秩相同。
"""

from __future__ import annotations

import numpy as np

Array = np.ndarray


def _as_4d(q: Array, k: Array, v: Array) -> tuple[Array, Array, Array, bool]:
    was_3d = q.ndim == 3
    if was_3d:
        q, k, v = q[None], k[None], v[None]
    elif q.ndim != 4:
        raise ValueError(f"expected 3D or 4D tensors, got q.ndim={q.ndim}")
    if q.shape[:2] != k.shape[:2] or k.shape[:2] != v.shape[:2]:
        raise ValueError(f"unexpected shapes q={q.shape} k={k.shape} v={v.shape}")
    if q.shape[-1] != k.shape[-1] or k.shape[-1] != v.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise ValueError(f"unexpected shapes q={q.shape} k={k.shape} v={v.shape}")
    return q, k, v, was_3d


def softmax(x: Array, axis: int = -1) -> Array:
    """Numerically stable softmax."""
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def _causal_mask(t_q: int, t_k: int, q_offset: int = 0) -> Array:
    """True 表示需要屏蔽的位置：key 的全局位置晚于 query 的全局位置。"""
    qi = np.arange(t_q)[:, None] + q_offset
    kj = np.arange(t_k)[None, :]
    return kj > qi


def naive_attention(q: Array, k: Array, v: Array, causal: bool = False) -> Array:
    """Materialise the full T x T score matrix (the baseline FlashAttention avoids)."""
    q4, k4, v4, was_3d = _as_4d(q, k, v)
    t_q, t_k = q4.shape[-2], k4.shape[-2]
    d = q4.shape[-1]
    scores = q4 @ np.swapaxes(k4, -1, -2) / np.sqrt(d)
    if causal:
        scores = np.where(_causal_mask(t_q, t_k), -np.inf, scores)
    probs = softmax(scores, axis=-1)
    out = probs @ v4
    return out[0] if was_3d else out


def lse_reference(q: Array, k: Array, causal: bool = False) -> Array:
    """logsumexp(Q K^T / sqrt(d)) 的参考实现，用于校验在线 softmax 的 running max / l。"""
    q4, k4, _, was_3d = _as_4d(q, k, k)
    t_q, t_k = q4.shape[-2], k4.shape[-2]
    d = q4.shape[-1]
    scores = q4 @ np.swapaxes(k4, -1, -2) / np.sqrt(d)
    if causal:
        scores = np.where(_causal_mask(t_q, t_k), -np.inf, scores)
    mx = np.max(scores, axis=-1, keepdims=True)
    lse = (mx + np.log(np.sum(np.exp(scores - mx), axis=-1, keepdims=True)))[..., 0]
    return lse[0] if was_3d else lse


def flash_attention(
    q: Array,
    k: Array,
    v: Array,
    block_size: int = 4,
    causal: bool = False,
    return_lse: bool = False,
):
    """Tiled attention with online softmax (IO-aware, no N x N matrix materialised).

    对每个 query 分块 i:
        m_i = -inf, l_i = 0, O_i = 0
        对每个 key/value 分块 j:
            S_ij = Q_i K_j^T / sqrt(d)      # 只在片上（小块）出现
            m_new = max(m_i, rowmax(S_ij))
            P_ij  = exp(S_ij - m_new)
            alpha = exp(m_i - m_new)
            l_i = alpha * l_i + rowsum(P_ij)
            O_i = alpha * O_i + P_ij V_j
            m_i = m_new
        O_i = O_i / l_i
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    q4, k4, v4, was_3d = _as_4d(q, k, v)
    bsz, num_heads, t_q, d = q4.shape
    t_k = k4.shape[-2]
    dtype = np.result_type(q4, k4, v4, np.float32)

    out = np.zeros((bsz, num_heads, t_q, d), dtype=dtype)
    lse = np.zeros((bsz, num_heads, t_q), dtype=dtype)
    scale = 1.0 / np.sqrt(d)

    for i0 in range(0, t_q, block_size):
        i1 = min(i0 + block_size, t_q)
        q_i = q4[:, :, i0:i1, :]  # (B, H, Bc, D)

        m = np.full((bsz, num_heads, i1 - i0), -np.inf, dtype=dtype)
        l = np.zeros((bsz, num_heads, i1 - i0), dtype=dtype)
        acc = np.zeros((bsz, num_heads, i1 - i0, d), dtype=dtype)

        for j0 in range(0, t_k, block_size):
            j1 = min(j0 + block_size, t_k)
            k_j = k4[:, :, j0:j1, :]
            v_j = v4[:, :, j0:j1, :]

            s = (q_i @ np.swapaxes(k_j, -1, -2)) * scale  # (B, H, Bc, Bj)
            if causal:
                mask = np.arange(j0, j1)[None, :] > np.arange(i0, i1)[:, None]
                s = np.where(mask[None, None, :, :], -np.inf, s)

            rowmax = np.max(s, axis=-1)  # (B, H, Bc)
            m_new = np.maximum(m, rowmax)
            # 若整行都被屏蔽，m_new 仍为 -inf：用 0 占位避免 -inf - (-inf) = nan
            safe_m = np.where(np.isfinite(m_new), m_new, 0.0)
            p = np.exp(s - safe_m[..., None])
            alpha = np.where(np.isfinite(m), np.exp(m - safe_m), 0.0)

            l = alpha * l + p.sum(axis=-1)
            acc = alpha[..., None] * acc + p @ v_j
            m = m_new

        out[:, :, i0:i1, :] = acc / l[..., None]
        lse[:, :, i0:i1] = m + np.log(l)

    if was_3d:
        out, lse = out[0], lse[0]
    if return_lse:
        return out, lse
    return out


def flash_attention_backward(
    q: Array,
    k: Array,
    v: Array,
    out: Array,
    grad_out: Array,
    lse: Array,
    block_size: int = 4,
    causal: bool = False,
) -> tuple[Array, Array, Array]:
    """FlashAttention 反向传播（FlashAttention-2 思路：用 LSE 重算 P，不落盘 N×N 矩阵）。

    参数:
        q, k, v : 与 flash_attention 前向相同，支持 (H, T, D) 或 (B, H, T, D)
        out     : 前向输出（与 q 同秩同形状）
        grad_out: 损失对 out 的梯度（与 out 同形）
        lse     : 前向返回的 logsumexp，形状 (B, H, T_q) 或 (H, T_q)
    返回 (dq, dk, dv)，形状分别与 q, k, v 相同。

    公式（每行 i）:
        D_i = sum_j P_ij dP_ij = dO_i · O_i
        dV_j  += P_ij^T dO_i
        dS_ij  = P_ij * (dP_ij - D_i),  dP_ij = dO_i V_j^T
        dQ_i  += (dS_ij * scale) K_j;   dK_j += (dS_ij * scale)^T Q_i
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    q4, k4, v4, was_3d = _as_4d(q, k, v)
    if was_3d:
        out4 = out[None] if out.ndim == 3 else out
        do4 = grad_out[None] if grad_out.ndim == 3 else grad_out
        lse4 = lse[None] if lse.ndim == 2 else lse
    else:
        out4, do4, lse4 = out, grad_out, lse
    if out4.shape != q4.shape or do4.shape != q4.shape:
        raise ValueError(f"shape mismatch: q={q4.shape} out={out4.shape} grad_out={do4.shape}")
    if lse4.shape != q4.shape[:-1]:
        raise ValueError(f"lse shape {lse4.shape} does not match query shape {q4.shape[:-1]}")

    bsz, num_heads, t_q, d = q4.shape
    t_k = k4.shape[-2]
    scale = 1.0 / np.sqrt(d)
    dq = np.zeros_like(q4)
    dk = np.zeros_like(k4)
    dv = np.zeros_like(v4)
    delta = np.sum(do4 * out4, axis=-1)  # (B, H, T_q) = D_i

    for i0 in range(0, t_q, block_size):
        i1 = min(i0 + block_size, t_q)
        q_i = q4[:, :, i0:i1, :]
        do_i = do4[:, :, i0:i1, :]
        lse_i = lse4[:, :, i0:i1]
        delta_i = delta[:, :, i0:i1]
        dq_i = np.zeros_like(q_i)
        for j0 in range(0, t_k, block_size):
            j1 = min(j0 + block_size, t_k)
            k_j = k4[:, :, j0:j1, :]
            v_j = v4[:, :, j0:j1, :]
            s = (q_i @ np.swapaxes(k_j, -1, -2)) * scale
            if causal:
                mask = np.arange(j0, j1)[None, :] > np.arange(i0, i1)[:, None]
                s = np.where(mask[None, None, :, :], -np.inf, s)
            p = np.exp(s - lse_i[..., None])  # 被屏蔽位置为 exp(-inf) = 0
            dv[:, :, j0:j1, :] += np.swapaxes(p, -1, -2) @ do_i
            dp = do_i @ np.swapaxes(v_j, -1, -2)  # (B, H, Bc, Bj)
            ds = p * (dp - delta_i[..., None]) * scale
            dq_i += ds @ k_j
            dk[:, :, j0:j1, :] += np.swapaxes(ds, -1, -2) @ q_i
        dq[:, :, i0:i1, :] = dq_i

    if was_3d:
        return dq[0], dk[0], dv[0]
    return dq, dk, dv