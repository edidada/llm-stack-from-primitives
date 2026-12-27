"""A tiny GPT-style decoder-only Transformer with manual forward/backward in NumPy.

对应 docs/02-transformer.md。为了“从零”且可在纯 CPU CI 中秒级运行，这里不依赖 PyTorch，
手写全部前向与反向传播：

    Embedding(wte + wpe)
      -> [ LayerNorm -> Multi-Head Causal Self-Attention -> Residual
           LayerNorm -> MLP(GELU)                    -> Residual ] x n_layer
      -> LayerNorm -> lm_head -> logits

测试见 tests/test_transformer.py：
    - 因果性：改动未来 token 不影响过去位置的 logits
    - 梯度正确性：手写 backward 与中心差分数值梯度逐项比对
    - 可训练性：在极小语料上做 Adam 训练，loss 显著下降
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Array = np.ndarray


@dataclass
class GPTConfig:
    vocab_size: int = 64
    d_model: int = 32
    n_head: int = 4
    n_layer: int = 2
    d_ff: int = 64
    max_seq_len: int = 64


def gelu(x: Array) -> Array:
    """GPT-2 的 tanh 近似 GELU。"""
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def gelu_backward(x: Array, dout: Array) -> Array:
    c = np.sqrt(2.0 / np.pi)
    u = c * (x + 0.044715 * x**3)
    t = np.tanh(u)
    du = c * (1.0 + 3.0 * 0.044715 * x**2)
    dgelu = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t**2) * du
    return dout * dgelu


def layernorm_forward(x: Array, g: Array, b: Array, eps: float = 1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)  # 有偏方差，与反向公式一致
    xhat = (x - mean) / np.sqrt(var + eps)
    out = xhat * g + b
    return out, (xhat, g, var, eps)


def layernorm_backward(dout: Array, cache) -> tuple[Array, Array, Array]:
    xhat, g, var, eps = cache
    axes = tuple(range(dout.ndim - 1))
    dg = (dout * xhat).sum(axis=axes)
    db = dout.sum(axis=axes)
    dxhat = dout * g
    dx = (1.0 / np.sqrt(var + eps)) * (
        dxhat - dxhat.mean(axis=-1, keepdims=True) - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True)
    )
    return dx, dg, db


def cross_entropy(logits: Array, targets: Array) -> float:
    """logits: (B, T, V), targets: (B, T) -> 平均负对数似然。"""
    b, t, v = logits.shape
    flat = logits.reshape(-1, v)
    flat = flat - flat.max(axis=-1, keepdims=True)
    log_probs = flat - np.log(np.exp(flat).sum(axis=-1, keepdims=True))
    idx = targets.reshape(-1)
    return float(-log_probs[np.arange(idx.size), idx].mean())


class MiniGPT:
    """Decoder-only Transformer with manual backpropagation (float64 以方便梯度检查)."""

    def __init__(self, config: GPTConfig, seed: int = 0, dtype=np.float64) -> None:
        if config.d_model % config.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.config = config
        self.dtype = dtype
        rng = np.random.default_rng(seed)
        c = config.d_model

        def init(name: str, shape: tuple[int, ...], std: float = 0.02) -> None:
            self.params[name] = rng.normal(0.0, std, size=shape).astype(dtype)

        self.params: dict[str, Array] = {}
        init("wte", (config.vocab_size, c))
        init("wpe", (config.max_seq_len, c))
        for l in range(config.n_layer):
            init(f"h{l}.ln1_g", (c,), std=1.0)
            self.params[f"h{l}.ln1_g"][:] = 1.0
            init(f"h{l}.ln1_b", (c,), std=0.0)
            init(f"h{l}.wq", (c, c))
            init(f"h{l}.wk", (c, c))
            init(f"h{l}.wv", (c, c))
            init(f"h{l}.wo", (c, c))
            init(f"h{l}.ln2_g", (c,), std=1.0)
            self.params[f"h{l}.ln2_g"][:] = 1.0
            init(f"h{l}.ln2_b", (c,), std=0.0)
            init(f"h{l}.w1", (c, config.d_ff))
            init(f"h{l}.b1", (config.d_ff,), std=0.0)
            init(f"h{l}.w2", (config.d_ff, c))
            init(f"h{l}.b2", (c,), std=0.0)
        init("lnf_g", (c,), std=1.0)
        self.params["lnf_g"][:] = 1.0
        init("lnf_b", (c,), std=0.0)
        init("head_w", (c, config.vocab_size))
        init("head_b", (config.vocab_size,), std=0.0)
        self._cache: dict | None = None

    # ------------------------------------------------------------------ #
    # forward
    # ------------------------------------------------------------------ #
    def forward(self, idx: Array) -> Array:
        idx = np.asarray(idx)
        b, t = idx.shape
        cfg = self.config
        if t > cfg.max_seq_len:
            raise ValueError(f"sequence length {t} exceeds max_seq_len {cfg.max_seq_len}")
        p = self.params
        nh = cfg.n_head
        dh = cfg.d_model // nh
        head_dim_scale = 1.0 / np.sqrt(dh)
        causal = np.triu(np.ones((t, t), dtype=bool), k=1)

        x = p["wte"][idx] + p["wpe"][:t][None, :, :]
        layers = []
        for l in range(cfg.n_layer):
            ln1, ln1_cache = layernorm_forward(x, p[f"h{l}.ln1_g"], p[f"h{l}.ln1_b"])
            q = (ln1 @ p[f"h{l}.wq"]).reshape(b, t, nh, dh).transpose(0, 2, 1, 3)
            k = (ln1 @ p[f"h{l}.wk"]).reshape(b, t, nh, dh).transpose(0, 2, 1, 3)
            v = (ln1 @ p[f"h{l}.wv"]).reshape(b, t, nh, dh).transpose(0, 2, 1, 3)

            scores = (q @ k.transpose(0, 1, 3, 2)) * head_dim_scale
            scores = np.where(causal[None, None, :, :], -1e30, scores)
            scores = scores - scores.max(axis=-1, keepdims=True)
            e = np.exp(scores)
            att = e / e.sum(axis=-1, keepdims=True)
            yh = att @ v  # (B, nh, T, dh)
            y = yh.transpose(0, 2, 1, 3).reshape(b, t, cfg.d_model)
            attn_out = y @ p[f"h{l}.wo"]
            x = x + attn_out

            ln2, ln2_cache = layernorm_forward(x, p[f"h{l}.ln2_g"], p[f"h{l}.ln2_b"])
            pre = ln2 @ p[f"h{l}.w1"] + p[f"h{l}.b1"]
            act = gelu(pre)
            ff = act @ p[f"h{l}.w2"] + p[f"h{l}.b2"]
            x = x + ff

            layers.append(
                {
                    "ln1": ln1,
                    "ln1_cache": ln1_cache,
                    "qh": q,
                    "kh": k,
                    "vh": v,
                    "att": att,
                    "y": y,
                    "ln2": ln2,
                    "ln2_cache": ln2_cache,
                    "pre": pre,
                    "act": act,
                }
            )

        xf, lnf_cache = layernorm_forward(x, p["lnf_g"], p["lnf_b"])
        logits = xf @ p["head_w"] + p["head_b"]
        self._cache = {"idx": idx, "layers": layers, "xf": xf, "lnf_cache": lnf_cache, "logits": logits}
        return logits

    # ------------------------------------------------------------------ #
    # backward
    # ------------------------------------------------------------------ #
    def loss_and_grads(self, idx: Array, targets: Array) -> tuple[float, dict[str, Array]]:
        """前向 + 反向，返回 (平均交叉熵 loss, 与 params 同 key 的梯度字典)。"""
        logits = self.forward(idx)
        assert self._cache is not None
        c = self._cache
        p = self.params
        cfg = self.config
        nh, dh = cfg.n_head, cfg.d_model // cfg.n_head
        idx = c["idx"]
        b, t = idx.shape
        v = cfg.vocab_size

        loss = cross_entropy(logits, targets)

        # dlogits: softmax(logits) - one_hot(target)，再除以 token 总数
        z = logits - logits.max(axis=-1, keepdims=True)
        probs = np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)
        dlogits = probs.copy()
        b_idx = np.arange(b)[:, None]
        t_idx = np.arange(t)[None, :]
        dlogits[b_idx, t_idx, targets] -= 1.0
        dlogits /= b * t

        grads: dict[str, Array] = {}
        flat_xf = c["xf"].reshape(-1, cfg.d_model)
        grads["head_w"] = flat_xf.T @ dlogits.reshape(-1, v)
        grads["head_b"] = dlogits.sum(axis=(0, 1))
        dx = dlogits @ p["head_w"].T
        dx, grads["lnf_g"], grads["lnf_b"] = layernorm_backward(dx, c["lnf_cache"])

        for l in reversed(range(cfg.n_layer)):
            lc = c["layers"][l]
            # ---- MLP 分支 ----
            grads[f"h{l}.w2"] = lc["act"].reshape(-1, cfg.d_ff).T @ dx.reshape(-1, cfg.d_model)
            grads[f"h{l}.b2"] = dx.sum(axis=(0, 1))
            dact = dx @ p[f"h{l}.w2"].T
            dpre = gelu_backward(lc["pre"], dact)
            grads[f"h{l}.w1"] = lc["ln2"].reshape(-1, cfg.d_model).T @ dpre.reshape(-1, cfg.d_ff)
            grads[f"h{l}.b1"] = dpre.sum(axis=(0, 1))
            dln2 = dpre @ p[f"h{l}.w1"].T
            dx_ln2, grads[f"h{l}.ln2_g"], grads[f"h{l}.ln2_b"] = layernorm_backward(dln2, lc["ln2_cache"])
            dx = dx + dx_ln2

            # ---- Attention 分支 ----
            grads[f"h{l}.wo"] = lc["y"].reshape(-1, cfg.d_model).T @ dx.reshape(-1, cfg.d_model)
            dy = dx @ p[f"h{l}.wo"].T
            dyh = dy.reshape(b, t, nh, dh).transpose(0, 2, 1, 3)

            att = lc["att"]
            dvh = att.transpose(0, 1, 3, 2) @ dyh
            datt = dyh @ lc["vh"].transpose(0, 1, 3, 2)
            # softmax 反向: ds = p * (dp - sum(dp * p))
            dscores = att * (datt - (datt * att).sum(axis=-1, keepdims=True))
            dscores = dscores / np.sqrt(dh)
            dqh = dscores @ lc["kh"]
            dkh = dscores.transpose(0, 1, 3, 2) @ lc["qh"]
            dq = dqh.transpose(0, 2, 1, 3).reshape(b, t, cfg.d_model)
            dk = dkh.transpose(0, 2, 1, 3).reshape(b, t, cfg.d_model)
            dv = dvh.transpose(0, 2, 1, 3).reshape(b, t, cfg.d_model)

            flat_ln1 = lc["ln1"].reshape(-1, cfg.d_model)
            grads[f"h{l}.wq"] = flat_ln1.T @ dq.reshape(-1, cfg.d_model)
            grads[f"h{l}.wk"] = flat_ln1.T @ dk.reshape(-1, cfg.d_model)
            grads[f"h{l}.wv"] = flat_ln1.T @ dv.reshape(-1, cfg.d_model)
            dln1 = dq @ p[f"h{l}.wq"].T + dk @ p[f"h{l}.wk"].T + dv @ p[f"h{l}.wv"].T
            dx_ln1, grads[f"h{l}.ln1_g"], grads[f"h{l}.ln1_b"] = layernorm_backward(dln1, lc["ln1_cache"])
            dx = dx + dx_ln1

        # ---- Embedding 反向 ----
        grads["wte"] = np.zeros_like(p["wte"])
        np.add.at(grads["wte"], idx, dx)
        grads["wpe"] = np.zeros_like(p["wpe"])
        grads["wpe"][:t] = dx.sum(axis=0)
        self._cache = None
        return loss, grads


class Adam:
    """Adam optimizer (decoupled weight decay 未启用，保持最小实现)."""

    def __init__(self, params: dict[str, Array], lr: float = 3e-3, betas=(0.9, 0.999), eps: float = 1e-8):
        self.params = params
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.step_count = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads: dict[str, Array]) -> None:
        b1, b2 = self.betas
        self.step_count += 1
        t = self.step_count
        for k, param in self.params.items():
            g = grads[k]
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            m_hat = self.m[k] / (1 - b1**t)
            v_hat = self.v[k] / (1 - b2**t)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)