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

import json
from dataclasses import asdict, dataclass
from pathlib import Path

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

    # ------------------------------------------------------------------ #
    # 推理：KV Cache 增量前向 + 采样生成
    # ------------------------------------------------------------------ #
    def count_params(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def _forward_cached(
        self, idx: Array, past_kv: list[tuple[Array, Array]] | None = None
    ) -> tuple[Array, list[tuple[Array, Array]]]:
        """增量解码：只用 idx 中的新 token + 历史 KV 缓存计算 logits。

        与 ``forward`` 数值等价，但每步只计算 T_new 个位置的 Q，复杂度从 O(T^2) 降为 O(T)。
        past_kv: 每层 (k, v)，形状 (B, n_head, T_past, head_dim)。
        """
        idx = np.asarray(idx)
        if idx.ndim != 2:
            raise ValueError(f"expected idx of shape (B, T), got {idx.shape}")
        b, t_new = idx.shape
        cfg = self.config
        past_len = 0 if past_kv is None else past_kv[0][0].shape[-2]
        if past_len + t_new > cfg.max_seq_len:
            raise ValueError(
                f"sequence length {past_len + t_new} exceeds max_seq_len {cfg.max_seq_len}"
            )
        p = self.params
        nh = cfg.n_head
        dh = cfg.d_model // nh
        scale = 1.0 / np.sqrt(dh)

        x = p["wte"][idx] + p["wpe"][past_len : past_len + t_new][None, :, :]
        new_kv: list[tuple[Array, Array]] = []
        for l in range(cfg.n_layer):
            ln1, _ = layernorm_forward(x, p[f"h{l}.ln1_g"], p[f"h{l}.ln1_b"])
            q = (ln1 @ p[f"h{l}.wq"]).reshape(b, t_new, nh, dh).transpose(0, 2, 1, 3)
            k_new = (ln1 @ p[f"h{l}.wk"]).reshape(b, t_new, nh, dh).transpose(0, 2, 1, 3)
            v_new = (ln1 @ p[f"h{l}.wv"]).reshape(b, t_new, nh, dh).transpose(0, 2, 1, 3)
            if past_kv is None:
                k_all, v_all = k_new, v_new
            else:
                k_prev, v_prev = past_kv[l]
                k_all = np.concatenate([k_prev, k_new], axis=2)
                v_all = np.concatenate([v_prev, v_new], axis=2)
            t_k = k_all.shape[-2]
            scores = (q @ k_all.swapaxes(-1, -2)) * scale
            if t_new > 1:
                q_pos = np.arange(past_len, past_len + t_new)[:, None]
                k_pos = np.arange(t_k)[None, :]
                scores = np.where((k_pos > q_pos)[None, None, :, :], -1e30, scores)
            scores = scores - scores.max(axis=-1, keepdims=True)
            e = np.exp(scores)
            att = e / e.sum(axis=-1, keepdims=True)
            yh = att @ v_all
            y = yh.transpose(0, 2, 1, 3).reshape(b, t_new, cfg.d_model)
            x = x + y @ p[f"h{l}.wo"]

            ln2, _ = layernorm_forward(x, p[f"h{l}.ln2_g"], p[f"h{l}.ln2_b"])
            pre = ln2 @ p[f"h{l}.w1"] + p[f"h{l}.b1"]
            x = x + gelu(pre) @ p[f"h{l}.w2"] + p[f"h{l}.b2"]
            new_kv.append((k_all, v_all))

        xf, _ = layernorm_forward(x, p["lnf_g"], p["lnf_b"])
        logits = xf @ p["head_w"] + p["head_b"]
        return logits, new_kv

    def generate(
        self,
        idx: Array,
        max_new_tokens: int = 16,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        stop_ids: set[int] | list[int] | None = None,
    ) -> Array:
        """自回归生成（带 KV Cache），返回 (B, T_prompt + T_new) 的 token id 数组。

        temperature=0 为贪心解码；>0 时按温度采样，支持 top_k / top_p（nucleus）截断；
        每个 batch 行共享随机数生成器（seed 固定可复现）。任一序列生成 stop token 时整批停止。
        """
        idx = np.asarray(idx)
        if idx.ndim != 2:
            raise ValueError(f"expected idx of shape (B, T), got {idx.shape}")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive")
        if top_p is not None and not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        stop = set(int(t) for t in (stop_ids or ()))
        rng = np.random.default_rng(seed)
        logits, kv = self._forward_cached(idx, None)
        out = idx
        for _ in range(max_new_tokens):
            step_logits = logits[:, -1, :].astype(np.float64)
            if temperature == 0.0:
                next_tok = np.argmax(step_logits, axis=-1)
            else:
                step_logits = step_logits / temperature
                if top_k is not None:
                    k = min(int(top_k), step_logits.shape[-1])
                    threshold = np.partition(step_logits, -k, axis=-1)[:, -k][:, None]
                    step_logits = np.where(step_logits < threshold, -np.inf, step_logits)
                step_logits = step_logits - step_logits.max(axis=-1, keepdims=True)
                probs = np.exp(step_logits)
                if top_p is not None:
                    # nucleus：按概率降序保留累计概率达到 top_p 的最小集合
                    order = np.argsort(-probs, axis=-1)
                    sorted_probs = np.take_along_axis(probs, order, axis=-1)
                    cdf = np.cumsum(sorted_probs, axis=-1)
                    keep_sorted = (cdf - sorted_probs) < top_p
                    keep_sorted[:, 0] = True
                    keep = np.zeros_like(keep_sorted, dtype=bool)
                    np.put_along_axis(keep, order, keep_sorted, axis=-1)
                    probs = np.where(keep, probs, 0.0)
                probs = probs / probs.sum(axis=-1, keepdims=True)
                next_tok = np.array(
                    [rng.choice(probs.shape[-1], p=probs[i]) for i in range(probs.shape[0])],
                    dtype=out.dtype,
                )
            out = np.concatenate([out, next_tok[:, None].astype(out.dtype)], axis=1)
            if stop and any(int(t) in stop for t in next_tok):
                break
            logits, kv = self._forward_cached(next_tok[:, None], kv)
        return out

    # ------------------------------------------------------------------ #
    # 序列化（Checkpoint）
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path) -> None:
        """保存权重 + 配置为单个 .npz（可审计、可复现）。"""
        meta = {
            "format_version": 1,
            "config": asdict(self.config),
            "dtype": np.dtype(self.dtype).name,
        }
        arrays = {f"param__{k}": v for k, v in self.params.items()}
        arrays["__meta__"] = np.array(json.dumps(meta, ensure_ascii=False))
        with Path(path).open("wb") as f:
            np.savez(f, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "MiniGPT":
        with np.load(Path(path), allow_pickle=False) as data:
            if "__meta__" not in data.files:
                raise ValueError("invalid checkpoint: missing __meta__")
            meta = json.loads(str(data["__meta__"]))
            cfg = GPTConfig(**meta["config"])
            model = cls(cfg, seed=0, dtype=np.dtype(meta.get("dtype", "float64")))
            for key in model.params:
                name = f"param__{key}"
                if name not in data.files:
                    raise ValueError(f"invalid checkpoint: missing parameter {key}")
                arr = data[name]
                if arr.shape != model.params[key].shape:
                    raise ValueError(f"shape mismatch for {key}: {arr.shape} vs {model.params[key].shape}")
                model.params[key] = arr.astype(model.dtype, copy=True)
        return model


def clip_grad_norm_(grads: dict[str, Array], max_norm: float) -> float:
    """全局 L2 梯度裁剪（in-place 缩放 grads），返回裁剪前的全局梯度范数。"""
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    total_sq = sum(float(np.sum(g * g)) for g in grads.values())
    total_norm = float(np.sqrt(total_sq))
    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-12)
        for k in grads:
            grads[k] *= scale
    return total_norm


class Adam:
    """AdamW optimizer: Adam + decoupled weight decay（仅作用于 ndim >= 2 的权重矩阵）。"""

    def __init__(
        self,
        params: dict[str, Array],
        lr: float = 3e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        if weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        self.params = params
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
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
            if self.weight_decay > 0.0 and param.ndim >= 2:
                param -= self.lr * self.weight_decay * param
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)