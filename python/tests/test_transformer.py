import numpy as np

from llm_stack.transformer import Adam, GPTConfig, MiniGPT, cross_entropy


def _tiny_config(**overrides):
    cfg = dict(vocab_size=13, d_model=8, n_head=2, n_layer=1, d_ff=16, max_seq_len=16)
    cfg.update(overrides)
    return GPTConfig(**cfg)


def test_forward_output_shape():
    cfg = _tiny_config(n_layer=2)
    model = MiniGPT(cfg, seed=0)
    idx = np.random.default_rng(0).integers(0, cfg.vocab_size, size=(2, 5))
    logits = model.forward(idx)
    assert logits.shape == (2, 5, cfg.vocab_size)
    assert np.all(np.isfinite(logits))


def test_causality_future_tokens_do_not_affect_past_logits():
    cfg = _tiny_config()
    model = MiniGPT(cfg, seed=1)
    idx_a = np.array([[1, 2, 3, 4, 5]])
    idx_b = idx_a.copy()
    idx_b[0, 3:] = [9, 10]  # 只改未来 token
    la = model.forward(idx_a)
    lb = model.forward(idx_b)
    np.testing.assert_allclose(la[:, :3, :], lb[:, :3, :], atol=1e-12)
    assert not np.allclose(la[:, 3:, :], lb[:, 3:, :])


def test_backward_matches_numeric_gradient():
    cfg = _tiny_config(vocab_size=11, d_model=8, n_head=2, n_layer=1, d_ff=16)
    model = MiniGPT(cfg, seed=2)
    # 给 LayerNorm 的 gain/bias 与 bias 项一些非零初值，避免数值梯度退化
    rng = np.random.default_rng(3)
    for k, v in model.params.items():
        if k.endswith("_g"):
            v[:] = 1.0 + 0.1 * rng.normal(size=v.shape)
        elif k.endswith("_b") or ".b1" in k or ".b2" in k or k == "head_b":
            v[:] = 0.05 * rng.normal(size=v.shape)

    idx = np.array([[1, 5, 2, 9, 3], [7, 0, 4, 8, 6]])
    targets = np.array([[5, 2, 9, 3, 1], [0, 4, 8, 6, 2]])
    loss, grads = model.loss_and_grads(idx, targets)
    assert np.isclose(loss, cross_entropy(model.forward(idx), targets), atol=1e-12)

    eps = 1e-6
    checked = 0
    for name, param in model.params.items():
        flat_param = param.ravel()
        flat_grad = grads[name].ravel()
        if flat_grad.size == 0:
            continue
        # 每个参数张量随机抽查若干个坐标（小模型下等价于全查，但避免 O(N) 次前向过慢）
        n_check = min(flat_grad.size, 6)
        positions = rng.choice(flat_grad.size, size=n_check, replace=False)
        for pos in positions:
            orig = flat_param[pos]
            flat_param[pos] = orig + eps
            loss_plus, _ = model.loss_and_grads(idx, targets)
            flat_param[pos] = orig - eps
            loss_minus, _ = model.loss_and_grads(idx, targets)
            flat_param[pos] = orig
            numeric = (loss_plus - loss_minus) / (2 * eps)
            analytic = float(flat_grad[pos])
            assert np.isclose(analytic, numeric, rtol=1e-5, atol=1e-8), (
                f"gradient mismatch on {name}[{pos}]: analytic={analytic} numeric={numeric}"
            )
            checked += 1
    assert checked >= 100


def test_training_reduces_loss():
    cfg = _tiny_config(vocab_size=16, d_model=16, n_head=2, n_layer=1, d_ff=32, max_seq_len=32)
    model = MiniGPT(cfg, seed=4)
    # 学习一条重复的“序列”：预测下一个 token
    seq = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8]])
    idx = seq[:, :-1]
    targets = seq[:, 1:]
    opt = Adam(model.params, lr=3e-3)

    initial_loss, grads = model.loss_and_grads(idx, targets)
    opt.step(grads)
    losses = [initial_loss]
    for _ in range(120):
        loss, grads = model.loss_and_grads(idx, targets)
        opt.step(grads)
        losses.append(loss)
    assert losses[-1] < initial_loss * 0.5, f"loss did not drop enough: {initial_loss} -> {losses[-1]}"
    assert min(losses) < 0.5