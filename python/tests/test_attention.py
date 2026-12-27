import numpy as np
import pytest

from llm_stack.attention import flash_attention, lse_reference, naive_attention, softmax


def _rand(shape, seed=0):
    return np.random.default_rng(seed).normal(size=shape)


@pytest.mark.parametrize("tq,tk", [(8, 8), (8, 12), (37, 37)])
@pytest.mark.parametrize("block_size", [1, 4, 8, 16])
def test_flash_matches_naive_causal_and_noncausal(tq, tk, block_size):
    q = _rand((2, 3, tq, 16), seed=1)
    k = _rand((2, 3, tk, 16), seed=2)
    v = _rand((2, 3, tk, 16), seed=3)
    for causal in (False, True):
        ref = naive_attention(q, k, v, causal=causal)
        out = flash_attention(q, k, v, block_size=block_size, causal=causal)
        np.testing.assert_allclose(out, ref, rtol=1e-10, atol=1e-10)


def test_flash_lse_matches_reference():
    q = _rand((2, 2, 13, 8), seed=4)
    k = _rand((2, 2, 13, 8), seed=5)
    v = _rand((2, 2, 13, 8), seed=6)
    for causal in (False, True):
        out, lse = flash_attention(q, k, v, block_size=5, causal=causal, return_lse=True)
        np.testing.assert_allclose(lse, lse_reference(q, k, causal=causal), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(out, naive_attention(q, k, v, causal=causal), rtol=1e-10, atol=1e-10)


def test_flash_supports_3d_single_head():
    q, k, v = _rand((2, 9, 4), 7), _rand((2, 9, 4), 8), _rand((2, 9, 4), 9)
    out = flash_attention(q, k, v, block_size=4, causal=True)
    assert out.shape == (2, 9, 4)
    np.testing.assert_allclose(out, naive_attention(q, k, v, causal=True), rtol=1e-10, atol=1e-10)


def test_causal_attention_first_token_only_sees_itself():
    q, k, v = _rand((1, 1, 6, 4), 10), _rand((1, 1, 6, 4), 11), _rand((1, 1, 6, 4), 12)
    out = naive_attention(q, k, v, causal=True)
    np.testing.assert_allclose(out[:, :, 0, :], v[:, :, 0, :], atol=1e-12)
    out_flash = flash_attention(q, k, v, block_size=2, causal=True)
    np.testing.assert_allclose(out_flash[:, :, 0, :], v[:, :, 0, :], atol=1e-12)


def test_softmax_rows_sum_to_one_and_shift_invariant():
    x = _rand((4, 7), 13) * 50
    p = softmax(x, axis=-1)
    np.testing.assert_allclose(p.sum(axis=-1), 1.0, atol=1e-12)
    np.testing.assert_allclose(p, softmax(x + 1000.0, axis=-1), atol=1e-12)


def test_invalid_block_size_raises():
    q = _rand((1, 1, 4, 4), 14)
    with pytest.raises(ValueError):
        flash_attention(q, q, q, block_size=0)