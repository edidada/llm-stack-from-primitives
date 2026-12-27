import numpy as np
import pytest

from llm_stack.ddp import data_parallel_gradients, ring_all_reduce_mean, ring_all_reduce_sum
from llm_stack.transformer import GPTConfig, MiniGPT


@pytest.mark.parametrize(
    "world_size,shape", [(2, (8,)), (3, (10,)), (4, (16,)), (8, (33,)), (5, (5,)), (4, (3, 7))]
)
def test_ring_all_reduce_sum_matches_numpy_sum(world_size, shape):
    rng = np.random.default_rng(world_size * 100 + int(np.prod(shape)))
    arrays = [rng.normal(size=shape).astype(np.float64) for _ in range(world_size)]
    got = ring_all_reduce_sum(arrays)
    expected = np.sum(arrays, axis=0)
    assert len(got) == world_size
    for rank in range(world_size):
        assert got[rank].shape == shape
        np.testing.assert_allclose(got[rank], expected, rtol=1e-12, atol=1e-12)


def test_ring_all_reduce_mean():
    arrays = [np.arange(16, dtype=np.float64) * (r + 1) for r in range(4)]
    got = ring_all_reduce_mean(arrays)
    expected = np.mean(arrays, axis=0)
    for g in got:
        np.testing.assert_allclose(g, expected)


def test_single_rank_is_identity():
    a = np.random.default_rng(0).normal(size=(4, 4))
    got = ring_all_reduce_sum([a])
    assert len(got) == 1
    np.testing.assert_allclose(got[0], a)
    assert got[0] is not a  # 返回副本


def _factory(seed=7):
    cfg = GPTConfig(vocab_size=12, d_model=8, n_head=2, n_layer=1, d_ff=16, max_seq_len=8)
    return lambda: MiniGPT(cfg, seed=seed)


@pytest.mark.parametrize("world_size", [2, 4])
def test_ddp_averaged_grads_equal_single_process_full_batch(world_size):
    rng = np.random.default_rng(5)
    full_idx = rng.integers(0, 12, size=(world_size, 6))
    full_targets = rng.integers(0, 12, size=(world_size, 6))

    ref_grads, ddp_grads = data_parallel_gradients(_factory(), full_idx, full_targets, world_size)

    assert set(ref_grads) == set(ddp_grads)
    for key in ref_grads:
        np.testing.assert_allclose(ddp_grads[key], ref_grads[key], rtol=1e-10, atol=1e-12)


def test_ddp_rejects_indivisible_batch():
    rng = np.random.default_rng(6)
    idx = rng.integers(0, 12, size=(5, 4))
    targets = rng.integers(0, 12, size=(5, 4))
    with pytest.raises(ValueError):
        data_parallel_gradients(_factory(), idx, targets, world_size=2)