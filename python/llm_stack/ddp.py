"""DDP (DistributedDataParallel) from scratch —— 用纯 NumPy 模拟梯度同步.

对应 docs/04-ddp.md。真实 PyTorch DDP 的机制：
    - 每个进程持有一份模型副本（rank 0 初始化后 broadcast 到所有进程）
    - 前向各自独立；反向传播时通过 autograd hook 触发梯度 all-reduce
    - 所有进程拿到一致的平均梯度后，各自用同样的优化器更新，权重始终保持一致
    - 一个 GPU 对应一个进程；所有进程必须执行相同数量的集合通信，否则快进程会等待超时

这里不依赖 torch.distributed，而是：
    1. ``ring_all_reduce_sum / mean``：实现 ring all-reduce（reduce-scatter + all-gather），
       验证分块环形通信的结果与直接求和完全一致；
    2. ``data_parallel_gradients``：把一个大 batch 切给 world_size 个“虚拟 rank”，
       各自前向/反向得到本地梯度，再 all-reduce 求平均，结果应与单进程整 batch 的梯度一致。
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

Array = np.ndarray


def ring_all_reduce_sum(arrays: Sequence[Array]) -> list[Array]:
    """Simulate ring all-reduce (sum) over W ranks; every rank gets the element-wise sum.

    arrays: 每个 rank 上形状相同的张量列表（这里把整个参数张量拉平后均分为 W 个 chunk）。
    返回：列表，长度为 W，每个元素都等于所有 rank 输入之和。
    """
    w = len(arrays)
    if w == 0:
        raise ValueError("need at least one rank")
    if w == 1:
        return [np.array(a, copy=True) for a in arrays]
    shape = arrays[0].shape
    for a in arrays:
        if a.shape != shape:
            raise ValueError(f"all ranks must have the same shape, got {shape} and {a.shape}")
    flat = [np.asarray(a).ravel() for a in arrays]

    # 每个 rank 持有 W 个分块；chunk i 的负责 rank 按 ring 轮转
    bounds = [(i * len(flat[0])) // w for i in range(w + 1)]

    def send_slice(arr_idx: int, chunk_idx: int) -> Array:
        return flat[arr_idx][bounds[chunk_idx] : bounds[chunk_idx + 1]].copy()

    # ---- reduce-scatter ----
    # 初始：rank r 持有自己的 chunk r（其余 chunk 的本地副本在收到时再并入）
    state: list[dict[int, Array]] = [{r: send_slice(r, r).copy()} for r in range(w)]
    for step in range(1, w):
        new_state: list[dict[int, Array]] = []
        for r in range(w):
            d = dict(state[r])
            recv_chunk = (r - step) % w
            src = (r - 1) % w
            # 接收到的部分和 + 本 rank 对同一 chunk 的本地梯度
            d[recv_chunk] = d.get(recv_chunk, send_slice(r, recv_chunk)) + state[src][recv_chunk]
            new_state.append(d)
        state = new_state
    # 此时 rank r 完整持有 chunk (r + 1) % w 的全局和

    # ---- all-gather ----
    owned: list[dict[int, Array]] = [{(r + 1) % w: state[r][(r + 1) % w]} for r in range(w)]
    for step in range(1, w):
        new_owned: list[dict[int, Array]] = []
        for r in range(w):
            d = dict(owned[r])
            recv_chunk = (r + 1 - step) % w
            d[recv_chunk] = owned[(r - 1) % w][recv_chunk]
            new_owned.append(d)
        owned = new_owned

    results: list[Array] = []
    for r in range(w):
        parts = [owned[r][i] for i in range(w)]
        results.append(np.concatenate(parts).reshape(shape))
    return results


def ring_all_reduce_mean(arrays: Sequence[Array]) -> list[Array]:
    w = len(arrays)
    return [s / w for s in ring_all_reduce_sum(arrays)]


def data_parallel_gradients(
    model_factory: Callable[[], "object"],
    full_idx: Array,
    full_targets: Array,
    world_size: int,
    merge_fn: Callable[[Sequence[Array]], list[Array]] | None = None,
    allow_uneven: bool = False,
) -> tuple[dict[str, Array], dict[str, Array]]:
    """Simulate a DDP gradient step.

    返回 (单进程整 batch 的参考梯度, 经 ring all-reduce 平均后的 DDP 梯度)。
    ``model_factory`` 需返回具备 loss_and_grads(idx, targets) -> (loss, grads) 的对象。

    allow_uneven=False（默认）要求 batch 能被 world_size 整除；
    allow_uneven=True 时按 numpy.array_split 切成大小相差不超过 1 的 shard，
    并按各 rank 样本数加权平均（等价于整 batch 均值梯度，工业界 drop_last=False 的语义）。
    """
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    n = full_idx.shape[0]
    if n == 0:
        raise ValueError("batch must not be empty")
    if n < world_size:
        raise ValueError("batch size must be >= world_size")
    if not allow_uneven and n % world_size != 0:
        raise ValueError("batch must be evenly divisible by world_size for mean-of-means equivalence")
    if allow_uneven and merge_fn is not None:
        raise ValueError("custom merge_fn requires equal shards; omit merge_fn when allow_uneven=True")

    # 参考：单进程处理完整 batch
    ref_model = model_factory()
    _, ref_grads = ref_model.loss_and_grads(full_idx, full_targets)

    # 各 rank 处理自己的 shard（等价于每个进程一份相同初始权重的模型副本）
    shard_bounds = np.array_split(np.arange(n), world_size)
    per_rank_grads: list[dict[str, Array]] = []
    shard_sizes: list[int] = []
    for r, positions in enumerate(shard_bounds):
        model = model_factory()  # 相同 seed => 相同初始权重（模拟 rank 0 broadcast）
        idx_r = full_idx[positions]
        tgt_r = full_targets[positions]
        _, grads_r = model.loss_and_grads(idx_r, tgt_r)
        per_rank_grads.append(grads_r)
        shard_sizes.append(int(len(positions)))

    ddp_grads: dict[str, Array] = {}
    for key in per_rank_grads[0]:
        if merge_fn is not None:
            reduced = merge_fn([g[key] for g in per_rank_grads])
            ddp_grads[key] = reduced[0]
        elif all(s == shard_sizes[0] for s in shard_sizes):
            ddp_grads[key] = ring_all_reduce_mean([g[key] for g in per_rank_grads])[0]
        else:
            # 不等长 shard：各 rank 的梯度是 shard 均值，先按样本数比例缩放，再求和
            scaled = [
                g[key] * (size / n) for g, size in zip(per_rank_grads, shard_sizes)
            ]
            ddp_grads[key] = ring_all_reduce_sum(scaled)[0]
    return ref_grads, ddp_grads


def average_gradients(grads_list: Sequence[dict[str, Array]], weights: Sequence[float] | None = None) -> dict[str, Array]:
    """合并多个 micro-batch 的梯度（梯度累积 / 加权平均）。

    weights 为空时等权平均；给出权重时按 weights 归一化加权平均（例如按 micro-batch 的 token 数）。
    """
    if not grads_list:
        raise ValueError("grads_list must not be empty")
    if weights is not None:
        if len(weights) != len(grads_list):
            raise ValueError("weights length must match grads_list")
        total = float(sum(weights))
        if total <= 0:
            raise ValueError("weights must sum to a positive value")
        norm_weights = [float(w) / total for w in weights]
    else:
        norm_weights = [1.0 / len(grads_list)] * len(grads_list)
    keys = list(grads_list[0].keys())
    for g in grads_list[1:]:
        if set(g.keys()) != set(keys):
            raise ValueError("all gradient dicts must have the same parameter keys")
    out: dict[str, Array] = {}
    for key in keys:
        acc = np.zeros_like(np.asarray(grads_list[0][key], dtype=np.float64))
        for g, w in zip(grads_list, norm_weights):
            acc += w * np.asarray(g[key], dtype=np.float64)
        out[key] = acc
    return out