# 04 · DDP（DistributedDataParallel）：从零理解梯度同步

## 1. PyTorch DDP 的核心机制

每个进程持有一份模型副本，反向传播时通过 autograd hook 触发梯度同步（all-reduce），
使所有进程的梯度一致，然后各自更新。

最小可用模板（来自 PyTorch 官方）：

```python
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

def worker(rank, world_size):
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    model = ToyModel().to(rank)
    ddp_model = DDP(model, device_ids=[rank])
    loss_fn = nn.MSELoss()
    optimizer = optim.SGD(ddp_model.parameters(), lr=0.001)
    # 训练循环...
    dist.destroy_process_group()
```

## 2. 关键注意点

- **一个 GPU 对应一个 DDP 进程**，GPU 不可共享（`torch.cuda.set_device(rank)` + `device_ids=[rank]`）
- **集体通信必须对齐**：所有进程必须执行相同数量的同步操作，且到达同步点的顺序一致，
  否则快进程会超时等待慢进程 —— 建议设置足够大的 `timeout`
- **权重仅由 rank 0 初始化**，然后 broadcast 到所有进程（否则各进程初始权重不同，同步梯度也没有意义）
- 梯度同步发生在反向传播期间（hook），DDP 会把参数梯度分桶（bucket）后按桶做 all-reduce，与反向计算重叠
- `find_unused_parameters=True` 会导致额外开销，能不用就不用

## 3. 本仓库实现：用 NumPy 模拟 DDP 梯度同步

`python/llm_stack/ddp.py`（纯 NumPy，无需 torch.distributed）：

1. `ring_all_reduce_sum / ring_all_reduce_mean`：**ring all-reduce** 的完整模拟
   - **reduce-scatter**：把每个 rank 的梯度张量拉平后均分为 W 个 chunk；第 s 步 rank r 接收来自 rank r−1 的 chunk `(r−s) mod W`，并与本地同一 chunk 相加；W−1 步后 rank r 完整持有 chunk `(r+1) mod W` 的全局和
   - **all-gather**：再把已规约的 chunk 沿环传播，W−1 步后每个 rank 拥有全部 chunk，拼回原形状
2. `data_parallel_gradients(model_factory, idx, targets, world_size)`：
   - 参考：单进程对完整 batch 做一次前向/反向
   - DDP 模拟：把 batch 均分给 `world_size` 个“虚拟 rank”，每个 rank 用相同 seed 的模型副本计算本地梯度，
     再经 `ring_all_reduce_mean` 求平均
   - 断言：**平均后的梯度与单进程整 batch 的梯度逐元素一致**（`rtol=1e-10`）

## 4. 测试（`python/tests/test_ddp.py`）

- `ring_all_reduce_sum`：W ∈ {2,3,4,5,8}，长度含不可整除（33/5/3×7）时与 `np.sum` 完全一致
- `ring_all_reduce_mean`：与 `np.mean` 一致；单 rank 时返回副本
- `data_parallel_gradients`：W ∈ {2,4} 时与单进程参考梯度一致；batch 不可整除时抛 `ValueError`

## 5. 与真实 DDP 的差别 / 进阶阅读

| 维度 | 本仓库模拟 | 真实 PyTorch DDP |
| --- | --- | --- |
| 通信原语 | Python 同步模拟 ring all-reduce | NCCL / Gloo 后端，CUDA kernel 级通信 |
| 通信时机 | 反向结束后统一 all-reduce | backward hook 触发，按 bucket 与反向重叠 |
| 进程模型 | 单进程内虚拟 rank | 每 GPU 一个进程（`torchrun --nproc_per_node=N`） |
| 梯度平均 | 求 mean | all-reduce 默认 SUM，再除以 world_size（等价 mean） |

上游参考：`third_party/MiniDDP-from-Scratch`（naive → hook → bucket 三阶段，支持多卡和纯 CPU，是理解 bucket 重叠的最佳材料）。
GPU 多卡 DDP 的实际运行任务在 `.github/workflows/gpu-paused.yml`（**当前暂停**）。

## 6. 可操作入口

```bash
cd python && pytest -q tests/test_ddp.py -v
```