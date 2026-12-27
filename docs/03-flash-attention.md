# 03 · FlashAttention：IO 感知的分块计算 + 在线 softmax

## 1. 为什么需要它

普通注意力要把 `S = QK^T`（大小 `N × N`）写入 HBM，再读回来做 softmax，再写回，再读回来乘 `V`，
每个元素访问 HBM 2-4 次，显存与带宽都是 `O(N²)` 级别。

FlashAttention 的核心是 **IO 感知的分块计算 + 在线 softmax**，避免把完整的 `N × N` 注意力矩阵写入 HBM：
让 K、V 分块流式进入片上 SRAM，边迭代边维护三个状态——运行最大值 `m_i`、运行归一化项 `l_i`、输出累加器 `O_i`，
最后只把结果写回 HBM。

## 2. 算法（单 query 块 `Q_i` 对全部 key/value 分块 `K_j, V_j` 迭代）

```text
初始化: m_i = -inf, l_i = 0, O_i = 0
for j in key/value blocks:
    S_ij  = Q_i K_j^T / sqrt(d)
    m_new = max(m_i, rowmax(S_ij))
    P_ij  = exp(S_ij - m_new)
    alpha = exp(m_i - m_new)
    l_i   = alpha * l_i + rowsum(P_ij)
    O_i   = alpha * O_i + P_ij V_j
    m_i   = m_new
O_i = O_i / l_i
```

数学上与朴素注意力**严格等价**；在线 softmax 的 `m_i + log(l_i)` 恰好是 `logsumexp(Q_i K^T / sqrt(d))`，可作为数值校验量。

因果掩码下的分块细节：
- 对角线块内需要逐元素判断 `key_pos > query_pos` 并置 `-inf`
- `j0 > i1 - 1` 之后的 key 块对当前 query 块全部被屏蔽，可直接 `break`
- 若某块整块被屏蔽，`rowmax = -inf`，需处理 `m_new = -inf` 避免 `-inf - (-inf)` 的 NaN

## 3. 学习路径（推荐 GStar 项目的三阶段）

| Stage | 内容 | 本仓库对应 |
| --- | --- | --- |
| Stage 1（PyTorch / NumPy） | 纯实现 tiling + online softmax，理解数学等价性 | `python/llm_stack/attention.py`、`cpp/` |
| Stage 2（Triton 入门） | 写第一个 GPU kernel，理解并行思维与内存访问模式 | `gpu-paused.yml` 的 `triton-flash-attention`（**暂停**） |
| Stage 3（Triton 完整版） | 高性能 kernel，支持因果与非因果模式 | 同上（暂停）；上游 `third_party/llm-from-scratch` 有 Triton 版可参考 |

Triton 实现的关键细节（来自上游教程）：
- 用指针算术重建 4D 索引 `[batch, head, seq_len, head_dim]`
- 分阶段处理对角线左侧（无需 mask）和右侧（需要 mask）的块
- 最后用 `O_block / l_i[:, None]` 归一化

## 4. 本仓库实现

- Python：`python/llm_stack/attention.py`（`naive_attention` / `flash_attention` / `lse_reference`，支持 `(H,T,D)` 与 `(B,H,T,D)`、交叉注意力 `tq != tk`、任意 `block_size`）
- C++17：`cpp/include/flash_attention_cpu.hpp`、`cpp/src/flash_attention_cpu.cpp`（单头 CPU 参考实现，CMake + CTest）
- C99：`c/include/attention.h`、`c/src/attention.c`（单头 CPU 参考实现，Makefile + libm，零依赖；测试 `c/tests/test_attention.c` 用 xorshift64* 生成确定性输入）
- 测试：
  - `python/tests/test_attention.py`：`(tq, tk) ∈ {(8,8),(8,12),(37,37)} × block ∈ {1,4,8,16}` × causal/非 causal，flash 与 naive 误差 `< 1e-10`；LSE 与参考一致；第一 token 因果输出等于 `v[0]`
  - `cpp/tests/test_flash_attention.cpp`：`{(8,8),(9,13),(37,37),(1,17)} × block ∈ {1,4,8,16,64}`，误差 `< 1e-9`；attention 权重对全 1 的 V 求和恒为 1；非法 `block_size=0` 抛异常
  - `c/tests/test_attention.c`：同样的 shape/block 组合，误差 `< 1e-9`；因果首 token 等于 `v[0]`；非法参数返回负值

## 5. 工程提示

- 分块大小 `block_size` 不要求整除序列长度：最后一块取 `min(i0+B, T)`，测试里专门覆盖了 `37 % 8 != 0`
- Python 实现用 `np.result_type(..., np.float32)` 保证输出 dtype 合理；float64 下数值误差可以做到 `1e-10` 量级
- CPU 版的意义是把数学和索引逻辑验证干净；性能来自 GPU 的片上 SRAM 复用（需要 GPU → 相关 CI 任务已暂停）

## 6. 可操作入口

```bash
# Python 等价性验证
cd python && pytest -q tests/test_attention.py -v

# C++ 编译 + CTest
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build --parallel
ctest --test-dir cpp/build --output-on-failure

# C99（Makefile）
bash scripts/build_c.sh    # 等价于 make -C c test
```

上游参考：`third_party/Reimplementation_flash-attention-from-scratch`（16 步 CUDA 优化，A100 达官方 FlashAttention-2 的 99.2%）、
`third_party/llm-from-scratch`（Triton）、`third_party/modern-llm-notebook`（tiling 讲解）。