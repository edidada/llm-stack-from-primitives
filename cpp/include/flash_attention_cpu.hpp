// FlashAttention CPU reference implementation (tiled + online softmax).
// 对应 docs/03-flash-attention.md：在不物化 T x T 注意力矩阵的前提下，
// 分块流式计算 softmax(Q K^T / sqrt(d)) V，维护 (m_i, l_i, O_i) 三个运行状态。
// 这是面向教学/验证用的单头 CPU 版本；GPU/Triton kernel 见 gpu-paused 工作流（当前暂停）。
#pragma once

#include <cstddef>
#include <vector>

namespace llmstack {

// 朴素实现：先物化 (tq, tk) 的完整 score 矩阵，再 softmax，再乘 V。
// q: (tq, d) 行主序；k, v: (tk, d) 行主序；返回 (tq, d)。
std::vector<double> naive_attention(const std::vector<double>& q,
                                    const std::vector<double>& k,
                                    const std::vector<double>& v,
                                    std::size_t tq,
                                    std::size_t tk,
                                    std::size_t d,
                                    bool causal);

// 分块 + 在线 softmax 实现；block_size 同时用于 query 分块与 key/value 分块。
std::vector<double> flash_attention(const std::vector<double>& q,
                                    const std::vector<double>& k,
                                    const std::vector<double>& v,
                                    std::size_t tq,
                                    std::size_t tk,
                                    std::size_t d,
                                    std::size_t block_size,
                                    bool causal);

// 每行 log-sum-exp（softmax 分母的 log），用于校验在线 softmax 的 running max/l。
std::vector<double> lse_reference(const std::vector<double>& q,
                                  const std::vector<double>& k,
                                  std::size_t tq,
                                  std::size_t tk,
                                  std::size_t d,
                                  bool causal);

}  // namespace llmstack