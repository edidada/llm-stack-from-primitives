#include "flash_attention_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace llmstack {
namespace {

constexpr double kNegInf = -std::numeric_limits<double>::infinity();

inline bool masked(std::size_t i, std::size_t j, bool causal) {
    return causal && j > i;
}

double dot_row(const std::vector<double>& a, std::size_t a_offset,
               const std::vector<double>& b, std::size_t b_offset, std::size_t d) {
    double s = 0.0;
    for (std::size_t x = 0; x < d; ++x) {
        s += a[a_offset + x] * b[b_offset + x];
    }
    return s;
}

void check_sizes(const std::vector<double>& q, const std::vector<double>& k,
                 const std::vector<double>& v, std::size_t tq, std::size_t tk, std::size_t d) {
    if (q.size() != tq * d || k.size() != tk * d || v.size() != tk * d) {
        throw std::invalid_argument("tensor size mismatch");
    }
}

}  // namespace

std::vector<double> naive_attention(const std::vector<double>& q,
                                    const std::vector<double>& k,
                                    const std::vector<double>& v,
                                    std::size_t tq,
                                    std::size_t tk,
                                    std::size_t d,
                                    bool causal) {
    check_sizes(q, k, v, tq, tk, d);
    const double scale = 1.0 / std::sqrt(static_cast<double>(d));
    std::vector<double> out(tq * d, 0.0);
    std::vector<double> scores(tk, 0.0);

    for (std::size_t i = 0; i < tq; ++i) {
        double row_max = kNegInf;
        for (std::size_t j = 0; j < tk; ++j) {
            if (masked(i, j, causal)) {
                scores[j] = kNegInf;
            } else {
                scores[j] = dot_row(q, i * d, k, j * d, d) * scale;
                row_max = std::max(row_max, scores[j]);
            }
        }
        double denom = 0.0;
        for (std::size_t j = 0; j < tk; ++j) {
            if (scores[j] == kNegInf) continue;
            scores[j] = std::exp(scores[j] - row_max);
            denom += scores[j];
        }
        for (std::size_t j = 0; j < tk; ++j) {
            if (scores[j] == kNegInf) continue;
            const double p = scores[j] / denom;
            for (std::size_t x = 0; x < d; ++x) {
                out[i * d + x] += p * v[j * d + x];
            }
        }
    }
    return out;
}

std::vector<double> flash_attention(const std::vector<double>& q,
                                    const std::vector<double>& k,
                                    const std::vector<double>& v,
                                    std::size_t tq,
                                    std::size_t tk,
                                    std::size_t d,
                                    std::size_t block_size,
                                    bool causal) {
    check_sizes(q, k, v, tq, tk, d);
    if (block_size == 0) {
        throw std::invalid_argument("block_size must be positive");
    }
    const double scale = 1.0 / std::sqrt(static_cast<double>(d));
    std::vector<double> out(tq * d, 0.0);

    for (std::size_t i0 = 0; i0 < tq; i0 += block_size) {
        const std::size_t i1 = std::min(i0 + block_size, tq);
        const std::size_t bc = i1 - i0;

        // 每个 query 行的在线 softmax 状态：m_i, l_i，以及输出累加器 O_i（直接写进 out 复用）
        std::vector<double> m(bc, kNegInf);
        std::vector<double> l(bc, 0.0);
        // out[i0..i1) 先清零作为 O_i 累加器
        for (std::size_t i = i0; i < i1; ++i) {
            for (std::size_t x = 0; x < d; ++x) out[i * d + x] = 0.0;
        }

        for (std::size_t j0 = 0; j0 < tk; j0 += block_size) {
            const std::size_t j1 = std::min(j0 + block_size, tk);
            const std::size_t bj = j1 - j0;
            if (causal && j0 > i1 - 1) break;  // 该 query 块之后的所有 key 块都被屏蔽

            std::vector<double> s_block(bc * bj, 0.0);
            for (std::size_t ri = 0; ri < bc; ++ri) {
                const std::size_t i = i0 + ri;
                const std::size_t base = ri * bj;
                double row_max = kNegInf;
                for (std::size_t cj = 0; cj < bj; ++cj) {
                    const std::size_t j = j0 + cj;
                    if (masked(i, j, causal)) {
                        s_block[base + cj] = kNegInf;
                    } else {
                        s_block[base + cj] = dot_row(q, i * d, k, j * d, d) * scale;
                        row_max = std::max(row_max, s_block[base + cj]);
                    }
                }
                // 在线更新：m_new = max(m_i, rowmax(S_ij))
                const double m_new = std::max(m[ri], row_max);
                if (m_new == kNegInf) continue;  // 整行被屏蔽且此前也没有有效分数
                const double alpha = (m[ri] == kNegInf) ? 0.0 : std::exp(m[ri] - m_new);

                l[ri] *= alpha;
                for (std::size_t x = 0; x < d; ++x) out[i * d + x] *= alpha;

                for (std::size_t cj = 0; cj < bj; ++cj) {
                    if (s_block[base + cj] == kNegInf) continue;
                    const double p = std::exp(s_block[base + cj] - m_new);
                    l[ri] += p;
                    const std::size_t j = j0 + cj;
                    for (std::size_t x = 0; x < d; ++x) {
                        out[i * d + x] += p * v[j * d + x];
                    }
                }
                m[ri] = m_new;
            }
        }

        // 最终归一化 O_i / l_i
        for (std::size_t ri = 0; ri < bc; ++ri) {
            const std::size_t i = i0 + ri;
            for (std::size_t x = 0; x < d; ++x) out[i * d + x] /= l[ri];
        }
    }
    return out;
}

std::vector<double> lse_reference(const std::vector<double>& q,
                                  const std::vector<double>& k,
                                  std::size_t tq,
                                  std::size_t tk,
                                  std::size_t d,
                                  bool causal) {
    if (q.size() != tq * d || k.size() != tk * d) {
        throw std::invalid_argument("tensor size mismatch");
    }
    const double scale = 1.0 / std::sqrt(static_cast<double>(d));
    std::vector<double> lse(tq, 0.0);
    for (std::size_t i = 0; i < tq; ++i) {
        double row_max = kNegInf;
        for (std::size_t j = 0; j < tk; ++j) {
            if (masked(i, j, causal)) continue;
            const double s = dot_row(q, i * d, k, j * d, d) * scale;
            row_max = std::max(row_max, s);
        }
        double denom = 0.0;
        for (std::size_t j = 0; j < tk; ++j) {
            if (masked(i, j, causal)) continue;
            const double s = dot_row(q, i * d, k, j * d, d) * scale;
            denom += std::exp(s - row_max);
        }
        lse[i] = row_max + std::log(denom);
    }
    return lse;
}

}  // namespace llmstack