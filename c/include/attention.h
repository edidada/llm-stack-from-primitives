/* Scaled dot-product attention (single head, pure C99):
 *   - naive_attention: materialise the full (tq x tk) score matrix
 *   - flash_attention: tiled computation with online softmax (no N x N matrix in memory)
 *
 * 对应 docs/03-flash-attention.md；与 cpp/ 的 C++ 实现、python/llm_stack/attention.py 数学等价。
 * 所有函数返回 0 表示成功，负数表示参数/内存错误。
 */
#ifndef LLMSTACK_ATTENTION_H
#define LLMSTACK_ATTENTION_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* q: (tq, d) row-major; k, v: (tk, d) row-major; out: (tq, d) row-major.
 * causal != 0 enables the upper-triangular mask (key position > query position is masked). */
int naive_attention(const double *q, const double *k, const double *v,
                    size_t tq, size_t tk, size_t d, int causal, double *out);

/* Tiled attention with online softmax; block_size is used for both query and key/value blocks. */
int flash_attention(const double *q, const double *k, const double *v,
                    size_t tq, size_t tk, size_t d, size_t block_size, int causal,
                    double *out);

#ifdef __cplusplus
}
#endif

#endif /* LLMSTACK_ATTENTION_H */