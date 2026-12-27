#include "attention.h"

#include <math.h>
#include <stdlib.h>

static int is_masked(size_t i, size_t j, int causal) {
    return causal && j > i;
}

static double dot_row(const double *a, const double *b, size_t d) {
    double s = 0.0;
    for (size_t x = 0; x < d; ++x) {
        s += a[x] * b[x];
    }
    return s;
}

int naive_attention(const double *q, const double *k, const double *v,
                    size_t tq, size_t tk, size_t d, int causal, double *out) {
    if (!q || !k || !v || !out || tq == 0 || tk == 0 || d == 0) {
        return -1;
    }
    const double scale = 1.0 / sqrt((double)d);
    double *scores = (double *)malloc(tk * sizeof(double));
    if (!scores) {
        return -2;
    }

    for (size_t i = 0; i < tq; ++i) {
        double row_max = -INFINITY;
        for (size_t j = 0; j < tk; ++j) {
            if (is_masked(i, j, causal)) {
                scores[j] = -INFINITY;
                continue;
            }
            const double s = dot_row(q + i * d, k + j * d, d) * scale;
            scores[j] = s;
            if (s > row_max) {
                row_max = s;
            }
        }
        double denom = 0.0;
        for (size_t j = 0; j < tk; ++j) {
            if (isinf(scores[j]) && scores[j] < 0.0) {
                continue;
            }
            scores[j] = exp(scores[j] - row_max);
            denom += scores[j];
        }
        for (size_t x = 0; x < d; ++x) {
            out[i * d + x] = 0.0;
        }
        for (size_t j = 0; j < tk; ++j) {
            if (isinf(scores[j]) && scores[j] < 0.0) {
                continue;
            }
            const double p = scores[j] / denom;
            for (size_t x = 0; x < d; ++x) {
                out[i * d + x] += p * v[j * d + x];
            }
        }
    }

    free(scores);
    return 0;
}

int flash_attention(const double *q, const double *k, const double *v,
                    size_t tq, size_t tk, size_t d, size_t block_size, int causal,
                    double *out) {
    if (!q || !k || !v || !out || tq == 0 || tk == 0 || d == 0 || block_size == 0) {
        return -1;
    }
    const double scale = 1.0 / sqrt((double)d);
    double *m = (double *)malloc(block_size * sizeof(double));
    double *l = (double *)malloc(block_size * sizeof(double));
    double *s_block = (double *)malloc(block_size * block_size * sizeof(double));
    if (!m || !l || !s_block) {
        free(m);
        free(l);
        free(s_block);
        return -2;
    }

    for (size_t i0 = 0; i0 < tq; i0 += block_size) {
        const size_t i1 = (i0 + block_size < tq) ? (i0 + block_size) : tq;
        const size_t bc = i1 - i0;

        for (size_t r = 0; r < bc; ++r) {
            const size_t i = i0 + r;
            m[r] = -INFINITY;
            l[r] = 0.0;
            for (size_t x = 0; x < d; ++x) {
                out[i * d + x] = 0.0;
            }
        }

        for (size_t j0 = 0; j0 < tk; j0 += block_size) {
            const size_t j1 = (j0 + block_size < tk) ? (j0 + block_size) : tk;
            const size_t bj = j1 - j0;
            if (causal && j0 > i1 - 1) {
                break; /* 该 query 块之后的所有 key 块都被掩码 */
            }

            for (size_t r = 0; r < bc; ++r) {
                const size_t i = i0 + r;
                double row_max = -INFINITY;
                for (size_t cj = 0; cj < bj; ++cj) {
                    const size_t j = j0 + cj;
                    if (is_masked(i, j, causal)) {
                        s_block[r * bj + cj] = -INFINITY;
                    } else {
                        const double s = dot_row(q + i * d, k + j * d, d) * scale;
                        s_block[r * bj + cj] = s;
                        if (s > row_max) {
                            row_max = s;
                        }
                    }
                }

                /* 在线 softmax 更新：m_new = max(m_i, rowmax(S_ij)) */
                const double m_new = (m[r] > row_max) ? m[r] : row_max;
                if (isinf(m_new) && m_new < 0.0) {
                    continue; /* 整行被掩码且此前没有有效分数 */
                }
                const double alpha = (isinf(m[r]) && m[r] < 0.0) ? 0.0 : exp(m[r] - m_new);

                l[r] *= alpha;
                for (size_t x = 0; x < d; ++x) {
                    out[i * d + x] *= alpha;
                }
                for (size_t cj = 0; cj < bj; ++cj) {
                    const double sv = s_block[r * bj + cj];
                    if (isinf(sv) && sv < 0.0) {
                        continue;
                    }
                    const double p = exp(sv - m_new);
                    l[r] += p;
                    const size_t j = j0 + cj;
                    for (size_t x = 0; x < d; ++x) {
                        out[i * d + x] += p * v[j * d + x];
                    }
                }
                m[r] = m_new;
            }
        }

        for (size_t r = 0; r < bc; ++r) {
            const size_t i = i0 + r;
            for (size_t x = 0; x < d; ++x) {
                out[i * d + x] /= l[r];
            }
        }
    }

    free(m);
    free(l);
    free(s_block);
    return 0;
}