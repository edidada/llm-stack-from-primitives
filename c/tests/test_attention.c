/* Self-contained test runner for the pure-C99 FlashAttention reference implementation. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "attention.h"

static int g_checks = 0;
static int g_failures = 0;

static void check(int cond, const char *msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

/* xorshift64* —— 确定性伪随机，保证 CI 结果可复现 */
static unsigned long long g_state = 88172645463325252ULL;

static double rand_uniform(void) {
    g_state ^= g_state << 13;
    g_state ^= g_state >> 7;
    g_state ^= g_state << 17;
    return ((double)(g_state >> 11) / (double)(1ULL << 53)) * 2.0 - 1.0;
}

static void fill_random(double *buf, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        buf[i] = rand_uniform();
    }
}

static double max_abs_diff(const double *a, const double *b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = fabs(a[i] - b[i]);
        if (d > m) {
            m = d;
        }
    }
    return m;
}

static void run_case(size_t tq, size_t tk, size_t d, size_t block, int causal) {
    const size_t nq = tq * d;
    const size_t nk = tk * d;
    double *q = (double *)malloc(nq * sizeof(double));
    double *k = (double *)malloc(nk * sizeof(double));
    double *v = (double *)malloc(nk * sizeof(double));
    double *ref = (double *)malloc(nq * sizeof(double));
    double *out = (double *)malloc(nq * sizeof(double));
    char label[160];

    if (!q || !k || !v || !ref || !out) {
        check(0, "malloc failed");
        free(q); free(k); free(v); free(ref); free(out);
        return;
    }
    fill_random(q, nq);
    fill_random(k, nk);
    fill_random(v, nk);

    int rc_ref = naive_attention(q, k, v, tq, tk, d, causal, ref);
    int rc_flash = flash_attention(q, k, v, tq, tk, d, block, causal, out);
    check(rc_ref == 0 && rc_flash == 0, "attention call should succeed");

    const double diff = max_abs_diff(out, ref, nq);
    snprintf(label, sizeof(label),
             "tq=%zu tk=%zu d=%zu block=%zu %s max_diff=%.3e",
             tq, tk, d, block, causal ? "causal" : "non-causal", diff);
    check(diff < 1e-9, label);

    free(q); free(k); free(v); free(ref); free(out);
}

int main(void) {
    static const size_t shapes[][2] = {{8, 8}, {9, 13}, {37, 37}, {1, 17}};
    static const size_t blocks[] = {1, 4, 8, 16, 64};

    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); ++s) {
        for (size_t b = 0; b < sizeof(blocks) / sizeof(blocks[0]); ++b) {
            run_case(shapes[s][0], shapes[s][1], 16, blocks[b], 0);
            run_case(shapes[s][0], shapes[s][1], 16, blocks[b], 1);
        }
    }

    /* 因果注意力：第一个 token 只能看到自己 -> 输出等于 v 的第一行 */
    {
        const size_t t = 6, d = 4;
        double *q = (double *)malloc(t * d * sizeof(double));
        double *k = (double *)malloc(t * d * sizeof(double));
        double *v = (double *)malloc(t * d * sizeof(double));
        double *out = (double *)malloc(t * d * sizeof(double));
        if (q && k && v && out) {
            fill_random(q, t * d);
            fill_random(k, t * d);
            fill_random(v, t * d);
            check(flash_attention(q, k, v, t, t, d, 2, 1, out) == 0, "causal call should succeed");
            check(max_abs_diff(out, v, d) < 1e-12, "causal first token must equal v[0]");
        } else {
            check(0, "malloc failed");
        }
        free(q); free(k); free(v); free(out);
    }

    /* 非法参数应返回负值 */
    {
        double dummy[4] = {0.0, 0.0, 0.0, 0.0};
        check(flash_attention(dummy, dummy, dummy, 1, 1, 1, 0, 0, dummy) != 0,
              "block_size=0 should be rejected");
        check(naive_attention(NULL, dummy, dummy, 1, 1, 1, 0, dummy) != 0,
              "NULL q should be rejected");
    }

    printf("c attention: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}