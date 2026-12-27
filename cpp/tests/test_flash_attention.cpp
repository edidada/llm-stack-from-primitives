// Self-contained test runner for the CPU FlashAttention reference implementation.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "flash_attention_cpu.hpp"

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] %s\n", msg.c_str());
    }
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

std::vector<double> random_matrix(std::size_t n, std::mt19937& rng) {
    std::normal_distribution<double> dist(0.0, 1.0);
    std::vector<double> out(n);
    for (auto& x : out) x = dist(rng);
    return out;
}

void run_case(std::size_t tq, std::size_t tk, std::size_t d, std::size_t block_size, bool causal, std::mt19937& rng) {
    auto q = random_matrix(tq * d, rng);
    auto k = random_matrix(tk * d, rng);
    auto v = random_matrix(tk * d, rng);

    const auto ref = llmstack::naive_attention(q, k, v, tq, tk, d, causal);
    const auto out = llmstack::flash_attention(q, k, v, tq, tk, d, block_size, causal);

    check(out.size() == ref.size(), "output size mismatch");
    const double diff = max_abs_diff(out, ref);
    const std::string label = "tq=" + std::to_string(tq) + " tk=" + std::to_string(tk) +
                              " d=" + std::to_string(d) + " block=" + std::to_string(block_size) +
                              (causal ? " causal" : " non-causal");
    check(diff < 1e-9, "flash vs naive mismatch (" + label + ") max_diff=" + std::to_string(diff));
    if (diff >= 1e-9) {
        std::fprintf(stderr, "  case %s diff=%g\n", label.c_str(), diff);
    }
}

}  // namespace

int main() {
    std::mt19937 rng(12345);

    // 1. 多种 (tq, tk, block) 组合，causal 与非 causal 都要和朴素实现逐元素一致
    const std::size_t shapes[][2] = {{8, 8}, {9, 13}, {37, 37}, {1, 17}};
    const std::size_t blocks[] = {1, 4, 8, 16, 64};
    for (const auto& sh : shapes) {
        for (std::size_t b : blocks) {
            run_case(sh[0], sh[1], 16, b, false, rng);
            run_case(sh[0], sh[1], 16, b, true, rng);
        }
    }

    // 2. 因果注意力：第一个 token 只能看到自己 -> 输出等于 v 的第一行
    {
        const std::size_t t = 6, d = 4;
        auto q = random_matrix(t * d, rng);
        auto k = random_matrix(t * d, rng);
        auto v = random_matrix(t * d, rng);
        auto out = llmstack::flash_attention(q, k, v, t, t, d, 2, true);
        double diff = 0.0;
        for (std::size_t x = 0; x < d; ++x) diff = std::max(diff, std::fabs(out[x] - v[x]));
        check(diff < 1e-12, "causal first token must equal v[0]");
    }

    // 3. 在线 softmax 的 log-sum-exp 与参考实现一致（通过输出对 v 全 1 的加权和间接验证）
    {
        const std::size_t t = 11, d = 8;
        auto q = random_matrix(t * d, rng);
        auto k = random_matrix(t * d, rng);
        std::vector<double> v(t * d, 1.0);
        auto out = llmstack::flash_attention(q, k, v, t, t, d, 4, true);
        for (std::size_t i = 0; i < t; ++i) {
            check(std::fabs(out[i * d] - 1.0) < 1e-12, "attention weights over ones-V must sum to 1");
        }
    }

    // 4. 非法参数应抛出异常
    {
        bool threw = false;
        try {
            std::vector<double> q(3, 0.0);
            llmstack::flash_attention(q, q, q, 1, 1, 1, 0, false);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "block_size=0 should throw std::invalid_argument");
    }

    std::printf("cpp flash_attention_cpu: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}