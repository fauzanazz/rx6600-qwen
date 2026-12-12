#include <cstdio>
#include <cstring>
#include <chrono>
#include <random>
#include <vector>
#include "quants.hpp"
using namespace q35;
int main() {
    std::mt19937 rng(7);
    const size_t n = 2048, nb = n / 256, bb = ggml_type_byte_size(GgmlType::IQ3_XXS);
    const int NW = 16;
    std::vector<std::vector<uint8_t>> ws(NW, std::vector<uint8_t>(nb * bb));
    for (auto& w : ws) {
        for (auto& b : w) b = (uint8_t)rng();
        for (size_t i = 0; i < nb; ++i) { uint16_t d = 0x3C00; std::memcpy(&w[i * bb], &d, 2); }
    }
    std::vector<std::vector<BlockQ8K>> ys(NW, std::vector<BlockQ8K>(nb));
    std::vector<float> x(n);
    for (int k = 0; k < NW; ++k) {
        for (auto& v : x) v = -2.f + 4.f * (rng() % 1000) / 1000.f;
        quantize_row_q8k(x.data(), ys[k].data(), n);
    }
    volatile float sink = 0;
    const int REP = 4000;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < REP; ++r) sink += vec_dot_q8k(GgmlType::IQ3_XXS, ws[r % NW].data(), ys[(r * 7) % NW].data(), n);
    double old_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    RowDot rd;
    double unpack_ms = 0;
    for (int k = 0; k < 64; ++k) {
        auto t1 = std::chrono::steady_clock::now();
        rd.set(GgmlType::IQ3_XXS, ws[k % NW].data(), n, true);
        unpack_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    }
    unpack_ms /= 64;
    rd.set(GgmlType::IQ3_XXS, ws[0].data(), n, true);
    auto t2 = std::chrono::steady_clock::now();
    for (int r = 0; r < REP; ++r) sink += rd.dot(ys[(r * 7) % NW].data());
    double dot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count();
    double old_us = old_ms * 1000.0 / REP, dot_us = dot_ms * 1000.0 / REP, un_us = unpack_ms * 1000.0;
    printf("old vec_dot: %.3f us/dot | unpack: %.3f us/row | new dot: %.3f us/dot | breakeven nt=%.1f | nt4: %.2fx nt8: %.2fx nt16: %.2fx nt32: %.2fx\n",
           old_us, un_us, dot_us, un_us / std::max(old_us - dot_us, 1e-9),
           4*old_us/(un_us+4*dot_us), 8*old_us/(un_us+8*dot_us), 16*old_us/(un_us+16*dot_us), 32*old_us/(un_us+32*dot_us));
    return 0;
}
