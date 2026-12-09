// Checks the int8 CPU expert dots (vec_dot_q8k, RowDot, IQ3_S -> Q4S) against a float reference on random rows.
// Build + run on WSL/Linux: tools/vktools/zig/zig c++ -std=c++20 -O2 -mavx2 -mfma -mf16c -Isrc src/cpu_dot_test.cpp -o build/cpu_dot_test && build/cpu_dot_test
#include <cstdio>
#include <random>
#include <vector>
#include "quants.hpp"

using namespace q35;

int main() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> ux(-3.f, 3.f);
    auto fp16 = [&]() { return (uint16_t)(((10u + rng() % 5u) << 10) | (rng() % 1024u)); };
    int fails = 0;
    for (GgmlType t : {GgmlType::IQ3_S, GgmlType::Q4_K}) {
        const size_t n = 2048, nb = n / 256, bb = ggml_type_byte_size(t);
        double worst_int = 0, worst_q = 0;
        for (int trial = 0; trial < 200; ++trial) {
            std::vector<uint8_t> w(nb * bb);
            for (auto& b : w) b = (uint8_t)rng();
            for (size_t i = 0; i < nb; ++i) {  // valid fp16 d (and dmin)
                uint16_t d = fp16(), dm = fp16();
                std::memcpy(&w[i * bb], &d, 2);
                if (t == GgmlType::Q4_K) std::memcpy(&w[i * bb + 2], &dm, 2);
            }
            std::vector<float> x(n), wf(n), xq(n);
            for (auto& v : x) v = ux(rng);
            std::vector<BlockQ8K> y(nb);
            quantize_row_q8k(x.data(), y.data(), n);
            dequantize_row(t, w.data(), wf.data(), n);
            double ref_q = 0, ref = 0, mag = 0;
            for (size_t i = 0; i < n; ++i) {
                xq[i] = y[i / 256].qs[i % 256] * y[i / 256].d;
                ref_q += (double)wf[i] * xq[i];
                ref += (double)wf[i] * x[i];
                mag += std::fabs((double)wf[i] * x[i]);
            }
            for (size_t b = 0; b < nb; ++b)
                for (int g = 0; g < 16; ++g) {
                    int s = 0;
                    for (int j = 0; j < 16; ++j) s += y[b].qs[16 * g + j];
                    if (s != y[b].bsums[g]) { printf("bsums mismatch\n"); return 1; }
                }
            double got = vec_dot_q8k(t, w.data(), y.data(), n);
            RowDot rd;
            rd.set(t, w.data(), n, true);  // unpacked row (IQ3_S) or in-place dot
            double got2 = rd.dot(y.data());
            double got3 = got, got4 = got;
            if (t == GgmlType::IQ3_S) {  // lossless re-encoding: same exact int8 math, in place and unpacked
                std::vector<BlockQ4S> q4(nb);
                transcode_iq3s_q4s((const BlockIQ3_S*)w.data(), q4.data(), nb);
                got3 = vec_dot_q4s_q8k(q4.data(), y.data(), nb);
                rd.set_q4s(q4.data(), n, true);
                got4 = rd.dot(y.data());
            }
            worst_int = std::max({worst_int, std::fabs(got - ref_q) / mag, std::fabs(got2 - ref_q) / mag,
                                  std::fabs(got3 - ref_q) / mag, std::fabs(got4 - ref_q) / mag});  // kernel vs exact int8 math
            worst_q = std::max(worst_q, std::fabs(got - ref) / mag);        // incl. activation quantization
        }
        bool ok = worst_int < 1e-5 && worst_q < 1e-2;
        fails += !ok;
        printf("%-6s kernel err %.2e  quant err %.2e  %s\n", t == GgmlType::IQ3_S ? "IQ3_S" : "Q4_K", worst_int, worst_q, ok ? "OK" : "FAIL");
    }
    return fails;
}
