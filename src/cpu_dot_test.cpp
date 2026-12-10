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
            for (size_t i = 0; i < nb; ++i) {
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
            rd.set(t, w.data(), n, true);
            double got2 = rd.dot(y.data());
            double got3 = got, got4 = got;
            if (t == GgmlType::IQ3_S) {
                std::vector<BlockQ4S> q4(nb);
                transcode_iq3s_q4s((const BlockIQ3_S*)w.data(), q4.data(), nb);
                got3 = vec_dot_q4s_q8k(q4.data(), y.data(), nb);
                rd.set_q4s(q4.data(), n, true);
                got4 = rd.dot(y.data());
            } else {
                const BlockQ8K* yp = y.data();
                float s;
                dotn_q8k((const BlockQ4_K*)w.data(), &yp, 1, nb, &s);
                got3 = s;
            }
            worst_int = std::max({worst_int, std::fabs(got - ref_q) / mag, std::fabs(got2 - ref_q) / mag,
                                  std::fabs(got3 - ref_q) / mag, std::fabs(got4 - ref_q) / mag});
            worst_q = std::max(worst_q, std::fabs(got - ref) / mag);
        }
        bool ok = worst_int < 1e-5 && worst_q < 1e-2;
        fails += !ok;
        printf("%-6s kernel err %.2e  quant err %.2e  %s\n", t == GgmlType::IQ3_S ? "IQ3_S" : "Q4_K", worst_int, worst_q, ok ? "OK" : "FAIL");
    }
    for (GgmlType t : {GgmlType::IQ3_S, GgmlType::Q4_K}) {
        const size_t n = 512, nb = n / 256, bb = ggml_type_byte_size(t), stride = 16;
        double worst = 0;
        for (int trial = 0; trial < 50; ++trial) {
            std::vector<uint8_t> w(8 * nb * bb);
            for (auto& b : w) b = (uint8_t)rng();
            for (size_t i = 0; i < 8 * nb; ++i) {
                uint16_t d = fp16(), dm = fp16();
                std::memcpy(&w[i * bb], &d, 2);
                if (t == GgmlType::Q4_K) std::memcpy(&w[i * bb + 2], &dm, 2);
            }
            std::vector<BlockQ4S> q4(8 * nb);
            if (t == GgmlType::IQ3_S) transcode_iq3s_q4s((const BlockIQ3_S*)w.data(), q4.data(), 8 * nb);
            std::vector<float> x(4 * n);
            for (auto& v : x) v = ux(rng);
            std::vector<BlockQ8K> y(4 * nb);
            quantize_row_q8k(x.data(), y.data(), 4 * n);
            const BlockQ8K* ys[4] = {&y[0], &y[nb], &y[2 * nb], &y[3 * nb]};
            const uint32_t tk[4] = {3, 0, 2, 1};
            const float tw[4] = {0.5f, -1.25f, 2.0f, 0.75f};
            auto check = [&](const auto* q) {
                for (int cnt = 1; cnt <= 4; ++cnt) {
                    std::vector<float> acc(4 * stride, 0.25f), ref(acc);
                    dotn_q8k_rows8(q, nb, ys, cnt, tk, tw, acc.data(), stride);
                    double mag = 1e-30;
                    for (int i = 0; i < cnt; ++i)
                        for (size_t k = 0; k < 8; ++k) {
                            float s;
                            dotn_q8k(q + k * nb, ys + i, 1, nb, &s);
                            ref[tk[i] * stride + k] += tw[i] * s;
                            mag = std::max(mag, std::fabs((double)tw[i] * s));
                        }
                    for (size_t i = 0; i < acc.size(); ++i) worst = std::max(worst, std::fabs((double)acc[i] - ref[i]) / mag);
                }
            };
            if (t == GgmlType::IQ3_S) check(q4.data()); else check((const BlockQ4_K*)w.data());
        }
        const bool ok = worst < 1e-5;
        fails += !ok;
        printf("rows8 %-5s tile err %.2e  %s\n", t == GgmlType::IQ3_S ? "Q4S" : "Q4_K", worst, ok ? "OK" : "FAIL");
    }
    return fails;
}
