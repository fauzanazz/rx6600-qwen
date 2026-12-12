#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>
#include "quants.hpp"

using namespace q35;

int main(int argc, char** argv) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> ux(-3.f, 3.f);
    auto fp16 = [&]() { return (uint16_t)(((10u + rng() % 5u) << 10) | (rng() % 1024u)); };
    int fails = 0;
    for (GgmlType t : {GgmlType::IQ3_S, GgmlType::Q4_K, GgmlType::IQ3_XXS, GgmlType::IQ4_XS}) {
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
            } else if (t == GgmlType::Q4_K) {
                const BlockQ8K* yp = y.data();
                float s;
                dotn_q8k((const BlockQ4_K*)w.data(), &yp, 1, nb, &s);
                got3 = s;
            } else {
                std::vector<float> x4(4 * n);
                for (auto& v : x4) v = ux(rng);
                std::vector<BlockQ8K> y4(4 * nb);
                quantize_row_q8k(x4.data(), y4.data(), 4 * n);
                const BlockQ8K* ys[4] = {&y4[0], &y4[nb], &y4[2 * nb], &y4[3 * nb]};
                std::vector<BlockQ4S> q4x(t == GgmlType::IQ3_XXS ? nb : 0);
                if (t == GgmlType::IQ3_XXS) {
                    transcode_iq3xxs_q4x((const BlockIQ3_XXS*)w.data(), q4x.data(), nb);
                    got3 = vec_dot_q4x_q8k(q4x.data(), y.data(), nb);
                    const BlockQ8K* yp = y.data();
                    float s;
                    dotn_q8k_q4x(q4x.data(), &yp, 1, nb, &s);
                    got4 = s;
                }
                for (int cnt = 1; cnt <= 4; ++cnt) {
                    float s[4];
                    if (t == GgmlType::IQ3_XXS) dotn_q8k((const BlockIQ3_XXS*)w.data(), ys, cnt, nb, s);
                    else dotn_q8k((const BlockIQ4_XS*)w.data(), ys, cnt, nb, s);
                    for (int i = 0; i < cnt; ++i)
                        if (s[i] != vec_dot_q8k(t, w.data(), ys[i], n)) { printf("%s dotn n=%d tok %d not bitwise\n", ggml_type_name(t), cnt, i); ++fails; }
                    if (t != GgmlType::IQ3_XXS) continue;
                    float sx[4];
                    dotn_q8k_q4x(q4x.data(), ys, cnt, nb, sx);
                    for (int i = 0; i < cnt; ++i) {
                        double m = 0;
                        for (size_t k = 0; k < n; ++k) m += std::fabs((double)wf[k] * ys[i][k / 256].qs[k % 256] * ys[i][k / 256].d);
                        if (std::fabs((double)sx[i] - s[i]) > 1e-5 * m) { printf("q4x dotn n=%d tok %d: %g vs %g\n", cnt, i, sx[i], s[i]); ++fails; }
                    }
                }
            }
            worst_int = std::max({worst_int, std::fabs(got - ref_q) / mag, std::fabs(got2 - ref_q) / mag,
                                  std::fabs(got3 - ref_q) / mag, std::fabs(got4 - ref_q) / mag});
            worst_q = std::max(worst_q, std::fabs(got - ref) / mag);
        }
        bool ok = worst_int < 1e-5 && worst_q < 1e-2;
        fails += !ok;
        printf("%-6s kernel err %.2e  quant err %.2e  %s\n", ggml_type_name(t), worst_int, worst_q, ok ? "OK" : "FAIL");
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
    if (argc > 1) {
        for (const char* tag : {"iq3xxs", "iq4xs_up24", "iq4xs_down32", "iq4nl"}) {
            std::string dir = argv[1];
            std::ifstream mt(dir + "/" + tag + ".meta");
            if (!mt.good()) { printf("dequant %-11s SKIP (no %s.meta)\n", tag, tag); continue; }
            size_t nr, K, rb;
            uint32_t qt;
            mt >> nr >> K >> rb >> qt;
            GgmlType t = (GgmlType)qt;
            std::vector<uint8_t> q(nr * rb);
            std::vector<float> ref(nr * K), got(nr * K);
            std::ifstream(dir + "/" + tag + ".qraw", std::ios::binary).read((char*)q.data(), q.size());
            std::ifstream(dir + "/" + tag + ".f32ref", std::ios::binary).read((char*)ref.data(), ref.size() * 4);
            for (size_t r = 0; r < nr; ++r) dequantize_row(t, q.data() + r * rb, got.data() + r * K, K);
            size_t bad = 0, first = 0;
            for (size_t i = 0; i < nr * K; ++i)
                if (std::memcmp(&got[i], &ref[i], 4) != 0) { if (!bad) first = i; ++bad; }
            bool ok = bad == 0;
            fails += !ok;
            printf("dequant %-11s rows=%zu K=%zu bitwise %s", tag, nr, K, ok ? "EXACT OK" : "MISMATCH");
            if (!ok) printf(" (%zu/%zu differ, first at %zu: got %.8g ref %.8g)", bad, nr * K, first, got[first], ref[first]);
            printf("\n");
        }
    }
    return fails;
}
