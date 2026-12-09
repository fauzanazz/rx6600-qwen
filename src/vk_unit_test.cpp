#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include "quants.hpp"
#include "vk_backend.hpp"

using namespace q35;

static uint16_t fp32_to_fp16(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | (exp << 10) | mant);
}

static bool test_type(VkBackend& vk, GgmlType t, uint32_t M, uint32_t K) {
    size_t bs = ggml_type_block_size(t);
    size_t bbytes = ggml_type_byte_size(t);
    size_t row_bytes = (K / bs) * bbytes;
    std::vector<uint8_t> w(M * row_bytes);

    // Fill deterministic valid blocks
    uint32_t rng = 1234567u + (uint32_t)t * 97u;
    auto next_u8 = [&]() -> uint8_t { rng = rng * 1664525u + 1013904223u; return (uint8_t)(rng >> 24); };
    for (auto& b : w) b = next_u8();

    // Ensure valid finite fp16 scales in every block
    uint16_t h1 = fp32_to_fp16(0.05f), h2 = fp32_to_fp16(0.02f);
    for (uint32_t r = 0; r < M; ++r) {
        uint8_t* rp = w.data() + r * row_bytes;
        if (t == GgmlType::F32) {
            float* fp = (float*)rp;
            for (uint32_t k = 0; k < K; ++k) fp[k] = ((int)(next_u8()) - 128) * 0.01f;
        } else if (t == GgmlType::Q8_0) {
            for (size_t i = 0; i < K / 32; ++i) std::memcpy(rp + i * 34, &h1, 2);
        } else if (t == GgmlType::Q4_K) {
            for (size_t i = 0; i < K / 256; ++i) { std::memcpy(rp + i * 144, &h1, 2); std::memcpy(rp + i * 144 + 2, &h2, 2); }
        } else if (t == GgmlType::Q5_K) {
            for (size_t i = 0; i < K / 256; ++i) { std::memcpy(rp + i * 176, &h1, 2); std::memcpy(rp + i * 176 + 2, &h2, 2); }
        } else if (t == GgmlType::Q6_K) {
            for (size_t i = 0; i < K / 256; ++i) std::memcpy(rp + i * 210 + 208, &h1, 2);
        } else if (t == GgmlType::IQ3_S) {
            for (size_t i = 0; i < K / 256; ++i) std::memcpy(rp + i * 110, &h1, 2);
        }
    }

    std::vector<float> x(K);
    for (uint32_t k = 0; k < K; ++k) x[k] = std::sin((float)k * 0.037f) * 0.5f;

    VkBuf buf = vk.upload_device_buffer(w.data(), w.size());
    std::vector<float> y_gpu(M, 0.f), y_cpu(M, 0.f);
    vk.matvec(t, buf, 0, x.data(), y_gpu.data(), M, K, 1.0f, false);
    for (uint32_t r = 0; r < M; ++r) y_cpu[r] = vec_dot(t, w.data() + r * row_bytes, x.data(), K);
    vk.destroy_buffer(buf, true);

    double max_err = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t r = 0; r < M; ++r) {
        max_err = std::max(max_err, (double)std::abs(y_gpu[r] - y_cpu[r]));
        dot += (double)y_gpu[r] * y_cpu[r];
        na  += (double)y_gpu[r] * y_gpu[r];
        nb  += (double)y_cpu[r] * y_cpu[r];
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    bool ok = (cos_sim > 0.999999 && max_err < 1e-3);
    printf("  %-8s (M=%u, K=%u): cos=%.7f max_err=%.2e [%s]\n",
           ggml_type_name(t), M, K, cos_sim, max_err, ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    try {
        VkBackend vk;
        vk.init("build", 6200);
        vk.print_memory_budget();
        bool ok = true;
        ok &= test_type(vk, GgmlType::F32,   64, 2048);
        ok &= test_type(vk, GgmlType::F32,  257, 2048);
        ok &= test_type(vk, GgmlType::F32,    7, 2046);
        ok &= test_type(vk, GgmlType::Q8_0,  64, 2048);
        ok &= test_type(vk, GgmlType::Q4_K,  64, 2048);
        ok &= test_type(vk, GgmlType::Q5_K,  64, 2048);
        ok &= test_type(vk, GgmlType::Q6_K,  64, 2048);
        ok &= test_type(vk, GgmlType::IQ3_S, 64, 2048);
        printf("Total GPU kernel time: %.3f ms across %llu dispatches\n",
               vk.total_gpu_ms, (unsigned long long)vk.total_dispatches);
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
