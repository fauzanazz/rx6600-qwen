#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "quants.hpp"
#include "vk_backend.hpp"

using namespace q35;

static void quant_xq32(const float* x, size_t K, std::vector<uint32_t>& xq, std::vector<float>& xd) {
    xq.resize(K / 4);
    xd.resize(K / 32);
    for (size_t g = 0; g < K / 32; ++g) {
        float amax = 0.f;
        for (size_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[g * 32 + j]));
        float d = amax / 127.f;
        float id = amax > 0.f ? 1.f / d : 0.f;
        xd[g] = d;
        for (size_t u = 0; u < 8; ++u) {
            uint32_t v = 0;
            for (size_t b = 0; b < 4; ++b) {
                int q = (int)std::nearbyint(x[g * 32 + u * 4 + b] * id);
                v |= (uint32_t)(q & 0xFF) << (8 * b);
            }
            xq[g * 8 + u] = v;
        }
    }
}

struct Stats {
    double cos = 0, maxrel = 0;
};

static Stats compare(const std::vector<float>& gpu, const std::vector<float>& cpu) {
    double dot = 0, na = 0, nb = 0, maxrel = 0, maxabs = 1e-30;
    for (size_t i = 0; i < cpu.size(); ++i) maxabs = std::max(maxabs, (double)std::fabs(cpu[i]));
    for (size_t i = 0; i < cpu.size(); ++i) {
        dot += (double)gpu[i] * cpu[i];
        na += (double)gpu[i] * gpu[i];
        nb += (double)cpu[i] * cpu[i];
        double denom = std::max(std::fabs((double)cpu[i]), 1e-3 * maxabs);
        maxrel = std::max(maxrel, std::fabs((double)gpu[i] - cpu[i]) / denom);
    }
    return {dot / (std::sqrt(na * nb) + 1e-12), maxrel};
}

int main(int argc, char** argv) {
    const char* shaders = argc > 1 ? argv[1] : "build_dev";
    const char* model = argc > 2 ? argv[2] : "C:/Users/mfauz/qwen4-models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf";
    try {
        GgufFile gf;
        gf.open(model);
        VkBackend vk;
        vk.init(shaders, 4096);

        std::mt19937 rng(7);
        std::uniform_real_distribution<float> ux(-1.f, 1.f);
        const int experts[8] = {3, 17, 42, 88, 129, 171, 200, 255};
        const uint32_t B = 5, K_use = 8, nslots = 8;
        int fails = 0;

        auto run_swiglu = [&](GgmlType t, const char* gname, const char* uname, const char* pipe, const char* tag) {
            const uint32_t K = 2048, M = 512;
            const size_t bb = ggml_type_byte_size(t);
            const size_t rb = (K / 256) * bb;
            const size_t mat_bytes = (size_t)M * rb;
            const size_t slot_stride = 2 * mat_bytes;
            const size_t up_rel = mat_bytes;

            std::vector<uint8_t> cache(nslots * slot_stride, 0);
            const TensorInfo& tg = gf.req(gname);
            const TensorInfo& tu = gf.req(uname);
            for (int s = 0; s < (int)nslots; ++s) {
                std::memcpy(cache.data() + s * slot_stride,          tg.data + (size_t)experts[s] * mat_bytes, mat_bytes);
                std::memcpy(cache.data() + s * slot_stride + up_rel, tu.data + (size_t)experts[s] * mat_bytes, mat_bytes);
            }

            std::vector<float> x(B * K);
            for (auto& v : x) v = ux(rng);
            std::vector<float> rout(B * 32, 0.f);
            for (uint32_t bt = 0; bt < B; ++bt)
                for (uint32_t k = 0; k < K_use; ++k) {
                    uint32_t slot = (bt * 3 + k) % nslots;
                    std::memcpy(&rout[bt * 32 + k], &slot, 4);
                    rout[bt * 32 + 8 + k] = 1.f / K_use;
                }
            std::vector<uint32_t> slotof(B * K_use);
            for (uint32_t bt = 0; bt < B; ++bt)
                for (uint32_t k = 0; k < K_use; ++k)
                    std::memcpy(&slotof[bt * K_use + k], &rout[bt * 32 + k], 4);

            VkBuf wbuf = vk.upload_device_buffer(cache.data(), cache.size());
            VkBuf rbuf = vk.upload_device_buffer(rout.data(), rout.size() * 4);
            VkBuf xbuf = vk.upload_device_buffer(x.data(), x.size() * 4);
            std::vector<float> yzeros(B * 8 * M, 0.f);
            VkBuf ybuf = vk.upload_device_buffer(yzeros.data(), yzeros.size() * 4);

            VkDescriptorSet ds = vk.alloc_ds4(wbuf, 0, rbuf, 0, xbuf, 0, ybuf, 0);
            struct PC { uint32_t M, K, slot_stride, rel_off, K_use; } pc{M, K, (uint32_t)slot_stride, (uint32_t)up_rel, K_use};
            vk.begin_batch();
            vk.cmd_dispatch(vk.op_pipes.at(pipe), vk.pipe_layout_fused, ds, &pc, sizeof(pc), (M + 3) / 4, K_use, B);
            vk.submit_batch();
            vk.drain();
            std::vector<float> ygpu(B * 8 * M);
            vk.download_from_offset(ybuf, 0, ygpu.data(), ygpu.size() * 4);

            std::vector<float> yref(B * 8 * M, 0.f), wg(K), wu(K);
            for (uint32_t bt = 0; bt < B; ++bt)
                for (uint32_t k = 0; k < K_use; ++k) {
                    size_t sbase = (size_t)slotof[bt * K_use + k] * slot_stride;
                    for (uint32_t r = 0; r < M; ++r) {
                        dequantize_row(t, cache.data() + sbase + (size_t)r * rb, wg.data(), K);
                        dequantize_row(t, cache.data() + sbase + up_rel + (size_t)r * rb, wu.data(), K);
                        float g = 0, u = 0;
                        for (uint32_t j = 0; j < K; ++j) { g += wg[j] * x[bt * K + j]; u += wu[j] * x[bt * K + j]; }
                        yref[(bt * 8 + k) * M + r] = (g / (1.f + std::exp(-g))) * u;
                    }
                }
            Stats st = compare(ygpu, yref);
            bool ok = st.cos > 0.99999 && st.maxrel < 1e-3;
            fails += !ok;
            printf("%-26s decode cos=%.7f maxrel=%.2e [%s]\n", tag, st.cos, st.maxrel, ok ? "PASS" : "FAIL");
            vk.destroy_buffer(wbuf, true); vk.destroy_buffer(rbuf, true);
            vk.destroy_buffer(xbuf, true); vk.destroy_buffer(ybuf, true);
        };

        auto run_down = [&](GgmlType t, const char* dname, const char* pipe, const char* tag) {
            const uint32_t K = 512, M = 2048;
            const size_t bb = ggml_type_byte_size(t);
            const size_t rb = (K / 256) * bb;
            const size_t mat_bytes = (size_t)M * rb;
            const size_t slot_stride = mat_bytes;

            std::vector<uint8_t> cache(nslots * slot_stride, 0);
            const TensorInfo& td = gf.req(dname);
            for (int s = 0; s < (int)nslots; ++s)
                std::memcpy(cache.data() + s * slot_stride, td.data + (size_t)experts[s] * mat_bytes, mat_bytes);

            std::vector<float> act(B * 8 * K);
            for (auto& v : act) v = ux(rng);
            std::vector<float> rout(B * 32, 0.f);
            for (uint32_t bt = 0; bt < B; ++bt)
                for (uint32_t k = 0; k < K_use; ++k) {
                    uint32_t slot = (bt * 3 + k) % nslots;
                    std::memcpy(&rout[bt * 32 + k], &slot, 4);
                    rout[bt * 32 + 8 + k] = 0.05f + 0.1f * k;
                }
            std::vector<uint32_t> slotof(B * K_use);
            for (uint32_t bt = 0; bt < B; ++bt)
                for (uint32_t k = 0; k < K_use; ++k)
                    std::memcpy(&slotof[bt * K_use + k], &rout[bt * 32 + k], 4);

            VkBuf wbuf = vk.upload_device_buffer(cache.data(), cache.size());
            VkBuf rbuf = vk.upload_device_buffer(rout.data(), rout.size() * 4);
            VkBuf abuf = vk.upload_device_buffer(act.data(), act.size() * 4);
            std::vector<float> yzeros(B * M, 0.f);
            VkBuf ybuf = vk.upload_device_buffer(yzeros.data(), yzeros.size() * 4);

            VkDescriptorSet ds = vk.alloc_ds4(wbuf, 0, rbuf, 0, abuf, 0, ybuf, 0);
            struct PC { uint32_t M, K, slot_stride, rel_off, K_use; } pc{M, K, (uint32_t)slot_stride, 0u, K_use};
            vk.begin_batch();
            vk.cmd_dispatch(vk.op_pipes.at(pipe), vk.pipe_layout_fused, ds, &pc, sizeof(pc), (M + 3) / 4, B, 1);
            vk.submit_batch();
            vk.drain();
            std::vector<float> ygpu(B * M);
            vk.download_from_offset(ybuf, 0, ygpu.data(), ygpu.size() * 4);

            std::vector<float> yref(B * M, 0.f), wd(K);
            for (uint32_t bt = 0; bt < B; ++bt)
                for (uint32_t k = 0; k < K_use; ++k) {
                    size_t sbase = (size_t)slotof[bt * K_use + k] * slot_stride;
                    float wk = rout[bt * 32 + 8 + k];
                    for (uint32_t r = 0; r < M; ++r) {
                        dequantize_row(t, cache.data() + sbase + (size_t)r * rb, wd.data(), K);
                        float s = 0;
                        for (uint32_t j = 0; j < K; ++j) s += wd[j] * act[(bt * 8 + k) * K + j];
                        yref[bt * M + r] += wk * s;
                    }
                }
            Stats st = compare(ygpu, yref);
            bool ok = st.cos > 0.99999 && st.maxrel < 1e-3;
            fails += !ok;
            printf("%-26s decode cos=%.7f maxrel=%.2e [%s]\n", tag, st.cos, st.maxrel, ok ? "PASS" : "FAIL");
            vk.destroy_buffer(wbuf, true); vk.destroy_buffer(rbuf, true);
            vk.destroy_buffer(abuf, true); vk.destroy_buffer(ybuf, true);
        };

        auto run_swiglu_batch = [&](GgmlType t, const char* gname, const char* uname, const char* pipe, const char* tag) {
            const uint32_t K = 2048, M = 512;
            const size_t bb = ggml_type_byte_size(t);
            const size_t rb = (K / 256) * bb;
            const size_t mat_bytes = (size_t)M * rb;
            const size_t slot_stride = 2 * mat_bytes;
            const size_t up_rel = mat_bytes;

            std::vector<uint8_t> cache(nslots * slot_stride, 0);
            const TensorInfo& tg = gf.req(gname);
            const TensorInfo& tu = gf.req(uname);
            for (int s = 0; s < (int)nslots; ++s) {
                std::memcpy(cache.data() + s * slot_stride,          tg.data + (size_t)experts[s] * mat_bytes, mat_bytes);
                std::memcpy(cache.data() + s * slot_stride + up_rel, tu.data + (size_t)experts[s] * mat_bytes, mat_bytes);
            }

            std::vector<float> x(B * K);
            for (auto& v : x) v = ux(rng);
            std::vector<std::vector<uint32_t>> xq(B);
            std::vector<std::vector<float>> xd(B);
            for (uint32_t bt = 0; bt < B; ++bt) quant_xq32(x.data() + bt * K, K, xq[bt], xd[bt]);

            uint32_t assign[5][8];
            for (uint32_t bt = 0; bt < B; ++bt) for (uint32_t k = 0; k < K_use; ++k) assign[bt][k] = (bt * 3 + k) % nslots;
            uint32_t moesz = 256 + 512 * B + B * (K / 4) + B * (K / 32);
            std::vector<uint32_t> moe(moesz, 0);
            for (uint32_t bt = 0; bt < B; ++bt)
                for (uint32_t k = 0; k < K_use; ++k) {
                    uint32_t slot = assign[bt][k];
                    uint32_t cnt = moe[slot];
                    moe[256 + slot * B + cnt] = bt * 8 + k;
                    float wk = 1.f / K_use;
                    uint32_t wbits;
                    std::memcpy(&wbits, &wk, 4);
                    moe[256 + 256 * B + slot * B + cnt] = wbits;
                    moe[slot] = cnt + 1;
                }
            uint32_t xq_off = 256 + 512 * B;
            uint32_t xd_off = xq_off + B * (K / 4);
            for (uint32_t bt = 0; bt < B; ++bt) {
                for (size_t i = 0; i < K / 4; ++i) moe[xq_off + bt * (K / 4) + i] = xq[bt][i];
                for (size_t i = 0; i < K / 32; ++i) {
                    uint32_t dbits;
                    std::memcpy(&dbits, &xd[bt][i], 4);
                    moe[xd_off + bt * (K / 32) + i] = dbits;
                }
            }

            VkBuf wbuf = vk.upload_device_buffer(cache.data(), cache.size());
            VkBuf mbuf = vk.upload_device_buffer(moe.data(), moe.size() * 4);
            std::vector<float> yzeros(B * 8 * M, 0.f);
            VkBuf ybuf = vk.upload_device_buffer(yzeros.data(), yzeros.size() * 4);

            VkDescriptorSet ds = vk.alloc_ds4(wbuf, 0, mbuf, 0, ybuf, 0, ybuf, 0);
            struct PC { uint32_t M, K, slot_stride, rel_off, K_use, B, pad0, pad1; } pc{M, K, (uint32_t)slot_stride, (uint32_t)up_rel, K_use, B, 0, 0};
            vk.begin_batch();
            vk.cmd_dispatch(vk.op_pipes.at(pipe), vk.pipe_layout_fused, ds, &pc, sizeof(pc), (M + 31) / 32, nslots, 1);
            vk.submit_batch();
            vk.drain();
            std::vector<float> ygpu(B * 8 * M);
            vk.download_from_offset(ybuf, 0, ygpu.data(), ygpu.size() * 4);

            std::vector<float> yref(B * 8 * M, 0.f), wg(K), wu(K), xa(K);
            for (uint32_t bt = 0; bt < B; ++bt) {
                for (uint32_t j = 0; j < K; ++j) {
                    int8_t q = (int8_t)((xq[bt][j / 4] >> (8 * (j % 4))) & 0xFF);
                    xa[j] = (float)q * xd[bt][j / 32];
                }
                for (uint32_t k = 0; k < K_use; ++k) {
                    size_t sbase = (size_t)assign[bt][k] * slot_stride;
                    for (uint32_t r = 0; r < M; ++r) {
                        dequantize_row(t, cache.data() + sbase + (size_t)r * rb, wg.data(), K);
                        dequantize_row(t, cache.data() + sbase + up_rel + (size_t)r * rb, wu.data(), K);
                        float g = 0, u = 0;
                        for (uint32_t j = 0; j < K; ++j) { g += wg[j] * xa[j]; u += wu[j] * xa[j]; }
                        yref[(bt * 8 + k) * M + r] = (g / (1.f + std::exp(-g))) * u;
                    }
                }
            }
            Stats st = compare(ygpu, yref);
            bool ok = st.cos > 0.99999 && st.maxrel < 1e-3;
            fails += !ok;
            printf("%-26s batch  cos=%.7f maxrel=%.2e [%s]\n", tag, st.cos, st.maxrel, ok ? "PASS" : "FAIL");
            vk.destroy_buffer(wbuf, true); vk.destroy_buffer(mbuf, true); vk.destroy_buffer(ybuf, true);
        };

        auto run_down_batch = [&](GgmlType t, const char* dname, const char* pipe, const char* tag) {
            const uint32_t K = 512, M = 2048, H = M, I = K;
            const size_t bb = ggml_type_byte_size(t);
            const size_t rb = (K / 256) * bb;
            const size_t mat_bytes = (size_t)M * rb;
            const size_t slot_stride = mat_bytes;

            std::vector<uint8_t> cache(nslots * slot_stride, 0);
            const TensorInfo& td = gf.req(dname);
            for (int s = 0; s < (int)nslots; ++s)
                std::memcpy(cache.data() + s * slot_stride, td.data + (size_t)experts[s] * mat_bytes, mat_bytes);

            std::vector<float> act(B * 8 * K);
            for (auto& v : act) v = ux(rng);
            std::vector<std::vector<uint32_t>> aq(B * 8);
            std::vector<std::vector<float>> ad(B * 8);
            for (uint32_t e = 0; e < B * 8; ++e) quant_xq32(act.data() + e * K, K, aq[e], ad[e]);

            uint32_t assign[5][8];
            for (uint32_t bt = 0; bt < B; ++bt) for (uint32_t k = 0; k < K_use; ++k) assign[bt][k] = (bt * 3 + k) % nslots;
            float wkarr[5][8];
            for (uint32_t bt = 0; bt < B; ++bt)
                for (uint32_t k = 0; k < K_use; ++k) wkarr[bt][k] = 0.05f + 0.07f * ((bt + k) % 5);

            uint32_t a0 = 256 + 512 * B + B * (H / 4) + B * (H / 32);
            uint32_t ad_off = a0 + B * 8 * (I / 4);
            uint32_t as_off = ad_off + B * 8 * (I / 32);
            uint32_t moesz = as_off + B * 8 * (I / 32);
            std::vector<uint32_t> moe(moesz, 0);
            for (uint32_t bt = 0; bt < B; ++bt)
                for (uint32_t k = 0; k < K_use; ++k) {
                    uint32_t slot = assign[bt][k];
                    uint32_t cnt = moe[slot];
                    moe[256 + slot * B + cnt] = bt * 8 + k;
                    uint32_t wbits;
                    std::memcpy(&wbits, &wkarr[bt][k], 4);
                    moe[256 + 256 * B + slot * B + cnt] = wbits;
                    moe[slot] = cnt + 1;
                }
            for (uint32_t e = 0; e < B * 8; ++e) {
                for (size_t i = 0; i < I / 4; ++i) moe[a0 + e * (I / 4) + i] = aq[e][i];
                for (size_t i = 0; i < I / 32; ++i) {
                    uint32_t dbits;
                    std::memcpy(&dbits, &ad[e][i], 4);
                    moe[ad_off + e * (I / 32) + i] = dbits;
                }
            }

            VkBuf wbuf = vk.upload_device_buffer(cache.data(), cache.size());
            VkBuf mbuf = vk.upload_device_buffer(moe.data(), moe.size() * 4);
            std::vector<float> yzeros(B * 8 * M, 0.f);
            VkBuf ybuf = vk.upload_device_buffer(yzeros.data(), yzeros.size() * 4);

            VkDescriptorSet ds = vk.alloc_ds4(wbuf, 0, mbuf, 0, ybuf, 0, ybuf, 0);
            struct PC { uint32_t M, K, slot_stride, rel_off, K_use, B, pad0, pad1; } pc{M, K, (uint32_t)slot_stride, 0u, K_use, B, 0, 0};
            vk.begin_batch();
            vk.cmd_dispatch(vk.op_pipes.at(pipe), vk.pipe_layout_fused, ds, &pc, sizeof(pc), (M + 63) / 64, nslots, 1);
            vk.submit_batch();
            vk.drain();
            std::vector<float> ygpu(B * 8 * M);
            vk.download_from_offset(ybuf, 0, ygpu.data(), ygpu.size() * 4);

            std::vector<float> yref(B * 8 * M, 0.f), wd(K), xa(K);
            for (uint32_t bt = 0; bt < B; ++bt)
                for (uint32_t k = 0; k < K_use; ++k) {
                    uint32_t e = bt * 8 + k;
                    for (uint32_t j = 0; j < K; ++j) {
                        int8_t q = (int8_t)((aq[e][j / 4] >> (8 * (j % 4))) & 0xFF);
                        xa[j] = (float)q * ad[e][j / 32];
                    }
                    size_t sbase = (size_t)assign[bt][k] * slot_stride;
                    for (uint32_t r = 0; r < M; ++r) {
                        dequantize_row(t, cache.data() + sbase + (size_t)r * rb, wd.data(), K);
                        float s = 0;
                        for (uint32_t j = 0; j < K; ++j) s += wd[j] * xa[j];
                        yref[e * M + r] = wkarr[bt][k] * s;
                    }
                }
            Stats st = compare(ygpu, yref);
            bool ok = st.cos > 0.99999 && st.maxrel < 1e-3;
            fails += !ok;
            printf("%-26s batch  cos=%.7f maxrel=%.2e [%s]\n", tag, st.cos, st.maxrel, ok ? "PASS" : "FAIL");
            vk.destroy_buffer(wbuf, true); vk.destroy_buffer(mbuf, true); vk.destroy_buffer(ybuf, true);
        };

        run_swiglu(GgmlType::IQ3_XXS, "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "routed_swiglu_iq3_xxs", "swiglu_iq3_xxs");
        run_swiglu(GgmlType::IQ4_XS, "blk.24.ffn_gate_exps.weight", "blk.24.ffn_up_exps.weight", "routed_swiglu_iq4_xs", "swiglu_iq4_xs");
        run_down(GgmlType::IQ4_XS, "blk.32.ffn_down_exps.weight", "routed_down_iq4_xs", "down_iq4_xs");
        run_swiglu_batch(GgmlType::IQ3_XXS, "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "routed_swiglu_iq3_xxs_batch", "swiglu_iq3_xxs");
        run_swiglu_batch(GgmlType::IQ4_XS, "blk.24.ffn_gate_exps.weight", "blk.24.ffn_up_exps.weight", "routed_swiglu_iq4_xs_batch", "swiglu_iq4_xs");
        run_down_batch(GgmlType::IQ4_XS, "blk.32.ffn_down_exps.weight", "routed_down_iq4_xs_batch", "down_iq4_xs");
        return fails;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
