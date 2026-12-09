#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>
#ifdef __F16C__
#include <immintrin.h>
#endif
#include "vk_backend.hpp"
#include "qwen35_engine.hpp"

namespace q35 {

inline uint16_t f32_to_f16(float f) {
#ifdef __F16C__
    return (uint16_t)_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT);
#else
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int e = int((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7BFFu);
    return (uint16_t)(s | (uint32_t(e) << 10) | (m >> 13));
#endif
}

// Quantize a [M x K] row-major tensor (from GGUF) into 36-byte/64-weight Q4_64 (9 uint32 per 64 weights)
inline std::vector<uint32_t> quantize_tensor_q4_fast(const TensorInfo& ti, ThreadPool& pool) {
    uint32_t K = (uint32_t)ti.dims[0];
    uint32_t M = (uint32_t)ti.dims[1];
    uint32_t nb64 = K / 64u;
    size_t rb = ti.row_bytes();
    std::vector<uint32_t> out((size_t)M * nb64 * 9u);

    pool.launch(M, [&](size_t r) {
        alignas(32) float row[8192];
        dequantize_row(ti.type, ti.data + r * rb, row, K);
        uint32_t* dst = out.data() + r * (size_t)nb64 * 9u;
        for (uint32_t b = 0; b < nb64; ++b) {
            const float* p0 = row + b * 64u;
            const float* p1 = p0 + 32u;
            float amax0 = 0.0f, amax1 = 0.0f;
            for (int i = 0; i < 32; ++i) {
                amax0 = std::max(amax0, std::abs(p0[i]));
                amax1 = std::max(amax1, std::abs(p1[i]));
            }
            float d0 = amax0 / 7.0f;
            float d1 = amax1 / 7.0f;
            float id0 = (d0 > 0.0f) ? (1.0f / d0) : 0.0f;
            float id1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
            uint16_t h0 = f32_to_f16(d0);
            uint16_t h1 = f32_to_f16(d1);
            dst[b * 9u + 0u] = uint32_t(h0) | (uint32_t(h1) << 16u);
            for (int j = 0; j < 4; ++j) {
                uint32_t w0 = 0, w1 = 0;
                for (int k = 0; k < 8; ++k) {
                    int q0 = (int)std::lrintf(p0[j * 8 + k] * id0) + 8;
                    int q1 = (int)std::lrintf(p1[j * 8 + k] * id1) + 8;
                    q0 = std::clamp(q0, 0, 15);
                    q1 = std::clamp(q1, 0, 15);
                    w0 |= (uint32_t(q0) << (k * 4));
                    w1 |= (uint32_t(q1) << (k * 4));
                }
                dst[b * 9u + 1u + j] = w0;
                dst[b * 9u + 5u + j] = w1;
            }
        }
    });
    pool.wait();
    return out;
}

struct GpuLayerGraph {
    bool is_full_attn = false;
    bool skip_layer = false;
    uint32_t attn_norm_off = 0;
    uint32_t post_norm_off = 0;
    // Linear attn offsets
    uint32_t conv_w_off = 0;
    uint32_t conv_st_off = 0;
    uint32_t ssm_st_off = 0;
    uint32_t ssm_par_off = 0;
    uint32_t ssm_ab_w_off = 0;
    // Full attn offsets
    uint32_t qk_norm_off = 0;
    uint32_t kv_cache_off = 0;
    // MoE offsets
    uint32_t router_w_off = 0;
    uint32_t exp_map_off = 0;
    uint32_t slot_stride = 0;
    uint32_t up_rel_off = 0;
    uint32_t down_rel_off = 0;

    // Optional Q4_64 fast-quantized dense overrides
    bool qkv_q4 = false, ssm_out_q4 = false, attn_q_q4 = false;

    // Pre-allocated descriptor sets
    VkDescriptorSet ds_attn_qkv = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_gate = VK_NULL_HANDLE;
    VkDescriptorSet ds_ssm_ab = VK_NULL_HANDLE;
    VkDescriptorSet ds_ssm_out = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_q = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_k = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_v = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_out = VK_NULL_HANDLE;
    VkDescriptorSet ds_shexp_swiglu = VK_NULL_HANDLE;
    // int8 batch GEMM sets (binding 1 = buf_xq); VK_NULL_HANDLE = tensor type has no int8 kernel
    VkDescriptorSet ds_attn_q_i8 = VK_NULL_HANDLE, ds_attn_qkv_i8 = VK_NULL_HANDLE, ds_ssm_out_i8 = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_k_i8 = VK_NULL_HANDLE, ds_attn_v_i8 = VK_NULL_HANDLE, ds_attn_out_i8 = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_gate_i8 = VK_NULL_HANDLE, ds_shexp_swiglu_i8 = VK_NULL_HANDLE, ds_shexp_down_i8 = VK_NULL_HANDLE;
    VkDescriptorSet ds_shexp_down = VK_NULL_HANDLE;
    VkDescriptorSet ds_routed_swiglu = VK_NULL_HANDLE;
    VkDescriptorSet ds_routed_swiglu_b = VK_NULL_HANDLE;   // batch: (cache, moe scratch, hnorm, mid_exp)
    VkDescriptorSet ds_routed_down = VK_NULL_HANDLE;
    VkDescriptorSet ds_routed_down_b = VK_NULL_HANDLE;
};

struct GpuGraph {
    // Prefill tokens per batch; must match the s_bt/s_k caps in routed_*_batch.comp.
    static constexpr uint32_t PREFILL_B = 256u;
    bool ready = false;
    bool fast_q4 = false;
    bool lm_q4 = false;
    uint32_t drop_layers = 0;
    uint32_t graph_max_ctx = 2048;
    uint32_t kv_cap = 2048;
    uint32_t ful_layers = 0;
    bool calibrated_cache = false;
    std::vector<int32_t> exp_map_host;
    std::vector<std::vector<int32_t>> layer_slot_exps;
    // Packed parameter buffers
    VkBuf buf_norms;
    VkBuf buf_conv_w;
    VkBuf buf_ssm_par;
    VkBuf buf_ssm_ab_w;
    VkBuf buf_router_w;
    VkBuf buf_exp_map;

    // GPU State buffers
    VkBuf buf_conv_st;
    VkBuf buf_ssm_st;
    VkBuf buf_kv_cache;

    // Activation scratch buffers
    VkBuf buf_h;
    VkBuf buf_hnorm;
    VkBuf buf_qkv;
    VkBuf buf_conv_out;
    VkBuf buf_core_out;
    VkBuf buf_rlogits;
    VkBuf buf_route;
    VkBuf buf_mid_sh;
    VkBuf buf_mid_exp;
    VkBuf buf_moe;   // moe scratch: cnt[256] | list[256*B] | wl[256*B] | xq[B*H/4] | xd[B*H/32] | aq[8B*I/4] | ad[8B*I/32] | as[8B*I/32]
    VkBuf buf_routed_out;
    VkBuf buf_attn_part;
    uint32_t out_norm_off = 0;

    // Shared descriptor sets
    VkDescriptorSet ds_rmsnorm = VK_NULL_HANDLE;
    VkDescriptorSet ds_conv1d = VK_NULL_HANDLE;
    VkDescriptorSet ds_gdn = VK_NULL_HANDLE;
    VkDescriptorSet ds_full_attn = VK_NULL_HANDLE;
    VkDescriptorSet ds_full_attn_split = VK_NULL_HANDLE;
    VkDescriptorSet ds_full_attn_merge = VK_NULL_HANDLE;
    VkDescriptorSet ds_router_mv = VK_NULL_HANDLE;
    VkDescriptorSet ds_router = VK_NULL_HANDLE;
    VkDescriptorSet ds_moe_prep = VK_NULL_HANDLE;
    VkDescriptorSet ds_moe_qact = VK_NULL_HANDLE;
    VkBuf buf_xq;   // int8 activations for gemm_q4_i8: xq[B*4096/4] | (d, d*sum q)[2*B*4096/32] at XQ_DS_OFF
    static constexpr uint32_t XQ_DS_OFF = PREFILL_B * 4096u / 4u;
    VkDescriptorSet ds_qx_hnorm = VK_NULL_HANDLE, ds_qx_core = VK_NULL_HANDLE, ds_qx_midsh = VK_NULL_HANDLE;
    VkDescriptorSet ds_scale_sh = VK_NULL_HANDLE;
    VkDescriptorSet ds_reduce_routed = VK_NULL_HANDLE;
    VkDescriptorSet ds_lm_head = VK_NULL_HANDLE;

    std::vector<GpuLayerGraph> lg;

    void init(Qwen35Engine& eng, uint32_t ctx_cap = 2048, bool use_fast_q4 = false,
              uint32_t n_drop = 0, const std::string& cache_map_path = "") {
        auto& vk = eng.vk;
        const auto& cfg = eng.cfg;
        const uint32_t H = cfg.hidden_size; // 2048
        const uint32_t I = cfg.moe_inter;   // 512
        const uint32_t L = cfg.n_layers;    // 40
        graph_max_ctx = std::min(eng.max_ctx, ctx_cap);
        kv_cap = std::min<uint32_t>(graph_max_ctx, 8192u); // start at 8K (45 MiB), grow dynamically up to 256K!
        fast_q4 = use_fast_q4;
        drop_layers = n_drop;
        // 0. Optional fast-Q4 re-quantization of heavy dense weights (Q8_0/Q6_K/Q5_K -> 4.5 bpw aligned Q4_64!)
        if (fast_q4) {
            auto tq0 = std::chrono::steady_clock::now();
            auto replace_q4 = [&](GpuTensor& gt, const std::string& name) {
                auto qdata = quantize_tensor_q4_fast(eng.gguf.req(name), eng.pool);
                vk.destroy_buffer(gt.buf, true);
                gt.buf = vk.upload_device_buffer(qdata.data(), qdata.size() * sizeof(uint32_t));
            };
            for (uint32_t l = 0; l < L; ++l) {
                std::string p = "blk." + std::to_string(l) + ".";
                auto& lw = eng.layers[l];
                if (lw.is_full_attn) {
                    replace_q4(lw.attn_q, p + "attn_q.weight");
                } else {
                    replace_q4(lw.attn_qkv, p + "attn_qkv.weight");
                    replace_q4(lw.ssm_out,  p + "ssm_out.weight");
                }

            }
            replace_q4(eng.output_weight, "output.weight");
            lm_q4 = true;
            double qs = std::chrono::duration<double>(std::chrono::steady_clock::now() - tq0).count();
            printf("[GPU-GRAPH] --fast-q4 re-quantized heavy dense + lm_head to 4.5-bpw aligned Q4_64 in %.2fs\n", qs);
        }

        // 1. Choose which middle linear layers to skip if --drop-layers N > 0 (never drop layer 0, 39, or full_attn!)
        std::vector<bool> skip(L, false);
        if (drop_layers > 0) {
            std::vector<uint32_t> cands;
            for (uint32_t l = 2; l + 2 < L; ++l) {
                if (!eng.layers[l].is_full_attn) cands.push_back(l);
            }
            uint32_t nd = std::min<uint32_t>(drop_layers, (uint32_t)cands.size());
            for (uint32_t k = 0; k < nd; ++k) {
                uint32_t idx = (k * (uint32_t)cands.size() + cands.size() / 2u) / nd;
                if (idx >= cands.size()) idx = (uint32_t)cands.size() - 1u;
                skip[cands[idx]] = true;
            }
            printf("[GPU-GRAPH] --drop-layers %u: running %u/%u layers (all 10 full_attn preserved)\n",
                   nd, L - nd, L);
        }

        // 2. Pack F32 norms, conv1d, ssm params, ssm alpha/beta, router weights
        std::vector<float> norms, conv_w, ssm_par, ssm_ab, router_w;
        lg.resize(L);

        uint32_t lin_idx = 0, ful_idx = 0;
        for (uint32_t l = 0; l < L; ++l) {
            const auto& lw = eng.layers[l];
            auto& g = lg[l];
            g.is_full_attn = lw.is_full_attn;
            g.skip_layer = skip[l];
            if (fast_q4) {
                g.attn_q_q4  = lw.is_full_attn;
                g.qkv_q4     = !lw.is_full_attn;
                g.ssm_out_q4 = !lw.is_full_attn;
            }

            g.attn_norm_off = (uint32_t)norms.size();
            norms.insert(norms.end(), lw.attn_norm, lw.attn_norm + H);
            g.post_norm_off = (uint32_t)norms.size();
            norms.insert(norms.end(), lw.post_attn_norm, lw.post_attn_norm + H);

            if (lw.is_full_attn) {
                g.qk_norm_off = (uint32_t)norms.size();
                norms.insert(norms.end(), lw.attn_q_norm, lw.attn_q_norm + cfg.head_dim);
                norms.insert(norms.end(), lw.attn_k_norm, lw.attn_k_norm + cfg.head_dim);
                g.kv_cache_off = ful_idx * (2u * kv_cap * 72u); // Q4_64: 72 uint32/tok per K or V
                ful_idx++;
            } else {
                g.conv_w_off = (uint32_t)conv_w.size();
                conv_w.insert(conv_w.end(), lw.ssm_conv1d, lw.ssm_conv1d + 8192u * 4u);
                g.conv_st_off = lin_idx * (3u * 8192u);
                g.ssm_st_off  = lin_idx * (32u * 128u * 128u);

                g.ssm_par_off = (uint32_t)ssm_par.size();
                ssm_par.insert(ssm_par.end(), lw.ssm_a, lw.ssm_a + 32u);
                ssm_par.insert(ssm_par.end(), lw.ssm_dt_bias, lw.ssm_dt_bias + 32u);
                ssm_par.insert(ssm_par.end(), lw.ssm_norm, lw.ssm_norm + 128u);

                g.ssm_ab_w_off = (uint32_t)ssm_ab.size();
                ssm_ab.insert(ssm_ab.end(), lw.ssm_alpha, lw.ssm_alpha + 32u * H);
                ssm_ab.insert(ssm_ab.end(), lw.ssm_beta,  lw.ssm_beta  + 32u * H);
                lin_idx++;
            }

            g.router_w_off = (uint32_t)router_w.size();
            router_w.insert(router_w.end(), lw.ffn_gate_inp, lw.ffn_gate_inp + 256u * H);
            router_w.insert(router_w.end(), lw.ffn_gate_inp_shexp, lw.ffn_gate_inp_shexp + H);
            g.exp_map_off = l * 256u;
        }
        out_norm_off = (uint32_t)norms.size();
        norms.insert(norms.end(), eng.output_norm, eng.output_norm + H);

        buf_norms    = vk.upload_device_buffer(norms.data(), norms.size() * sizeof(float));
        buf_conv_w   = vk.upload_device_buffer(conv_w.data(), conv_w.size() * sizeof(float));
        buf_ssm_par  = vk.upload_device_buffer(ssm_par.data(), ssm_par.size() * sizeof(float));
        buf_ssm_ab_w = vk.upload_device_buffer(ssm_ab.data(), ssm_ab.size() * sizeof(float));
        buf_router_w = vk.upload_device_buffer(router_w.data(), router_w.size() * sizeof(float));

        buf_conv_st  = vk.create_buffer((VkDeviceSize)lin_idx * 3u * 8192u * sizeof(float),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        buf_ssm_st   = vk.create_buffer((VkDeviceSize)lin_idx * 32u * 128u * 128u * sizeof(float),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        ful_layers = ful_idx;
        buf_kv_cache = vk.create_buffer((VkDeviceSize)ful_layers * 2u * kv_cap * 72u * sizeof(uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        auto mk_dev = [&](size_t floats) {
            return vk.create_buffer(std::max<size_t>(256, floats * sizeof(float)),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        };
        try {
            buf_h = vk.create_buffer((VkDeviceSize)PREFILL_B * H * sizeof(float),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false);
        } catch (...) {
            buf_h = vk.create_buffer((VkDeviceSize)PREFILL_B * H * sizeof(float),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false);
        }
        buf_hnorm    = mk_dev((size_t)PREFILL_B * H);
        buf_qkv      = mk_dev((size_t)PREFILL_B * 16384u);
        buf_conv_out = mk_dev((size_t)PREFILL_B * 16384u);
        buf_core_out = mk_dev((size_t)PREFILL_B * 4096u);
        buf_rlogits  = mk_dev((size_t)PREFILL_B * 257u);
        buf_route    = mk_dev((size_t)PREFILL_B * 32u);
        buf_mid_sh     = mk_dev((size_t)PREFILL_B * I);
        buf_mid_exp    = mk_dev((size_t)PREFILL_B * 8u * I);
        buf_moe        = mk_dev(256u + (size_t)PREFILL_B * (512u + H / 4u + H / 32u + 8u * (I / 4u + I / 16u)));
        buf_routed_out = mk_dev((size_t)PREFILL_B * 8u * H);
        buf_xq         = mk_dev((size_t)XQ_DS_OFF + (size_t)PREFILL_B * 4096u / 16u);
        buf_attn_part  = mk_dev(16u * 32u * 256u + 1024u); // split-K attention partials (S_MAX=32)
        // Hybrid MoE: readback of hnorm [PREFILL_B*H] + router logits [PREFILL_B*257] (host cached),
        // and the CPU expert output that the GPU adds into h (host coherent, read by the shader over PCIe).
        auto mk_host = [&](size_t floats, VkBufferUsageFlags usage) {
            try { return vk.create_buffer(floats * sizeof(float), usage,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, false); }
            catch (...) { return vk.create_buffer(floats * sizeof(float), usage,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false); }
        };
        buf_moe_rb  = mk_host((size_t)PREFILL_B * (H + 257u), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        buf_cpu_add = mk_host((size_t)PREFILL_B * H, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        std::vector<float> freq_map;
        if (!cache_map_path.empty()) {
            std::ifstream cf(cache_map_path, std::ios::binary);
            if (cf) {
                freq_map.resize((size_t)L * 256u);
                cf.read((char*)freq_map.data(), freq_map.size() * sizeof(float));
                if (cf.gcount() == (std::streamsize)(freq_map.size() * sizeof(float))) {
                    calibrated_cache = true;
                    printf("[GPU-GRAPH] Loaded frequency-calibrated expert map: %s\n", cache_map_path.c_str());
                } else {
                    freq_map.clear();
                }
            }
        }

        // Pre-fill each layer's GPU expert cache (ranked by calibrated frequency or fallback router L2 norm)
        exp_map_host.assign((size_t)L * 256u, -1);
        layer_slot_exps.assign(L, {});
        for (uint32_t l = 0; l < L; ++l) {
            auto& lw = eng.layers[l];
            auto& g  = lg[l];
            if (lw.cache_slots == 0) continue;
            g.slot_stride  = (uint32_t)((lw.slots.size() > 1) ? (lw.slots[1].gate_off - lw.slots[0].gate_off)
                                                              : (lw.slots[0].down_off + lw.down_exp_bytes));
            g.up_rel_off   = (uint32_t)(lw.slots[0].up_off   - lw.slots[0].gate_off);
            g.down_rel_off = (uint32_t)(lw.slots[0].down_off - lw.slots[0].gate_off);

            std::vector<std::pair<float, int32_t>> ranked(256);
            for (int32_t e = 0; e < 256; ++e) {
                float score = 0.0f;
                if (calibrated_cache) {
                    score = freq_map[(size_t)l * 256u + (uint32_t)e];
                } else {
                    const float* rw = lw.ffn_gate_inp + (size_t)e * H;
                    for (uint32_t i = 0; i < H; ++i) score += rw[i] * rw[i];
                }
                ranked[e] = {score, e};
            }
            std::partial_sort(ranked.begin(), ranked.begin() + lw.cache_slots, ranked.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });

            layer_slot_exps[l].resize(lw.cache_slots);
            for (uint32_t s = 0; s < lw.cache_slots; ++s) {
                int32_t e = ranked[s].second;
                auto& sl = lw.slots[s];
                vk.upload_to_offset(lw.exp_cache_buf, sl.gate_off, lw.gate_exps_cpu.data + (size_t)e * lw.gate_exp_bytes, lw.gate_exp_bytes);
                vk.upload_to_offset(lw.exp_cache_buf, sl.up_off,   lw.up_exps_cpu.data   + (size_t)e * lw.up_exp_bytes,   lw.up_exp_bytes);
                vk.upload_to_offset(lw.exp_cache_buf, sl.down_off, lw.down_exps_cpu.data + (size_t)e * lw.down_exp_bytes, lw.down_exp_bytes);
                sl.expert_id = e;
                lw.exp_to_slot[e] = s;
                layer_slot_exps[l][s] = e;
                exp_map_host[l * 256u + (uint32_t)e] = (int32_t)s;
            }
        }
        buf_exp_map = vk.upload_device_buffer(exp_map_host.data(), exp_map_host.size() * sizeof(int32_t));
        // Pre-allocate ALL descriptor sets ONCE
        ds_rmsnorm   = vk.alloc_ds3(buf_norms, 0, buf_h, 0, buf_hnorm, 0);
        ds_conv1d    = vk.alloc_ds4(buf_conv_w, 0, buf_conv_st, 0, buf_qkv, 0, buf_conv_out, 0);
        ds_gdn       = vk.alloc_ds4(buf_conv_out, 0, buf_ssm_st, 0, buf_ssm_par, 0, buf_core_out, 0);
        ds_full_attn = vk.alloc_ds4(buf_qkv, 0, buf_kv_cache, 0, buf_norms, 0, buf_core_out, 0);
        ds_full_attn_split = vk.alloc_ds4(buf_qkv, 0, buf_kv_cache, 0, buf_norms, 0, buf_attn_part, 0);
        ds_full_attn_merge = vk.alloc_ds4(buf_qkv, 0, buf_attn_part, 0, buf_norms, 0, buf_core_out, 0);
        ds_router_mv = vk.alloc_ds3(buf_router_w, 0, buf_hnorm, 0, buf_rlogits, 0);
        ds_router    = vk.alloc_ds4(buf_rlogits, 0, buf_hnorm, 0, buf_exp_map, 0, buf_route, 0);
        ds_moe_prep  = vk.alloc_ds4(buf_route, 0, buf_hnorm, 0, buf_moe, 0, buf_moe, 0);
        ds_moe_qact  = vk.alloc_ds4(buf_mid_exp, 0, buf_moe, 0, buf_moe, 0, buf_moe, 0);
        ds_qx_hnorm  = vk.alloc_ds3(buf_hnorm, 0, buf_xq, 0, buf_xq, 0);
        ds_qx_core   = vk.alloc_ds3(buf_core_out, 0, buf_xq, 0, buf_xq, 0);
        ds_qx_midsh  = vk.alloc_ds3(buf_mid_sh, 0, buf_xq, 0, buf_xq, 0);
        ds_scale_sh      = vk.alloc_ds3(buf_rlogits, 0, buf_mid_sh, 0, buf_mid_sh, 0);
        ds_reduce_routed = vk.alloc_ds3(buf_route, 0, buf_routed_out, 0, buf_h, 0);
        ds_cpu_add       = vk.alloc_ds3(buf_cpu_add, 0, buf_h, 0, buf_h, 0);
        ds_lm_head       = vk.alloc_ds3(eng.output_weight.buf, 0, buf_hnorm, 0, vk.buf_y, 0);
        const size_t z_byte_off  = 8192u * sizeof(float);
        const size_t ab_byte_off = 12288u * sizeof(float);
        const size_t k_byte_off  = 8192u * sizeof(float);
        const size_t v_byte_off  = (8192u + 512u) * sizeof(float);

        // int8 set for a tensor with an int8 batch kernel (Q4_64 via fast-q4, or Q8_0 / Q4_K / IQ3_S)
        auto i8_ok = [](GgmlType t) { return t == GgmlType::Q8_0 || t == GgmlType::Q4_K || t == GgmlType::IQ3_S; };
        auto ds_i8 = [&](const auto& w, bool q4, const VkBuf& y, size_t y_off) {
            return (q4 || i8_ok(w.type)) ? vk.alloc_ds3(w.buf, 0, buf_xq, 0, y, y_off) : VK_NULL_HANDLE;
        };
        for (uint32_t l = 0; l < L; ++l) {
            const auto& lw = eng.layers[l];
            auto& g = lg[l];
            if (lw.is_full_attn) {
                g.ds_attn_q   = vk.alloc_ds3(lw.attn_q.buf, 0, buf_hnorm, 0, buf_qkv, 0);
                g.ds_attn_k   = vk.alloc_ds3(lw.attn_k.buf, 0, buf_hnorm, 0, buf_qkv, k_byte_off);
                g.ds_attn_v   = vk.alloc_ds3(lw.attn_v.buf, 0, buf_hnorm, 0, buf_qkv, v_byte_off);
                g.ds_attn_out = vk.alloc_ds3(lw.attn_output.buf, 0, buf_core_out, 0, buf_h, 0);
                g.ds_attn_q_i8   = ds_i8(lw.attn_q, g.attn_q_q4, buf_qkv, 0);
                g.ds_attn_k_i8   = ds_i8(lw.attn_k, false, buf_qkv, k_byte_off);
                g.ds_attn_v_i8   = ds_i8(lw.attn_v, false, buf_qkv, v_byte_off);
                g.ds_attn_out_i8 = ds_i8(lw.attn_output, false, buf_h, 0);
            } else {
                g.ds_attn_qkv  = vk.alloc_ds3(lw.attn_qkv.buf, 0, buf_hnorm, 0, buf_qkv, 0);
                g.ds_attn_gate = vk.alloc_ds3(lw.attn_gate.buf, 0, buf_hnorm, 0, buf_conv_out, z_byte_off);
                g.ds_ssm_ab    = vk.alloc_ds3(buf_ssm_ab_w, 0, buf_hnorm, 0, buf_conv_out, ab_byte_off);
                g.ds_ssm_out   = vk.alloc_ds3(lw.ssm_out.buf, 0, buf_core_out, 0, buf_h, 0);
                g.ds_attn_qkv_i8  = ds_i8(lw.attn_qkv, g.qkv_q4, buf_qkv, 0);
                g.ds_attn_gate_i8 = ds_i8(lw.attn_gate, false, buf_conv_out, z_byte_off);
                g.ds_ssm_out_i8   = ds_i8(lw.ssm_out, g.ssm_out_q4, buf_h, 0);
            }
            g.ds_shexp_swiglu  = vk.alloc_ds4(lw.ffn_gate_shexp.buf, 0, lw.ffn_up_shexp.buf, 0, buf_hnorm, 0, buf_mid_sh, 0);
            g.ds_shexp_down    = vk.alloc_ds3(lw.ffn_down_shexp.buf, 0, buf_mid_sh, 0, buf_h, 0);
            if (lw.ffn_gate_shexp.type == lw.ffn_up_shexp.type && i8_ok(lw.ffn_gate_shexp.type) && lw.ffn_gate_shexp.type != GgmlType::IQ3_S)
                g.ds_shexp_swiglu_i8 = vk.alloc_ds4(lw.ffn_gate_shexp.buf, 0, lw.ffn_up_shexp.buf, 0, buf_xq, 0, buf_mid_sh, 0);
            g.ds_shexp_down_i8 = ds_i8(lw.ffn_down_shexp, false, buf_h, 0);
            g.ds_routed_swiglu = vk.alloc_ds4(lw.exp_cache_buf, 0, buf_route, 0, buf_hnorm, 0, buf_mid_exp, 0);
            g.ds_routed_swiglu_b = vk.alloc_ds4(lw.exp_cache_buf, 0, buf_moe, 0, buf_hnorm, 0, buf_mid_exp, 0);
            g.ds_routed_down   = vk.alloc_ds4(lw.exp_cache_buf, 0, buf_route, 0, buf_mid_exp, 0, buf_h, 0);
            g.ds_routed_down_b = vk.alloc_ds4(lw.exp_cache_buf, 0, buf_moe, 0, buf_mid_exp, 0, buf_routed_out, 0);
        }

        reset_state(eng);
        ready = true;
        printf("[GPU-GRAPH] 1-submit-per-token full-GPU pipeline ready (max_ctx=%u, kv_cap=%u, %u cached experts/layer [%s], fast_q4=%d, drop=%u)\n",
               graph_max_ctx, kv_cap, eng.layers[0].cache_slots, calibrated_cache ? "freq-calibrated" : "L2-norm", (int)fast_q4, drop_layers);
        vk.print_memory_budget();
    }

    void reset_state(Qwen35Engine& eng) {
        eng.vk.zero_device_buffer(buf_conv_st);
        eng.vk.zero_device_buffer(buf_ssm_st);
        // buf_kv_cache does not need zeroing: op_full_attn writes pos before reading 0..pos
    }

    void save_recurrent_state(Qwen35Engine& eng, std::vector<uint8_t>& out) {
        size_t s1 = (size_t)buf_conv_st.size, s2 = (size_t)buf_ssm_st.size;
        out.resize(s1 + s2);
        eng.vk.download_from_offset(buf_conv_st, 0, out.data(), s1);
        eng.vk.download_from_offset(buf_ssm_st,  0, out.data() + s1, s2);
    }

    void restore_recurrent_state(Qwen35Engine& eng, const std::vector<uint8_t>& in) {
        size_t s1 = (size_t)buf_conv_st.size, s2 = (size_t)buf_ssm_st.size;
        if (in.size() != s1 + s2) return;
        eng.vk.upload_to_offset(buf_conv_st, 0, in.data(), s1);
        eng.vk.upload_to_offset(buf_ssm_st,  0, in.data() + s1, s2);
    }
    void grow_kv_cache(Qwen35Engine& eng, uint32_t target_cap, uint32_t valid_tokens) {
        auto& vk = eng.vk;
        const uint32_t L = eng.cfg.n_layers;
        uint32_t new_cap = std::min(graph_max_ctx, std::max(target_cap, kv_cap));
        if (new_cap <= kv_cap) return;

        const VkDeviceSize tok_bytes    = 72u * sizeof(uint32_t);
        const VkDeviceSize new_kv_bytes = (VkDeviceSize)ful_layers * 2u * new_cap * tok_bytes;

        // 1. Save valid K/V tokens to host RAM and free old buf_kv_cache FIRST (zero transient VRAM spike!)
        const uint32_t copy_toks = std::min(valid_tokens, kv_cap);
        const size_t slice_bytes = (size_t)copy_toks * tok_bytes;
        std::vector<uint8_t> saved_kv;
        if (slice_bytes > 0) {
            saved_kv.resize((size_t)ful_layers * 2u * slice_bytes);
            for (uint32_t fidx = 0; fidx < ful_layers; ++fidx) {
                size_t old_base = (size_t)fidx * 2u * kv_cap * tok_bytes;
                vk.download_from_offset(buf_kv_cache, old_base, saved_kv.data() + (size_t)(fidx * 2u) * slice_bytes, slice_bytes);
                vk.download_from_offset(buf_kv_cache, old_base + (size_t)kv_cap * tok_bytes,
                                        saved_kv.data() + (size_t)(fidx * 2u + 1u) * slice_bytes, slice_bytes);
            }
        }
        vk.destroy_buffer(buf_kv_cache, true);

        // 2. If new_kv_bytes exceeds remaining VRAM headroom, shrink expert caches in-place (destroy-first = zero spike!)
        uint32_t cur_slots = eng.layers[0].cache_slots;
        VkDeviceSize slot_stride = lg[0].slot_stride;
        VkDeviceSize headroom = (vk.vram_limit_bytes > vk.vram_allocated) ? (vk.vram_limit_bytes - vk.vram_allocated) : 0;
        if (new_kv_bytes > headroom && cur_slots > 8 && slot_stride > 0) {
            VkDeviceSize deficit = new_kv_bytes - headroom;
            uint32_t drop_slots = (uint32_t)((deficit + (VkDeviceSize)L * slot_stride - 1) / ((VkDeviceSize)L * slot_stride));
            uint32_t new_slots = (cur_slots > drop_slots + 8) ? (cur_slots - drop_slots) : 8u;
            for (uint32_t l = 0; l < L; ++l) {
                auto& lw = eng.layers[l];
                auto& g  = lg[l];
                vk.destroy_buffer(lw.exp_cache_buf, true);
                VkDeviceSize keep_bytes = (VkDeviceSize)new_slots * g.slot_stride;
                lw.exp_cache_buf = vk.create_buffer(keep_bytes,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
                for (uint32_t s = 0; s < new_slots; ++s) {
                    int32_t e = layer_slot_exps[l][s];
                    auto& sl = lw.slots[s];
                    vk.upload_to_offset(lw.exp_cache_buf, sl.gate_off, lw.gate_exps_cpu.data + (size_t)e * lw.gate_exp_bytes, lw.gate_exp_bytes);
                    vk.upload_to_offset(lw.exp_cache_buf, sl.up_off,   lw.up_exps_cpu.data   + (size_t)e * lw.up_exp_bytes,   lw.up_exp_bytes);
                    vk.upload_to_offset(lw.exp_cache_buf, sl.down_off, lw.down_exps_cpu.data + (size_t)e * lw.down_exp_bytes, lw.down_exp_bytes);
                }
                for (uint32_t s = new_slots; s < lw.cache_slots; ++s) {
                    int32_t e = layer_slot_exps[l][s];
                    if (e >= 0) exp_map_host[l * 256u + (uint32_t)e] = -1;
                    lw.exp_to_slot.erase(e);
                }
                lw.cache_slots = new_slots;
                lw.slots.resize(new_slots);
                layer_slot_exps[l].resize(new_slots);
                vk.update_ds_binding(g.ds_routed_swiglu, 0, lw.exp_cache_buf, 0);
                vk.update_ds_binding(g.ds_routed_swiglu_b, 0, lw.exp_cache_buf, 0);
                vk.update_ds_binding(g.ds_routed_down,   0, lw.exp_cache_buf, 0);
                vk.update_ds_binding(g.ds_routed_down_b, 0, lw.exp_cache_buf, 0);
            }
            vk.upload_to_offset(buf_exp_map, 0, exp_map_host.data(), exp_map_host.size() * sizeof(int32_t));
        }

        // 3. Allocate expanded buf_kv_cache and restore saved K/V tokens
        buf_kv_cache = vk.create_buffer(new_kv_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        if (slice_bytes > 0) {
            for (uint32_t fidx = 0; fidx < ful_layers; ++fidx) {
                size_t new_base = (size_t)fidx * 2u * new_cap * tok_bytes;
                vk.upload_to_offset(buf_kv_cache, new_base, saved_kv.data() + (size_t)(fidx * 2u) * slice_bytes, slice_bytes);
                vk.upload_to_offset(buf_kv_cache, new_base + (size_t)new_cap * tok_bytes,
                                    saved_kv.data() + (size_t)(fidx * 2u + 1u) * slice_bytes, slice_bytes);
            }
        }
        kv_cap = new_cap;
        uint32_t fidx = 0;
        for (uint32_t l = 0; l < L; ++l) {
            if (!lg[l].is_full_attn) continue;
            lg[l].kv_cache_off = fidx * (2u * kv_cap * 72u);
            fidx++;
        }
        vk.update_ds_binding(ds_full_attn, 1, buf_kv_cache, 0);
        vk.update_ds_binding(ds_full_attn_split, 1, buf_kv_cache, 0);
        printf("[GPU-GRAPH] Dynamic KV cache grew -> %u tokens (%.1f MiB KV, %u cached experts/layer, VRAM %.1f MiB)\n",
               kv_cap, (double)new_kv_bytes / 1048576.0, eng.layers[0].cache_slots, (double)vk.vram_allocated / 1048576.0);
    }

    // ---- Hybrid MoE ----
    // The GPU routes only among the experts cached in VRAM. For a token whose true top-K router
    // weight on uncached experts exceeds moe_cpu_thr, the route is replaced by the exact one
    // (cached experts keep their true weight, uncached get weight 0) and the CPU computes the
    // uncached experts while the GPU runs the cached ones; the GPU then adds the CPU result to h.
    // moe_cpu_thr >= 1 restores pure cache-only routing (one submit per token).
    float moe_cpu_thr = 0.15f;
    VkBuf buf_moe_rb, buf_cpu_add;
    VkDescriptorSet ds_cpu_add = VK_NULL_HANDLE;
    struct CpuExpJob { int32_t e; std::vector<std::pair<uint32_t, float>> toks; };  // (token, weight)
    std::vector<CpuExpJob> cpu_jobs;
    std::vector<float> cpu_acts, cpu_out;
    bool cpu_pending = false;
    uint64_t moe_tok_layers = 0, moe_cpu_tok_layers = 0, moe_cpu_exp_toks = 0;

    // Call right after the router top-K barrier. Ends the current submit, reads back router
    // logits, and records exact routes for the tokens that need CPU experts.
    void hyb_mid(Qwen35Engine& eng, uint32_t l, uint32_t B, uint32_t K_use) {
        cpu_pending = false;
        if (moe_cpu_thr >= 1.0f) return;
        auto& vk = eng.vk;
        const uint32_t H = eng.cfg.hidden_size;
        vk.cmd_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy c0{0, 0, (VkDeviceSize)B * H * sizeof(float)};
        VkBufferCopy c1{0, (VkDeviceSize)PREFILL_B * H * sizeof(float), (VkDeviceSize)B * 257u * sizeof(float)};
        vk.vkCmdCopyBuffer(vk.cmd, buf_hnorm.buffer, buf_moe_rb.buffer, 1, &c0);
        vk.vkCmdCopyBuffer(vk.cmd, buf_rlogits.buffer, buf_moe_rb.buffer, 1, &c1);
        vk.cmd_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
        vk.submit_batch();
        vk.wait_batch();
        vk.begin_batch();

        const float* rl = (const float*)buf_moe_rb.mapped + (size_t)PREFILL_B * H;
        const int32_t* emap = exp_map_host.data() + (size_t)l * 256u;
        cpu_jobs.clear();
        int32_t job_of[256];
        std::fill(job_of, job_of + 256, -1);
        for (uint32_t bt = 0; bt < B; ++bt) {
            const float* lg = rl + (size_t)bt * 257u;
            std::pair<float, int32_t> top[8];
            for (uint32_t k = 0; k < K_use; ++k) top[k] = {-INFINITY, -1};
            for (int32_t e = 0; e < 256; ++e) {
                if (lg[e] <= top[K_use - 1].first) continue;
                top[K_use - 1] = {lg[e], e};
                for (int k = (int)K_use - 1; k > 0 && top[k].first > top[k - 1].first; --k) std::swap(top[k], top[k - 1]);
            }
            // softmax then top-K renormalization: the full softmax denominator cancels
            float w[8], sum = 0.0f, miss = 0.0f;
            for (uint32_t k = 0; k < K_use; ++k) { w[k] = std::exp(top[k].first - top[0].first); sum += w[k]; }
            for (uint32_t k = 0; k < K_use; ++k) { w[k] /= sum; if (emap[top[k].second] < 0) miss += w[k]; }
            ++moe_tok_layers;
            if (miss <= moe_cpu_thr) continue;
            ++moe_cpu_tok_layers;
            float row[16] = {};
            for (uint32_t k = 0; k < 8u; ++k) {
                int32_t e = (k < K_use) ? top[k].second : -1;
                bool gpu = e >= 0 && emap[e] >= 0;
                uint32_t slot = gpu ? (uint32_t)emap[e] : 0u;
                std::memcpy(&row[k], &slot, 4);
                row[8 + k] = gpu ? w[k] : 0.0f;
                if (e >= 0 && !gpu) {
                    if (job_of[e] < 0) { job_of[e] = (int32_t)cpu_jobs.size(); cpu_jobs.push_back({e, {}}); }
                    cpu_jobs[job_of[e]].toks.push_back({bt, w[k]});
                }
            }
            vk.cmd_copy_staged(buf_route, (size_t)bt * 32u * sizeof(float), row, sizeof(row));
        }
        if (cpu_jobs.empty()) return;
        vk.cmd_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        cpu_pending = true;
    }

    // Call after the routed-expert output is in h. Runs the CPU experts while the GPU MoE
    // executes, then records h += cpu_out.
    void hyb_end(Qwen35Engine& eng, uint32_t l, uint32_t B) {
        if (!cpu_pending) return;
        cpu_pending = false;
        auto& vk = eng.vk;
        const uint32_t H = eng.cfg.hidden_size;
        vk.submit_batch();
        run_cpu_experts(eng, eng.layers[l], B);
        vk.wait_batch();
        vk.begin_batch();
        struct { uint32_t N, mode; } apc{H, 0u};
        vk.cmd_dispatch(vk.op_pipes.at("op_add"), vk.pipe_layout, ds_cpu_add, &apc, sizeof(apc), (H + 255u) / 256u, B, 1);
        vk.cmd_barrier();
    }

    void run_cpu_experts(Qwen35Engine& eng, const LayerWeights& lw, uint32_t B) {
        const uint32_t H = eng.cfg.hidden_size, I = eng.cfg.moe_inter;
        const float* X = (const float*)buf_moe_rb.mapped;
        const size_t nj = cpu_jobs.size();
        std::vector<size_t> aoff(nj + 1, 0);
        for (size_t j = 0; j < nj; ++j) aoff[j + 1] = aoff[j] + cpu_jobs[j].toks.size();
        moe_cpu_exp_toks += aoff[nj];
        cpu_acts.resize(aoff[nj] * I);
        cpu_out.assign((size_t)B * H, 0.0f);
        const size_t grb = lw.gate_exps_cpu.row_bytes(), urb = lw.up_exps_cpu.row_bytes(), drb = lw.down_exps_cpu.row_bytes();
        constexpr uint32_t RA = 16, RD = 32;  // rows dequantized once per task, reused for every token of the expert
        const size_t ta = I / RA;
        eng.pool.launch(nj * ta, [&](size_t id) {
            const size_t j = id / ta;
            const auto& jb = cpu_jobs[j];
            const uint32_t r0 = (uint32_t)(id % ta) * RA;
            thread_local std::vector<float> gw, uw;
            gw.resize((size_t)RA * H); uw.resize((size_t)RA * H);
            const uint8_t* gp = lw.gate_exps_cpu.data + (size_t)jb.e * lw.gate_exp_bytes + (size_t)r0 * grb;
            const uint8_t* up = lw.up_exps_cpu.data   + (size_t)jb.e * lw.up_exp_bytes   + (size_t)r0 * urb;
            for (uint32_t r = 0; r < RA; ++r) {
                dequantize_row(lw.gate_exps_cpu.type, gp + r * grb, gw.data() + (size_t)r * H, H);
                dequantize_row(lw.up_exps_cpu.type,   up + r * urb, uw.data() + (size_t)r * H, H);
            }
            for (size_t ti = 0; ti < jb.toks.size(); ++ti) {
                const float* x = X + (size_t)jb.toks[ti].first * H;
                float* act = cpu_acts.data() + (aoff[j] + ti) * I + r0;
                for (uint32_t r = 0; r < RA; ++r) {
                    float g = vec_dot(GgmlType::F32, (const uint8_t*)(gw.data() + (size_t)r * H), x, H);
                    float u = vec_dot(GgmlType::F32, (const uint8_t*)(uw.data() + (size_t)r * H), x, H);
                    act[r] = g / (1.0f + std::exp(-g)) * u;
                }
            }
        });
        eng.pool.wait();
        eng.pool.launch(H / RD, [&](size_t id) {
            const uint32_t r0 = (uint32_t)id * RD;
            thread_local std::vector<float> dw;
            dw.resize((size_t)RD * I);
            for (size_t j = 0; j < nj; ++j) {
                const auto& jb = cpu_jobs[j];
                const uint8_t* dp = lw.down_exps_cpu.data + (size_t)jb.e * lw.down_exp_bytes + (size_t)r0 * drb;
                for (uint32_t r = 0; r < RD; ++r) dequantize_row(lw.down_exps_cpu.type, dp + r * drb, dw.data() + (size_t)r * I, I);
                for (size_t ti = 0; ti < jb.toks.size(); ++ti) {
                    const float* act = cpu_acts.data() + (aoff[j] + ti) * I;
                    float* out = cpu_out.data() + (size_t)jb.toks[ti].first * H + r0;
                    const float w = jb.toks[ti].second;
                    for (uint32_t r = 0; r < RD; ++r)
                        out[r] += w * vec_dot(GgmlType::F32, (const uint8_t*)(dw.data() + (size_t)r * I), act, I);
                }
            }
        });
        eng.pool.wait();
        std::memcpy(buf_cpu_add.mapped, cpu_out.data(), cpu_out.size() * sizeof(float));
    }

    void forward_token(Qwen35Engine& eng, int32_t token_id, uint32_t pos, std::vector<float>* out_logits) {
        if (pos >= kv_cap && kv_cap < graph_max_ctx) {
            uint32_t next_cap = std::min(graph_max_ctx, std::max(kv_cap * 2u, pos + 1u));
            grow_kv_cache(eng, next_cap, pos);
        }
        auto& vk = eng.vk;
        const auto& cfg = eng.cfg;
        const uint32_t H = cfg.hidden_size; // 2048
        const uint32_t I = cfg.moe_inter;   // 512
        const uint32_t K_use = (eng.active_top_k > 0 && eng.active_top_k <= cfg.n_experts_used)
                                ? eng.active_top_k : cfg.n_experts_used;

        alignas(32) float emb[2048];
        dequantize_row(eng.token_embd_cpu.type,
                       eng.token_embd_cpu.data + (size_t)token_id * eng.token_embd_cpu.row_bytes(),
                       emb, H);
        std::memcpy(buf_h.mapped, emb, H * sizeof(float));

        VkPipeline p_norm   = vk.op_pipes.at("op_rmsnorm");
        VkPipeline p_add    = vk.op_pipes.at("op_add");
        VkPipeline p_conv   = vk.op_pipes.at("op_conv1d_silu");
        VkPipeline p_gdn    = vk.op_pipes.at("op_gdn_step");
        VkPipeline p_full   = vk.op_pipes.at("op_full_attn");
        VkPipeline p_merge  = vk.op_pipes.at("op_full_attn_merge");
        VkPipeline p_router = vk.op_pipes.at("op_router_topk");
        VkPipeline p_rswi   = vk.op_pipes.at("routed_swiglu_iq3_s");
        VkPipeline p_rd_q4k = vk.op_pipes.at("routed_down_q4_k");
        VkPipeline p_rd_iq3 = vk.op_pipes.at("routed_down_iq3_s");
        VkPipeline p_q4f    = vk.op_pipes.count("matvec_q4_fast") ? vk.op_pipes.at("matvec_q4_fast") : VK_NULL_HANDLE;
        VkPipeline p_f32    = vk.pipelines.at((uint32_t)GgmlType::F32);

        struct NormPC { uint32_t N, w_off; float eps; uint32_t zc; };
        struct AddPC  { uint32_t N, mode; };
        struct ConvPC { uint32_t cdim, w_off, st_off; };
        struct GdnPC  { uint32_t st_off, par_off, z_off, ab_off; float eps; uint32_t neg_exp; };
        struct FullPC { uint32_t pos, max_ctx, k_off, v_off, kv_off, norm_off; float eps, theta; uint32_t chunk_size; };
        struct RoutPC { uint32_t map_off, K_use; };
        struct RExpPC { uint32_t M, K, slot_stride, rel_off, K_use; };

        vk.begin_batch();
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = eng.layers[l];
            const auto& g  = lg[l];
            if (g.skip_layer) continue;

            // Pre-attention RMSNorm: h -> hnorm
            NormPC npc{H, g.attn_norm_off, cfg.rms_eps, eng.norm_zero_centered ? 1u : 0u};
            vk.cmd_dispatch(p_norm, vk.pipe_layout, ds_rmsnorm, &npc, sizeof(npc), 1);
            vk.cmd_barrier();

            if (g.is_full_attn) {
                MatvecPC pcq{lw.attn_q.M, H, 0, 1.0f, 0};
                MatvecPC pck{lw.attn_k.M, H, 0, 1.0f, 0};
                MatvecPC pcv{lw.attn_v.M, H, 0, 1.0f, 0};
                if (g.attn_q_q4) vk.cmd_dispatch(p_q4f, vk.pipe_layout, g.ds_attn_q, &pcq, sizeof(pcq), lw.attn_q.M);
                else             vk.cmd_dispatch(vk.pipelines.at((uint32_t)lw.attn_q.type), vk.pipe_layout, g.ds_attn_q, &pcq, sizeof(pcq), (lw.attn_q.M + 3u) / 4u);
                vk.cmd_dispatch(vk.pipelines.at((uint32_t)lw.attn_k.type), vk.pipe_layout, g.ds_attn_k, &pck, sizeof(pck), (lw.attn_k.M + 3u) / 4u);
                vk.cmd_dispatch(vk.pipelines.at((uint32_t)lw.attn_v.type), vk.pipe_layout, g.ds_attn_v, &pcv, sizeof(pcv), (lw.attn_v.M + 3u) / 4u);
                vk.cmd_barrier();

                // Split-K attention: pass 1 computes per-chunk partials, pass 2 merges them.
                // Chunk sizing targets ~256 serial iterations/lane (wave64): more chunks at long
                // ctx turns attention from latency-bound serial scan into parallel work.
                uint32_t total_pos = pos + 1u;
                uint32_t nsplit = (total_pos + 1023u) / 1024u;
                if (nsplit > 32u) nsplit = 32u;
                uint32_t chunk = (total_pos + nsplit - 1u) / nsplit;
                FullPC fpc{pos, kv_cap, 8192u, 8192u + 512u, g.kv_cache_off, g.qk_norm_off, cfg.rms_eps, cfg.rope_theta, chunk};
                vk.cmd_dispatch(p_full, vk.pipe_layout_fused, ds_full_attn_split, &fpc, sizeof(fpc), 16, nsplit, 1);
                vk.cmd_barrier();
                uint32_t mpc = nsplit;
                vk.cmd_dispatch(p_merge, vk.pipe_layout_fused, ds_full_attn_merge, &mpc, sizeof(mpc), 16);
                vk.cmd_barrier();

                MatvecPC pco{H, 4096u, 0, 1.0f, 1u};
                vk.cmd_dispatch(vk.pipelines.at((uint32_t)lw.attn_output.type), vk.pipe_layout, g.ds_attn_out, &pco, sizeof(pco), (H + 3u) / 4u);
                vk.cmd_barrier();
            } else {
                MatvecPC pc_qkv{8192u, H, 0, 1.0f, 0};
                MatvecPC pc_gat{4096u, H, 0, 1.0f, 0};
                MatvecPC pc_ab{64u, H, g.ssm_ab_w_off, 1.0f, 0};
                if (g.qkv_q4) vk.cmd_dispatch(p_q4f, vk.pipe_layout, g.ds_attn_qkv, &pc_qkv, sizeof(pc_qkv), 8192u);
                else          vk.cmd_dispatch(vk.pipelines.at((uint32_t)lw.attn_qkv.type), vk.pipe_layout, g.ds_attn_qkv, &pc_qkv, sizeof(pc_qkv), 8192u / 4u);
                vk.cmd_dispatch(vk.pipelines.at((uint32_t)lw.attn_gate.type), vk.pipe_layout, g.ds_attn_gate, &pc_gat, sizeof(pc_gat), 4096u / 4u);
                vk.cmd_dispatch(p_f32,                                        vk.pipe_layout, g.ds_ssm_ab,    &pc_ab,  sizeof(pc_ab),  64u / 4u);
                vk.cmd_barrier();

                ConvPC cpc{8192u, g.conv_w_off, g.conv_st_off};
                vk.cmd_dispatch(p_conv, vk.pipe_layout_fused, ds_conv1d, &cpc, sizeof(cpc), 8192u / 64u);
                vk.cmd_barrier();

                GdnPC gpc{g.ssm_st_off, g.ssm_par_off, 8192u, 12288u, cfg.rms_eps, eng.ssm_a_is_neg_exp ? 1u : 0u};
                vk.cmd_dispatch(p_gdn, vk.pipe_layout_fused, ds_gdn, &gpc, sizeof(gpc), 32);
                vk.cmd_barrier();

                MatvecPC pco{H, 4096u, 0, 1.0f, 1u};
                if (g.ssm_out_q4) vk.cmd_dispatch(p_q4f, vk.pipe_layout, g.ds_ssm_out, &pco, sizeof(pco), H);
                else              vk.cmd_dispatch(vk.pipelines.at((uint32_t)lw.ssm_out.type), vk.pipe_layout, g.ds_ssm_out, &pco, sizeof(pco), (H + 3u) / 4u);
                vk.cmd_barrier();
            }

            // Post-attention RMSNorm: h -> hnorm
            NormPC npc2{H, g.post_norm_off, cfg.rms_eps, eng.norm_zero_centered ? 1u : 0u};
            vk.cmd_dispatch(p_norm, vk.pipe_layout, ds_rmsnorm, &npc2, sizeof(npc2), 1);
            vk.cmd_barrier();

            // Coalesced router matvec + Shared expert SwiGLU in parallel
            MatvecPC pc_rmv{257u, H, g.router_w_off, 1.0f, 0};
            FusedSwigluPC fspc{I, H, 0, 0, 0};
            vk.cmd_dispatch(p_f32, vk.pipe_layout, ds_router_mv, &pc_rmv, sizeof(pc_rmv), (257u + 3u) / 4u);
            vk.cmd_dispatch(vk.fused_pipelines.at((uint32_t)lw.ffn_gate_shexp.type), vk.pipe_layout_fused, g.ds_shexp_swiglu, &fspc, sizeof(fspc), I);
            vk.cmd_barrier();

            // 1-KiB router softmax/top-K + scale_sh in parallel
            RoutPC rpc{g.exp_map_off, K_use};
            AddPC  spc{I, 2u};
            vk.cmd_dispatch(p_router, vk.pipe_layout_fused, ds_router,   &rpc, sizeof(rpc), 1);
            vk.cmd_dispatch(p_add,    vk.pipe_layout,       ds_scale_sh, &spc, sizeof(spc), (I + 255u) / 256u);
            vk.cmd_barrier();
            hyb_mid(eng, l, 1, K_use);

            // Routed SwiGLU + Shared down_proj in parallel
            RExpPC repc{I, H, g.slot_stride, g.up_rel_off, K_use};
            MatvecPC pcd{H, I, 0, 1.0f, 1u};
            vk.cmd_dispatch(p_rswi, vk.pipe_layout_fused, g.ds_routed_swiglu, &repc, sizeof(repc), (I + 3u) / 4u, K_use);
            vk.cmd_dispatch(vk.pipelines.at((uint32_t)lw.ffn_down_shexp.type), vk.pipe_layout, g.ds_shexp_down, &pcd, sizeof(pcd), (H + 3u) / 4u);
            vk.cmd_barrier();

            // Routed down_proj -> h (add=1)
            RExpPC rdpc{H, I, g.slot_stride, g.down_rel_off, K_use};
            VkPipeline p_rd = (lw.down_exps_cpu.type == GgmlType::Q4_K) ? p_rd_q4k : p_rd_iq3;
            vk.cmd_dispatch(p_rd, vk.pipe_layout_fused, g.ds_routed_down, &rdpc, sizeof(rdpc), (H + 3u) / 4u);
            vk.cmd_barrier();
            hyb_end(eng, l, 1);
        }

        if (out_logits) {
            NormPC npc_out{H, out_norm_off, cfg.rms_eps, eng.norm_zero_centered ? 1u : 0u};
            vk.cmd_dispatch(p_norm, vk.pipe_layout, ds_rmsnorm, &npc_out, sizeof(npc_out), 1);
            vk.cmd_barrier();

            MatvecPC pclm{cfg.vocab_size, H, 0, 1.0f, 0};
            if (lm_q4) vk.cmd_dispatch(p_q4f, vk.pipe_layout, ds_lm_head, &pclm, sizeof(pclm), cfg.vocab_size);
            else       vk.cmd_dispatch(vk.pipelines.at((uint32_t)eng.output_weight.type), vk.pipe_layout, ds_lm_head, &pclm, sizeof(pclm), (cfg.vocab_size + 3u) / 4u);
        }

        vk.submit_batch();
        vk.wait_batch();

        if (out_logits) {
            out_logits->resize(cfg.vocab_size);
            std::memcpy(out_logits->data(), vk.buf_y.mapped, cfg.vocab_size * sizeof(float));
        }
    }

    void forward_batch(Qwen35Engine& eng, const std::vector<int32_t>& toks, uint32_t pos0, std::vector<float>* out_logits) {
        if (toks.empty()) return;
        auto& vk = eng.vk;
        const auto& cfg = eng.cfg;
        const uint32_t H = cfg.hidden_size; // 2048
        const uint32_t I = cfg.moe_inter;   // 512
        const uint32_t K_use = (eng.active_top_k > 0 && eng.active_top_k <= cfg.n_experts_used)
                               ? eng.active_top_k : cfg.n_experts_used;

        auto gemm_pipe = [&](GgmlType t) -> VkPipeline {
            switch (t) {
                case GgmlType::F32:   return vk.op_pipes.at("gemm_f32");
                case GgmlType::Q8_0:  return vk.op_pipes.at("gemm_q8_0");
                case GgmlType::Q4_K:  return vk.op_pipes.at("gemm_q4_k");
                case GgmlType::Q5_K:  return vk.op_pipes.at("gemm_q5_k");
                case GgmlType::Q6_K:  return vk.op_pipes.at("gemm_q6_k");
                case GgmlType::IQ3_S: return vk.op_pipes.at("gemm_iq3_s");
                default: throw std::runtime_error("Unsupported gemm GgmlType");
            }
        };
        VkPipeline p_gq4i8   = vk.op_pipes.at("gemm_q4_i8");
        VkPipeline p_qx      = vk.op_pipes.at("quant_x_q8");
        VkPipeline p_gi8_q8  = vk.op_pipes.at("gemm_i8_q8_0");
        VkPipeline p_gi8_q4k = vk.op_pipes.at("gemm_i8_q4_k");
        VkPipeline p_gi8_iq3 = vk.op_pipes.at("gemm_i8_iq3_s");
        VkPipeline p_swi8_q8 = vk.op_pipes.at("swiglu_i8_q8_0");
        VkPipeline p_swi8_q4k = vk.op_pipes.at("swiglu_i8_q4_k");
        VkPipeline p_gf32    = vk.op_pipes.at("gemm_f32");
        VkPipeline p_gsw_q8  = vk.op_pipes.at("gemm_swiglu_q8_0");
        VkPipeline p_gsw_q4k = vk.op_pipes.at("gemm_swiglu_q4_k");
        VkPipeline p_norm    = vk.op_pipes.at("op_rmsnorm");
        VkPipeline p_add     = vk.op_pipes.at("op_add");
        VkPipeline p_conv_b  = vk.op_pipes.at("op_conv1d_silu_batch");
        VkPipeline p_gdn_b   = vk.op_pipes.at("op_gdn_step_batch");
        VkPipeline p_gdn_pre = vk.op_pipes.at("op_gdn_prep_batch");
        VkPipeline p_gdn_out = vk.op_pipes.at("op_gdn_out_batch");
        VkPipeline p_kvw     = vk.op_pipes.at("op_full_attn_kv_write");
        VkPipeline p_full_b  = vk.op_pipes.at("op_full_attn_batch");
        VkPipeline p_router   = vk.op_pipes.at("op_router_topk");
        VkPipeline p_rswi_b   = vk.op_pipes.at("routed_swiglu_iq3_s_batch");
        VkPipeline p_moe_prep = vk.op_pipes.at("moe_prep_q8");
        VkPipeline p_moe_qact = vk.op_pipes.at("moe_quant_act");
        VkPipeline p_rd_q4k_b = vk.op_pipes.at("routed_down_q4_k_batch");
        VkPipeline p_rd_iq3_b = vk.op_pipes.at("routed_down_iq3_s_batch");
        VkPipeline p_red_r    = vk.op_pipes.at("op_reduce_routed");
        VkPipeline p_q4f      = vk.op_pipes.count("matvec_q4_fast") ? vk.op_pipes.at("matvec_q4_fast") : VK_NULL_HANDLE;

        struct GemmPC  { uint32_t M, K, B, y_stride, x_stride, add_mode, w_off, pad; };
        struct NormPC  { uint32_t N, w_off; float eps; uint32_t zc; };
        struct AddPC   { uint32_t N, mode; };
        struct ConvBPC { uint32_t cdim, w_off, st_off, B, in_stride, out_stride; };
        struct GdnBPC  { uint32_t st_off, par_off, z_off, ab_off; float eps; uint32_t neg_exp, B, in_stride; };
        struct FullPC  { uint32_t pos0, max_ctx, k_off, v_off, kv_off, norm_off; float eps, theta; uint32_t nb; };
        struct RoutPC  { uint32_t map_off, K_use; };
        struct RExpBPC { uint32_t M, K, slot_stride, rel_off, K_use, B, pad0, pad1; };
        struct RedPC   { uint32_t M, K_use; };

        size_t done = 0;
        while (done < toks.size()) {
            uint32_t B = (uint32_t)std::min<size_t>(PREFILL_B, toks.size() - done);
            uint32_t cur_pos = pos0 + (uint32_t)done;
            bool is_last_chunk = (done + B == toks.size());
            if (B == 1u) {
                forward_token(eng, toks[done], cur_pos, is_last_chunk ? out_logits : nullptr);
                done += 1;
                continue;
            }
            if (cur_pos + B > kv_cap && kv_cap < graph_max_ctx) {
                uint32_t next_cap = kv_cap;
                while (next_cap < cur_pos + B && next_cap < graph_max_ctx) next_cap = std::min(graph_max_ctx, next_cap * 2u);
                grow_kv_cache(eng, next_cap, cur_pos);
            }

            // 1. Dequantize B token embeddings directly into BAR-mapped buf_h
            float* h_ptr = (float*)buf_h.mapped;
            for (uint32_t b = 0; b < B; ++b) {
                dequantize_row(eng.token_embd_cpu.type,
                               eng.token_embd_cpu.data + (size_t)toks[done + b] * eng.token_embd_cpu.row_bytes(),
                               h_ptr + (size_t)b * H, H);
            }

            uint32_t btiles = (B + 7u) / 8u;
            // ds_i8 != null: int8 kernel on buf_xq (X must already be quantized by quant_x); q4f: weights are Q4_64
            auto dispatch_gemm = [&](GgmlType t, bool use_q4f, VkDescriptorSet ds, VkDescriptorSet ds_i8, const GemmPC& pc) {
                if (ds_i8 != VK_NULL_HANDLE) {
                    GemmPC pq = pc; pq.pad = XQ_DS_OFF;
                    VkPipeline p = use_q4f ? p_gq4i8 : t == GgmlType::Q8_0 ? p_gi8_q8 : t == GgmlType::Q4_K ? p_gi8_q4k : p_gi8_iq3;
                    vk.cmd_dispatch(p, vk.pipe_layout, ds_i8, &pq, sizeof(pq), (pc.M + 63u) / 64u, (B + 63u) / 64u, 1);
                } else if (t == GgmlType::IQ3_S || t == GgmlType::Q4_K) {
                    vk.cmd_dispatch(gemm_pipe(t), vk.pipe_layout, ds, &pc, sizeof(pc), (pc.M + 63u) / 64u, (B + 63u) / 64u, 1);
                } else {
                    uint32_t rt = (t == GgmlType::Q8_0) ? 64u : 4u; // q8_0 covers 64 rows/workgroup
                    vk.cmd_dispatch(gemm_pipe(t), vk.pipe_layout, ds, &pc, sizeof(pc), (pc.M + rt - 1u) / rt, btiles, 1);
                }
            };
            auto quant_x = [&](VkDescriptorSet ds, uint32_t K, bool barrier = true) {
                struct { uint32_t K, x_stride, ds_off; } qpc{K, K, XQ_DS_OFF};
                vk.cmd_dispatch(p_qx, vk.pipe_layout, ds, &qpc, sizeof(qpc), B, 1, 1);
                if (barrier) vk.cmd_barrier();
            };
            vk.begin_batch();
            for (uint32_t l = 0; l < cfg.n_layers; ++l) {
                const auto& lw = eng.layers[l];
                const auto& g  = lg[l];
                if (g.skip_layer) continue;

                NormPC npc{H, g.attn_norm_off, cfg.rms_eps, eng.norm_zero_centered ? 1u : 0u};
                vk.cmd_dispatch(p_norm, vk.pipe_layout, ds_rmsnorm, &npc, sizeof(npc), 1, B, 1);
                vk.cmd_barrier();

                if (g.is_full_attn) {
                    GemmPC pcq{lw.attn_q.M, H, B, 16384u, H, 0, 0, 0};
                    GemmPC pck{lw.attn_k.M, H, B, 16384u, H, 0, 0, 0};
                    GemmPC pcv{lw.attn_v.M, H, B, 16384u, H, 0, 0, 0};
                    quant_x(ds_qx_hnorm, H);
                    dispatch_gemm(lw.attn_q.type, g.attn_q_q4, g.ds_attn_q, g.ds_attn_q_i8, pcq);
                    dispatch_gemm(lw.attn_k.type, false, g.ds_attn_k, g.ds_attn_k_i8, pck);
                    dispatch_gemm(lw.attn_v.type, false, g.ds_attn_v, g.ds_attn_v_i8, pcv);
                    vk.cmd_barrier();

                    FullPC fpc{cur_pos, kv_cap, 8192u, 8192u + 512u, g.kv_cache_off, g.qk_norm_off, cfg.rms_eps, cfg.rope_theta, B};
                    vk.cmd_dispatch(p_kvw,    vk.pipe_layout_fused, ds_full_attn, &fpc, sizeof(fpc), 2,  B, 1);
                    vk.cmd_barrier();
                    vk.cmd_dispatch(p_full_b, vk.pipe_layout_fused, ds_full_attn, &fpc, sizeof(fpc), 2,  (B + 7u) / 8u, 1);  // 8 tokens per workgroup
                    vk.cmd_barrier();
                    GemmPC pco{H, 4096u, B, H, 4096u, 1u, 0, 0};
                    quant_x(ds_qx_core, 4096u);
                    dispatch_gemm(lw.attn_output.type, false, g.ds_attn_out, g.ds_attn_out_i8, pco);
                    vk.cmd_barrier();
                } else {
                    GemmPC pc_qkv{8192u, H, B, 16384u, H, 0, 0, 0};
                    GemmPC pc_gat{4096u, H, B, 16384u, H, 0, 0, 0};
                    GemmPC pc_ab {64u,   H, B, 16384u, H, 0, g.ssm_ab_w_off, 0};
                    quant_x(ds_qx_hnorm, H);
                    dispatch_gemm(lw.attn_qkv.type, g.qkv_q4, g.ds_attn_qkv, g.ds_attn_qkv_i8, pc_qkv);
                    dispatch_gemm(lw.attn_gate.type, false, g.ds_attn_gate, g.ds_attn_gate_i8, pc_gat);
                    vk.cmd_dispatch(p_gf32, vk.pipe_layout, g.ds_ssm_ab, &pc_ab, sizeof(pc_ab), 64u / 4u, btiles, 1);
                    vk.cmd_barrier();

                    ConvBPC cpc{8192u, g.conv_w_off, g.conv_st_off, B, 16384u, 16384u};
                    vk.cmd_dispatch(p_conv_b, vk.pipe_layout_fused, ds_conv1d, &cpc, sizeof(cpc), 8192u / 64u);
                    vk.cmd_barrier();
                    GdnBPC gpc{g.ssm_st_off, g.ssm_par_off, 8192u, 12288u, cfg.rms_eps, eng.ssm_a_is_neg_exp ? 1u : 0u, B, 16384u};
                    vk.cmd_dispatch(p_gdn_pre, vk.pipe_layout_fused, ds_gdn, &gpc, sizeof(gpc), 16, B, 1);
                    vk.cmd_barrier();
                    vk.cmd_dispatch(p_gdn_b, vk.pipe_layout_fused, ds_gdn, &gpc, sizeof(gpc), 32, 128u / 64u, 1);  // CW = 64 columns
                    vk.cmd_barrier();
                    vk.cmd_dispatch(p_gdn_out, vk.pipe_layout_fused, ds_gdn, &gpc, sizeof(gpc), 32, B, 1);
                    vk.cmd_barrier();
                    GemmPC pc_so{H, 4096u, B, H, 4096u, 1u, 0, 0};
                    quant_x(ds_qx_core, 4096u);
                    dispatch_gemm(lw.ssm_out.type, g.ssm_out_q4, g.ds_ssm_out, g.ds_ssm_out_i8, pc_so);
                    vk.cmd_barrier();
                }

                // Post-attention RMSNorm + MoE
                NormPC npc2{H, g.post_norm_off, cfg.rms_eps, eng.norm_zero_centered ? 1u : 0u};
                vk.cmd_dispatch(p_norm, vk.pipe_layout, ds_rmsnorm, &npc2, sizeof(npc2), 1, B, 1);
                vk.cmd_barrier();
                if (g.ds_shexp_swiglu_i8 != VK_NULL_HANDLE) quant_x(ds_qx_hnorm, H);

                GemmPC pcr{257u, H, B, 257u, H, 0, g.router_w_off, 0};
                vk.cmd_dispatch(p_gf32, vk.pipe_layout, ds_router_mv, &pcr, sizeof(pcr), (257u + 3u) / 4u, btiles, 1);
                GemmPC pcsh{I, H, B, I, H, 0, 0, 0};
                VkPipeline p_gsw = (lw.ffn_gate_shexp.type == GgmlType::Q8_0) ? p_gsw_q8 : p_gsw_q4k;
                if (g.ds_shexp_swiglu_i8 != VK_NULL_HANDLE) {
                    GemmPC pq = pcsh; pq.pad = XQ_DS_OFF;
                    VkPipeline p = (lw.ffn_gate_shexp.type == GgmlType::Q8_0) ? p_swi8_q8 : p_swi8_q4k;
                    vk.cmd_dispatch(p, vk.pipe_layout_fused, g.ds_shexp_swiglu_i8, &pq, sizeof(pq), (I + 31u) / 32u, (B + 63u) / 64u, 1);
                } else {
                    vk.cmd_dispatch(p_gsw, vk.pipe_layout_fused, g.ds_shexp_swiglu, &pcsh, sizeof(pcsh), (I + 3u) / 4u, btiles, 1);
                }
                vk.cmd_barrier();

                RoutPC rpc{g.exp_map_off, K_use};
                AddPC spc{I, 2u};
                vk.cmd_dispatch(p_router, vk.pipe_layout_fused, ds_router, &rpc, sizeof(rpc), B, 1, 1);
                vk.cmd_dispatch(p_add,    vk.pipe_layout, ds_scale_sh, &spc, sizeof(spc), (I + 255u) / 256u, B, 1);
                vk.cmd_barrier();
                hyb_mid(eng, l, B, K_use);
                uint32_t n_slots = lw.cache_slots;
                RExpBPC rswpc{I, H, g.slot_stride, g.up_rel_off, K_use, B, 0, 0};
                GemmPC pcd{H, I, B, H, I, 1u, 0, 0};
                struct { uint32_t n_slots, K, K_use, B; } prpc{n_slots, H, K_use, B};
                vk.cmd_dispatch(p_moe_prep, vk.pipe_layout_fused, ds_moe_prep, &prpc, sizeof(prpc), n_slots + B, 1, 1);
                if (g.ds_shexp_down_i8 != VK_NULL_HANDLE) quant_x(ds_qx_midsh, I, false);
                vk.cmd_barrier();
                vk.cmd_dispatch(p_rswi_b, vk.pipe_layout_fused, g.ds_routed_swiglu_b, &rswpc, sizeof(rswpc), (I + 31u) / 32u, n_slots, (B + 31u) / 32u);  // z = 32-token chunks
                dispatch_gemm(lw.ffn_down_shexp.type, false, g.ds_shexp_down, g.ds_shexp_down_i8, pcd);
                vk.cmd_barrier();
                struct { uint32_t I, H, B; } qapc{I, H, B};
                vk.cmd_dispatch(p_moe_qact, vk.pipe_layout_fused, ds_moe_qact, &qapc, sizeof(qapc), B * 8u, 1, 1);   // mid_exp -> int8
                vk.cmd_barrier();
                RExpBPC rdpc{H, I, g.slot_stride, g.down_rel_off, K_use, B, 0, 0};
                VkPipeline p_rd_b = (lw.down_exps_cpu.type == GgmlType::Q4_K) ? p_rd_q4k_b : p_rd_iq3_b;
                vk.cmd_dispatch(p_rd_b, vk.pipe_layout_fused, g.ds_routed_down_b, &rdpc, sizeof(rdpc), (H + 63u) / 64u, n_slots, (B + 31u) / 32u);  // z = 32-token chunks
                vk.cmd_barrier();
                RedPC redpc{H, K_use};
                vk.cmd_dispatch(p_red_r, vk.pipe_layout, ds_reduce_routed, &redpc, sizeof(redpc), (H + 255u) / 256u, B, 1);
                vk.cmd_barrier();
                hyb_end(eng, l, B);
            }

            if (is_last_chunk && out_logits) {
                // Copy last token's hidden state h[(B-1)*H .. B*H] to h[0..H], then run final norm + lm_head
                VkBufferCopy cp{(VkDeviceSize)(B - 1u) * H * sizeof(float), 0, (VkDeviceSize)H * sizeof(float)};
                vk.vkCmdCopyBuffer(vk.cmd, buf_h.buffer, buf_h.buffer, 1, &cp);
                vk.cmd_barrier();

                NormPC npc_out{H, out_norm_off, cfg.rms_eps, eng.norm_zero_centered ? 1u : 0u};
                vk.cmd_dispatch(p_norm, vk.pipe_layout, ds_rmsnorm, &npc_out, sizeof(npc_out), 1);
                vk.cmd_barrier();

                MatvecPC pclm{cfg.vocab_size, H, 0, 1.0f, 0};
                if (lm_q4) vk.cmd_dispatch(p_q4f, vk.pipe_layout, ds_lm_head, &pclm, sizeof(pclm), cfg.vocab_size);
                else       vk.cmd_dispatch(vk.pipelines.at((uint32_t)eng.output_weight.type), vk.pipe_layout, ds_lm_head, &pclm, sizeof(pclm), (cfg.vocab_size + 3u) / 4u);
            }

            vk.submit_batch();
            vk.wait_batch();

            if (is_last_chunk && out_logits) {
                out_logits->resize(cfg.vocab_size);
                std::memcpy(out_logits->data(), vk.buf_y.mapped, cfg.vocab_size * sizeof(float));
            }
            done += B;
        }
    }
};

} // namespace q35
