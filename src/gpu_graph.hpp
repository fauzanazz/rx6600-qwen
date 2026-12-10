#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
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
    uint32_t conv_w_off = 0;
    uint32_t conv_st_off = 0;
    uint32_t ssm_st_off = 0;
    uint32_t ssm_par_off = 0;
    uint32_t ssm_ab_w_off = 0;
    uint32_t qk_norm_off = 0;
    uint32_t kv_cache_off = 0;
    uint32_t router_w_off = 0;
    uint32_t exp_map_off = 0;
    uint32_t slot_stride = 0;
    uint32_t up_rel_off = 0;
    uint32_t down_rel_off = 0;

    bool qkv_q4 = false, ssm_out_q4 = false, attn_q_q4 = false;

    VkDescriptorSet ds_attn_qkv = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_gate = VK_NULL_HANDLE;
    VkDescriptorSet ds_ssm_ab = VK_NULL_HANDLE;
    VkDescriptorSet ds_ssm_out = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_q = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_k = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_v = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_out = VK_NULL_HANDLE;
    VkDescriptorSet ds_shexp_swiglu = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_q_i8 = VK_NULL_HANDLE, ds_attn_qkv_i8 = VK_NULL_HANDLE, ds_ssm_out_i8 = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_k_i8 = VK_NULL_HANDLE, ds_attn_v_i8 = VK_NULL_HANDLE, ds_attn_out_i8 = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_gate_i8 = VK_NULL_HANDLE, ds_shexp_swiglu_i8 = VK_NULL_HANDLE, ds_shexp_down_i8 = VK_NULL_HANDLE;
    VkDescriptorSet ds_shexp_down = VK_NULL_HANDLE;
    VkDescriptorSet ds_routed_swiglu = VK_NULL_HANDLE;
    VkDescriptorSet ds_routed_swiglu_b = VK_NULL_HANDLE;
    VkDescriptorSet ds_routed_down = VK_NULL_HANDLE;
    VkDescriptorSet ds_routed_down_b = VK_NULL_HANDLE;
};

struct GpuGraph {
    static constexpr uint32_t PREFILL_B = 1024u;
    static constexpr size_t PIPE_MIN_TOKENS = 64;
    static constexpr int NLANE = 4;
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
    VkBuf buf_norms;
    VkBuf buf_conv_w;
    VkBuf buf_ssm_par;
    VkBuf buf_ssm_ab_w;
    VkBuf buf_router_w;
    VkBuf buf_exp_map;

    VkBuf buf_conv_st;
    VkBuf buf_ssm_st;
    VkBuf buf_kv_cache;

    VkBuf buf_h;
    VkBuf buf_hnorm;
    VkBuf buf_qkv;
    VkBuf buf_conv_out;
    VkBuf buf_core_out;
    VkBuf buf_rlogits;
    VkBuf buf_route;
    VkBuf buf_mid_sh;
    VkBuf buf_mid_exp;
    VkBuf buf_moe;
    VkBuf buf_routed_out;
    VkBuf buf_attn_part;
    uint32_t out_norm_off = 0;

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
    VkBuf buf_xq;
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
        const uint32_t H = cfg.hidden_size;
        const uint32_t I = cfg.moe_inter;
        const uint32_t L = cfg.n_layers;
        graph_max_ctx = std::min(eng.max_ctx, ctx_cap);
        kv_cap = std::min<uint32_t>(graph_max_ctx, 8192u);
        fast_q4 = use_fast_q4;
        drop_layers = n_drop;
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
                g.kv_cache_off = ful_idx * (2u * kv_cap * 72u);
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
        buf_rlogits  = mk_dev((size_t)REC_OFF + (size_t)PREFILL_B * 32u);
        buf_route    = mk_dev((size_t)PREFILL_B * 32u);
        buf_mid_sh     = mk_dev((size_t)PREFILL_B * I);
        buf_mid_exp    = mk_dev((size_t)PREFILL_B * 8u * I);
        buf_moe        = mk_dev(256u + (size_t)PREFILL_B * (512u + H / 4u + H / 32u + 8u * (I / 4u + I / 16u)));
        buf_routed_out = mk_dev((size_t)PREFILL_B * 8u * H);
        buf_xq         = mk_dev((size_t)XQ_DS_OFF + (size_t)PREFILL_B * 4096u / 16u);
        buf_attn_part  = mk_dev(16u * 64u * 256u + 2048u);
        auto mk_host = [&](size_t floats, VkBufferUsageFlags usage) {
            try { return vk.create_buffer(floats * sizeof(float), usage,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, false); }
            catch (...) { return vk.create_buffer(floats * sizeof(float), usage,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false); }
        };
        for (int z = 0; z < NLANE; ++z) {
            buf_moe_rb[z]  = mk_host((size_t)PREFILL_B * (H + 32u), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            buf_cpu_add[z] = mk_host((size_t)PREFILL_B * H, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            buf_h_park[z]  = mk_dev((size_t)PREFILL_B * H);
        }
        if (vk.has_host_sync && vk.op_pipes.count("moe_hostsync") && !getenv("QWENVK_NO_HOSTSYNC")) {
            const VkMemoryPropertyFlags uc = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;
            auto mk_uc = [&](size_t floats, VkMemoryPropertyFlags pref) {
                try { return vk.create_buffer(floats * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, uc | pref, false); }
                catch (...) { return vk.create_buffer(floats * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, uc, false); }
            };
            try {
                buf_hs_out = mk_uc(HS_HDR + (size_t)L * (32u + H), VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
                buf_hs_in  = mk_uc(HS_HDR + (size_t)H, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                host_sync = true;
            } catch (const std::exception& e) {
                vk.destroy_buffer(buf_hs_out);
                printf("[GPU-GRAPH] in-submit hybrid MoE handoff off: %s\n", e.what());
            }
        }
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
        if (moe_cpu_thr < 1.0f) {
            std::vector<std::pair<uint32_t, uint32_t>> uncached;
            for (uint32_t l = 0; l < L; ++l)
                for (uint32_t e = 0; e < 256u; ++e)
                    if (exp_map_host[l * 256u + e] < 0) uncached.push_back({l, e});
            prepare_cpu_experts(eng, uncached);
            if (moe_swap > 0) swap_init(eng);
        }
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
        for (int z = 0; z < NLANE; ++z) ds_cpu_add[z] = vk.alloc_ds3(buf_cpu_add[z], 0, buf_h, 0, buf_h, 0);
        if (host_sync) {
            ds_hs_pub = vk.alloc_ds4(buf_rlogits, 0, buf_hnorm, 0, buf_hs_out, 0, buf_hs_in, 0);
            ds_hs_add = vk.alloc_ds4(buf_rlogits, 0, buf_h, 0, buf_hs_out, 0, buf_hs_in, 0);
        }
        ds_lm_head       = vk.alloc_ds3(eng.output_weight.buf, 0, buf_hnorm, 0, vk.buf_y, 0);
        const size_t z_byte_off  = 8192u * sizeof(float);
        const size_t ab_byte_off = 12288u * sizeof(float);
        const size_t k_byte_off  = 8192u * sizeof(float);
        const size_t v_byte_off  = (8192u + 512u) * sizeof(float);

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

        uint32_t cur_slots = eng.layers[0].cache_slots;
        VkDeviceSize slot_stride = lg[0].slot_stride;
        VkDeviceSize headroom = (vk.vram_limit_bytes > vk.vram_allocated) ? (vk.vram_limit_bytes - vk.vram_allocated) : 0;
        if (new_kv_bytes > headroom && cur_slots > 8 && slot_stride > 0) {
            swap_cancel();
            VkDeviceSize deficit = new_kv_bytes - headroom;
            uint32_t drop_slots = (uint32_t)((deficit + (VkDeviceSize)L * slot_stride - 1) / ((VkDeviceSize)L * slot_stride));
            uint32_t new_slots = (cur_slots > drop_slots + 8) ? (cur_slots - drop_slots) : 8u;
            std::vector<std::pair<uint32_t, uint32_t>> evicted;
            const VkBufferUsageFlags exp_use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            VkDeviceSize park_bytes = 0;
            for (const auto& g : lg) park_bytes = std::max(park_bytes, (VkDeviceSize)new_slots * g.slot_stride);
            VkBuf park{};
            auto gpu_copy = [&](const VkBuf& src, const VkBuf& dst, VkDeviceSize bytes) {
                vk.begin_batch();
                const VkBufferCopy cp{0, 0, bytes};
                vk.vkCmdCopyBuffer(vk.cmd, src.buffer, dst.buffer, 1, &cp);
                vk.submit_batch();
                vk.wait_batch();
            };
            for (uint32_t l = 0; l < L; ++l) {
                auto& lw = eng.layers[l];
                auto& g  = lg[l];
                VkBuf old = lw.exp_cache_buf;
                VkDeviceSize keep_bytes = (VkDeviceSize)new_slots * g.slot_stride;
                if (vk.vram_allocated + keep_bytes <= vk.vram_limit_bytes) {
                    lw.exp_cache_buf = vk.create_buffer(keep_bytes, exp_use, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
                    gpu_copy(old, lw.exp_cache_buf, keep_bytes);
                    vk.destroy_buffer(old, true);
                } else {
                    if (!park.size) park = vk.create_buffer(park_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false);
                    gpu_copy(old, park, keep_bytes);
                    vk.destroy_buffer(old, true);
                    lw.exp_cache_buf = vk.create_buffer(keep_bytes, exp_use, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
                    gpu_copy(park, lw.exp_cache_buf, keep_bytes);
                }
                for (uint32_t s = new_slots; s < lw.cache_slots; ++s) {
                    int32_t e = layer_slot_exps[l][s];
                    if (e >= 0) { exp_map_host[l * 256u + (uint32_t)e] = -1; evicted.push_back({l, (uint32_t)e}); }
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
            if (park.size) vk.destroy_buffer(park, false);
            vk.upload_to_offset(buf_exp_map, 0, exp_map_host.data(), exp_map_host.size() * sizeof(int32_t));
            if (!plan_map.empty()) plan_map = exp_map_host;
            if (moe_cpu_thr < 1.0f) prepare_cpu_experts(eng, evicted);
        }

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

    static constexpr uint32_t REC_OFF = PREFILL_B * 257u;
    static constexpr uint32_t HS_HDR = 64u;
    static constexpr uint32_t HS_MAX_ITER = 500000u;
    struct HsPC { uint32_t mode, seq, rec_off, slot_off, N, max_iter; };
    float moe_cpu_thr = 0.15f;
    VkBuf buf_moe_rb[NLANE], buf_cpu_add[NLANE], buf_h_park[NLANE];
    VkDescriptorSet ds_cpu_add[NLANE] = {};
    bool host_sync = false, hs_active = false;
    VkBuf buf_hs_out, buf_hs_in;
    VkDescriptorSet ds_hs_pub = VK_NULL_HANDLE, ds_hs_add = VK_NULL_HANDLE;
    struct CpuExpJob { int32_t e; std::vector<std::pair<uint32_t, float>> toks; };
    std::vector<CpuExpJob> cpu_jobs;
    ThreadPool prefill_pool;
    std::vector<float> cpu_acts;
    std::vector<uint32_t> cpu_toks;
    std::vector<BlockQ8K> cpu_xq, cpu_aq;
    std::vector<std::unique_ptr<BlockQ4S[]>> cpu_q4s;
    bool cpu_pending = false;
    uint64_t moe_tok_layers = 0, moe_cpu_tok_layers = 0, moe_cpu_exp_toks = 0, moe_drop_exp_toks = 0, hyb_syncs = 0;
    double hyb_ms_sync = 0.0, hyb_ms_route = 0.0, hyb_ms_cpu = 0.0, hyb_ms_tail = 0.0;
    using hclk = std::chrono::steady_clock;
    static double ms_since(hclk::time_point t) { return std::chrono::duration<double, std::milli>(hclk::now() - t).count(); }

    static void drop_pages(const void* p, size_t bytes) {
#ifdef _WIN32
        VirtualUnlock((LPVOID)p, bytes);
#else
        (void)p; (void)bytes;
#endif
    }
    static void cpu_ready(const TensorInfo& m, const uint8_t* src, size_t bytes, std::unique_ptr<BlockQ4S[]>& q) {
        if (m.type == GgmlType::IQ3_S) {
            if (!q) {
                const size_t nb = bytes / sizeof(BlockIQ3_S);
                q.reset(new BlockQ4S[nb]);
                transcode_iq3s_q4s((const BlockIQ3_S*)src, q.get(), nb);
            }
            drop_pages(src, bytes);
            return;
        }
        const volatile uint8_t* p = src;
        uint8_t sink = 0;
        for (size_t o = 0; o < bytes; o += 4096) sink ^= p[o];
        (void)sink;
    }
    void prepare_cpu_experts(Qwen35Engine& eng, const std::vector<std::pair<uint32_t, uint32_t>>& le) {
        auto t0 = hclk::now();
        if (cpu_q4s.empty()) cpu_q4s.resize((size_t)eng.cfg.n_layers * 256u * 3u);
        auto mat = [&](size_t id, size_t& bytes) -> const TensorInfo& {
            const auto& lw = eng.layers[le[id / 3].first];
            const int t = (int)(id % 3);
            bytes = t == 0 ? lw.gate_exp_bytes : t == 1 ? lw.up_exp_bytes : lw.down_exp_bytes;
            return t == 0 ? lw.gate_exps_cpu : t == 1 ? lw.up_exps_cpu : lw.down_exps_cpu;
        };
        eng.pool.launch(le.size() * 3u, [&](size_t id) {
            size_t bytes;
            const TensorInfo& m = mat(id, bytes);
            cpu_ready(m, m.data + (size_t)le[id / 3].second * bytes, bytes,
                      cpu_q4s[((size_t)le[id / 3].first * 256u + le[id / 3].second) * 3u + id % 3]);
        });
        eng.pool.wait();
        size_t n_q4s = 0, q4s_bytes = 0, other_bytes = 0;
        for (size_t id = 0; id < le.size() * 3u; ++id) {
            size_t bytes;
            if (mat(id, bytes).type == GgmlType::IQ3_S) { ++n_q4s; q4s_bytes += bytes / sizeof(BlockIQ3_S) * sizeof(BlockQ4S); }
            else other_bytes += bytes;
        }
        printf("[GPU-GRAPH] CPU experts ready: %zu IQ3_S matrices -> Q4S (%.1f GiB RAM), %.1f GiB other pre-faulted, %.1f s\n",
               n_q4s, (double)q4s_bytes / 1073741824.0, (double)other_bytes / 1073741824.0, ms_since(t0) / 1000.0);
    }

    uint32_t moe_swap = 4;
    std::vector<float> exp_score;
    std::vector<int32_t> plan_map;
    std::vector<uint8_t> swap_busy;
    struct Swap { uint32_t l, s; int32_t e_out, e_in; std::unique_ptr<BlockQ4S[]> q4s[3]; };
    struct SwapJob { std::atomic<int> state{0}; std::vector<Swap> sw; size_t stg_off = 0; double ms = 0.0; };
    SwapJob swap_jobs[2];
    uint32_t swap_dec = 0, swap_wrk = 0, swap_app = 0;
    VkBuf buf_swap_stg;
    size_t swap_stride = 0;
    std::thread swap_thr;
    std::mutex swap_mtx;
    std::condition_variable swap_cv;
    bool swap_stop = false;
    uint64_t moe_swaps = 0;
    double swap_ms_worker = 0.0;

    ~GpuGraph() {
        if (!swap_thr.joinable()) return;
        { std::lock_guard<std::mutex> lk(swap_mtx); swap_stop = true; }
        swap_cv.notify_all();
        swap_thr.join();
    }

    void swap_init(Qwen35Engine& eng) {
        exp_score.assign(exp_map_host.size(), 0.0f);
        for (size_t i = 0; i < exp_score.size(); ++i) if (exp_map_host[i] >= 0) exp_score[i] = 1e-3f;
        plan_map = exp_map_host;
        swap_busy.assign(eng.cfg.n_layers, 0);
        for (const auto& g : lg) swap_stride = std::max<size_t>(swap_stride, g.slot_stride);
        buf_swap_stg = eng.vk.create_buffer(2u * moe_swap * swap_stride, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false);
        for (uint32_t i = 0; i < 2u; ++i) swap_jobs[i].stg_off = (size_t)i * moe_swap * swap_stride;
        swap_thr = std::thread([this, &eng]() { swap_worker(eng); });
        printf("[GPU-GRAPH] Expert swapping: up to %u per decode token (%.1f MiB host staging)\n",
               moe_swap, 2.0 * moe_swap * swap_stride / 1048576.0);
    }

    void swap_worker(Qwen35Engine& eng) {
        for (;;) {
            SwapJob& j = swap_jobs[swap_wrk];
            {
                std::unique_lock<std::mutex> lk(swap_mtx);
                swap_cv.wait(lk, [&]() { return swap_stop || j.state.load() == 1; });
                if (swap_stop) return;
            }
            const auto t0 = hclk::now();
            for (size_t k = 0; k < j.sw.size(); ++k) {
                Swap& sw = j.sw[k];
                const auto& lw = eng.layers[sw.l];
                const TensorInfo* mt[3] = {&lw.gate_exps_cpu, &lw.up_exps_cpu, &lw.down_exps_cpu};
                const size_t mb[3] = {lw.gate_exp_bytes, lw.up_exp_bytes, lw.down_exp_bytes};
                const size_t rel[3] = {0, lg[sw.l].up_rel_off, lg[sw.l].down_rel_off};
                uint8_t* dst = (uint8_t*)buf_swap_stg.mapped + j.stg_off + k * swap_stride;
                for (int t = 0; t < 3; ++t) {
                    const uint8_t* in = mt[t]->data + (size_t)sw.e_in * mb[t];
                    std::memcpy(dst + rel[t], in, mb[t]);
                    if (mt[t]->type == GgmlType::IQ3_S) drop_pages(in, mb[t]);
                    cpu_ready(*mt[t], mt[t]->data + (size_t)sw.e_out * mb[t], mb[t], sw.q4s[t]);
                }
            }
            j.ms = ms_since(t0);
            j.state.store(2, std::memory_order_release);
            swap_wrk ^= 1u;
        }
    }

    void swap_apply(Qwen35Engine& eng) {
        auto& vk = eng.vk;
        bool any = false;
        while (swap_jobs[swap_app].state.load(std::memory_order_acquire) == 2) {
            SwapJob& j = swap_jobs[swap_app];
            for (size_t k = 0; k < j.sw.size(); ++k) {
                Swap& sw = j.sw[k];
                auto& lw = eng.layers[sw.l];
                const size_t m_out = (size_t)sw.l * 256u + (uint32_t)sw.e_out, m_in = (size_t)sw.l * 256u + (uint32_t)sw.e_in;
                const VkBufferCopy cp{j.stg_off + k * swap_stride, lw.slots[sw.s].gate_off, lg[sw.l].down_rel_off + lw.down_exp_bytes};
                vk.vkCmdCopyBuffer(vk.cmd, buf_swap_stg.buffer, lw.exp_cache_buf.buffer, 1, &cp);
                const int32_t none = -1, slot = (int32_t)sw.s;
                vk.vkCmdUpdateBuffer(vk.cmd, buf_exp_map.buffer, m_out * sizeof(int32_t), sizeof(int32_t), &none);
                vk.vkCmdUpdateBuffer(vk.cmd, buf_exp_map.buffer, m_in * sizeof(int32_t), sizeof(int32_t), &slot);
                exp_map_host[m_out] = -1;
                exp_map_host[m_in] = slot;
                layer_slot_exps[sw.l][sw.s] = sw.e_in;
                lw.slots[sw.s].expert_id = sw.e_in;
                lw.exp_to_slot.erase(sw.e_out);
                lw.exp_to_slot[sw.e_in] = sw.s;
                for (int t = 0; t < 3; ++t) {
                    cpu_q4s[m_out * 3u + t] = std::move(sw.q4s[t]);
                    cpu_q4s[m_in * 3u + t].reset();
                }
                swap_busy[sw.l] = 0;
            }
            moe_swaps += j.sw.size();
            swap_ms_worker += j.ms;
            j.state.store(3);
            swap_app ^= 1u;
            any = true;
        }
        if (any) vk.cmd_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    }

    void swap_decide(Qwen35Engine& eng) {
        if (!swap_thr.joinable()) return;
        for (auto& j : swap_jobs) if (j.state.load() == 3) { j.sw.clear(); j.state.store(0); }
        SwapJob& j = swap_jobs[swap_dec];
        if (moe_swap == 0 || moe_cpu_thr >= 1.0f || j.state.load() != 0) return;
        struct Cand { float gain; uint32_t l; int32_t e_out, e_in; };
        std::vector<Cand> c;
        for (uint32_t l = 0; l < eng.cfg.n_layers; ++l) {
            if (swap_busy[l] || lg[l].skip_layer || eng.layers[l].cache_slots == 0) continue;
            const float* sc = exp_score.data() + (size_t)l * 256u;
            const int32_t* pm = plan_map.data() + (size_t)l * 256u;
            int32_t bi = -1, wi = -1;
            for (int32_t e = 0; e < 256; ++e) {
                if (pm[e] < 0) { if (bi < 0 || sc[e] > sc[bi]) bi = e; }
                else if (wi < 0 || sc[e] < sc[wi]) wi = e;
            }
            if (bi >= 0 && wi >= 0 && sc[bi] > 1.2f * sc[wi]) c.push_back({sc[bi] - 1.2f * sc[wi], l, wi, bi});
        }
        const size_t n = std::min<size_t>(c.size(), moe_swap);
        if (n == 0) return;
        std::partial_sort(c.begin(), c.begin() + n, c.end(), [](const Cand& a, const Cand& b) { return a.gain > b.gain; });
        for (size_t k = 0; k < n; ++k) {
            int32_t* pm = plan_map.data() + (size_t)c[k].l * 256u;
            const uint32_t s = (uint32_t)pm[c[k].e_out];
            pm[c[k].e_in] = (int32_t)s;
            pm[c[k].e_out] = -1;
            swap_busy[c[k].l] = 1;
            j.sw.push_back(Swap{c[k].l, s, c[k].e_out, c[k].e_in, {}});
        }
        { std::lock_guard<std::mutex> lk(swap_mtx); j.state.store(1); }
        swap_cv.notify_one();
        swap_dec ^= 1u;
    }

    void swap_cancel() {
        if (!swap_thr.joinable()) return;
        for (auto& j : swap_jobs) {
            while (j.state.load(std::memory_order_acquire) == 1) std::this_thread::yield();
            if (j.state.load() == 2) { j.sw.clear(); j.state.store(0); }
        }
        swap_app = swap_dec;
        std::fill(swap_busy.begin(), swap_busy.end(), 0);
    }

    void print_hyb_stats(const char* tag) {
        printf("[HYBRID %s] thr=%.2f token-layers=%llu cpu=%llu (%.1f%%) cpu expert-tokens=%llu dropped=%llu syncs=%llu swaps=%llu | ms: sync=%.1f route=%.1f cpu=%.1f tail=%.1f swap-worker=%.1f\n",
               tag, moe_cpu_thr, (unsigned long long)moe_tok_layers, (unsigned long long)moe_cpu_tok_layers,
               100.0 * (double)moe_cpu_tok_layers / (double)std::max<uint64_t>(1, moe_tok_layers),
               (unsigned long long)moe_cpu_exp_toks, (unsigned long long)moe_drop_exp_toks, (unsigned long long)hyb_syncs,
               (unsigned long long)moe_swaps, hyb_ms_sync, hyb_ms_route, hyb_ms_cpu, hyb_ms_tail, swap_ms_worker);
        moe_tok_layers = moe_cpu_tok_layers = moe_cpu_exp_toks = moe_drop_exp_toks = hyb_syncs = moe_swaps = 0;
        hyb_ms_sync = hyb_ms_route = hyb_ms_cpu = hyb_ms_tail = swap_ms_worker = 0.0;
    }

    void collect_jobs(Qwen35Engine& eng, uint32_t l, const float* recs, uint32_t B, uint32_t first_cpu_tok = 0) {
        cpu_jobs.clear();
        cpu_toks.clear();
        int32_t job_of[256];
        std::fill(job_of, job_of + 256, -1);
        static FILE* route_dump = getenv("QWENVK_DUMP_ROUTES") ? fopen(getenv("QWENVK_DUMP_ROUTES"), "wb") : nullptr;
        if (route_dump) { const uint32_t hd[2] = {l, B}; fwrite(hd, sizeof(uint32_t), 2u, route_dump); }
        for (uint32_t bt = 0; bt < B; ++bt) {
            const float* r = recs + (size_t)bt * 32u;
            ++moe_tok_layers;
            for (uint32_t k = 0; k < 8u; ++k)
                if (r[16 + k] != 3.0f && !(r[k] >= 0.0f && r[k] < 256.0f)) throw std::runtime_error("bad hybrid MoE route record");
            if (!exp_score.empty()) {
                float* sc = exp_score.data() + (size_t)l * 256u;
                for (uint32_t e = 0; e < 256u; ++e) sc[e] *= 0.989228f;
                for (uint32_t k = 0; k < 8u; ++k) if (r[16 + k] != 3.0f) sc[(uint32_t)r[k]] += r[8 + k];
            }
            if (eng.track_exp_freq) {
                auto& f = eng.exp_freq;
                if (f.size() != (size_t)eng.cfg.n_layers * 256u) f.assign((size_t)eng.cfg.n_layers * 256u, 0.0f);
                for (uint32_t k = 0; k < 8u; ++k) if (r[16 + k] != 3.0f) f[(size_t)l * 256u + (uint32_t)r[k]] += r[8 + k];
            }
            if (route_dump) fwrite(r, sizeof(float), 16u, route_dump);
            if (r[24] == 0.0f || bt < first_cpu_tok) continue;
            ++moe_cpu_tok_layers;
            cpu_toks.push_back(bt);
            for (uint32_t k = 0; k < 8u; ++k) {
                if (r[16 + k] == 2.0f) ++moe_drop_exp_toks;
                if (r[16 + k] != 1.0f) continue;
                const int32_t e = (int32_t)r[k];
                if (job_of[e] < 0) { job_of[e] = (int32_t)cpu_jobs.size(); cpu_jobs.push_back({e, {}}); }
                cpu_jobs[job_of[e]].toks.push_back({bt, r[8 + k]});
            }
        }
        if (route_dump && l + 1u == eng.cfg.n_layers) fflush(route_dump);
    }

    void hyb_mid(Qwen35Engine& eng, uint32_t l, uint32_t B, uint32_t first_cpu_tok = 0) {
        cpu_pending = false;
        auto& vk = eng.vk;
        const uint32_t H = eng.cfg.hidden_size;
        if (hs_active) {
            HsPC pc{0u, l + 1u, REC_OFF, l * (32u + H), H, HS_MAX_ITER};
            vk.cmd_dispatch(vk.op_pipes.at("moe_hostsync"), vk.pipe_layout_fused, ds_hs_pub, &pc, sizeof(pc), 1);
            return;
        }
        if (moe_cpu_thr >= 1.0f && !eng.track_exp_freq) return;
        hyb_readback(eng, B, 0);
        auto t0 = hclk::now();
        vk.submit_batch();
        vk.wait_batch();
        vk.begin_batch();
        hyb_ms_sync += ms_since(t0); ++hyb_syncs;
        hyb_collect(eng, l, B, 0, first_cpu_tok);
        cpu_pending = !cpu_jobs.empty();
    }

    void hyb_readback(Qwen35Engine& eng, uint32_t B, int z) {
        auto& vk = eng.vk;
        const uint32_t H = eng.cfg.hidden_size;
        vk.cmd_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy c0{0, 0, (VkDeviceSize)B * H * sizeof(float)};
        VkBufferCopy c1{(VkDeviceSize)REC_OFF * sizeof(float), (VkDeviceSize)PREFILL_B * H * sizeof(float), (VkDeviceSize)B * 32u * sizeof(float)};
        vk.vkCmdCopyBuffer(vk.cmd, buf_hnorm.buffer, buf_moe_rb[z].buffer, 1, &c0);
        vk.vkCmdCopyBuffer(vk.cmd, buf_rlogits.buffer, buf_moe_rb[z].buffer, 1, &c1);
        vk.cmd_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
    }

    void hyb_collect(Qwen35Engine& eng, uint32_t l, uint32_t B, int z, uint32_t first_cpu_tok) {
        auto t0 = hclk::now();
        collect_jobs(eng, l, (const float*)buf_moe_rb[z].mapped + (size_t)PREFILL_B * eng.cfg.hidden_size, B, first_cpu_tok);
        hyb_ms_route += ms_since(t0);
    }

    void hyb_end(Qwen35Engine& eng, uint32_t l, uint32_t B) {
        auto& vk = eng.vk;
        const uint32_t H = eng.cfg.hidden_size;
        if (hs_active) {
            VkPipeline p = vk.op_pipes.at("moe_hostsync");
            HsPC pc{1u, l + 1u, REC_OFF, 0u, H, HS_MAX_ITER};
            vk.cmd_dispatch(p, vk.pipe_layout_fused, ds_hs_add, &pc, sizeof(pc), 1);
            vk.cmd_barrier();
            pc.mode = 2u;
            vk.cmd_dispatch(p, vk.pipe_layout_fused, ds_hs_add, &pc, sizeof(pc), (H + 255u) / 256u);
            vk.cmd_barrier();
            return;
        }
        if (!cpu_pending) return;
        cpu_pending = false;
        auto t0 = hclk::now();
        run_cpu_experts(eng, eng.pool, l, B, cpu_jobs, cpu_toks, (const float*)buf_moe_rb[0].mapped, (float*)buf_cpu_add[0].mapped, true);
        hyb_ms_cpu += ms_since(t0);
        t0 = hclk::now();
        vk.wait_batch();
        vk.begin_batch();
        hyb_ms_tail += ms_since(t0); ++hyb_syncs;
        struct { uint32_t N, mode; } apc{H, 0u};
        vk.cmd_dispatch(vk.op_pipes.at("op_add"), vk.pipe_layout, ds_cpu_add[0], &apc, sizeof(apc), (H + 255u) / 256u, B, 1);
        vk.cmd_barrier();
    }

    void run_cpu_experts(Qwen35Engine& eng, ThreadPool& pool, uint32_t l, uint32_t B, const std::vector<CpuExpJob>& jobs, const std::vector<uint32_t>& toks,
                         const float* X, float* dst, bool submit) {
        const LayerWeights& lw = eng.layers[l];
        const uint32_t H = eng.cfg.hidden_size, I = eng.cfg.moe_inter;
        const size_t nbH = H / 256, nbI = I / 256;
        const size_t nj = jobs.size();
        std::vector<size_t> aoff(nj + 1, 0);
        for (size_t j = 0; j < nj; ++j) aoff[j + 1] = aoff[j] + jobs[j].toks.size();
        moe_cpu_exp_toks += aoff[nj];
        cpu_xq.resize((size_t)B * nbH);
        constexpr size_t QT = 16, QA = 64;
        auto par = [&](size_t n, std::function<void(size_t)> f) {
            if (n == 1) { f(0); return; }
            pool.launch(n, std::move(f));
            pool.wait();
        };
        par((toks.size() + QT - 1) / QT, [&](size_t id) {
            for (size_t i = id * QT, e = std::min(toks.size(), i + QT); i < e; ++i)
                quantize_row_q8k(X + (size_t)toks[i] * H, cpu_xq.data() + (size_t)toks[i] * nbH, H);
        });
        cpu_acts.resize(aoff[nj] * I);
        const TensorInfo* mt[3] = {&lw.gate_exps_cpu, &lw.up_exps_cpu, &lw.down_exps_cpu};
        const size_t mbytes[3] = {lw.gate_exp_bytes, lw.up_exp_bytes, lw.down_exp_bytes};
        const size_t mn[3] = {H, H, I};
        auto row_dots = [&](RowDot& rd, int t, int32_t e, uint32_t r, const BlockQ8K* const* ys, size_t nt, float* out) {
            const size_t nb = mn[t] / 256;
            const BlockQ4S* q = cpu_q4s.empty() ? nullptr : cpu_q4s[((size_t)l * 256u + (uint32_t)e) * 3u + t].get();
            if (q) {
                for (size_t i = 0; i < nt; i += 4) dotn_q8k(q + (size_t)r * nb, ys + i, (int)std::min<size_t>(4, nt - i), nb, out + i);
                return;
            }
            const uint8_t* w = mt[t]->data + (size_t)e * mbytes[t] + (size_t)r * mt[t]->row_bytes();
            if (mt[t]->type == GgmlType::Q4_K) {
                for (size_t i = 0; i < nt; i += 4) dotn_q8k((const BlockQ4_K*)w, ys + i, (int)std::min<size_t>(4, nt - i), nb, out + i);
                return;
            }
            rd.set(mt[t]->type, w, mn[t], nt > 1);
            for (size_t i = 0; i < nt; ++i) out[i] = rd.dot(ys[i]);
        };
        auto grouped = [&](int t, int32_t e) {
            return (!cpu_q4s.empty() && cpu_q4s[((size_t)l * 256u + (uint32_t)e) * 3u + t]) || mt[t]->type == GgmlType::Q4_K;
        };
        constexpr uint32_t RA = 16, RD = 32;
        const size_t ta = I / RA;
        pool.launch(nj * ta, [&](size_t id) {
            thread_local RowDot rg, ru;
            thread_local std::vector<const BlockQ8K*> ys;
            thread_local std::vector<float> g, u;
            const size_t j = id / ta;
            const auto& jb = jobs[j];
            const size_t nt = jb.toks.size();
            ys.resize(nt); g.resize(RA * nt); u.resize(RA * nt);
            for (size_t i = 0; i < nt; ++i) ys[i] = cpu_xq.data() + (size_t)jb.toks[i].first * nbH;
            const uint32_t r0 = (uint32_t)(id % ta) * RA;
            const size_t step = grouped(0, jb.e) && grouped(1, jb.e) ? 4 : nt;
            for (size_t i = 0; i < nt; i += step) {
                const size_t n = std::min(step, nt - i);
                for (uint32_t k = 0; k < RA; ++k) {
                    row_dots(rg, 0, jb.e, r0 + k, ys.data() + i, n, g.data() + k * nt + i);
                    row_dots(ru, 1, jb.e, r0 + k, ys.data() + i, n, u.data() + k * nt + i);
                }
            }
            for (uint32_t k = 0; k < RA; ++k)
                for (size_t i = 0; i < nt; ++i) {
                    const float gv = g[k * nt + i];
                    cpu_acts[(aoff[j] + i) * I + r0 + k] = gv / (1.0f + std::exp(-gv)) * u[k * nt + i];
                }
        });
        if (submit) eng.vk.submit_batch();
        pool.wait();
        cpu_aq.resize(aoff[nj] * nbI);
        par((aoff[nj] + QA - 1) / QA, [&](size_t id) {
            for (size_t a = id * QA, e = std::min(aoff[nj], a + QA); a < e; ++a)
                quantize_row_q8k(cpu_acts.data() + a * I, cpu_aq.data() + a * nbI, I);
        });
        pool.launch(H / RD, [&](size_t id) {
            thread_local RowDot rd;
            thread_local std::vector<const BlockQ8K*> ys;
            thread_local std::vector<float> s, acc;
            const uint32_t r0 = (uint32_t)id * RD;
            acc.assign((size_t)B * RD, 0.0f);
            for (size_t j = 0; j < nj; ++j) {
                const auto& jb = jobs[j];
                const size_t nt = jb.toks.size();
                ys.resize(nt); s.resize(nt);
                for (size_t i = 0; i < nt; ++i) ys[i] = cpu_aq.data() + (aoff[j] + i) * nbI;
                auto tile = [&](auto* x) {
                    x += (size_t)r0 * nbI;
                    for (size_t i = 0; i < nt; i += 4) {
                        const int n = (int)std::min<size_t>(4, nt - i);
                        uint32_t tk[4];
                        float tw[4];
                        for (int t = 0; t < n; ++t) { tk[t] = jb.toks[i + t].first; tw[t] = jb.toks[i + t].second; }
                        for (uint32_t g = 0; g < RD; g += 8)
                            dotn_q8k_rows8(x + (size_t)g * nbI, nbI, ys.data() + i, n, tk, tw, acc.data() + g, RD);
                    }
                };
                if (const BlockQ4S* q = cpu_q4s.empty() ? nullptr : cpu_q4s[((size_t)l * 256u + (uint32_t)jb.e) * 3u + 2u].get()) { tile(q); continue; }
                if (mt[2]->type == GgmlType::Q4_K) { tile((const BlockQ4_K*)(mt[2]->data + (size_t)jb.e * mbytes[2])); continue; }
                for (uint32_t r = 0; r < RD; ++r) {
                    row_dots(rd, 2, jb.e, r0 + r, ys.data(), nt, s.data());
                    for (size_t i = 0; i < nt; ++i) acc[(size_t)jb.toks[i].first * RD + r] += jb.toks[i].second * s[i];
                }
            }
            for (uint32_t bt = 0; bt < B; ++bt) std::memcpy(dst + (size_t)bt * H + r0, acc.data() + (size_t)bt * RD, RD * sizeof(float));
            _mm_sfence();
        });
        pool.wait();
    }

    void hs_host_loop(Qwen35Engine& eng) {
        auto& vk = eng.vk;
        const uint32_t H = eng.cfg.hidden_size;
        volatile const uint32_t* oflag = (volatile const uint32_t*)buf_hs_out.mapped;
        volatile uint32_t* iflag = (volatile uint32_t*)buf_hs_in.mapped;
        const float* slots = (const float*)buf_hs_out.mapped + HS_HDR;
        float* cpu_res = (float*)buf_hs_in.mapped + HS_HDR;
        for (uint32_t l = 0; l < eng.cfg.n_layers; ++l) {
            if (lg[l].skip_layer) continue;
            auto t0 = hclk::now();
            for (uint32_t n = 1; oflag[0] < l + 1u && oflag[1] == 0; ++n) {
                if ((n & 1023u) == 0) {
                    VkResult fr = vk.vkWaitForFences(vk.device, 1, &vk.fence, VK_TRUE, 0);
                    if (fr != VK_TIMEOUT && oflag[0] < l + 1u)
                        throw std::runtime_error("hybrid MoE: submit ended without publishing layer " + std::to_string(l));
                }
                _mm_pause();
            }
            if (oflag[1] != 0) return;
            std::atomic_thread_fence(std::memory_order_acquire);
            hyb_ms_sync += ms_since(t0); ++hyb_syncs;
            t0 = hclk::now();
            const float* slot = slots + (size_t)l * (32u + H);
            collect_jobs(eng, l, slot, 1);
            hyb_ms_route += ms_since(t0);
            if (cpu_jobs.empty()) continue;
            t0 = hclk::now();
            run_cpu_experts(eng, eng.pool, l, 1, cpu_jobs, cpu_toks, slot + 32, cpu_res, false);
            _mm_sfence();
            iflag[0] = l + 1u;
            _mm_sfence();
            hyb_ms_cpu += ms_since(t0);
        }
    }

    void forward_token(Qwen35Engine& eng, int32_t token_id, uint32_t pos, std::vector<float>* out_logits) {
        eng.vk.drain();
        if (pos >= kv_cap && kv_cap < graph_max_ctx) {
            uint32_t next_cap = std::min(graph_max_ctx, std::max(kv_cap * 2u, pos + 1u));
            grow_kv_cache(eng, next_cap, pos);
        }
        auto& vk = eng.vk;
        const auto& cfg = eng.cfg;
        const uint32_t H = cfg.hidden_size;
        const uint32_t I = cfg.moe_inter;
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
        struct RoutPC { uint32_t map_off, K_use; float thr; uint32_t rec_off; };
        struct RExpPC { uint32_t M, K, slot_stride, rel_off, K_use; };

        vk.begin_batch();
        swap_apply(eng);
        hs_active = host_sync && (moe_cpu_thr < 1.0f || eng.track_exp_freq);
        if (hs_active) {
            ((volatile uint32_t*)buf_hs_out.mapped)[0] = 0u;
            ((volatile uint32_t*)buf_hs_out.mapped)[1] = 0u;
            ((volatile uint32_t*)buf_hs_in.mapped)[0] = 0u;
        }
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = eng.layers[l];
            const auto& g  = lg[l];
            if (g.skip_layer) continue;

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

                uint32_t total_pos = pos + 1u;
                uint32_t nsplit = std::min(40u, (total_pos + 63u) / 64u);
                uint32_t chunk = (total_pos + nsplit - 1u) / nsplit;
                FullPC fpc{pos, kv_cap, 8192u, 8192u + 512u, g.kv_cache_off, g.qk_norm_off, cfg.rms_eps, cfg.rope_theta, chunk};
                vk.cmd_dispatch(p_full, vk.pipe_layout_fused, ds_full_attn_split, &fpc, sizeof(fpc), 2, nsplit, 1);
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

            NormPC npc2{H, g.post_norm_off, cfg.rms_eps, eng.norm_zero_centered ? 1u : 0u};
            vk.cmd_dispatch(p_norm, vk.pipe_layout, ds_rmsnorm, &npc2, sizeof(npc2), 1);
            vk.cmd_barrier();

            MatvecPC pc_rmv{257u, H, g.router_w_off, 1.0f, 0};
            FusedSwigluPC fspc{I, H, 0, 0, 0};
            vk.cmd_dispatch(p_f32, vk.pipe_layout, ds_router_mv, &pc_rmv, sizeof(pc_rmv), (257u + 3u) / 4u);
            vk.cmd_dispatch(vk.fused_pipelines.at((uint32_t)lw.ffn_gate_shexp.type), vk.pipe_layout_fused, g.ds_shexp_swiglu, &fspc, sizeof(fspc), I);
            vk.cmd_barrier();

            RoutPC rpc{g.exp_map_off, K_use, moe_cpu_thr, REC_OFF};
            AddPC  spc{I, 2u};
            vk.cmd_dispatch(p_router, vk.pipe_layout_fused, ds_router,   &rpc, sizeof(rpc), 1);
            vk.cmd_dispatch(p_add,    vk.pipe_layout,       ds_scale_sh, &spc, sizeof(spc), (I + 255u) / 256u);
            vk.cmd_barrier();
            hyb_mid(eng, l, 1);

            RExpPC repc{I, H, g.slot_stride, g.up_rel_off, K_use};
            MatvecPC pcd{H, I, 0, 1.0f, 1u};
            vk.cmd_dispatch(p_rswi, vk.pipe_layout_fused, g.ds_routed_swiglu, &repc, sizeof(repc), (I + 3u) / 4u, K_use);
            vk.cmd_dispatch(vk.pipelines.at((uint32_t)lw.ffn_down_shexp.type), vk.pipe_layout, g.ds_shexp_down, &pcd, sizeof(pcd), (H + 3u) / 4u);
            vk.cmd_barrier();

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
        const bool hs = hs_active;
        hs_active = false;
        if (hs) hs_host_loop(eng);
        vk.wait_batch();
        if (hs && ((volatile const uint32_t*)buf_hs_out.mapped)[1] != 0)
            fprintf(stderr, "[HYBRID] warning: the GPU timed out waiting for CPU experts; this token skipped some of them\n");
        swap_decide(eng);

        if (out_logits) {
            out_logits->resize(cfg.vocab_size);
            std::memcpy(out_logits->data(), vk.buf_y.mapped, cfg.vocab_size * sizeof(float));
        }
    }

    void forward_batch(Qwen35Engine& eng, const std::vector<int32_t>& toks, uint32_t pos0, std::vector<float>* out_logits) {
        if (toks.empty()) return;
        auto& vk = eng.vk;
        vk.drain();
        const auto& cfg = eng.cfg;
        const uint32_t H = cfg.hidden_size;
        const uint32_t I = cfg.moe_inter;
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
        struct RoutPC  { uint32_t map_off, K_use; float thr; uint32_t rec_off; };
        struct RExpBPC { uint32_t M, K, slot_stride, rel_off, K_use, B, pad0, pad1; };
        struct RedPC   { uint32_t M, K_use; };

        uint32_t B = 0, cur_pos = 0, btiles = 0;
        auto dispatch_gemm = [&](GgmlType t, bool use_q4f, VkDescriptorSet ds, VkDescriptorSet ds_i8, const GemmPC& pc) {
            if (ds_i8 != VK_NULL_HANDLE) {
                GemmPC pq = pc; pq.pad = XQ_DS_OFF;
                VkPipeline p = use_q4f ? p_gq4i8 : t == GgmlType::Q8_0 ? p_gi8_q8 : t == GgmlType::Q4_K ? p_gi8_q4k : p_gi8_iq3;
                vk.cmd_dispatch(p, vk.pipe_layout, ds_i8, &pq, sizeof(pq), (pc.M + 63u) / 64u, (B + 63u) / 64u, 1);
            } else if (t == GgmlType::IQ3_S || t == GgmlType::Q4_K) {
                vk.cmd_dispatch(gemm_pipe(t), vk.pipe_layout, ds, &pc, sizeof(pc), (pc.M + 63u) / 64u, (B + 63u) / 64u, 1);
            } else if (t == GgmlType::F32) {
                vk.cmd_dispatch(gemm_pipe(t), vk.pipe_layout, ds, &pc, sizeof(pc), (pc.M + 63u) / 64u, (B + 31u) / 32u, 1);
            } else {
                uint32_t rt = (t == GgmlType::Q8_0) ? 64u : 4u;
                vk.cmd_dispatch(gemm_pipe(t), vk.pipe_layout, ds, &pc, sizeof(pc), (pc.M + rt - 1u) / rt, btiles, 1);
            }
        };
        auto quant_x = [&](VkDescriptorSet ds, uint32_t K, bool barrier = true) {
            struct { uint32_t K, x_stride, ds_off; } qpc{K, K, XQ_DS_OFF};
            vk.cmd_dispatch(p_qx, vk.pipe_layout, ds, &qpc, sizeof(qpc), B, 1, 1);
            if (barrier) vk.cmd_barrier();
        };
        auto record_attn = [&](uint32_t l) {
            const auto& lw = eng.layers[l];
            const auto& g  = lg[l];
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
                vk.cmd_dispatch(p_full_b, vk.pipe_layout_fused, ds_full_attn, &fpc, sizeof(fpc), 2,  (B + 7u) / 8u, 1);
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
                vk.cmd_dispatch(p_gf32, vk.pipe_layout, g.ds_ssm_ab, &pc_ab, sizeof(pc_ab), 1, (B + 31u) / 32u, 1);
                vk.cmd_barrier();

                ConvBPC cpc{8192u, g.conv_w_off, g.conv_st_off, B, 16384u, 16384u};
                vk.cmd_dispatch(p_conv_b, vk.pipe_layout_fused, ds_conv1d, &cpc, sizeof(cpc), 8192u / 64u);
                vk.cmd_barrier();
                GdnBPC gpc{g.ssm_st_off, g.ssm_par_off, 8192u, 12288u, cfg.rms_eps, eng.ssm_a_is_neg_exp ? 1u : 0u, B, 16384u};
                vk.cmd_dispatch(p_gdn_pre, vk.pipe_layout_fused, ds_gdn, &gpc, sizeof(gpc), 16, B, 1);
                vk.cmd_barrier();
                vk.cmd_dispatch(p_gdn_b, vk.pipe_layout_fused, ds_gdn, &gpc, sizeof(gpc), 32, 128u / 64u, 1);
                vk.cmd_barrier();
                vk.cmd_dispatch(p_gdn_out, vk.pipe_layout_fused, ds_gdn, &gpc, sizeof(gpc), 32, B, 1);
                vk.cmd_barrier();
                GemmPC pc_so{H, 4096u, B, H, 4096u, 1u, 0, 0};
                quant_x(ds_qx_core, 4096u);
                dispatch_gemm(lw.ssm_out.type, g.ssm_out_q4, g.ds_ssm_out, g.ds_ssm_out_i8, pc_so);
                vk.cmd_barrier();
            }

            NormPC npc2{H, g.post_norm_off, cfg.rms_eps, eng.norm_zero_centered ? 1u : 0u};
            vk.cmd_dispatch(p_norm, vk.pipe_layout, ds_rmsnorm, &npc2, sizeof(npc2), 1, B, 1);
            vk.cmd_barrier();
            if (g.ds_shexp_swiglu_i8 != VK_NULL_HANDLE) quant_x(ds_qx_hnorm, H);

            GemmPC pcr{257u, H, B, 257u, H, 0, g.router_w_off, 0};
            vk.cmd_dispatch(p_gf32, vk.pipe_layout, ds_router_mv, &pcr, sizeof(pcr), (257u + 63u) / 64u, (B + 31u) / 32u, 1);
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

            RoutPC rpc{g.exp_map_off, K_use, moe_cpu_thr, REC_OFF};
            AddPC spc{I, 2u};
            vk.cmd_dispatch(p_router, vk.pipe_layout_fused, ds_router, &rpc, sizeof(rpc), B, 1, 1);
            vk.cmd_dispatch(p_add,    vk.pipe_layout, ds_scale_sh, &spc, sizeof(spc), (I + 255u) / 256u, B, 1);
            vk.cmd_barrier();
        };
        auto record_moe = [&](uint32_t l) {
            const auto& lw = eng.layers[l];
            const auto& g  = lg[l];
            uint32_t n_slots = lw.cache_slots;
            RExpBPC rswpc{I, H, g.slot_stride, g.up_rel_off, K_use, B, 0, 0};
            GemmPC pcd{H, I, B, H, I, 1u, 0, 0};
            struct { uint32_t n_slots, K, K_use, B; } prpc{n_slots, H, K_use, B};
            vk.cmd_dispatch(p_moe_prep, vk.pipe_layout_fused, ds_moe_prep, &prpc, sizeof(prpc), n_slots + B, 1, 1);
            if (g.ds_shexp_down_i8 != VK_NULL_HANDLE) quant_x(ds_qx_midsh, I, false);
            vk.cmd_barrier();
            vk.cmd_dispatch(p_rswi_b, vk.pipe_layout_fused, g.ds_routed_swiglu_b, &rswpc, sizeof(rswpc), (I + 31u) / 32u, n_slots, (B + 31u) / 32u);
            dispatch_gemm(lw.ffn_down_shexp.type, false, g.ds_shexp_down, g.ds_shexp_down_i8, pcd);
            vk.cmd_barrier();
            struct { uint32_t I, H, B; } qapc{I, H, B};
            vk.cmd_dispatch(p_moe_qact, vk.pipe_layout_fused, ds_moe_qact, &qapc, sizeof(qapc), B * 8u, 1, 1);
            vk.cmd_barrier();
            RExpBPC rdpc{H, I, g.slot_stride, g.down_rel_off, K_use, B, 0, 0};
            VkPipeline p_rd_b = (lw.down_exps_cpu.type == GgmlType::Q4_K) ? p_rd_q4k_b : p_rd_iq3_b;
            vk.cmd_dispatch(p_rd_b, vk.pipe_layout_fused, g.ds_routed_down_b, &rdpc, sizeof(rdpc), (H + 63u) / 64u, n_slots, (B + 31u) / 32u);
            vk.cmd_barrier();
            RedPC redpc{H, K_use};
            vk.cmd_dispatch(p_red_r, vk.pipe_layout, ds_reduce_routed, &redpc, sizeof(redpc), (H + 255u) / 256u, B, 1);
            vk.cmd_barrier();
        };
        auto record_logits = [&]() {
            VkBufferCopy cp{(VkDeviceSize)(B - 1u) * H * sizeof(float), 0, (VkDeviceSize)H * sizeof(float)};
            vk.vkCmdCopyBuffer(vk.cmd, buf_h.buffer, buf_h.buffer, 1, &cp);
            vk.cmd_barrier();

            NormPC npc_out{H, out_norm_off, cfg.rms_eps, eng.norm_zero_centered ? 1u : 0u};
            vk.cmd_dispatch(p_norm, vk.pipe_layout, ds_rmsnorm, &npc_out, sizeof(npc_out), 1);
            vk.cmd_barrier();

            MatvecPC pclm{cfg.vocab_size, H, 0, 1.0f, 0};
            if (lm_q4) vk.cmd_dispatch(p_q4f, vk.pipe_layout, ds_lm_head, &pclm, sizeof(pclm), cfg.vocab_size);
            else       vk.cmd_dispatch(vk.pipelines.at((uint32_t)eng.output_weight.type), vk.pipe_layout, ds_lm_head, &pclm, sizeof(pclm), (cfg.vocab_size + 3u) / 4u);
        };
        auto read_logits = [&]() {
            out_logits->resize(cfg.vocab_size);
            std::memcpy(out_logits->data(), vk.buf_y.mapped, cfg.vocab_size * sizeof(float));
        };
        auto set_chunk = [&](size_t off, size_t len) {
            B = (uint32_t)len;
            cur_pos = pos0 + (uint32_t)off;
            btiles = (B + 7u) / 8u;
        };
        auto ensure_kv = [&](uint32_t end_pos, uint32_t valid_tokens) {
            if (end_pos <= kv_cap || kv_cap >= graph_max_ctx) return;
            uint32_t next_cap = kv_cap;
            while (next_cap < end_pos && next_cap < graph_max_ctx) next_cap = std::min(graph_max_ctx, next_cap * 2u);
            grow_kv_cache(eng, next_cap, valid_tokens);
        };
        auto load_embeddings = [&](size_t off, float* h_ptr) {
            for (uint32_t b = 0; b < B; ++b)
                dequantize_row(eng.token_embd_cpu.type,
                               eng.token_embd_cpu.data + (size_t)toks[off + b] * eng.token_embd_cpu.row_bytes(),
                               h_ptr + (size_t)b * H, H);
        };
        auto copy_h = [&](const VkBuf& src, const VkBuf& dst) {
            vk.cmd_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            VkBufferCopy cp{0, 0, (VkDeviceSize)B * H * sizeof(float)};
            vk.vkCmdCopyBuffer(vk.cmd, src.buffer, dst.buffer, 1, &cp);
            vk.cmd_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        };
        uint32_t last_l = 0;
        for (uint32_t l = 0; l < cfg.n_layers; ++l) if (!lg[l].skip_layer) last_l = l;
        auto first_cpu_tok = [&](uint32_t l, bool logits) { return l != last_l ? 0u : logits ? B - 1u : B; };
        const size_t n = toks.size();
        ensure_kv(pos0 + (uint32_t)n, pos0);
        const bool pipelined = (moe_cpu_thr < 1.0f || eng.track_exp_freq) && n >= PIPE_MIN_TOKENS;
        size_t nc = (n + PREFILL_B - 1) / PREFILL_B;
        if (pipelined) nc = std::max<size_t>(nc, 2);
        auto chunk_off = [&](size_t c) { return c * n / nc; };

        if (!pipelined) {
            for (size_t c = 0; c < nc; ++c) {
                const size_t off = chunk_off(c);
                set_chunk(off, chunk_off(c + 1) - off);
                const bool logits = out_logits && off + B == n;
                if (B == 1u) {
                    forward_token(eng, toks[off], cur_pos, logits ? out_logits : nullptr);
                    continue;
                }
                ensure_kv(cur_pos + B, cur_pos);
                load_embeddings(off, (float*)buf_h.mapped);
                vk.begin_batch();
                for (uint32_t l = 0; l < cfg.n_layers; ++l) {
                    if (lg[l].skip_layer) continue;
                    record_attn(l);
                    hyb_mid(eng, l, B, first_cpu_tok(l, logits));
                    record_moe(l);
                    hyb_end(eng, l, B);
                }
                if (logits) record_logits();
                vk.submit_batch();
                vk.wait_batch();
                if (logits) read_logits();
            }
            return;
        }

        struct Lane {
            size_t off = 0, len = 0, li = 0;
            uint32_t job_l = 0;
            bool fresh = true, pending = false, logits = false, busy = false;
            std::vector<CpuExpJob> jobs;
            std::vector<uint32_t> toks;
        };
        std::vector<uint32_t> lays;
        for (uint32_t l = 0; l < cfg.n_layers; ++l) if (!lg[l].skip_layer) lays.push_back(l);
        Lane ln[NLANE];
        std::mutex mtx;
        std::condition_variable cv_job, cv_done;
        std::deque<int> jobq;
        bool quit = false;
        std::exception_ptr cpu_err;
        const uint32_t hc = std::thread::hardware_concurrency();
        prefill_pool.start(std::max(eng.n_threads, hc > 2u ? hc - 2u : 1u));
        std::thread cpu_thr([&]() {
            std::unique_lock<std::mutex> lk(mtx);
            while (true) {
                cv_job.wait(lk, [&]() { return quit || !jobq.empty(); });
                if (quit) return;
                const int z = jobq.front();
                jobq.pop_front();
                lk.unlock();
                auto t0 = hclk::now();
                std::exception_ptr err;
                try {
                    run_cpu_experts(eng, prefill_pool, ln[z].job_l, (uint32_t)ln[z].len, ln[z].jobs, ln[z].toks,
                                    (const float*)buf_moe_rb[z].mapped, (float*)buf_cpu_add[z].mapped, false);
                } catch (...) { err = std::current_exception(); }
                const double ms = ms_since(t0);
                lk.lock();
                hyb_ms_cpu += ms;
                if (err && !cpu_err) cpu_err = err;
                ln[z].busy = false;
                ln[z].pending = !err;
                cv_done.notify_all();
            }
        });
        struct Joiner {
            std::thread& t; std::mutex& m; std::condition_variable& cv; bool& quit;
            ~Joiner() { { std::lock_guard<std::mutex> g(m); quit = true; } cv.notify_all(); t.join(); }
        } joiner{cpu_thr, mtx, cv_job, quit};
        auto wait_cpu = [&](int z) {
            auto t0 = hclk::now();
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [&]() { return !ln[z].busy; });
            hyb_ms_tail += ms_since(t0);
            if (cpu_err) std::rethrow_exception(cpu_err);
        };
        int resident = -1;
        auto bind_lane = [&](int z) {
            set_chunk(ln[z].off, ln[z].len);
            if (ln[z].fresh) copy_h(buf_moe_rb[z], buf_h);
            else if (resident != z) copy_h(buf_h_park[z], buf_h);
            resident = z;
            ln[z].fresh = false;
            if (!ln[z].pending) return;
            struct { uint32_t N, mode; } apc{H, 0u};
            vk.cmd_dispatch(p_add, vk.pipe_layout, ds_cpu_add[z], &apc, sizeof(apc), (H + 255u) / 256u, B, 1);
            vk.cmd_barrier();
            ln[z].pending = false;
        };
        struct Step { uint32_t slot; int z; uint32_t l; };
        std::deque<Step> fly;
        auto retire = [&]() {
            const Step st = fly.front();
            fly.pop_front();
            Lane& a = ln[st.z];
            auto t0 = hclk::now();
            vk.wait_slot(st.slot);
            hyb_ms_sync += ms_since(t0);
            ++hyb_syncs;
            hyb_collect(eng, st.l, (uint32_t)a.len, st.z, first_cpu_tok(st.l, a.logits));
            if (cpu_jobs.empty()) return;
            std::swap(a.jobs, cpu_jobs);
            std::swap(a.toks, cpu_toks);
            a.job_l = st.l;
            std::lock_guard<std::mutex> g(mtx);
            a.busy = true;
            jobq.push_back(st.z);
            cv_job.notify_one();
        };
        auto settle = [&](int z) {
            while (std::any_of(fly.begin(), fly.end(), [&](const Step& st) { return st.z == z; })) retire();
            wait_cpu(z);
        };
        std::vector<int> act, idle;
        for (int z = NLANE - 1; z >= 0; --z) idle.push_back(z);
        size_t next_c = 0;
        while (next_c < nc || !act.empty()) {
            if (next_c < nc && act.size() < (size_t)NLANE) {
                const int z = idle.back();
                idle.pop_back();
                settle(z);
                Lane& a = ln[z];
                a.off = chunk_off(next_c);
                a.len = chunk_off(next_c + 1) - a.off;
                a.li = 0;
                a.fresh = true;
                a.pending = false;
                a.logits = out_logits && a.off + a.len == n;
                ++next_c;
                act.push_back(z);
            }
            for (const int z : act) {
                Lane& a = ln[z];
                const uint32_t l = lays[a.li];
                if (fly.size() >= 2u) retire();
                settle(z);
                if (a.fresh) {
                    set_chunk(a.off, a.len);
                    load_embeddings(a.off, (float*)buf_moe_rb[z].mapped);
                }
                vk.begin_batch();
                bind_lane(z);
                record_attn(l);
                hyb_readback(eng, B, z);
                record_moe(l);
                copy_h(buf_h, buf_h_park[z]);
                fly.push_back({vk.submit_async(), z, l});
                ++a.li;
            }
            for (size_t i = 0; i < act.size();) {
                const int z = act[i];
                if (ln[z].li < lays.size()) { ++i; continue; }
                if (ln[z].logits) {
                    settle(z);
                    while (!fly.empty()) retire();
                    vk.begin_batch();
                    bind_lane(z);
                    record_logits();
                    vk.submit_batch();
                    vk.wait_batch();
                    read_logits();
                }
                act.erase(act.begin() + (std::ptrdiff_t)i);
                idle.push_back(z);
            }
        }
        while (!fly.empty()) retire();
        for (int z = 0; z < NLANE; ++z) wait_cpu(z);
    }
};

}
