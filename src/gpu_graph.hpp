#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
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
#include "qsa_ref.hpp"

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
    uint32_t q4_hc_attn_norm_off = 0;
    uint32_t q4_hc_ffn_norm_off = 0;
    VkDescriptorSet ds_q4_down_a = VK_NULL_HANDLE, ds_q4_up_a = VK_NULL_HANDLE;
    VkDescriptorSet ds_q4_down_f = VK_NULL_HANDLE, ds_q4_up_f = VK_NULL_HANDLE;
    VkDescriptorSet ds_q4_z = VK_NULL_HANDLE, ds_q4_ba = VK_NULL_HANDLE, ds_q4_z_i8 = VK_NULL_HANDLE;
    VkPipeline q4_pipe_rswi = VK_NULL_HANDLE, q4_pipe_rdown = VK_NULL_HANDLE;
    VkDescriptorSet ds_q4_up_ab = VK_NULL_HANDLE, ds_q4_up_fb = VK_NULL_HANDLE;
    VkPipeline q4_pipe_rswi_b = VK_NULL_HANDLE, q4_pipe_rdown_b = VK_NULL_HANDLE;
    uint32_t idxq_norm_off = 0, idxk_norm_off = 0;
    VkDescriptorSet ds_idxq_mv = VK_NULL_HANDLE, ds_idxk_mv = VK_NULL_HANDLE;
    VkDescriptorSet ds_idxq_b = VK_NULL_HANDLE, ds_idxk_b = VK_NULL_HANDLE;
    VkDescriptorSet ds_qsa_pool = VK_NULL_HANDLE, ds_qsa_tail = VK_NULL_HANDLE;
    VkDescriptorSet ds_qsa_query = VK_NULL_HANDLE, ds_qsa_score = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_out_qsa = VK_NULL_HANDLE;
};

struct GpuGraph {
    static constexpr uint32_t PREFILL_B = 1024u;
    static constexpr uint32_t Q4_PREFILL_B = 384u;
    static constexpr size_t PIPE_MIN_TOKENS = 64;
    static constexpr int NLANE = 4;
    bool ready = false;
    bool fast_q4 = false;
    bool lm_q4 = false;
    uint32_t drop_layers = 0;
    uint32_t graph_max_ctx = 2048;
    uint32_t kv_cap = 2048;
    uint32_t kv_tok_u32 = 72u;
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

    bool q4_qsa = false, q4_had = false;
    uint32_t pool_cap = 0, pool_pairs = 0;
    VkBuf buf_qsa_act, buf_qsa_io, buf_qsa_pooled, buf_qsa_tail;
    VkDescriptorSet ds_qsa_kvwrite = VK_NULL_HANDLE, ds_qsa_topk = VK_NULL_HANDLE, ds_qsa_attn = VK_NULL_HANDLE;
    static constexpr uint32_t QSA_ACT_RAWK = 0, QSA_ACT_RAWQ = Q4_PREFILL_B * 128u,
        QSA_ACT_QPREP = QSA_ACT_RAWQ + Q4_PREFILL_B * 512u, QSA_ACT_FLOATS = QSA_ACT_QPREP + Q4_PREFILL_B * 512u;
    static constexpr uint32_t QSA_IO_SEL = 0, QSA_IO_OUT = Q4_PREFILL_B * 512u,
        QSA_IO_PART = QSA_IO_OUT + Q4_PREFILL_B * 4096u;
    static constexpr uint32_t QSA_NSPLIT = 32, QSA_NSPLIT_B = 4;
    static constexpr uint32_t QSA_IO_SCORE = QSA_IO_PART + std::max(Q4_PREFILL_B * QSA_NSPLIT_B, QSA_NSPLIT) * 2u * 2064u;
    VkBuf buf_h;
    VkBuf buf_hnorm;
    VkBuf buf_qkv;
    VkBuf buf_conv_out;
    VkBuf buf_core_out;
    VkBuf buf_rlogits;
    VkBuf buf_route;
    VkBuf buf_q4_R, buf_q4_xn, buf_q4_lo, buf_q4_gate, buf_q4_hcw, buf_q4_plew;
    VkBuf buf_q4_plekv, buf_q4_pleemb, buf_q4_plest;
    VkDescriptorSet ds_q4b_plekv = VK_NULL_HANDLE, ds_q4b_plegate = VK_NULL_HANDLE, ds_q4b_pleconv = VK_NULL_HANDLE;
    VkDescriptorSet ds_q4b_plekv_l[NLANE] = {}, ds_q4_comb_cpu_l[NLANE] = {};
    static constexpr size_t Q4_LOPARK_FLOATS = (size_t)Q4_PREFILL_B * 8192u;
    int q4_batch_prec = []() {
        const char* e = getenv("QWENVK_Q4_BATCH_PREC");
        if (!e || !std::strcmp(e, "int8")) return 1;
        if (!std::strcmp(e, "mixed")) return 2;
        return 0;
    }();
    VkDescriptorSet ds_q4_hcn = VK_NULL_HANDLE, ds_q4_lo = VK_NULL_HANDLE, ds_q4_coll = VK_NULL_HANDLE;
    VkDescriptorSet ds_q4_comb = VK_NULL_HANDLE, ds_q4_plestep = VK_NULL_HANDLE, ds_q4_reduce = VK_NULL_HANDLE;
    VkDescriptorSet ds_q4_plek = VK_NULL_HANDLE, ds_q4_plev = VK_NULL_HANDLE;
    VkDescriptorSet ds_q4_down_head = VK_NULL_HANDLE, ds_q4_up_head = VK_NULL_HANDLE;
    VkDescriptorSet ds_gdn_q4 = VK_NULL_HANDLE;
    uint32_t q4_head_norm_off = 0;
    std::vector<int32_t> q4_hist;
    bool q4d_on = getenv("QWENVK_Q4_DUMP") != nullptr;
    std::string q4d_dir = q4d_on ? getenv("QWENVK_Q4_DUMP") : "";
    uint32_t q4d_from = getenv("QWENVK_Q4_DUMP_FROM") ? (uint32_t)atoi(getenv("QWENVK_Q4_DUMP_FROM")) : 0;
    uint32_t q4d_idxstride = 0, q4d_off_idx = 0;
    VkBuf buf_q4d;
    std::vector<float> q4d_frames;
    uint32_t q4d_ntok = 0;
    static constexpr uint32_t Q4D_XN_A = 0, Q4D_LO_A = 8192, Q4D_MIX_A = 8452, Q4D_CONVZ = 10500,
        Q4D_CORE = 22852, Q4D_ATTOUT = 26948, Q4D_COMB_A = 28996, Q4D_XN_F = 37188, Q4D_LO_F = 45380,
        Q4D_MIX_F = 45640, Q4D_RLOG = 47688, Q4D_SHEXP = 47976, Q4D_FFN = 50024, Q4D_COMB_F = 52072,
        Q4D_LSTRIDE = 60264;
    uint32_t q4d_base = 0, q4d_frame = 0;
    static constexpr uint32_t Q4D_PLE_KEY = 0, Q4D_PLE_VALUE = 8192, Q4D_PLE_GATE = 10240,
        Q4D_PLE_GATED = 10244, Q4D_PLE_CONV = 18436, Q4D_PLEKV_FLOATS = 26628;
    uint32_t q4d_off_hcinit = 0, q4d_off_rnorm = 0, q4d_off_plekv = 0, q4d_off_pleemb = 0, q4d_off_logits = 0;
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
        q4_qsa = cfg.is_qwen4() && !getenv("QWENVK_Q4_KVF16") && !getenv("QWENVK_Q4_KVQ4");
        q4_had = q4_qsa && !getenv("QWENVK_Q4_NOHAD");
        if (cfg.is_qwen4() && getenv("QWENVK_Q4_KVF16")) kv_tok_u32 = 256u;
        if (cfg.is_qwen4()) printf("[GPU-GRAPH] qwen4 attention: %s%s\n",
            q4_qsa ? "qsa q4" : (kv_tok_u32 == 256u ? "dense f16" : "dense q4"), q4_had ? "+hadamard" : "");
        fast_q4 = use_fast_q4 && !cfg.is_qwen4();
        if (use_fast_q4 && cfg.is_qwen4()) printf("[GPU-GRAPH] --fast-q4 ignored for qwen4exp (keeps original quant types)\n");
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

        std::vector<float> norms, conv_w, ssm_par, ssm_ab, router_w, hcw, plew;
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

            if (!cfg.is_qwen4()) {
                g.attn_norm_off = (uint32_t)norms.size();
                norms.insert(norms.end(), lw.attn_norm, lw.attn_norm + H);
                g.post_norm_off = (uint32_t)norms.size();
                norms.insert(norms.end(), lw.post_attn_norm, lw.post_attn_norm + H);
            } else {
                g.q4_hc_attn_norm_off = (uint32_t)hcw.size();
                hcw.insert(hcw.end(), lw.hc_attn_norm, lw.hc_attn_norm + 8192u);
                g.q4_hc_ffn_norm_off = (uint32_t)hcw.size();
                hcw.insert(hcw.end(), lw.hc_ffn_norm, lw.hc_ffn_norm + 8192u);
            }

            if (lw.is_full_attn) {
                g.qk_norm_off = (uint32_t)norms.size();
                norms.insert(norms.end(), lw.attn_q_norm, lw.attn_q_norm + cfg.head_dim);
                norms.insert(norms.end(), lw.attn_k_norm, lw.attn_k_norm + cfg.head_dim);
                g.kv_cache_off = ful_idx * (2u * kv_cap * kv_tok_u32);
                if (cfg.is_qwen4()) {
                    g.idxq_norm_off = (uint32_t)norms.size();
                    norms.insert(norms.end(), lw.index_q_norm, lw.index_q_norm + 128u);
                    g.idxk_norm_off = (uint32_t)norms.size();
                    norms.insert(norms.end(), lw.index_k_norm, lw.index_k_norm + 128u);
                }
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

                if (!cfg.is_qwen4()) {
                    g.ssm_ab_w_off = (uint32_t)ssm_ab.size();
                    ssm_ab.insert(ssm_ab.end(), lw.ssm_alpha, lw.ssm_alpha + 32u * H);
                    ssm_ab.insert(ssm_ab.end(), lw.ssm_beta,  lw.ssm_beta  + 32u * H);
                }
                lin_idx++;
            }

            g.router_w_off = (uint32_t)router_w.size();
            router_w.insert(router_w.end(), lw.ffn_gate_inp, lw.ffn_gate_inp + 256u * H);
            router_w.insert(router_w.end(), lw.ffn_gate_inp_shexp, lw.ffn_gate_inp_shexp + H);
            g.exp_map_off = l * 256u;
        }
        if (!cfg.is_qwen4()) {
            out_norm_off = (uint32_t)norms.size();
            norms.insert(norms.end(), eng.output_norm, eng.output_norm + H);
        } else {
            q4_head_norm_off = (uint32_t)hcw.size();
            hcw.insert(hcw.end(), eng.output_hc_norm, eng.output_hc_norm + 8192u);
            const auto& plw = eng.layers[cfg.ple_layer];
            plew.insert(plew.end(), plw.ple_norm_key, plw.ple_norm_key + 8192u);
            plew.insert(plew.end(), plw.ple_norm_query, plw.ple_norm_query + 8192u);
            plew.insert(plew.end(), plw.ple_norm_conv, plw.ple_norm_conv + 8192u);
            plew.insert(plew.end(), plw.ple_conv1d_f32.begin(), plw.ple_conv1d_f32.end());
        }
        if (norms.empty()) norms.resize(256, 0.0f);
        if (ssm_ab.empty()) ssm_ab.resize(256, 0.0f);

        buf_norms    = vk.upload_device_buffer(norms.data(), norms.size() * sizeof(float));
        buf_conv_w   = vk.upload_device_buffer(conv_w.data(), conv_w.size() * sizeof(float));
        buf_ssm_par  = vk.upload_device_buffer(ssm_par.data(), ssm_par.size() * sizeof(float));
        buf_ssm_ab_w = vk.upload_device_buffer(ssm_ab.data(), ssm_ab.size() * sizeof(float));
        buf_router_w = vk.upload_device_buffer(router_w.data(), router_w.size() * sizeof(float));
        if (cfg.is_qwen4()) {
            buf_q4_hcw  = vk.upload_device_buffer(hcw.data(), hcw.size() * sizeof(float));
            buf_q4_plew = vk.upload_device_buffer(plew.data(), plew.size() * sizeof(float));
        }

        buf_conv_st  = vk.create_buffer((VkDeviceSize)lin_idx * 3u * 8192u * sizeof(float),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        buf_ssm_st   = vk.create_buffer((VkDeviceSize)lin_idx * 32u * 128u * 128u * sizeof(float),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        ful_layers = ful_idx;
        buf_kv_cache = vk.create_buffer((VkDeviceSize)ful_layers * 2u * kv_cap * kv_tok_u32 * sizeof(uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        auto mk_dev = [&](size_t floats) {
            return vk.create_buffer(std::max<size_t>(256, floats * sizeof(float)),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        };
        if (q4_qsa) {
            pool_cap = (kv_cap + 3u) / 4u;
            pool_pairs = (pool_cap + 1u) / 2u;
            buf_qsa_pooled = mk_dev((size_t)ful_layers * 128u * pool_pairs);
            buf_qsa_tail = mk_dev((size_t)ful_layers * 128u);
            buf_qsa_act = mk_dev(QSA_ACT_FLOATS);
            const uint32_t pool_cap_max = (graph_max_ctx + 3u) / 4u;
            buf_qsa_io = mk_dev((size_t)QSA_IO_SCORE + (size_t)pool_cap_max * Q4_PREFILL_B);
        }
        const size_t BT = cfg.is_qwen4() ? (size_t)Q4_PREFILL_B : (size_t)PREFILL_B;
        try {
            buf_h = vk.create_buffer((VkDeviceSize)BT * H * sizeof(float),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false);
        } catch (...) {
            buf_h = vk.create_buffer((VkDeviceSize)BT * H * sizeof(float),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false);
        }
        buf_hnorm    = mk_dev(BT * H);
        buf_qkv      = mk_dev(BT * 16384u);
        buf_conv_out = mk_dev(BT * 16384u);
        buf_core_out = mk_dev(BT * 4096u);
        buf_rlogits  = mk_dev((size_t)REC_OFF + BT * 32u);
        buf_route    = mk_dev(BT * 32u);
        buf_mid_sh     = mk_dev(BT * I);
        buf_mid_exp    = mk_dev(BT * 8u * I);
        buf_moe        = mk_dev(256u + BT * (512u + H / 4u + H / 32u + 8u * (I / 4u + I / 16u)));
        buf_routed_out = mk_dev(BT * 8u * H);
        buf_xq         = mk_dev((size_t)XQ_DS_OFF + BT * 4096u / 16u);
        buf_attn_part  = mk_dev(16u * 64u * 256u + 2048u);
        if (cfg.is_qwen4()) {
            buf_q4_R     = mk_dev(BT * 8192u);
            buf_q4_xn    = mk_dev(BT * 8192u);
            buf_q4_lo    = mk_dev(BT * 288u);
            buf_q4_gate  = mk_dev(BT * 8192u);
            buf_q4_plekv = mk_dev(BT * 26632u);
            buf_q4_plest = mk_dev(9u * 8192u);
            buf_q4_pleemb = vk.create_buffer((size_t)NLANE * BT * 2048u * sizeof(float),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false);
            if (q4d_on) {
                q4d_base = L * Q4D_LSTRIDE;
                q4d_off_hcinit = q4d_base;
                q4d_off_rnorm  = q4d_off_hcinit + 8192u;
                q4d_off_plekv  = q4d_off_rnorm + 2048u;
                q4d_off_pleemb = q4d_off_plekv + Q4D_PLEKV_FLOATS;
                q4d_off_logits = q4d_off_pleemb + 2048u;
                q4d_off_idx = q4d_off_logits + cfg.vocab_size;
                q4d_idxstride = q4_qsa ? (1152u + pool_cap) : 0u;
                q4d_frame = q4d_off_idx + (q4_qsa ? ful_layers * q4d_idxstride : 0u);
                try {
                    buf_q4d = vk.create_buffer((VkDeviceSize)q4d_frame * Q4_PREFILL_B * sizeof(float),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, false);
                } catch (...) {
                    buf_q4d = vk.create_buffer((VkDeviceSize)q4d_frame * Q4_PREFILL_B * sizeof(float),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false);
                }
                printf("[GPU-GRAPH] QWENVK_Q4_DUMP capture active: %.1f MiB per token frame -> %s\n",
                       (double)q4d_frame * 4.0 / 1048576.0, q4d_dir.c_str());
            }
        }
        auto mk_host = [&](size_t floats, VkBufferUsageFlags usage) {
            try { return vk.create_buffer(floats * sizeof(float), usage,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, false); }
            catch (...) { return vk.create_buffer(floats * sizeof(float), usage,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false); }
        };
        // Qwen4 lanes also stage B x 8192 HC embeddings at the start of buf_moe_rb, so the route records go after both
        rb_rec = std::max<size_t>((size_t)PREFILL_B * H, cfg.is_qwen4() ? (size_t)Q4_PREFILL_B * 8192u : 0u);
        for (int z = 0; z < NLANE; ++z) {
            buf_moe_rb[z]  = mk_host(rb_rec + (size_t)PREFILL_B * 32u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            buf_cpu_add[z] = mk_host((size_t)PREFILL_B * H, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            buf_h_park[z]  = mk_dev(std::max<size_t>((size_t)PREFILL_B * H, Q4_LOPARK_FLOATS + (size_t)Q4_PREFILL_B * 288u));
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
            if (moe_swap > 0 && !(cfg.is_qwen4() && q4_route_debug)) swap_init(eng);
            else if (moe_swap > 0) printf("[GPU-GRAPH] QWENVK_Q4_FORCE_ROUTES: expert swapping disabled for deterministic routing\n");
        }
        if (cfg.is_qwen4()) {
            auto repack_hc_q8 = [&](GpuTensor& gt, const TensorInfo& ti, bool permute_up) {
                if (gt.type != GgmlType::Q8_0) throw std::runtime_error("HC weight is not Q8_0");
                const uint32_t nr = gt.M, nb = gt.K / 32u;
                const size_t rb = ti.row_bytes();
                if (gt.K % 32u || rb != (size_t)nb * 34u) throw std::runtime_error("bad HC Q8_0 geometry");
                std::vector<uint8_t> img((size_t)nr * rb);
                eng.pool.launch(nr, [&](size_t dr) {
                    size_t sr = dr;
                    if (permute_up) {
                        const size_t i = dr / 4u, s = dr % 4u;
                        sr = s * 2048u + i;
                    }
                    const uint8_t* src = ti.data + sr * rb;
                    uint8_t* dst = img.data() + dr * rb;
                    for (uint32_t ib = 0; ib < nb; ++ib) {
                        std::memcpy(dst + ib * 2u, src + ib * 34u, 2u);
                        std::memcpy(dst + nb * 2u + ib * 32u, src + ib * 34u + 2u, 32u);
                    }
                });
                eng.pool.wait();
                vk.destroy_buffer(gt.buf, true);
                gt.buf = vk.upload_device_buffer(img.data(), img.size());
            };
            const auto thc0 = std::chrono::steady_clock::now();
            for (uint32_t l = 0; l < L; ++l) {
                std::string p = "blk." + std::to_string(l) + ".";
                auto& lw = eng.layers[l];
                repack_hc_q8(lw.hc_attn_down_inject, eng.gguf.req(p + "hc_attn_down_inject.weight"), false);
                repack_hc_q8(lw.hc_attn_up,          eng.gguf.req(p + "hc_attn_up.weight"), true);
                repack_hc_q8(lw.hc_ffn_down_inject,  eng.gguf.req(p + "hc_ffn_down_inject.weight"), false);
                repack_hc_q8(lw.hc_ffn_up,           eng.gguf.req(p + "hc_ffn_up.weight"), true);
            }
            repack_hc_q8(eng.output_hc_down, eng.gguf.req("output_hc_down.weight"), false);
            repack_hc_q8(eng.output_hc_up,   eng.gguf.req("output_hc_up.weight"), true);
            printf("[GPU-GRAPH] packed/permuted HC Q8_0 weights in %.2fs\n",
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - thc0).count());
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
        if (cfg.is_qwen4()) {
            ds_q4_hcn   = vk.alloc_ds3(buf_q4_R, 0, buf_q4_hcw, 0, buf_q4_xn, 0);
            ds_q4_lo    = vk.alloc_ds3(buf_q4_lo, 0, buf_q4_lo, 0, buf_q4_lo, 0);
            ds_q4_coll  = vk.alloc_ds3(buf_q4_xn, 0, buf_q4_gate, 0, buf_hnorm, 0);
            ds_q4_reduce = vk.alloc_ds3(buf_q4_gate, 0, buf_q4_gate, 0, buf_q4_lo, 0);
            ds_q4_comb  = vk.alloc_ds3(buf_q4_R, 0, buf_h, 0, buf_q4_lo, 0);
            ds_gdn_q4   = vk.alloc_ds4(buf_conv_out, 0, buf_ssm_st, 0, buf_ssm_par, 0, buf_core_out, 0);
            ds_q4_down_head = vk.alloc_ds3(eng.output_hc_down.buf, 0, buf_q4_xn, 0, buf_q4_gate, 0);
            ds_q4_up_head   = vk.alloc_ds4(eng.output_hc_up.buf, 0, buf_q4_lo, 0, buf_q4_xn, 0, buf_hnorm, 0);
            const auto& plw = eng.layers[cfg.ple_layer];
            ds_q4_plek    = vk.alloc_ds3(plw.ple_key.buf, 0, buf_q4_pleemb, 0, buf_q4_plekv, 0);
            ds_q4_plev    = vk.alloc_ds3(plw.ple_value.buf, 0, buf_q4_pleemb, 0, buf_q4_plekv, 8192u * sizeof(float));
            ds_q4_plestep = vk.alloc_ds4(buf_q4_plekv, 0, buf_q4_R, 0, buf_q4_plew, 0, buf_q4_plest, 0);
            ds_q4b_plekv   = vk.alloc_ds4(plw.ple_key.buf, 0, plw.ple_value.buf, 0, buf_q4_pleemb, 0, buf_q4_plekv, 0);
            for (int z = 0; z < NLANE; ++z) {
                ds_q4b_plekv_l[z] = vk.alloc_ds4(plw.ple_key.buf, 0, plw.ple_value.buf, 0,
                    buf_q4_pleemb, (size_t)z * Q4_PREFILL_B * 2048u * sizeof(float), buf_q4_plekv, 0);
                ds_q4_comb_cpu_l[z] = vk.alloc_ds3(buf_q4_R, 0, buf_cpu_add[z], 0, buf_h_park[z], Q4_LOPARK_FLOATS * sizeof(float));
            }
            ds_q4b_plegate = vk.alloc_ds4(buf_q4_plekv, 0, buf_q4_R, 0, buf_q4_plew, 0, buf_q4_plest, 0);
            ds_q4b_pleconv = vk.alloc_ds4(buf_q4_plekv, 0, buf_q4_R, 0, buf_q4_plew, 0, buf_q4_plest, 0);
        }
        if (q4_qsa) {
            ds_qsa_kvwrite = vk.alloc_ds4(buf_qkv, 0, buf_kv_cache, 0, buf_norms, 0, buf_qsa_io, 0);
            ds_qsa_topk    = vk.alloc_ds4(buf_qsa_io, (size_t)QSA_IO_SCORE * sizeof(uint32_t), buf_qsa_io, (size_t)QSA_IO_SEL * sizeof(uint32_t), buf_qsa_io, 0, buf_qsa_io, 0);
            ds_qsa_attn    = vk.alloc_ds4(buf_qkv, 0, buf_kv_cache, 0, buf_norms, 0, buf_qsa_io, 0);
        }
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
                if (q4_qsa) {
                    const size_t fidx = g.kv_cache_off / (2u * kv_cap * kv_tok_u32);
                    const size_t pooled_off = fidx * 128u * pool_pairs * sizeof(uint32_t);
                    const size_t tail_off = fidx * 128u * sizeof(float);
                    g.ds_idxq_mv  = vk.alloc_ds3(lw.index_q_proj.buf, 0, buf_hnorm, 0, buf_qsa_act, QSA_ACT_RAWQ * sizeof(float));
                    g.ds_idxk_mv  = vk.alloc_ds3(lw.index_k_proj.buf, 0, buf_hnorm, 0, buf_qsa_act, QSA_ACT_RAWK * sizeof(float));
                    g.ds_idxq_b   = vk.alloc_ds4(lw.index_q_proj.buf, 0, lw.index_q_proj.buf, 0, buf_hnorm, 0, buf_qsa_act, QSA_ACT_RAWQ * sizeof(float));
                    g.ds_idxk_b   = vk.alloc_ds4(lw.index_k_proj.buf, 0, lw.index_k_proj.buf, 0, buf_hnorm, 0, buf_qsa_act, QSA_ACT_RAWK * sizeof(float));
                    g.ds_qsa_pool = vk.alloc_ds4(buf_qsa_act, QSA_ACT_RAWK * sizeof(float), buf_qsa_pooled, pooled_off,
                                                 buf_norms, (size_t)g.idxk_norm_off * sizeof(float), buf_qsa_tail, tail_off);
                    g.ds_qsa_tail = vk.alloc_ds4(buf_qsa_act, QSA_ACT_RAWK * sizeof(float), buf_qsa_act, 0, buf_qsa_act, 0, buf_qsa_tail, tail_off);
                    g.ds_qsa_query = vk.alloc_ds4(buf_qsa_act, QSA_ACT_RAWQ * sizeof(float), buf_norms, (size_t)g.idxq_norm_off * sizeof(float),
                                                  buf_qsa_act, QSA_ACT_QPREP * sizeof(float), buf_qsa_tail, tail_off);
                    g.ds_qsa_score = vk.alloc_ds4(buf_qsa_act, QSA_ACT_QPREP * sizeof(float), buf_qsa_pooled, pooled_off,
                                                  buf_qsa_io, (size_t)QSA_IO_SCORE * sizeof(uint32_t), buf_qsa_tail, tail_off);
                    g.ds_attn_out_qsa = vk.alloc_ds3(lw.attn_output.buf, 0, buf_qsa_io, (size_t)QSA_IO_OUT * sizeof(uint32_t), buf_h, 0);
                }
                g.ds_attn_q_i8   = ds_i8(lw.attn_q, g.attn_q_q4, buf_qkv, 0);
                g.ds_attn_k_i8   = ds_i8(lw.attn_k, false, buf_qkv, k_byte_off);
                g.ds_attn_v_i8   = ds_i8(lw.attn_v, false, buf_qkv, v_byte_off);
                g.ds_attn_out_i8 = ds_i8(lw.attn_output, false, buf_h, 0);
            } else if (cfg.is_qwen4()) {
                g.ds_attn_qkv  = vk.alloc_ds3(lw.attn_qkv.buf, 0, buf_hnorm, 0, buf_qkv, 0);
                g.ds_q4_z      = vk.alloc_ds3(lw.attn_qkv.buf, 0, buf_hnorm, 0, buf_conv_out, z_byte_off);
                g.ds_q4_ba     = vk.alloc_ds3(lw.ssm_beta_alpha.buf, 0, buf_hnorm, 0, buf_conv_out, ab_byte_off);
                if (lw.attn_qkv.type == GgmlType::Q6_K) {
                    g.ds_attn_qkv_i8 = vk.alloc_ds3(lw.attn_qkv.buf, 0, buf_xq, 0, buf_qkv, 0);
                    g.ds_q4_z_i8     = vk.alloc_ds3(lw.attn_qkv.buf, 0, buf_xq, 0, buf_conv_out, z_byte_off);
                }
                g.ds_ssm_out   = vk.alloc_ds3(lw.ssm_out.buf, 0, buf_core_out, 0, buf_h, 0);
            } else {
                g.ds_attn_qkv  = vk.alloc_ds3(lw.attn_qkv.buf, 0, buf_hnorm, 0, buf_qkv, 0);
                g.ds_attn_gate = vk.alloc_ds3(lw.attn_gate.buf, 0, buf_hnorm, 0, buf_conv_out, z_byte_off);
                g.ds_ssm_ab    = vk.alloc_ds3(buf_ssm_ab_w, 0, buf_hnorm, 0, buf_conv_out, ab_byte_off);
                g.ds_ssm_out   = vk.alloc_ds3(lw.ssm_out.buf, 0, buf_core_out, 0, buf_h, 0);
                g.ds_attn_qkv_i8  = ds_i8(lw.attn_qkv, g.qkv_q4, buf_qkv, 0);
                g.ds_attn_gate_i8 = ds_i8(lw.attn_gate, false, buf_conv_out, z_byte_off);
                g.ds_ssm_out_i8   = ds_i8(lw.ssm_out, g.ssm_out_q4, buf_h, 0);
            }
            if (cfg.is_qwen4()) {
                g.ds_q4_down_a = vk.alloc_ds3(lw.hc_attn_down_inject.buf, 0, buf_q4_xn, 0, buf_q4_gate, 0);
                g.ds_q4_up_a   = vk.alloc_ds4(lw.hc_attn_up.buf, 0, buf_q4_lo, 0, buf_q4_xn, 0, buf_hnorm, 0);
                g.ds_q4_down_f = vk.alloc_ds3(lw.hc_ffn_down_inject.buf, 0, buf_q4_xn, 0, buf_q4_gate, 0);
                g.ds_q4_up_f   = vk.alloc_ds4(lw.hc_ffn_up.buf, 0, buf_q4_lo, 0, buf_q4_xn, 0, buf_hnorm, 0);
            g.ds_ssm_out_i8 = ds_i8(lw.ssm_out, false, buf_h, 0);
                g.ds_q4_up_ab = vk.alloc_ds3(lw.hc_attn_up.buf, 0, buf_q4_lo, 0, buf_q4_gate, 0);
                g.ds_q4_up_fb = vk.alloc_ds3(lw.hc_ffn_up.buf, 0, buf_q4_lo, 0, buf_q4_gate, 0);
                auto rswi_type = lw.gate_exps_cpu.type;
                const char* rswi_name = rswi_type == GgmlType::IQ3_XXS ? "routed_swiglu_iq3_xxs"
                                      : rswi_type == GgmlType::IQ4_XS  ? "routed_swiglu_iq4_xs" : "routed_swiglu_iq3_s";
                const char* rdn_name  = lw.down_exps_cpu.type == GgmlType::Q4_K   ? "routed_down_q4_k"
                                      : lw.down_exps_cpu.type == GgmlType::IQ4_XS ? "routed_down_iq4_xs" : "routed_down_iq3_s";
                g.q4_pipe_rswi  = vk.op_pipes.at(rswi_name);
                g.q4_pipe_rdown = vk.op_pipes.at(rdn_name);
                const char* rswi_bname = rswi_type == GgmlType::IQ3_XXS ? "routed_swiglu_iq3_xxs_batch"
                                       : rswi_type == GgmlType::IQ4_XS  ? "routed_swiglu_iq4_xs_batch" : "routed_swiglu_iq3_s_batch";
                const char* rdn_bname  = lw.down_exps_cpu.type == GgmlType::Q4_K   ? "routed_down_q4_k_batch"
                                       : lw.down_exps_cpu.type == GgmlType::IQ4_XS ? "routed_down_iq4_xs_batch" : "routed_down_iq3_s_batch";
                g.q4_pipe_rswi_b = vk.op_pipes.at(rswi_bname);
                g.q4_pipe_rdown_b = vk.op_pipes.at(rdn_bname);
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
        if (eng.cfg.is_qwen4()) {
            eng.vk.zero_device_buffer(buf_q4_plest);
            q4_hist.clear();
            if (q4_qsa) eng.vk.zero_device_buffer(buf_qsa_tail);
        }
    }

    void save_recurrent_state(Qwen35Engine& eng, std::vector<uint8_t>& out) {
        size_t s1 = (size_t)buf_conv_st.size, s2 = (size_t)buf_ssm_st.size;
        size_t s3 = eng.cfg.is_qwen4() ? (size_t)buf_q4_plest.size : 0;
        size_t s4 = q4_qsa ? (size_t)buf_qsa_tail.size : 0;
        const size_t base = s1 + s2 + s3 + s4;
        const size_t hbytes = eng.cfg.is_qwen4() ? sizeof(uint32_t) + q4_hist.size() * sizeof(int32_t) : 0;
        out.resize(base + hbytes);
        eng.vk.download_from_offset(buf_conv_st, 0, out.data(), s1);
        eng.vk.download_from_offset(buf_ssm_st,  0, out.data() + s1, s2);
        if (s3) eng.vk.download_from_offset(buf_q4_plest, 0, out.data() + s1 + s2, s3);
        if (s4) eng.vk.download_from_offset(buf_qsa_tail, 0, out.data() + s1 + s2 + s3, s4);
        if (hbytes) {
            const uint32_t n = (uint32_t)q4_hist.size();
            std::memcpy(out.data() + base, &n, sizeof(n));
            if (n) std::memcpy(out.data() + base + sizeof(n), q4_hist.data(), n * sizeof(int32_t));
        }
    }

    void restore_recurrent_state(Qwen35Engine& eng, const std::vector<uint8_t>& in) {
        size_t s1 = (size_t)buf_conv_st.size, s2 = (size_t)buf_ssm_st.size;
        size_t s3 = eng.cfg.is_qwen4() ? (size_t)buf_q4_plest.size : 0;
        size_t s4 = q4_qsa ? (size_t)buf_qsa_tail.size : 0;
        const size_t base = s1 + s2 + s3 + s4;
        if (eng.cfg.is_qwen4()) {
            if (in.size() < base + sizeof(uint32_t)) return;
        } else if (in.size() != base) return;
        eng.vk.upload_to_offset(buf_conv_st, 0, in.data(), s1);
        eng.vk.upload_to_offset(buf_ssm_st,  0, in.data() + s1, s2);
        if (s3) eng.vk.upload_to_offset(buf_q4_plest, 0, in.data() + s1 + s2, s3);
        if (s4) eng.vk.upload_to_offset(buf_qsa_tail, 0, in.data() + s1 + s2 + s3, s4);
        if (eng.cfg.is_qwen4()) {
            uint32_t n = 0;
            std::memcpy(&n, in.data() + base, sizeof(n));
            if (in.size() != base + sizeof(n) + (size_t)n * sizeof(int32_t)) return;
            q4_hist.resize(n);
            if (n) std::memcpy(q4_hist.data(), in.data() + base + sizeof(n), n * sizeof(int32_t));
        }
    }
    void grow_kv_cache(Qwen35Engine& eng, uint32_t target_cap, uint32_t valid_tokens) {
        auto& vk = eng.vk;
        const uint32_t L = eng.cfg.n_layers;
        uint32_t new_cap = std::min(graph_max_ctx, std::max(target_cap, kv_cap));
        if (new_cap <= kv_cap) return;

        const VkDeviceSize tok_bytes    = (VkDeviceSize)kv_tok_u32 * sizeof(uint32_t);
        const VkDeviceSize new_kv_bytes = (VkDeviceSize)ful_layers * 2u * new_cap * tok_bytes;
        constexpr VkDeviceSize budget_margin = 128ull << 20;
        auto headroom = [&](VkDeviceSize freed = 0) {
            const VkDeviceSize lim = (vk.vram_limit_bytes + freed > vk.vram_allocated) ? (vk.vram_limit_bytes + freed - vk.vram_allocated) : 0;
            const VkDeviceSize d0 = vk.device_free_bytes();
            const VkDeviceSize dev = (d0 > ~VkDeviceSize(0) - freed) ? d0 : d0 + freed;
            return std::min(lim, dev > budget_margin ? dev - budget_margin : 0);
        };
        const uint32_t new_pool_cap = (new_cap + 3u) / 4u, new_pairs = (new_pool_cap + 1u) / 2u;
        const bool pool_grow = q4_qsa && new_pairs != pool_pairs;
        const VkDeviceSize pool_bytes = pool_grow ? (VkDeviceSize)ful_layers * 128u * new_pairs * 4u : 0;
        const VkDeviceSize total_need = new_kv_bytes + pool_bytes;
        const uint32_t cur_slots = eng.layers[0].cache_slots;
        const VkDeviceSize slot_stride = lg[0].slot_stride;
        const VkDeviceSize spare = (cur_slots > 8 && slot_stride > 0) ? (VkDeviceSize)(cur_slots - 8) * L * slot_stride : 0;
        auto grow_err = [&](const std::string& why) {
            return KvGrowError("out of GPU memory: KV cache cannot grow from " + std::to_string(kv_cap) + " to " +
                               std::to_string(new_cap) + " tokens (" + why + ")");
        };
        const VkDeviceSize free_est = headroom(buf_kv_cache.size);
        if (total_need > free_est + spare) {
            throw grow_err(std::to_string(total_need >> 20) + " MiB needed, " + std::to_string((free_est + spare) >> 20) +
                           " MiB free after dropping cached experts");
        }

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

        const VkBufferUsageFlags kv_use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        auto upload_kv = [&](uint32_t cap) {
            for (uint32_t fidx = 0; slice_bytes > 0 && fidx < ful_layers; ++fidx) {
                size_t base = (size_t)fidx * 2u * cap * tok_bytes;
                vk.upload_to_offset(buf_kv_cache, base, saved_kv.data() + (size_t)(fidx * 2u) * slice_bytes, slice_bytes);
                vk.upload_to_offset(buf_kv_cache, base + (size_t)cap * tok_bytes,
                                    saved_kv.data() + (size_t)(fidx * 2u + 1u) * slice_bytes, slice_bytes);
            }
        };
        auto bind_kv = [&]() {
            uint32_t fidx = 0;
            for (uint32_t l = 0; l < L; ++l) {
                if (!lg[l].is_full_attn) continue;
                lg[l].kv_cache_off = fidx * (2u * kv_cap * kv_tok_u32);
                if (q4_qsa) {
                    const size_t pooled_off = (size_t)fidx * 128u * pool_pairs * sizeof(uint32_t);
                    vk.update_ds_binding(lg[l].ds_qsa_pool, 1, buf_qsa_pooled, pooled_off);
                    vk.update_ds_binding(lg[l].ds_qsa_score, 1, buf_qsa_pooled, pooled_off);
                }
                fidx++;
            }
            vk.update_ds_binding(ds_full_attn, 1, buf_kv_cache, 0);
            vk.update_ds_binding(ds_full_attn_split, 1, buf_kv_cache, 0);
            if (q4_qsa) {
                vk.update_ds_binding(ds_qsa_kvwrite, 1, buf_kv_cache, 0);
                vk.update_ds_binding(ds_qsa_attn, 1, buf_kv_cache, 0);
            }
        };
        auto roll_back = [&](const std::string& why) {
            buf_kv_cache = vk.create_buffer((VkDeviceSize)ful_layers * 2u * kv_cap * tok_bytes, kv_use, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
            upload_kv(kv_cap);
            bind_kv();
            throw grow_err(why);
        };
        auto shrink_slots = [&](uint32_t new_slots) {
            swap_cancel();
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
                if (keep_bytes <= headroom()) {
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
        };

        const VkDeviceSize room = headroom();
        if (total_need > room && spare > 0) {
            VkDeviceSize deficit = total_need - room + (q4_qsa ? (VkDeviceSize)(96u << 20) : 0);
            uint32_t drop_slots = (uint32_t)((deficit + (VkDeviceSize)L * slot_stride - 1) / ((VkDeviceSize)L * slot_stride));
            shrink_slots((cur_slots > drop_slots + 8) ? (cur_slots - drop_slots) : 8u);
        }

        VkBuf new_pool{};
        for (int attempt = 0;; ++attempt) {
            try {
                buf_kv_cache = vk.create_buffer(new_kv_bytes, kv_use, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
                if (pool_grow) new_pool = vk.create_buffer(pool_bytes, kv_use, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
                break;
            } catch (const std::runtime_error& e) {
                vk.destroy_buffer(buf_kv_cache, true);
                if (attempt == 0 && eng.layers[0].cache_slots > 8 && slot_stride > 0) { shrink_slots(8); continue; }
                roll_back(e.what());
            }
        }
        upload_kv(new_cap);
        kv_cap = new_cap;
        if (pool_grow) {
            const size_t old_stride = (size_t)128u * pool_pairs, new_stride = (size_t)128u * new_pairs;
            std::vector<uint8_t> repacked((size_t)ful_layers * new_stride * 4u, 0);
            std::vector<uint8_t> oldl(old_stride * 4u);
            const uint32_t copy_pools = std::min((valid_tokens + 3u) / 4u, pool_cap);
            for (uint32_t fi = 0; fi < ful_layers; ++fi) {
                vk.download_from_offset(buf_qsa_pooled, (size_t)fi * old_stride * 4u, oldl.data(), oldl.size());
                uint32_t* dst = (uint32_t*)(repacked.data() + (size_t)fi * new_stride * 4u);
                const uint32_t* srcp = (const uint32_t*)oldl.data();
                for (uint32_t d = 0; d < 128u; ++d) {
                    for (uint32_t pp = 0; pp < copy_pools; ++pp) {
                        uint32_t ow = srcp[d * pool_pairs + pp / 2u];
                        uint32_t half = (pp & 1u) ? (ow >> 16) : (ow & 0xffffu);
                        uint32_t& dw = dst[d * new_pairs + pp / 2u];
                        if (pp & 1u) dw = (dw & 0xffffu) | (half << 16);
                        else         dw = (dw & 0xffff0000u) | half;
                    }
                }
            }
            vk.destroy_buffer(buf_qsa_pooled, true);
            buf_qsa_pooled = new_pool;
            vk.upload_to_offset(buf_qsa_pooled, 0, repacked.data(), repacked.size());
            pool_cap = new_pool_cap;
            pool_pairs = new_pairs;
        }
        bind_kv();
        printf("[GPU-GRAPH] Dynamic KV cache grew -> %u tokens (%.1f MiB KV, %u cached experts/layer, VRAM %.1f MiB)\n",
               kv_cap, (double)new_kv_bytes / 1048576.0, eng.layers[0].cache_slots, (double)vk.vram_allocated / 1048576.0);
    }

    static constexpr uint32_t REC_OFF = PREFILL_B * 257u;
    static constexpr uint32_t HS_HDR = 64u;
    static constexpr uint32_t HS_MAX_ITER = 500000u;
    struct HsPC { uint32_t mode, seq, rec_off, slot_off, N, max_iter; };
    float moe_cpu_thr = 0.15f;
    VkBuf buf_moe_rb[NLANE], buf_cpu_add[NLANE], buf_h_park[NLANE];
    size_t rb_rec = 0;  // float offset of the route records in buf_moe_rb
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
    bool q4_route_debug = getenv("QWENVK_Q4_FORCE_ROUTES") != nullptr;
    std::string q4_route_path = q4_route_debug && std::string(getenv("QWENVK_Q4_FORCE_ROUTES")) != "1"
                              ? getenv("QWENVK_Q4_FORCE_ROUTES") : "toktest_tmp/q4routes.bin";
    bool q4_route_dirty = false;
    int q4_route_phase = 0;
    uint32_t q4_route_pos0 = 0;
    std::vector<float> q4_route_ref;
    std::vector<float> q4_route_forced;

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
    // Qwen4 PLE: hashed 2/3-gram rows into per_layer_token_embd (16 heads), as in llama.cpp qwen4exp
    static void ple_rows(const ModelConfig& cfg, int64_t tok, int64_t p1, int64_t p2, uint32_t* rows) {
        const int64_t prev[2] = {p1, p2};
        int64_t ctx[3] = {tok, 0, 0};
        bool cut = false;
        for (int s = 1; s < 3; ++s) {
            cut = cut || prev[s - 1] < 0 || prev[s - 1] == cfg.ple_eos_token_id;
            ctx[s] = cut ? cfg.ple_eos_token_id : prev[s - 1];
        }
        for (int nn = 2; nn <= 3; ++nn) {
            uint64_t mixed = (uint64_t)ctx[0] * cfg.ple_multipliers[0];
            for (int j = 1; j < nn; ++j) mixed ^= (uint64_t)ctx[j] * cfg.ple_multipliers[j];
            for (int g = 0; g < 8; ++g) {
                const int hi = (nn - 2) * 8 + g;
                rows[hi] = (uint32_t)(mixed % cfg.ple_head_vocab_sizes[hi] + cfg.ple_head_offsets[hi]);
            }
        }
    }
    // The PLE table is an 11 GiB mmap read at random rows: ask the OS for all rows at once so the
    // disk reads run concurrently instead of one page fault at a time.
    static void prefetch_rows(const TensorInfo& pt, const uint32_t* rows, size_t n) {
#ifdef _WIN32
        std::vector<WIN32_MEMORY_RANGE_ENTRY> r(n);
        for (size_t i = 0; i < n; ++i) r[i] = {(PVOID)(pt.data + (size_t)rows[i] * pt.row_bytes()), pt.row_bytes()};
        PrefetchVirtualMemory(GetCurrentProcess(), n, r.data(), 0);
#else
        (void)pt; (void)rows; (void)n;
#endif
    }
    static void cpu_ready(const TensorInfo& m, const uint8_t* src, size_t bytes, std::unique_ptr<BlockQ4S[]>& q) {
        if (m.type == GgmlType::IQ3_S || m.type == GgmlType::IQ3_XXS) {
            if (!q) {
                const size_t nb = bytes / ggml_type_byte_size(m.type);
                q.reset(new BlockQ4S[nb]);
                if (m.type == GgmlType::IQ3_S) transcode_iq3s_q4s((const BlockIQ3_S*)src, q.get(), nb);
                else transcode_iq3xxs_q4x((const BlockIQ3_XXS*)src, q.get(), nb);
            }
            if (m.type == GgmlType::IQ3_S) {
                drop_pages(src, bytes);
                return;
            }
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
            const GgmlType ty = mat(id, bytes).type;
            if (ty == GgmlType::IQ3_S || ty == GgmlType::IQ3_XXS) { ++n_q4s; q4s_bytes += bytes / ggml_type_byte_size(ty) * sizeof(BlockQ4S); }
            else other_bytes += bytes;
        }
        printf("[GPU-GRAPH] CPU experts ready: %zu IQ3_S/IQ3_XXS matrices -> Q4S/Q4X (%.1f GiB RAM), %.1f GiB other pre-faulted, %.1f s\n",
               n_q4s, (double)q4s_bytes / 1073741824.0, (double)other_bytes / 1073741824.0, ms_since(t0) / 1000.0);
    }

    uint32_t moe_swap = 4;
    std::vector<float> exp_score;
    std::vector<int32_t> plan_map;
    std::vector<uint8_t> swap_busy;
    struct Swap { uint32_t l, s; int32_t e_out, e_in; std::unique_ptr<BlockQ4S[]> q4s[3]; };
    struct SwapJob { std::atomic<int> state{0}; std::vector<Swap> sw; size_t stg_off = 0; double ms = 0.0; uint64_t tok = 0; };
    SwapJob swap_jobs[2];
    uint32_t swap_dec = 0, swap_wrk = 0, swap_app = 0;
    static constexpr uint64_t kSwapLag = 2;
    uint64_t swap_tok = 0;
    double swap_ms_wait = 0.0;
    VkBuf buf_swap_stg;
    size_t swap_stride = 0;
    std::thread swap_thr;
    std::mutex swap_mtx;
    std::condition_variable swap_cv;
    bool swap_stop = false;
    uint64_t moe_swaps = 0;
    double swap_ms_worker = 0.0;

    ~GpuGraph() {
        q4_routes_flush();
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
        ++swap_tok;
        for (;;) {
            SwapJob& j = swap_jobs[swap_app];
            const int st = j.state.load(std::memory_order_acquire);
            if ((st != 1 && st != 2) || j.tok + kSwapLag > swap_tok) break;
            if (st == 1) {
                const auto t0 = hclk::now();
                while (j.state.load(std::memory_order_acquire) == 1) std::this_thread::yield();
                swap_ms_wait += ms_since(t0);
            }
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
        j.tok = swap_tok;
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
        printf("[HYBRID %s] thr=%.2f token-layers=%llu cpu=%llu (%.1f%%) cpu expert-tokens=%llu dropped=%llu syncs=%llu swaps=%llu | ms: sync=%.1f route=%.1f cpu=%.1f tail=%.1f swap-worker=%.1f swap-wait=%.1f\n",
               tag, moe_cpu_thr, (unsigned long long)moe_tok_layers, (unsigned long long)moe_cpu_tok_layers,
               100.0 * (double)moe_cpu_tok_layers / (double)std::max<uint64_t>(1, moe_tok_layers),
               (unsigned long long)moe_cpu_exp_toks, (unsigned long long)moe_drop_exp_toks, (unsigned long long)hyb_syncs,
               (unsigned long long)moe_swaps, hyb_ms_sync, hyb_ms_route, hyb_ms_cpu, hyb_ms_tail, swap_ms_worker, swap_ms_wait);
        moe_tok_layers = moe_cpu_tok_layers = moe_cpu_exp_toks = moe_drop_exp_toks = hyb_syncs = moe_swaps = 0;
        hyb_ms_sync = hyb_ms_route = hyb_ms_cpu = hyb_ms_tail = swap_ms_worker = swap_ms_wait = 0.0;
    }

    void q4_routes_flush() {
        if (!q4_route_debug || !q4_route_dirty || q4_route_ref.empty()) return;
        std::ofstream f(q4_route_path, std::ios::binary | std::ios::trunc);
        f.write((const char*)q4_route_ref.data(), q4_route_ref.size() * sizeof(float));
        if (f) printf("[GPU-GRAPH] QWENVK_Q4_FORCE_ROUTES wrote %zu route records to %s\n",
                      q4_route_ref.size() / 32u, q4_route_path.c_str());
        q4_route_dirty = false;
    }

    void q4_routes_load() {
        if (!q4_route_debug || !q4_route_ref.empty()) return;
        std::ifstream f(q4_route_path, std::ios::binary | std::ios::ate);
        if (!f) return;
        const size_t bytes = (size_t)f.tellg();
        q4_route_ref.resize(bytes / sizeof(float), -1.0f);
        f.seekg(0);
        f.read((char*)q4_route_ref.data(), bytes);
        printf("[GPU-GRAPH] QWENVK_Q4_FORCE_ROUTES loaded %zu route records from %s\n",
               q4_route_ref.size() / 32u, q4_route_path.c_str());
    }

    size_t q4_route_index(const Qwen35Engine& eng, uint32_t l, uint32_t pos) const {
        return ((size_t)pos * eng.cfg.n_layers + l) * 32u;
    }

    void q4_apply_forced_routes(Qwen35Engine& eng, uint32_t l, uint32_t B) {
        std::vector<float> rout((size_t)B * 32u, 0.0f);
        for (uint32_t bt = 0; bt < B; ++bt) {
            const size_t ri = q4_route_index(eng, l, q4_route_pos0 + bt);
            if (ri + 32u > q4_route_ref.size() || q4_route_ref[ri + 16u] == -1.0f)
                throw std::runtime_error("QWENVK_Q4_FORCE_ROUTES: missing per-token route record");
            const float* r = q4_route_ref.data() + ri;
            for (uint32_t k = 0; k < 8u; ++k) {
                if (r[16u + k] != 0.0f) continue;
                const int32_t e = (int32_t)r[k];
                const int32_t slot = exp_map_host[(size_t)l * 256u + (uint32_t)e];
                if (slot < 0) throw std::runtime_error("QWENVK_Q4_FORCE_ROUTES: recorded GPU expert is no longer cached");
                const uint32_t us = (uint32_t)slot;
                std::memcpy(&rout[(size_t)bt * 32u + k], &us, sizeof(float));
                rout[(size_t)bt * 32u + 8u + k] = r[8u + k];
            }
        }
        eng.vk.cmd_copy_staged(buf_route, 0, rout.data(), rout.size() * sizeof(float));
        eng.vk.cmd_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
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
            if (q4_route_phase == 1) {
                const size_t ri = q4_route_index(eng, l, q4_route_pos0 + bt);
                if (ri + 32u > q4_route_ref.size()) q4_route_ref.resize(ri + 32u, -1.0f);
                std::memcpy(q4_route_ref.data() + ri, r, 32u * sizeof(float));
                q4_route_dirty = true;
            }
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
            for (uint32_t k = 0; k < 8u; ++k) {
                if (r[16 + k] == 1.0f) ++eng.exp_cache_misses;
                else if (r[16 + k] == 0.0f) ++eng.exp_cache_hits;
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
        if (q4_route_phase == 2) q4_apply_forced_routes(eng, l, B);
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
        VkBufferCopy c1{(VkDeviceSize)REC_OFF * sizeof(float), (VkDeviceSize)rb_rec * sizeof(float), (VkDeviceSize)B * 32u * sizeof(float)};
        vk.vkCmdCopyBuffer(vk.cmd, buf_hnorm.buffer, buf_moe_rb[z].buffer, 1, &c0);
        vk.vkCmdCopyBuffer(vk.cmd, buf_rlogits.buffer, buf_moe_rb[z].buffer, 1, &c1);
        vk.cmd_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
    }

    void hyb_collect(Qwen35Engine& eng, uint32_t l, uint32_t B, int z, uint32_t first_cpu_tok) {
        auto t0 = hclk::now();
        const float* recs = (const float*)buf_moe_rb[z].mapped + rb_rec;
        if (q4_route_phase == 2) {
            q4_route_forced.resize((size_t)B * 32u);
            for (uint32_t bt = 0; bt < B; ++bt) {
                const size_t ri = q4_route_index(eng, l, q4_route_pos0 + bt);
                if (ri + 32u > q4_route_ref.size() || q4_route_ref[ri + 16u] == -1.0f)
                    throw std::runtime_error("QWENVK_Q4_FORCE_ROUTES: missing per-token route record");
                std::memcpy(q4_route_forced.data() + (size_t)bt * 32u, q4_route_ref.data() + ri, 32u * sizeof(float));
            }
            recs = q4_route_forced.data();
        }
        collect_jobs(eng, l, recs, B, first_cpu_tok);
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
                const bool q4x = mt[t]->type == GgmlType::IQ3_XXS;
                for (size_t i = 0; i < nt; i += 4) {
                    const int n = (int)std::min<size_t>(4, nt - i);
                    if (q4x) dotn_q8k_q4x(q + (size_t)r * nb, ys + i, n, nb, out + i);
                    else dotn_q8k(q + (size_t)r * nb, ys + i, n, nb, out + i);
                }
                return;
            }
            const uint8_t* w = mt[t]->data + (size_t)e * mbytes[t] + (size_t)r * mt[t]->row_bytes();
            auto grp = [&](auto* x) { for (size_t i = 0; i < nt; i += 4) dotn_q8k(x, ys + i, (int)std::min<size_t>(4, nt - i), nb, out + i); };
            switch (mt[t]->type) {
                case GgmlType::Q4_K: grp((const BlockQ4_K*)w); return;
                case GgmlType::IQ3_XXS: grp((const BlockIQ3_XXS*)w); return;
                case GgmlType::IQ4_XS: grp((const BlockIQ4_XS*)w); return;
                default: break;
            }
            rd.set(mt[t]->type, w, mn[t], nt > 1);
            for (size_t i = 0; i < nt; ++i) out[i] = rd.dot(ys[i]);
        };
        auto grouped = [&](int t, int32_t e) {
            const GgmlType ty = mt[t]->type;
            return (!cpu_q4s.empty() && cpu_q4s[((size_t)l * 256u + (uint32_t)e) * 3u + t]) ||
                   ty == GgmlType::Q4_K || ty == GgmlType::IQ3_XXS || ty == GgmlType::IQ4_XS;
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
                if (const BlockQ4S* q = cpu_q4s.empty() || mt[2]->type != GgmlType::IQ3_S ? nullptr : cpu_q4s[((size_t)l * 256u + (uint32_t)jb.e) * 3u + 2u].get()) { tile(q); continue; }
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
            static const bool probe_nocpu = getenv("QWENVK_PROBE_NOCPU") != nullptr;
            if (probe_nocpu) std::memset(cpu_res, 0, H * sizeof(float));
            else run_cpu_experts(eng, eng.pool, l, 1, cpu_jobs, cpu_toks, slot + 32, cpu_res, false);
            _mm_sfence();
            iflag[0] = l + 1u;
            _mm_sfence();
            hyb_ms_cpu += ms_since(t0);
        }
    }

    struct Q4DCopy { const VkBuf* src; size_t src_off, dst_off, nfloats; };
    void q4d_group(VkBackend& vk, std::initializer_list<Q4DCopy> cps) {
        if (!q4d_on) return;
        vk.cmd_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        for (const auto& c : cps) {
            VkBufferCopy cp{(VkDeviceSize)(c.src_off * 4u), (VkDeviceSize)(c.dst_off * 4u), (VkDeviceSize)(c.nfloats * 4u)};
            vk.vkCmdCopyBuffer(vk.cmd, c.src->buffer, buf_q4d.buffer, 1, &cp);
        }
        vk.cmd_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }
    struct Q4DCopyB { const VkBuf* src; size_t src_off, src_stride, dst_off, nfloats; };
    void q4d_group_batch(VkBackend& vk, std::initializer_list<Q4DCopyB> cps, uint32_t B) {
        if (!q4d_on) return;
        vk.cmd_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        for (const auto& c : cps) {
            for (uint32_t b = 0; b < B; ++b) {
                VkBufferCopy cp{(VkDeviceSize)((c.src_off + (size_t)b * c.src_stride) * 4u),
                                (VkDeviceSize)(((size_t)b * q4d_frame + c.dst_off) * 4u),
                                (VkDeviceSize)(c.nfloats * 4u)};
                vk.vkCmdCopyBuffer(vk.cmd, c.src->buffer, buf_q4d.buffer, 1, &cp);
            }
        }
        vk.cmd_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }

    static void q4d_write_bin(const std::string& path, const int64_t ne[4], const std::vector<float>& data) {
        std::ofstream f(path, std::ios::binary);
        f.write((const char*)ne, 32);
        f.write((const char*)data.data(), data.size() * sizeof(float));
    }

    void q4_dump_flush(Qwen35Engine& eng) {
        if (!q4d_on || q4d_ntok == 0) return;
        const auto& cfg = eng.cfg;
        const uint32_t L = cfg.n_layers;
        const uint32_t T = q4d_ntok;
        std::error_code ec;
        std::filesystem::create_directories(q4d_dir, ec);
        auto col2 = [&](uint32_t l, uint32_t slot, uint32_t dim) {
            std::vector<float> out((size_t)dim * T);
            for (uint32_t t = 0; t < T; ++t) {
                const float* fr = q4d_frames.data() + (size_t)t * q4d_frame + (size_t)l * Q4D_LSTRIDE + slot;
                std::memcpy(out.data() + (size_t)t * dim, fr, dim * sizeof(float));
            }
            return out;
        };
        auto wr2o = [&](const std::string& name, uint32_t occ, uint32_t l, uint32_t slot, uint32_t dim) {
            const int64_t ne[4] = {dim, T, 1, 1};
            q4d_write_bin(q4d_dir + "/" + name + "." + std::to_string(occ) + ".bin", ne, col2(l, slot, dim));
        };
        auto wr3 = [&](const std::string& name, uint32_t occ, uint32_t l, uint32_t slot) {
            const int64_t ne[4] = {2048, 4, T, 1};
            q4d_write_bin(q4d_dir + "/" + name + "." + std::to_string(occ) + ".bin", ne, col2(l, slot, 8192u));
        };
        for (uint32_t l = 0; l < L; ++l) {
            const bool fa = eng.layers[l].is_full_attn;
            wr2o("hc_norm-" + std::to_string(l), 0, l, Q4D_XN_A, 8192u);
            wr2o("hc_norm-" + std::to_string(l), 1, l, Q4D_XN_F, 8192u);
            wr2o("hc_mixed-" + std::to_string(l), 0, l, Q4D_MIX_A, 2048u);
            wr2o("hc_mixed-" + std::to_string(l), 1, l, Q4D_MIX_F, 2048u);
            {
                auto inj_a = col2(l, Q4D_LO_A + 256u, 4u), inj_f = col2(l, Q4D_LO_F + 256u, 4u);
                const int64_t ne[4] = {4, T, 1, 1};
                q4d_write_bin(q4d_dir + "/hc_inject-" + std::to_string(l) + ".0.bin", ne, inj_a);
                q4d_write_bin(q4d_dir + "/hc_inject-" + std::to_string(l) + ".1.bin", ne, inj_f);
            }
            wr3("hc_combine-" + std::to_string(l), 0, l, Q4D_COMB_A);
            wr3("hc_combine-" + std::to_string(l), 1, l, Q4D_COMB_F);
            wr2o("router_logits-" + std::to_string(l), 0, l, Q4D_RLOG, 257u);
            wr2o("ffn_shexp_gated-" + std::to_string(l), 0, l, Q4D_SHEXP, 2048u);
            wr2o("ffn_out-" + std::to_string(l), 0, l, Q4D_FFN, 2048u);
            {
                std::vector<float> moe((size_t)2048 * T);
                for (uint32_t t = 0; t < T; ++t) {
                    const float* fr = q4d_frames.data() + (size_t)t * q4d_frame + (size_t)l * Q4D_LSTRIDE;
                    for (uint32_t i = 0; i < 2048u; ++i) moe[(size_t)t * 2048u + i] = fr[Q4D_FFN + i] - fr[Q4D_SHEXP + i];
                }
                const int64_t ne[4] = {2048, T, 1, 1};
                q4d_write_bin(q4d_dir + "/ffn_moe_out-" + std::to_string(l) + ".0.bin", ne, moe);
            }
            if (fa) {
                wr2o("attn_output-" + std::to_string(l), 0, l, Q4D_ATTOUT, 2048u);
            } else {
                wr2o("linear_attn_out-" + std::to_string(l), 0, l, Q4D_ATTOUT, 2048u);
                wr2o("final_output-" + std::to_string(l), 0, l, Q4D_CORE, 4096u);
                wr2o("conv_output_silu-" + std::to_string(l), 0, l, Q4D_CONVZ, 8192u);
                wr2o("z-" + std::to_string(l), 0, l, Q4D_CONVZ + 8192u, 4096u);
                wr2o("beta_alpha-" + std::to_string(l), 0, l, Q4D_CONVZ + 12288u, 64u);
                {
                    std::vector<float> be((size_t)32 * T), al((size_t)32 * T);
                    for (uint32_t t = 0; t < T; ++t) {
                        const float* fr = q4d_frames.data() + (size_t)t * q4d_frame + (size_t)l * Q4D_LSTRIDE + Q4D_CONVZ + 12288u;
                        std::memcpy(be.data() + (size_t)t * 32u, fr, 32u * sizeof(float));
                        std::memcpy(al.data() + (size_t)t * 32u, fr + 32u, 32u * sizeof(float));
                    }
                    const int64_t neb[4] = {1, 32, T, 1}, nea[4] = {32, T, 1, 1};
                    q4d_write_bin(q4d_dir + "/beta-" + std::to_string(l) + ".0.bin", neb, be);
                    q4d_write_bin(q4d_dir + "/alpha-" + std::to_string(l) + ".0.bin", nea, al);
                }
            }
        }
        {
            std::vector<float> hc((size_t)8192 * T);
            for (uint32_t t = 0; t < T; ++t)
                std::memcpy(hc.data() + (size_t)t * 8192u, q4d_frames.data() + (size_t)t * q4d_frame + q4d_off_hcinit, 8192u * sizeof(float));
            const int64_t ne[4] = {2048, 4, T, 1};
            q4d_write_bin(q4d_dir + "/hc_init.0.bin", ne, hc);
        }
        {
            std::vector<float> rn((size_t)2048 * T);
            for (uint32_t t = 0; t < T; ++t)
                std::memcpy(rn.data() + (size_t)t * 2048u, q4d_frames.data() + (size_t)t * q4d_frame + q4d_off_rnorm, 2048u * sizeof(float));
            const int64_t ne[4] = {2048, T, 1, 1};
            q4d_write_bin(q4d_dir + "/result_norm.0.bin", ne, rn);
        }
        {
            std::vector<float> lg((size_t)cfg.vocab_size * T);
            for (uint32_t t = 0; t < T; ++t)
                std::memcpy(lg.data() + (size_t)t * cfg.vocab_size, q4d_frames.data() + (size_t)t * q4d_frame + q4d_off_logits, cfg.vocab_size * sizeof(float));
            const int64_t ne[4] = {cfg.vocab_size, T, 1, 1};
            q4d_write_bin(q4d_dir + "/result_output.0.bin", ne, lg);
        }
        {
            auto tail = [&](uint32_t sub, uint32_t dim) {
                std::vector<float> out((size_t)dim * T);
                for (uint32_t t = 0; t < T; ++t)
                    std::memcpy(out.data() + (size_t)t * dim, q4d_frames.data() + (size_t)t * q4d_frame + q4d_off_plekv + sub, dim * sizeof(float));
                return out;
            };
            auto tail_e = [&](uint32_t sub, uint32_t dim) {
                std::vector<float> out((size_t)dim * T);
                for (uint32_t t = 0; t < T; ++t)
                    std::memcpy(out.data() + (size_t)t * dim, q4d_frames.data() + (size_t)t * q4d_frame + q4d_off_pleemb + sub, dim * sizeof(float));
                return out;
            };
            {
                const int64_t ne[4] = {2048, T, 1, 1};
                q4d_write_bin(q4d_dir + "/ple_key_rows.0.bin", ne, tail(Q4D_PLE_KEY, 2048u));
                q4d_write_bin(q4d_dir + "/ple_value.0.bin", ne, tail(Q4D_PLE_VALUE, 2048u));
                q4d_write_bin(q4d_dir + "/ple_embd.0.bin", ne, tail_e(0u, 2048u));
            }
            {
                auto g = tail(Q4D_PLE_GATE, 4u);
                const int64_t ne[4] = {1, 4, T, 1};
                q4d_write_bin(q4d_dir + "/ple_gate-1.0.bin", ne, g);
            }
            {
                auto gv = tail(Q4D_PLE_GATED, 8192u), cv = tail(Q4D_PLE_CONV, 8192u);
                const int64_t ne[4] = {2048, 4, T, 1};
                q4d_write_bin(q4d_dir + "/ple_gated_value-1.0.bin", ne, gv);
                q4d_write_bin(q4d_dir + "/ple_conv_out-1.0.bin", ne, cv);
            }
            {
                const int64_t ne[4] = {8192, T, 1, 1};
                q4d_write_bin(q4d_dir + "/ple_key_full.0.bin", ne, tail(Q4D_PLE_KEY, 8192u));
            }
        }
        if (q4_qsa) {
            uint32_t fi = 0;
            for (uint32_t l = 0; l < L; ++l) {
                if (!eng.layers[l].is_full_attn) continue;
                const uint32_t slot = q4d_off_idx + fi * q4d_idxstride;
                {
                    std::vector<float> rawk((size_t)128 * T);
                    for (uint32_t t = 0; t < T; ++t)
                        std::memcpy(rawk.data() + (size_t)t * 128u, q4d_frames.data() + (size_t)t * q4d_frame + slot, 128u * sizeof(float));
                    const int64_t ne[4] = {128, T, 1, 1};
                    q4d_write_bin(q4d_dir + "/indexer_k_raw-" + std::to_string(l) + ".0.bin", ne, rawk);
                }
                {
                    std::vector<float> qp((size_t)512 * T);
                    for (uint32_t t = 0; t < T; ++t)
                        std::memcpy(qp.data() + (size_t)t * 512u, q4d_frames.data() + (size_t)t * q4d_frame + slot + 128u, 512u * sizeof(float));
                    const int64_t ne[4] = {128, 4, T, 1};
                    q4d_write_bin(q4d_dir + "/indexer_q-" + std::to_string(l) + ".0.bin", ne, qp);
                }
                {
                    std::vector<float> sel((size_t)512 * T);
                    for (uint32_t t = 0; t < T; ++t)
                        std::memcpy(sel.data() + (size_t)t * 512u, q4d_frames.data() + (size_t)t * q4d_frame + slot + 640u, 512u * sizeof(float));
                    const int64_t ne[4] = {512, T, 1, 1};
                    q4d_write_bin(q4d_dir + "/indexer_top_k-" + std::to_string(l) + ".0.bin", ne, sel);
                }
                {
                    const uint32_t nrow = q4d_idxstride - 1152u;
                    std::vector<float> sc((size_t)nrow * T);
                    for (uint32_t t = 0; t < T; ++t)
                        std::memcpy(sc.data() + (size_t)t * nrow, q4d_frames.data() + (size_t)t * q4d_frame + slot + 1152u, nrow * sizeof(float));
                    const int64_t ne[4] = {nrow, T, 1, 1};
                    q4d_write_bin(q4d_dir + "/indexer_score-" + std::to_string(l) + ".0.bin", ne, sc);
                }
                ++fi;
            }
            {
                const size_t stride = (size_t)128u * pool_pairs;
                std::vector<uint8_t> pl(stride * 4u);
                fi = 0;
                for (uint32_t l = 0; l < L; ++l) {
                    if (!eng.layers[l].is_full_attn) continue;
                    eng.vk.download_from_offset(buf_qsa_pooled, (size_t)fi * stride * 4u, pl.data(), pl.size());
                    std::vector<float> key((size_t)128 * pool_cap, 0.0f);
                    for (uint32_t d = 0; d < 128u; ++d)
                        for (uint32_t pp = 0; pp < pool_cap; ++pp) {
                            uint32_t w = ((const uint32_t*)pl.data())[d * pool_pairs + pp / 2u];
                            uint16_t h = (uint16_t)((pp & 1u) ? (w >> 16) : (w & 0xffffu));
                            key[(size_t)pp * 128u + d] = qsa::f16_to_f32(h);
                        }
                    const int64_t ne[4] = {128, pool_cap, 1, 1};
                    q4d_write_bin(q4d_dir + "/indexer_k-" + std::to_string(l) + ".0.bin", ne, key);
                    ++fi;
                }
            }
        }
        printf("[GPU-GRAPH] QWENVK_Q4_DUMP wrote %u token columns to %s\n", T, q4d_dir.c_str());
        q4d_on = false;
    }


    void forward_token_q4(Qwen35Engine& eng, int32_t token_id, uint32_t pos, std::vector<float>* out_logits) {
        eng.vk.drain();
        if (pos >= kv_cap && kv_cap < graph_max_ctx) {
            uint32_t next_cap = std::min(graph_max_ctx, std::max(kv_cap * 2u, pos + 1u));
            grow_kv_cache(eng, next_cap, pos);
        }
        if (pos >= kv_cap) {
            fprintf(stderr, "[ERROR] token position %u exceeds context capacity %u\n", pos, kv_cap);
            exit(1);
        }
        auto& vk = eng.vk;
        const auto& cfg = eng.cfg;
        const uint32_t H = cfg.hidden_size;
        const uint32_t I = cfg.moe_inter;
        const uint32_t K_use = (eng.active_top_k > 0 && eng.active_top_k <= cfg.n_experts_used)
                                ? eng.active_top_k : cfg.n_experts_used;
        const bool route_recording = q4_route_debug && q4_route_phase == 0;
        if (route_recording) {
            if (pos == 0) q4_route_ref.clear();
            q4_route_phase = 1;
            q4_route_pos0 = pos;
        }


        alignas(32) float emb[2048];
        dequantize_row(eng.token_embd_cpu.type,
                       eng.token_embd_cpu.data + (size_t)token_id * eng.token_embd_cpu.row_bytes(),
                       emb, H);
        alignas(32) float rep[8192];
        for (uint32_t s = 0; s < 4u; ++s) std::memcpy(rep + s * H, emb, H * sizeof(float));

        alignas(32) float ple_emb[2048];
        {
            uint32_t rows[16];
            ple_rows(cfg, token_id, pos >= 1u ? q4_hist[pos - 1u] : -1, pos >= 2u ? q4_hist[pos - 2u] : -1, rows);
            const TensorInfo& pt = eng.per_layer_embd_cpu;
            prefetch_rows(pt, rows, 16);
            for (int h = 0; h < 16; ++h)
                dequantize_row(pt.type, pt.data + (size_t)rows[h] * pt.row_bytes(), ple_emb + h * 128, 128);
            std::memcpy(buf_q4_pleemb.mapped, ple_emb, sizeof(ple_emb));
        }
        q4_hist.push_back(token_id);

        VkPipeline p_norm   = vk.op_pipes.at("op_rmsnorm");
        VkPipeline p_add    = vk.op_pipes.at("op_add");
        VkPipeline p_conv   = vk.op_pipes.at("op_conv1d_silu");
        VkPipeline p_gdn    = vk.op_pipes.at("op_gdn_step_q4");
        VkPipeline p_full   = vk.op_pipes.at(kv_tok_u32 == 256u ? "op_full_attn_f16" : "op_full_attn");
        VkPipeline p_merge  = vk.op_pipes.at("op_full_attn_merge");
        VkPipeline p_router = vk.op_pipes.at("op_router_topk");
        VkPipeline p_f32    = vk.pipelines.at((uint32_t)GgmlType::F32);
        VkPipeline p_hcn    = vk.op_pipes.at("hc_norm");
        VkPipeline p_hcds   = vk.op_pipes.at("hc_down_split_q8p");
        VkPipeline p_hcdr   = vk.op_pipes.at("hc_down_reduce");
        VkPipeline p_hcup   = vk.op_pipes.at("hc_upmix_q8p");
        VkPipeline p_hcomb  = vk.op_pipes.at("hc_combine");
        VkPipeline p_ple    = vk.op_pipes.at("q4_ple_step");
        VkPipeline p_bf16   = vk.op_pipes.at("matvec_bf16");

        struct NormPC { uint32_t N, w_off; float eps; uint32_t zc; };
        struct AddPC  { uint32_t N, mode; };
        struct ConvPC { uint32_t cdim, w_off, st_off; };
        struct GdnPC  { uint32_t st_off, par_off, z_off, ab_off; float eps; uint32_t neg_exp; };
        struct FullPC { uint32_t pos, max_ctx, k_off, v_off, kv_off, norm_off; float eps, theta; uint32_t chunk_size; };
        struct RoutPC { uint32_t map_off, K_use; float thr; uint32_t rec_off; };
        struct RExpPC { uint32_t M, K, slot_stride, rel_off, K_use; };
        struct HcNormPC { uint32_t w_off; float eps; uint32_t r_stride, pad; };
        struct HcDownSplitPC { uint32_t M, K, w_off_bytes, x_stride, split, chunk_blocks, pad0, w_bytes; };
        struct HcDownReducePC { uint32_t M, split, lo_n; float scale; uint32_t y_stride, pad0, pad1, pad2; };
        struct HcUpmixPC { uint32_t K, w_off_bytes, xn_stride, y_stride, hidden, lo_stride, pad1, w_bytes; };
        struct QsaKvPC { uint32_t pos0, max_ctx, k_off, v_off, kv_off, norm_off; float eps, theta; uint32_t had; };
        struct QsaPoolPC { uint32_t pos0, nb, first_pool, poolcap, poolpairs; float eps, theta; };
        struct QsaTailPC { uint32_t pos0, nb; };
        struct QsaQueryPC { uint32_t pos0, nb; float eps, theta; };
        struct QsaScorePC { uint32_t pos0, poolcap, poolpairs, score_stride; };
        struct QsaTopkPC { uint32_t pos0, poolcap, score_stride, sel_stride; };
        struct QsaAttnPC { uint32_t pos0, max_ctx, k_off, v_off, kv_off, norm_off; float eps, theta;
                           uint32_t nb, sel_off, out_off, poolcap, nsplit, part_off, had; };
        VkPipeline p_qsa_kw = VK_NULL_HANDLE, p_qsa_pool = VK_NULL_HANDLE, p_qsa_tail = VK_NULL_HANDLE,
                   p_qsa_query = VK_NULL_HANDLE, p_qsa_score = VK_NULL_HANDLE, p_qsa_topk = VK_NULL_HANDLE,
                   p_qsa_part = VK_NULL_HANDLE, p_qsa_mg = VK_NULL_HANDLE;
        if (q4_qsa) {
            p_qsa_kw = vk.op_pipes.at("qsa_kv_write");
            p_qsa_pool = vk.op_pipes.at("qsa_pool_write");
            p_qsa_tail = vk.op_pipes.at("qsa_tail_write");
            p_qsa_query = vk.op_pipes.at("qsa_index_query");
            p_qsa_score = vk.op_pipes.at("qsa_score");
            p_qsa_topk = vk.op_pipes.at("qsa_topk");
            p_qsa_part = vk.op_pipes.at("qsa_sparse_attn_part");
            p_qsa_mg = vk.op_pipes.at("qsa_sparse_attn_merge");
        }
        struct CombPC { uint32_t inj_off, r_stride, b_stride, inj_stride; };

        vk.begin_batch();
        swap_apply(eng);
        hs_active = host_sync && (moe_cpu_thr < 1.0f || eng.track_exp_freq);
        if (hs_active) {
            ((volatile uint32_t*)buf_hs_out.mapped)[0] = 0u;
            ((volatile uint32_t*)buf_hs_out.mapped)[1] = 0u;
            ((volatile uint32_t*)buf_hs_in.mapped)[0] = 0u;
        }
        vk.cmd_copy_staged(buf_q4_R, 0, rep, sizeof(rep));
        vk.cmd_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

        auto hc_mix = [&](uint32_t w_off, VkDescriptorSet ds_down, VkDescriptorSet ds_up, uint32_t m_lo,
                          uint32_t xn_dst, uint32_t lo_dst, uint32_t mix_dst) {
            HcNormPC npc{w_off, cfg.rms_eps, 8192u, 0u};
            vk.cmd_dispatch(p_hcn, vk.pipe_layout, ds_q4_hcn, &npc, sizeof(npc), 4);
            vk.cmd_barrier();
            HcDownSplitPC dsp{m_lo, 8192u, 0u, 8192u, 4u, 64u, 0u, 0u};
            vk.cmd_dispatch(p_hcds, vk.pipe_layout, ds_down, &dsp, sizeof(dsp), (m_lo * 4u + 3u) / 4u);
            vk.cmd_barrier();
            HcDownReducePC drp{m_lo, 4u, std::min(256u, m_lo), 0.25f, m_lo, 0u, 0u, 0u};
            vk.cmd_dispatch(p_hcdr, vk.pipe_layout, ds_q4_reduce, &drp, sizeof(drp), (m_lo + 255u) / 256u);
            vk.cmd_barrier();
            HcUpmixPC up{256u, 0u, 8192u, 2048u, 2048u, m_lo, 0u, 0u};
            vk.cmd_dispatch(p_hcup, vk.pipe_layout_fused, ds_up, &up, sizeof(up), 128u);
            vk.cmd_barrier();
            if (q4d_on && xn_dst != UINT32_MAX)
                q4d_group(vk, {{&buf_q4_xn, 0, xn_dst, 8192u}, {&buf_q4_lo, 0, lo_dst, 260u}, {&buf_hnorm, 0, mix_dst, 2048u}});
            else if (q4d_on && mix_dst != UINT32_MAX)
                q4d_group(vk, {{&buf_hnorm, 0, mix_dst, 2048u}});
        };
        auto hc_combine = [&](uint32_t comb_dst) {
            CombPC cpc{256u, 8192u, 2048u, 260u};
            vk.cmd_dispatch(p_hcomb, vk.pipe_layout, ds_q4_comb, &cpc, sizeof(cpc), 8);
            vk.cmd_barrier();
            if (q4d_on && comb_dst != UINT32_MAX) q4d_group(vk, {{&buf_q4_R, 0, comb_dst, 8192u}});
        };

        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = eng.layers[l];
            const auto& g  = lg[l];
            if (g.skip_layer) continue;

            if ((int32_t)l == cfg.ple_layer) {
                MatvecPC pck{8192u, H, 0, 1.0f, 0};
                vk.cmd_dispatch(p_bf16, vk.pipe_layout, ds_q4_plek, &pck, sizeof(pck), 8192u / 4u);
                MatvecPC pcv{2048u, H, 0, 1.0f, 0};
                vk.cmd_dispatch(p_bf16, vk.pipe_layout, ds_q4_plev, &pcv, sizeof(pcv), 2048u / 4u);
                vk.cmd_barrier();
                struct { float eps; } ppc{cfg.rms_eps};
                vk.cmd_dispatch(p_ple, vk.pipe_layout_fused, ds_q4_plestep, &ppc, sizeof(ppc), 4);
                vk.cmd_barrier();
                if (q4d_on) q4d_group(vk, {{&buf_q4_plekv, 0, (size_t)q4d_off_plekv, Q4D_PLEKV_FLOATS}});
            }

            hc_mix(g.q4_hc_attn_norm_off, g.ds_q4_down_a, g.ds_q4_up_a, 260u,
                   l * Q4D_LSTRIDE + Q4D_XN_A, l * Q4D_LSTRIDE + Q4D_LO_A, l * Q4D_LSTRIDE + Q4D_MIX_A);

            if (g.is_full_attn) {
                MatvecPC pcq{lw.attn_q.M, H, 0, 1.0f, 0};
                MatvecPC pck{lw.attn_k.M, H, 0, 1.0f, 0};
                MatvecPC pcv{lw.attn_v.M, H, 0, 1.0f, 0};
                vk.cmd_dispatch(vk.pipelines.at((uint32_t)lw.attn_q.type), vk.pipe_layout, g.ds_attn_q, &pcq, sizeof(pcq), (lw.attn_q.M + 3u) / 4u);
                vk.cmd_dispatch(vk.pipelines.at((uint32_t)lw.attn_k.type), vk.pipe_layout, g.ds_attn_k, &pck, sizeof(pck), (lw.attn_k.M + 3u) / 4u);
                vk.cmd_dispatch(vk.pipelines.at((uint32_t)lw.attn_v.type), vk.pipe_layout, g.ds_attn_v, &pcv, sizeof(pcv), (lw.attn_v.M + 3u) / 4u);
                vk.cmd_barrier();

                if (q4_qsa) {
                    MatvecPC pciq{512u, H, 0, 1.0f, 0};
                    MatvecPC pcik{128u, H, 0, 1.0f, 0};
                    vk.cmd_dispatch(p_bf16, vk.pipe_layout, g.ds_idxq_mv, &pciq, sizeof(pciq), (512u + 3u) / 4u);
                    vk.cmd_dispatch(p_bf16, vk.pipe_layout, g.ds_idxk_mv, &pcik, sizeof(pcik), (128u + 3u) / 4u);
                    vk.cmd_barrier();

                    QsaKvPC kvpc{pos, kv_cap, 8192u, 8704u, g.kv_cache_off, g.qk_norm_off, cfg.rms_eps, cfg.rope_theta, q4_had ? 1u : 0u};
                    vk.cmd_dispatch(p_qsa_kw, vk.pipe_layout_fused, ds_qsa_kvwrite, &kvpc, sizeof(kvpc), 2, 1, 1);
                    vk.cmd_barrier();

                    if ((pos & 3u) == 3u) {
                        QsaPoolPC ppc{pos, 1u, pos / 4u, pool_cap, pool_pairs, cfg.rms_eps, cfg.rope_theta};
                        vk.cmd_dispatch(p_qsa_pool, vk.pipe_layout_fused, g.ds_qsa_pool, &ppc, sizeof(ppc), 1, 1, 1);
                        vk.cmd_barrier();
                    }
                    QsaTailPC qtpc{pos, 1u};
                    vk.cmd_dispatch(p_qsa_tail, vk.pipe_layout_fused, g.ds_qsa_tail, &qtpc, sizeof(qtpc), 1, 1, 1);
                    vk.cmd_barrier();

                    QsaQueryPC qipc{pos, 1u, cfg.rms_eps, cfg.rope_theta};
                    vk.cmd_dispatch(p_qsa_query, vk.pipe_layout_fused, g.ds_qsa_query, &qipc, sizeof(qipc), 4, 1, 1);
                    vk.cmd_barrier();

                    QsaScorePC qspc{pos, pool_cap, pool_pairs, pool_cap};
                    vk.cmd_dispatch(p_qsa_score, vk.pipe_layout_fused, g.ds_qsa_score, &qspc, sizeof(qspc), (pool_pairs + 255u) / 256u, 1, 1);
                    vk.cmd_barrier();

                    QsaTopkPC tkpc{pos, pool_cap, pool_cap, 512u};
                    vk.cmd_dispatch(p_qsa_topk, vk.pipe_layout_fused, ds_qsa_topk, &tkpc, sizeof(tkpc), 1, 1, 1);
                    vk.cmd_barrier();

                    QsaAttnPC sapc{pos, kv_cap, 8192u, 8704u, g.kv_cache_off, g.qk_norm_off, cfg.rms_eps, cfg.rope_theta,
                                   1u, QSA_IO_SEL, QSA_IO_OUT, pool_cap, QSA_NSPLIT, QSA_IO_PART, q4_had ? 1u : 0u};
                    vk.cmd_dispatch(p_qsa_part, vk.pipe_layout_fused, ds_qsa_attn, &sapc, sizeof(sapc), 2, 1, QSA_NSPLIT);
                    vk.cmd_barrier();
                    vk.cmd_dispatch(p_qsa_mg, vk.pipe_layout_fused, ds_qsa_attn, &sapc, sizeof(sapc), 2, 1, 1);
                    vk.cmd_barrier();

                    if (q4d_on) {
                        const uint32_t fidx = g.kv_cache_off / (2u * kv_cap * kv_tok_u32);
                        const size_t islot = (size_t)q4d_off_idx + (size_t)fidx * q4d_idxstride;
                        q4d_group(vk, {{&buf_qsa_act, (size_t)QSA_ACT_RAWK, islot, 128u},
                                       {&buf_qsa_act, (size_t)QSA_ACT_QPREP, islot + 128u, 512u},
                                       {&buf_qsa_io, (size_t)QSA_IO_SEL, islot + 640u, 512u},
                                       {&buf_qsa_io, (size_t)QSA_IO_SCORE, islot + 1152u, q4d_idxstride - 1152u}});
                    }

                    MatvecPC pco{H, 4096u, 0, 1.0f, 0u};
                    vk.cmd_dispatch(vk.pipelines.at((uint32_t)lw.attn_output.type), vk.pipe_layout, g.ds_attn_out_qsa, &pco, sizeof(pco), (H + 3u) / 4u);
                    vk.cmd_barrier();
                } else {
                    uint32_t total_pos = pos + 1u;
                    uint32_t nsplit = std::min(40u, (total_pos + 63u) / 64u);
                    uint32_t chunk = (total_pos + nsplit - 1u) / nsplit;
                    FullPC fpc{pos, kv_cap, 8192u, 8192u + 512u, g.kv_cache_off, g.qk_norm_off, cfg.rms_eps, cfg.rope_theta, chunk};
                    vk.cmd_dispatch(p_full, vk.pipe_layout_fused, ds_full_attn_split, &fpc, sizeof(fpc), 2, nsplit, 1);
                    vk.cmd_barrier();
                    uint32_t mpc = nsplit;
                    vk.cmd_dispatch(p_merge, vk.pipe_layout_fused, ds_full_attn_merge, &mpc, sizeof(mpc), 16);
                    vk.cmd_barrier();

                    MatvecPC pco{H, 4096u, 0, 1.0f, 0u};
                    vk.cmd_dispatch(vk.pipelines.at((uint32_t)lw.attn_output.type), vk.pipe_layout, g.ds_attn_out, &pco, sizeof(pco), (H + 3u) / 4u);
                    vk.cmd_barrier();
                }
            } else {
                MatvecPC pc_qkv{8192u, H, 0, 1.0f, 0};
                const uint32_t qkvr = H / (uint32_t)ggml_type_block_size(lw.attn_qkv.type) * (uint32_t)ggml_type_byte_size(lw.attn_qkv.type);
                MatvecPC pc_z{4096u, H, 8192u * qkvr, 1.0f, 0};
                MatvecPC pc_ab{64u, H, 0, 1.0f, 0};
                vk.cmd_dispatch(vk.pipelines.at((uint32_t)lw.attn_qkv.type), vk.pipe_layout, g.ds_attn_qkv, &pc_qkv, sizeof(pc_qkv), 8192u / 4u);
                vk.cmd_dispatch(vk.pipelines.at((uint32_t)lw.attn_qkv.type), vk.pipe_layout, g.ds_q4_z, &pc_z, sizeof(pc_z), 4096u / 4u);
                vk.cmd_dispatch(vk.pipelines.at((uint32_t)lw.ssm_beta_alpha.type), vk.pipe_layout, g.ds_q4_ba, &pc_ab, sizeof(pc_ab), 64u / 4u);
                vk.cmd_barrier();

                ConvPC cpc{8192u, g.conv_w_off, g.conv_st_off};
                vk.cmd_dispatch(p_conv, vk.pipe_layout_fused, ds_conv1d, &cpc, sizeof(cpc), 8192u / 64u);
                vk.cmd_barrier();

                GdnPC gpc{g.ssm_st_off, g.ssm_par_off, 8192u, 12288u, cfg.rms_eps, eng.ssm_a_is_neg_exp ? 1u : 0u};
                vk.cmd_dispatch(p_gdn, vk.pipe_layout_fused, ds_gdn_q4, &gpc, sizeof(gpc), 32);
                vk.cmd_barrier();

                MatvecPC pco{H, 4096u, 0, 1.0f, 0u};
                vk.cmd_dispatch(vk.pipelines.at((uint32_t)lw.ssm_out.type), vk.pipe_layout, g.ds_ssm_out, &pco, sizeof(pco), (H + 3u) / 4u);
                vk.cmd_barrier();
            }
            if (q4d_on) {
                if (!g.is_full_attn)
                    q4d_group(vk, {{&buf_conv_out, 0, l * Q4D_LSTRIDE + Q4D_CONVZ, 12352u},
                                   {&buf_core_out, 0, l * Q4D_LSTRIDE + Q4D_CORE, 4096u},
                                   {&buf_h, 0, l * Q4D_LSTRIDE + Q4D_ATTOUT, 2048u}});
                else
                    q4d_group(vk, {{&buf_h, 0, l * Q4D_LSTRIDE + Q4D_ATTOUT, 2048u}});
            }


            hc_combine(l * Q4D_LSTRIDE + Q4D_COMB_A);

            hc_mix(g.q4_hc_ffn_norm_off, g.ds_q4_down_f, g.ds_q4_up_f, 260u,
                   l * Q4D_LSTRIDE + Q4D_XN_F, l * Q4D_LSTRIDE + Q4D_LO_F, l * Q4D_LSTRIDE + Q4D_MIX_F);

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
            if (q4d_on) q4d_group(vk, {{&buf_rlogits, 0, l * Q4D_LSTRIDE + Q4D_RLOG, 288u}});
            hyb_mid(eng, l, 1);

            RExpPC repc{I, H, g.slot_stride, g.up_rel_off, K_use};
            MatvecPC pcd{H, I, 0, 1.0f, 0u};
            vk.cmd_dispatch(g.q4_pipe_rswi, vk.pipe_layout_fused, g.ds_routed_swiglu, &repc, sizeof(repc), (I + 3u) / 4u, K_use);
            vk.cmd_dispatch(vk.pipelines.at((uint32_t)lw.ffn_down_shexp.type), vk.pipe_layout, g.ds_shexp_down, &pcd, sizeof(pcd), (H + 3u) / 4u);
            vk.cmd_barrier();
            if (q4d_on) q4d_group(vk, {{&buf_h, 0, l * Q4D_LSTRIDE + Q4D_SHEXP, 2048u}});

            RExpPC rdpc{H, I, g.slot_stride, g.down_rel_off, K_use};
            vk.cmd_dispatch(g.q4_pipe_rdown, vk.pipe_layout_fused, g.ds_routed_down, &rdpc, sizeof(rdpc), (H + 3u) / 4u);
            vk.cmd_barrier();
            hyb_end(eng, l, 1);
            if (q4d_on) q4d_group(vk, {{&buf_h, 0, l * Q4D_LSTRIDE + Q4D_FFN, 2048u}});

            hc_combine(l * Q4D_LSTRIDE + Q4D_COMB_F);
        }

        if (out_logits) {
            hc_mix(q4_head_norm_off, ds_q4_down_head, ds_q4_up_head, 256u, UINT32_MAX, UINT32_MAX, (uint32_t)q4d_off_rnorm);
            MatvecPC pclm{cfg.vocab_size, H, 0, 1.0f, 0};
            vk.cmd_dispatch(vk.pipelines.at((uint32_t)eng.output_weight.type), vk.pipe_layout, ds_lm_head, &pclm, sizeof(pclm), (cfg.vocab_size + 3u) / 4u);
            if (q4d_on) q4d_group(vk, {{&vk.buf_y, 0, (size_t)q4d_off_logits, cfg.vocab_size}});
        }

        vk.submit_batch();
        const bool hs = hs_active;
        hs_active = false;
        if (hs) hs_host_loop(eng);
        vk.wait_batch();
        if (hs && ((volatile const uint32_t*)buf_hs_out.mapped)[1] != 0)
            fprintf(stderr, "[HYBRID] warning: the GPU timed out waiting for CPU experts; this token skipped some of them\n");
        swap_decide(eng);
        if (q4d_on && pos >= q4d_from) {
            float* fr = (float*)buf_q4d.mapped + q4d_off_pleemb;
            std::memcpy(fr, ple_emb, sizeof(ple_emb));
            std::memcpy((float*)buf_q4d.mapped + q4d_off_hcinit, rep, sizeof(rep));
            const size_t old = q4d_frames.size();
            q4d_frames.resize(old + q4d_frame);
            std::memcpy(q4d_frames.data() + old, buf_q4d.mapped, (size_t)q4d_frame * sizeof(float));
            ++q4d_ntok;
        }

        if (out_logits) {
            out_logits->resize(cfg.vocab_size);
            std::memcpy(out_logits->data(), vk.buf_y.mapped, cfg.vocab_size * sizeof(float));
        }
        if (route_recording) q4_route_phase = 0;
    }

    void forward_token(Qwen35Engine& eng, int32_t token_id, uint32_t pos, std::vector<float>* out_logits) {
        if (eng.cfg.is_qwen4()) { forward_token_q4(eng, token_id, pos, out_logits); return; }
        eng.vk.drain();
        if (pos >= kv_cap && kv_cap < graph_max_ctx) {
            uint32_t next_cap = std::min(graph_max_ctx, std::max(kv_cap * 2u, pos + 1u));
            grow_kv_cache(eng, next_cap, pos);
        }
        if (pos >= kv_cap) {
            fprintf(stderr, "[ERROR] token position %u exceeds context capacity %u\n", pos, kv_cap);
            exit(1);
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

    void forward_batch_q4(Qwen35Engine& eng, const std::vector<int32_t>& toks, uint32_t pos0, std::vector<float>* out_logits) {
        if (toks.empty()) return;
        if (!q4_qsa) {
            for (size_t i = 0; i < toks.size(); ++i)
                forward_token_q4(eng, toks[i], pos0 + (uint32_t)i, (out_logits && i + 1 == toks.size()) ? out_logits : nullptr);
            return;
        }
        auto& vk = eng.vk;
        vk.drain();
        const auto& cfg = eng.cfg;
        const uint32_t H = cfg.hidden_size;
        const uint32_t I = cfg.moe_inter;
        const uint32_t K_use = (eng.active_top_k > 0 && eng.active_top_k <= cfg.n_experts_used)
                               ? eng.active_top_k : cfg.n_experts_used;
        const bool route_forcing = q4_route_debug;
        const int route_phase_prev = q4_route_phase;
        if (route_forcing) q4_route_phase = 2;
        if (route_forcing) q4_routes_load();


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
        VkPipeline p_gi8_q6k = vk.op_pipes.at("gemm_i8_q6_k");
        VkPipeline p_swi8_q8 = vk.op_pipes.at("swiglu_i8_q8_0");
        VkPipeline p_swi8_q4k = vk.op_pipes.at("swiglu_i8_q4_k");
        VkPipeline p_gf32    = vk.op_pipes.at("gemm_f32");
        VkPipeline p_gsw_q8  = vk.op_pipes.at("gemm_swiglu_q8_0");
        VkPipeline p_gsw_q4k = vk.op_pipes.at("gemm_swiglu_q4_k");
        VkPipeline p_add     = vk.op_pipes.at("op_add");
        VkPipeline p_conv_b  = vk.op_pipes.at("op_conv1d_silu_batch");
        VkPipeline p_gdn_b   = vk.op_pipes.at("op_gdn_step_batch");
        VkPipeline p_gdn_pre = vk.op_pipes.at("q4b_gdn_prep");
        VkPipeline p_gdn_out = vk.op_pipes.at("q4b_gdn_out");
        VkPipeline p_router  = vk.op_pipes.at("op_router_topk");
        VkPipeline p_moe_prep = vk.op_pipes.at("moe_prep_q8");
        VkPipeline p_moe_qact = vk.op_pipes.at("moe_quant_act");
        VkPipeline p_red_r    = vk.op_pipes.at("op_reduce_routed");
        VkPipeline p_hcn      = vk.op_pipes.at("hc_norm");
        VkPipeline p_hcdbs    = vk.op_pipes.at("hc_down_batch_split_q8p");
        VkPipeline p_hcdr     = vk.op_pipes.at("hc_down_reduce");
        VkPipeline p_hcbg     = vk.op_pipes.at("hc_down_batch_q8p");
        VkPipeline p_hccoll   = vk.op_pipes.at("hc_collect");
        VkPipeline p_hcomb    = vk.op_pipes.at("hc_combine");
        VkPipeline p_hcds     = vk.op_pipes.at("hc_down_split_q8p");
        VkPipeline p_hcup     = vk.op_pipes.at("hc_upmix_q8p");
        VkPipeline p_plekv    = vk.op_pipes.at("q4b_plekv");
        VkPipeline p_plekv_exact = vk.op_pipes.at("q4b_plekv_exact");
        VkPipeline p_plestep_exact = vk.op_pipes.at("q4b_ple_step_exact");
        VkPipeline p_plegate  = vk.op_pipes.at("q4b_ple_gate");
        VkPipeline p_pleconv  = vk.op_pipes.at("q4b_ple_conv");
        VkPipeline p_qsa_kw   = vk.op_pipes.at("qsa_kv_write");
        VkPipeline p_qsa_pool = vk.op_pipes.at("qsa_pool_write");
        VkPipeline p_qsa_tail = vk.op_pipes.at("qsa_tail_write");
        VkPipeline p_qsa_query = vk.op_pipes.at("qsa_index_query");
        VkPipeline p_qsa_score = vk.op_pipes.at("qsa_score");
        VkPipeline p_qsa_topk = vk.op_pipes.at("qsa_topk");
        VkPipeline p_qsa_qprep = vk.op_pipes.at("qsa_q_prep");
        VkPipeline p_qsa_tile = vk.op_pipes.at("qsa_attn_tile");
        VkPipeline p_qsa_mg   = vk.op_pipes.at("qsa_sparse_attn_merge");

        struct GemmPC  { uint32_t M, K, B, y_stride, x_stride, add_mode, w_off, pad; };
        struct AddPC   { uint32_t N, mode; };
        struct ConvBPC { uint32_t cdim, w_off, st_off, B, in_stride, out_stride; };
        struct GdnBPC  { uint32_t st_off, par_off, z_off, ab_off; float eps; uint32_t neg_exp, B, in_stride; };
        struct RoutPC  { uint32_t map_off, K_use; float thr; uint32_t rec_off; };
        struct RExpBPC { uint32_t M, K, slot_stride, rel_off, K_use, B, pad0, pad1; };
        struct RedPC   { uint32_t M, K_use; };
        struct HcNormPC { uint32_t w_off; float eps; uint32_t r_stride, pad; };
        struct HcDownBatchSplitPC { uint32_t M, K, B, x_stride, w_off_bytes, split, chunk_blocks, pad; };
        struct HcDownReducePC { uint32_t M, split, lo_n; float scale; uint32_t y_stride, pad0, pad1, pad2; };
        struct HcBatchGemmPC { uint32_t M, K, B, y_stride, x_stride, w_off_bytes; float scale; uint32_t lo_n; };
        struct HcCollectPC { uint32_t xn_stride, gate_stride, y_stride, compact_rows; };
        struct HcCombinePC { uint32_t inj_off, r_stride, b_stride, inj_stride; };
        struct HcDownSplitPC { uint32_t M, K, w_off_bytes, x_stride, split, chunk_blocks, pad0, w_bytes; };
        struct HcUpmixPC { uint32_t K, w_off_bytes, xn_stride, y_stride, hidden, lo_stride, pad1, w_bytes; };
        struct PleKvPC { uint32_t M, K, B, y_stride, x_stride, add_mode, key_rows, pad; };
        struct PleGatePC { float eps; uint32_t B, kv_stride, r_stride, gate_off; };
        struct PleConvPC { uint32_t B, kv_stride, r_stride, gate_off; };
        struct QsaKvPC { uint32_t pos0, max_ctx, k_off, v_off, kv_off, norm_off; float eps, theta; uint32_t had; };
        struct QsaPoolPC { uint32_t pos0, nb, first_pool, poolcap, poolpairs; float eps, theta; };
        struct QsaTailPC { uint32_t pos0, nb; };
        struct QsaQueryPC { uint32_t pos0, nb; float eps, theta; };
        struct QsaScorePC { uint32_t pos0, poolcap, poolpairs, score_stride; };
        struct QsaTopkPC { uint32_t pos0, poolcap, score_stride, sel_stride; };
        struct QsaAttnPC { uint32_t pos0, max_ctx, k_off, v_off, kv_off, norm_off; float eps, theta;
                           uint32_t nb, sel_off, out_off, poolcap, nsplit, part_off, had; };
        const bool q4_batch_fp32 = q4_batch_prec == 0 || getenv("QWENVK_Q4_BATCH_FP32") != nullptr;
        const int prec = q4_batch_fp32 ? 0 : q4_batch_prec;

        uint32_t B = 0, cur_pos = 0;
        auto dispatch_gemm = [&](GgmlType t, bool use_q4f, VkDescriptorSet ds, VkDescriptorSet ds_i8, const GemmPC& pc, bool moe_group = false) {
            const bool use_i8 = ds_i8 != VK_NULL_HANDLE && (prec == 1 || (prec == 2 && moe_group));
            if (use_i8) {
                GemmPC pq = pc; pq.pad = XQ_DS_OFF; pq.w_off = pc.w_off >> 2u; // int8 kernels take the offset in u32
                VkPipeline p = use_q4f ? p_gq4i8 : t == GgmlType::Q8_0 ? p_gi8_q8 : t == GgmlType::Q4_K ? p_gi8_q4k
                             : t == GgmlType::Q6_K ? p_gi8_q6k : p_gi8_iq3;
                vk.cmd_dispatch(p, vk.pipe_layout, ds_i8, &pq, sizeof(pq), (pc.M + 63u) / 64u, (B + 63u) / 64u, 1);
            } else if (t == GgmlType::IQ3_S || t == GgmlType::Q4_K) {
                vk.cmd_dispatch(gemm_pipe(t), vk.pipe_layout, ds, &pc, sizeof(pc), (pc.M + 63u) / 64u, (B + 63u) / 64u, 1);
            } else if (t == GgmlType::F32) {
                vk.cmd_dispatch(gemm_pipe(t), vk.pipe_layout, ds, &pc, sizeof(pc), (pc.M + 63u) / 64u, (B + 31u) / 32u, 1);
            } else {
                uint32_t rt = (t == GgmlType::Q8_0) ? 64u : 4u;
                uint32_t bt = (t == GgmlType::Q8_0) ? (B + 7u) / 8u : (B + 7u) / 8u;
                vk.cmd_dispatch(gemm_pipe(t), vk.pipe_layout, ds, &pc, sizeof(pc), (pc.M + rt - 1u) / rt, bt, 1);
            }
        };
        auto quant_x = [&](VkDescriptorSet ds, uint32_t K, bool barrier = true) {
            struct { uint32_t K, x_stride, ds_off; } qpc{K, K, XQ_DS_OFF};
            vk.cmd_dispatch(p_qx, vk.pipe_layout, ds, &qpc, sizeof(qpc), B, 1, 1);
            if (barrier) vk.cmd_barrier();
        };
        auto hc_mix_b = [&](uint32_t w_off, VkDescriptorSet ds_down, VkDescriptorSet ds_up, uint32_t m_lo,
                            uint32_t xn_dst, uint32_t lo_dst, uint32_t mix_dst) {
            HcNormPC npc{w_off, cfg.rms_eps, 8192u, 0u};
            vk.cmd_dispatch(p_hcn, vk.pipe_layout, ds_q4_hcn, &npc, sizeof(npc), 4, B, 1);
            vk.cmd_barrier();
            HcDownBatchSplitPC dsp{m_lo, 8192u, B, 8192u, 0u, 16u, 16u, 0u};
            vk.cmd_dispatch(p_hcdbs, vk.pipe_layout, ds_down, &dsp, sizeof(dsp), (m_lo + 63u) / 64u, (B + 31u) / 32u, 16u);
            vk.cmd_barrier();
            HcDownReducePC drp{m_lo, 16u, std::min(256u, m_lo), 0.25f, m_lo, 0u, 0u, 0u};
            vk.cmd_dispatch(p_hcdr, vk.pipe_layout, ds_q4_reduce, &drp, sizeof(drp), (m_lo + 255u) / 256u, B, 1);
            vk.cmd_barrier();
            HcBatchGemmPC up{8192u, 256u, B, 8192u, m_lo, 0u, 1.0f, 0u};
            vk.cmd_dispatch(p_hcbg, vk.pipe_layout, ds_up, &up, sizeof(up), 128u, (B + 31u) / 32u, 1);
            vk.cmd_barrier();
            HcCollectPC cp{8192u, 8192u, 2048u, 1u};
            vk.cmd_dispatch(p_hccoll, vk.pipe_layout, ds_q4_coll, &cp, sizeof(cp), 8, B, 1);
            vk.cmd_barrier();
            if (q4d_on) q4d_group_batch(vk, {{&buf_q4_xn, 0, 8192u, xn_dst, 8192u},
                                             {&buf_q4_lo, 0, 260u, lo_dst, 260u},
                                             {&buf_hnorm, 0, 2048u, mix_dst, 2048u}}, B);
        };
        auto hc_combine_b = [&](uint32_t comb_dst) {
            HcCombinePC cp{256u, 8192u, 2048u, 260u};
            vk.cmd_dispatch(p_hcomb, vk.pipe_layout, ds_q4_comb, &cp, sizeof(cp), 8, B, 1);
            vk.cmd_barrier();
            if (q4d_on) q4d_group_batch(vk, {{&buf_q4_R, 0, 8192u, comb_dst, 8192u}}, B);
        };
        auto record_ple = [&](int z) {
            PleKvPC pk{10240u, H, B, 26632u, H, 0u, 8192u, 0u};
            const VkDescriptorSet ds_pkv = ds_q4b_plekv_l[z];
            if (q4_batch_fp32) vk.cmd_dispatch(p_plekv_exact, vk.pipe_layout_fused, ds_pkv, &pk, sizeof(pk), 2560u, B, 1);
            else vk.cmd_dispatch(p_plekv, vk.pipe_layout_fused, ds_pkv, &pk, sizeof(pk), 160u, (B + 31u) / 32u, 1);
            vk.cmd_barrier();
            if (q4_batch_fp32) {
                struct PleStepPC { float eps; uint32_t tok, kv_stride, r_stride; };
                for (uint32_t b = 0; b < B; ++b) {
                    PleStepPC psp{cfg.rms_eps, b, 26632u, 8192u};
                    vk.cmd_dispatch(p_plestep_exact, vk.pipe_layout_fused, ds_q4b_plegate, &psp, sizeof(psp), 4, 1, 1);
                    vk.cmd_barrier();
                }
            } else {
                PleGatePC pg{cfg.rms_eps, B, 26632u, 8192u, 0u};
                vk.cmd_dispatch(p_plegate, vk.pipe_layout_fused, ds_q4b_plegate, &pg, sizeof(pg), 4, B, 1);
                vk.cmd_barrier();
                PleConvPC pcv{B, 26632u, 8192u, 0u};
                vk.cmd_dispatch(p_pleconv, vk.pipe_layout_fused, ds_q4b_pleconv, &pcv, sizeof(pcv), 128u, 1, 1);
                vk.cmd_barrier();
            }
            if (q4d_on) q4d_group_batch(vk, {{&buf_q4_plekv, 0, 26632u, (size_t)q4d_off_plekv, 26628u}}, B);
        };
        auto record_attention = [&](uint32_t l) {
            const auto& lw = eng.layers[l];
            const auto& g  = lg[l];
            if (g.is_full_attn) {
                GemmPC pcq{lw.attn_q.M, H, B, 16384u, H, 0, 0, 0};
                GemmPC pck{lw.attn_k.M, H, B, 16384u, H, 0, 0, 0};
                GemmPC pcv{lw.attn_v.M, H, B, 16384u, H, 0, 0, 0};
                if (prec == 1) quant_x(ds_qx_hnorm, H);
                dispatch_gemm(lw.attn_q.type, false, g.ds_attn_q, g.ds_attn_q_i8, pcq);
                dispatch_gemm(lw.attn_k.type, false, g.ds_attn_k, g.ds_attn_k_i8, pck);
                dispatch_gemm(lw.attn_v.type, false, g.ds_attn_v, g.ds_attn_v_i8, pcv);
                PleKvPC pciq{512u, H, B, 512u, H, 0u, 512u, 0u};
                PleKvPC pcik{128u, H, B, 128u, H, 0u, 128u, 0u};
                vk.cmd_dispatch(p_plekv, vk.pipe_layout_fused, g.ds_idxq_b, &pciq, sizeof(pciq), (512u + 63u) / 64u, (B + 31u) / 32u, 1);
                vk.cmd_dispatch(p_plekv, vk.pipe_layout_fused, g.ds_idxk_b, &pcik, sizeof(pcik), (128u + 63u) / 64u, (B + 31u) / 32u, 1);
                vk.cmd_barrier();

                QsaKvPC kvpc{cur_pos, kv_cap, 8192u, 8704u, g.kv_cache_off, g.qk_norm_off, cfg.rms_eps, cfg.rope_theta, q4_had ? 1u : 0u};
                vk.cmd_dispatch(p_qsa_kw, vk.pipe_layout_fused, ds_qsa_kvwrite, &kvpc, sizeof(kvpc), 2, B, 1);
                vk.cmd_barrier();
                const uint32_t n_new = (cur_pos + B) / 4u - cur_pos / 4u;
                if (n_new) {
                    QsaPoolPC ppc{cur_pos, B, cur_pos / 4u, pool_cap, pool_pairs, cfg.rms_eps, cfg.rope_theta};
                    vk.cmd_dispatch(p_qsa_pool, vk.pipe_layout_fused, g.ds_qsa_pool, &ppc, sizeof(ppc), n_new, 1, 1);
                    vk.cmd_barrier();
                }
                QsaTailPC qtpc{cur_pos, B};
                vk.cmd_dispatch(p_qsa_tail, vk.pipe_layout_fused, g.ds_qsa_tail, &qtpc, sizeof(qtpc), 1, 1, 1);
                vk.cmd_barrier();
                QsaQueryPC qipc{cur_pos, B, cfg.rms_eps, cfg.rope_theta};
                vk.cmd_dispatch(p_qsa_query, vk.pipe_layout_fused, g.ds_qsa_query, &qipc, sizeof(qipc), 4, B, 1);
                vk.cmd_barrier();
                QsaScorePC qspc{cur_pos, pool_cap, pool_pairs, pool_cap};
                vk.cmd_dispatch(p_qsa_score, vk.pipe_layout_fused, g.ds_qsa_score, &qspc, sizeof(qspc), (pool_pairs + 255u) / 256u, B, 1);
                vk.cmd_barrier();
                QsaTopkPC tkpc{cur_pos, pool_cap, pool_cap, 512u};
                vk.cmd_dispatch(p_qsa_topk, vk.pipe_layout_fused, ds_qsa_topk, &tkpc, sizeof(tkpc), B, 1, 1);
                vk.cmd_barrier();
                QsaAttnPC sapc{cur_pos, kv_cap, 8192u, 8704u, g.kv_cache_off, g.qk_norm_off, cfg.rms_eps, cfg.rope_theta,
                               B, QSA_IO_SEL, QSA_IO_OUT, pool_cap, QSA_NSPLIT_B, QSA_IO_PART, q4_had ? 1u : 0u};
                vk.cmd_dispatch(p_qsa_qprep, vk.pipe_layout_fused, ds_qsa_attn, &sapc, sizeof(sapc), 2, B, 1);
                vk.cmd_barrier();
                vk.cmd_dispatch(p_qsa_tile, vk.pipe_layout_fused, ds_qsa_attn, &sapc, sizeof(sapc), 2, B, QSA_NSPLIT_B);
                vk.cmd_barrier();
                vk.cmd_dispatch(p_qsa_mg, vk.pipe_layout_fused, ds_qsa_attn, &sapc, sizeof(sapc), 2, B, 1);
                vk.cmd_barrier();
                GemmPC pco{H, 4096u, B, H, 4096u, 0, 0, 0};
                dispatch_gemm(lw.attn_output.type, false, g.ds_attn_out_qsa, VK_NULL_HANDLE, pco);
                vk.cmd_barrier();
                if (q4d_on) q4d_group_batch(vk, {{&buf_h, 0, 2048u, l * Q4D_LSTRIDE + Q4D_ATTOUT, 2048u}}, B);
            } else {
                GemmPC pc_qkv{8192u, H, B, 16384u, H, 0, 0, 0};
                const uint32_t qkvr = H / (uint32_t)ggml_type_block_size(lw.attn_qkv.type) * (uint32_t)ggml_type_byte_size(lw.attn_qkv.type);
                GemmPC pc_z{4096u, H, B, 16384u, H, 0, 8192u * qkvr, 0};
                GemmPC pc_ab{64u, H, B, 16384u, H, 0, 0, 0};
                if (prec == 1 && g.ds_attn_qkv_i8 != VK_NULL_HANDLE) quant_x(ds_qx_hnorm, H);
                dispatch_gemm(lw.attn_qkv.type, false, g.ds_attn_qkv, g.ds_attn_qkv_i8, pc_qkv);
                dispatch_gemm(lw.attn_qkv.type, false, g.ds_q4_z, g.ds_q4_z_i8, pc_z);
                dispatch_gemm(lw.ssm_beta_alpha.type, false, g.ds_q4_ba, VK_NULL_HANDLE, pc_ab);
                vk.cmd_barrier();

                ConvBPC cpc{8192u, g.conv_w_off, g.conv_st_off, B, 16384u, 16384u};
                vk.cmd_dispatch(p_conv_b, vk.pipe_layout_fused, ds_conv1d, &cpc, sizeof(cpc), 8192u / 64u);
                vk.cmd_barrier();
                GdnBPC gpc{g.ssm_st_off, g.ssm_par_off, 8192u, 12288u, cfg.rms_eps, eng.ssm_a_is_neg_exp ? 1u : 0u, B, 16384u};
                vk.cmd_dispatch(p_gdn_pre, vk.pipe_layout_fused, ds_gdn_q4, &gpc, sizeof(gpc), 16, B, 1);
                vk.cmd_barrier();
                vk.cmd_dispatch(p_gdn_b, vk.pipe_layout_fused, ds_gdn_q4, &gpc, sizeof(gpc), 32, 128u / 64u, 1);
                vk.cmd_barrier();
                vk.cmd_dispatch(p_gdn_out, vk.pipe_layout_fused, ds_gdn_q4, &gpc, sizeof(gpc), 32, B, 1);
                vk.cmd_barrier();
                GemmPC pc_so{H, 4096u, B, H, 4096u, 0, 0, 0};
                if (prec == 1) quant_x(ds_qx_core, 4096u);
                dispatch_gemm(lw.ssm_out.type, false, g.ds_ssm_out, g.ds_ssm_out_i8, pc_so);
                vk.cmd_barrier();
                if (q4d_on) q4d_group_batch(vk, {{&buf_conv_out, 0, 16384u, l * Q4D_LSTRIDE + Q4D_CONVZ, 12352u},
                                                 {&buf_core_out, 0, 4096u, l * Q4D_LSTRIDE + Q4D_CORE, 4096u},
                                                 {&buf_h, 0, 2048u, l * Q4D_LSTRIDE + Q4D_ATTOUT, 2048u}}, B);
            }
        };
        auto record_moe_in = [&](uint32_t l) {
            const auto& lw = eng.layers[l];
            const auto& g  = lg[l];
            const bool shexp_i8 = prec != 0 && g.ds_shexp_swiglu_i8 != VK_NULL_HANDLE;
            if (shexp_i8) quant_x(ds_qx_hnorm, H);
            GemmPC pcr{257u, H, B, 257u, H, 0, g.router_w_off, 0};
            vk.cmd_dispatch(p_gf32, vk.pipe_layout, ds_router_mv, &pcr, sizeof(pcr), (257u + 63u) / 64u, (B + 31u) / 32u, 1);
            GemmPC pcsh{I, H, B, I, H, 0, 0, 0};
            if (shexp_i8) {
                GemmPC pq = pcsh; pq.pad = XQ_DS_OFF;
                VkPipeline p = (lw.ffn_gate_shexp.type == GgmlType::Q8_0) ? p_swi8_q8 : p_swi8_q4k;
                vk.cmd_dispatch(p, vk.pipe_layout_fused, g.ds_shexp_swiglu_i8, &pq, sizeof(pq), (I + 31u) / 32u, (B + 63u) / 64u, 1);
            } else {
                VkPipeline p_gsw = (lw.ffn_gate_shexp.type == GgmlType::Q8_0) ? p_gsw_q8 : p_gsw_q4k;
                vk.cmd_dispatch(p_gsw, vk.pipe_layout_fused, g.ds_shexp_swiglu, &pcsh, sizeof(pcsh), (I + 3u) / 4u, (B + 7u) / 8u, 1);
            }
            vk.cmd_barrier();
            RoutPC rpc{g.exp_map_off, K_use, moe_cpu_thr, REC_OFF};
            AddPC spc{I, 2u};
            vk.cmd_dispatch(p_router, vk.pipe_layout_fused, ds_router, &rpc, sizeof(rpc), B, 1, 1);
            vk.cmd_dispatch(p_add,    vk.pipe_layout, ds_scale_sh, &spc, sizeof(spc), (I + 255u) / 256u, B, 1);
            vk.cmd_barrier();
            if (q4d_on) q4d_group_batch(vk, {{&buf_rlogits, 0, 257u, l * Q4D_LSTRIDE + Q4D_RLOG, 257u}}, B);
        };
        auto record_moe = [&](uint32_t l) {
            const auto& lw = eng.layers[l];
            const auto& g  = lg[l];
            GemmPC pcd{H, I, B, H, I, 0, 0, 0};
            if (q4_batch_fp32) {
                struct RExpPC { uint32_t M, K, slot_stride, rel_off, K_use; };
                RExpPC repc{I, H, g.slot_stride, g.up_rel_off, K_use};
                vk.cmd_dispatch(g.q4_pipe_rswi, vk.pipe_layout_fused, g.ds_routed_swiglu, &repc, sizeof(repc), (I + 3u) / 4u, K_use, B);
                dispatch_gemm(lw.ffn_down_shexp.type, false, g.ds_shexp_down, VK_NULL_HANDLE, pcd, true);
                vk.cmd_barrier();
                if (q4d_on) q4d_group_batch(vk, {{&buf_h, 0, 2048u, l * Q4D_LSTRIDE + Q4D_SHEXP, 2048u}}, B);
                RExpPC rdpc{H, I, g.slot_stride, g.down_rel_off, K_use};
                vk.cmd_dispatch(g.q4_pipe_rdown, vk.pipe_layout_fused, g.ds_routed_down, &rdpc, sizeof(rdpc), (H + 3u) / 4u, B, 1);
                vk.cmd_barrier();
                return;
            }
            uint32_t n_slots = lw.cache_slots;
            RExpBPC rswpc{I, H, g.slot_stride, g.up_rel_off, K_use, B, 0, 0};
            struct { uint32_t n_slots, K, K_use, B; } prpc{n_slots, H, K_use, B};
            vk.cmd_dispatch(p_moe_prep, vk.pipe_layout_fused, ds_moe_prep, &prpc, sizeof(prpc), n_slots + B, 1, 1);
            if (prec != 0 && g.ds_shexp_down_i8 != VK_NULL_HANDLE) quant_x(ds_qx_midsh, I, false);
            vk.cmd_barrier();
            vk.cmd_dispatch(g.q4_pipe_rswi_b, vk.pipe_layout_fused, g.ds_routed_swiglu_b, &rswpc, sizeof(rswpc), (I + 31u) / 32u, n_slots, (B + 31u) / 32u);
            dispatch_gemm(lw.ffn_down_shexp.type, false, g.ds_shexp_down, g.ds_shexp_down_i8, pcd, true);
            vk.cmd_barrier();
            if (q4d_on) q4d_group_batch(vk, {{&buf_h, 0, 2048u, l * Q4D_LSTRIDE + Q4D_SHEXP, 2048u}}, B);
            struct { uint32_t I, H, B; } qapc{I, H, B};
            vk.cmd_dispatch(p_moe_qact, vk.pipe_layout_fused, ds_moe_qact, &qapc, sizeof(qapc), B * 8u, 1, 1);
            vk.cmd_barrier();
            RExpBPC rdpc{H, I, g.slot_stride, g.down_rel_off, K_use, B, 0, 0};
            vk.cmd_dispatch(g.q4_pipe_rdown_b, vk.pipe_layout_fused, g.ds_routed_down_b, &rdpc, sizeof(rdpc), (H + 63u) / 64u, n_slots, (B + 31u) / 32u);
            vk.cmd_barrier();
            RedPC redpc{H, K_use};
            vk.cmd_dispatch(p_red_r, vk.pipe_layout, ds_reduce_routed, &redpc, sizeof(redpc), (H + 255u) / 256u, B, 1);
            vk.cmd_barrier();
        };
        auto record_logits = [&]() {
            vk.cmd_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            VkBufferCopy cp{(VkDeviceSize)(B - 1u) * 8192u * sizeof(float), 0, (VkDeviceSize)8192u * sizeof(float)};
            vk.vkCmdCopyBuffer(vk.cmd, buf_q4_R.buffer, buf_q4_R.buffer, 1, &cp);
            vk.cmd_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            HcNormPC npc{q4_head_norm_off, cfg.rms_eps, 8192u, 0u};
            vk.cmd_dispatch(p_hcn, vk.pipe_layout, ds_q4_hcn, &npc, sizeof(npc), 4);
            vk.cmd_barrier();
            HcDownSplitPC dsp{256u, 8192u, 0u, 8192u, 4u, 64u, 0u, 0u};
            vk.cmd_dispatch(p_hcds, vk.pipe_layout, ds_q4_down_head, &dsp, sizeof(dsp), 256u);
            vk.cmd_barrier();
            HcDownReducePC drp{256u, 4u, 256u, 0.25f, 256u, 0u, 0u, 0u};
            vk.cmd_dispatch(p_hcdr, vk.pipe_layout, ds_q4_reduce, &drp, sizeof(drp), 1u);
            vk.cmd_barrier();
            HcUpmixPC up{256u, 0u, 8192u, 2048u, 2048u, 256u, 0u, 0u};
            vk.cmd_dispatch(p_hcup, vk.pipe_layout_fused, ds_q4_up_head, &up, sizeof(up), 128u);
            vk.cmd_barrier();
            MatvecPC pclm{cfg.vocab_size, H, 0, 1.0f, 0};
            vk.cmd_dispatch(vk.pipelines.at((uint32_t)eng.output_weight.type), vk.pipe_layout, ds_lm_head, &pclm, sizeof(pclm), (cfg.vocab_size + 3u) / 4u);
        };
        auto read_logits = [&]() {
            out_logits->resize(cfg.vocab_size);
            std::memcpy(out_logits->data(), vk.buf_y.mapped, cfg.vocab_size * sizeof(float));
        };
        auto ensure_kv = [&](uint32_t end_pos, uint32_t valid_tokens) {
            if (end_pos <= kv_cap || kv_cap >= graph_max_ctx) return;
            uint32_t next_cap = kv_cap;
            while (next_cap < end_pos && next_cap < graph_max_ctx) next_cap = std::min(graph_max_ctx, next_cap * 2u);
            grow_kv_cache(eng, next_cap, valid_tokens);
        };

        const TensorInfo& ple_t = eng.per_layer_embd_cpu;
        std::vector<uint32_t> ple_r(toks.size() * 16u);
        for (size_t i = 0; i < toks.size(); ++i) {
            auto prev = [&](size_t s) -> int64_t {
                if (pos0 + i < s) return -1;
                const size_t tp = pos0 + i - s;
                return tp < pos0 ? (tp < q4_hist.size() ? q4_hist[tp] : -1) : toks[tp - pos0];
            };
            ple_rows(cfg, toks[i], prev(1), prev(2), ple_r.data() + i * 16u);
        }
        // prefetch PLE rows on a side thread, at most PLE_AHEAD tokens past the staged ones
        constexpr size_t PLE_AHEAD = 4096;
        std::atomic<size_t> ple_staged{0};
        std::atomic<bool> ple_quit{false};
        struct JoinOnExit { std::thread t; std::atomic<bool>& q; ~JoinOnExit() { q = true; if (t.joinable()) t.join(); } }
        ple_pf{std::thread([&]() {
            for (size_t i = 0; i < toks.size() && !ple_quit; ) {
                if (i >= ple_staged.load() + PLE_AHEAD) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); continue; }
                const size_t e = std::min(toks.size(), i + 256u);
                prefetch_rows(ple_t, ple_r.data() + i * 16u, (e - i) * 16u);
                i = e;
            }
        }), ple_quit};
        auto stage_tokens = [&](size_t off, uint32_t len, float* rep_dst, float* ple_dst) {
            for (uint32_t b = 0; b < len; ++b) {
                alignas(32) float emb[2048];
                dequantize_row(eng.token_embd_cpu.type,
                               eng.token_embd_cpu.data + (size_t)toks[off + b] * eng.token_embd_cpu.row_bytes(),
                               emb, H);
                for (uint32_t s = 0; s < 4u; ++s)
                    std::memcpy(rep_dst + (size_t)b * 8192u + s * H, emb, H * sizeof(float));
                const uint32_t* rows = ple_r.data() + (off + b) * 16u;
                for (int hh = 0; hh < 16; ++hh)
                    dequantize_row(ple_t.type, ple_t.data + (size_t)rows[hh] * ple_t.row_bytes(), ple_dst + (size_t)b * 2048u + hh * 128u, 128);
            }
            ple_staged = off + len;
            q4_hist.insert(q4_hist.end(), toks.begin() + off, toks.begin() + off + len);
        };

        std::vector<float> rep((size_t)Q4_PREFILL_B * 8192u);
        const size_t n = toks.size();
        ensure_kv(pos0 + (uint32_t)n, pos0);
        const bool pipelined = !q4d_on && !route_forcing && !getenv("QWENVK_Q4_NOPIPE") && (moe_cpu_thr < 1.0f || eng.track_exp_freq) && n >= PIPE_MIN_TOKENS;
        const size_t nc = (n + Q4_PREFILL_B - 1) / Q4_PREFILL_B;
        if (!pipelined) {
            for (size_t c = 0; c < nc; ++c) {
                const size_t off = c * Q4_PREFILL_B;
                B = (uint32_t)std::min<size_t>(Q4_PREFILL_B, n - off);
                cur_pos = pos0 + (uint32_t)off;
                q4_route_pos0 = cur_pos;
                const bool logits = out_logits && off + B == n;
                if (B == 1u) {
                    forward_token_q4(eng, toks[off], cur_pos, logits ? out_logits : nullptr);
                    continue;
                }
                ensure_kv(cur_pos + B, cur_pos);
                stage_tokens(off, B, rep.data(), (float*)buf_q4_pleemb.mapped);

                vk.begin_batch();
                vk.cmd_copy_staged(buf_q4_R, 0, rep.data(), (size_t)B * 8192u * sizeof(float));
                vk.cmd_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
                for (uint32_t l = 0; l < cfg.n_layers; ++l) {
                    const auto& g = lg[l];
                    if (g.skip_layer) continue;
                    if ((int32_t)l == cfg.ple_layer) record_ple(0);
                    hc_mix_b(g.q4_hc_attn_norm_off, g.ds_q4_down_a, g.ds_q4_up_ab, 260u,
                             l * Q4D_LSTRIDE + Q4D_XN_A, l * Q4D_LSTRIDE + Q4D_LO_A, l * Q4D_LSTRIDE + Q4D_MIX_A);
                    record_attention(l);
                    hc_combine_b(l * Q4D_LSTRIDE + Q4D_COMB_A);
                    hc_mix_b(g.q4_hc_ffn_norm_off, g.ds_q4_down_f, g.ds_q4_up_fb, 260u,
                             l * Q4D_LSTRIDE + Q4D_XN_F, l * Q4D_LSTRIDE + Q4D_LO_F, l * Q4D_LSTRIDE + Q4D_MIX_F);
                    record_moe_in(l);
                    hyb_mid(eng, l, B);
                    record_moe(l);
                    hyb_end(eng, l, B);
                    if (q4d_on) q4d_group_batch(vk, {{&buf_h, 0, 2048u, l * Q4D_LSTRIDE + Q4D_FFN, 2048u}}, B);
                    hc_combine_b(l * Q4D_LSTRIDE + Q4D_COMB_F);
                }
                if (logits) record_logits();
                vk.submit_batch();
                vk.wait_batch();
                if (q4d_on && cur_pos >= q4d_from) {
                    float* base = (float*)buf_q4d.mapped;
                    const float* pemb = (const float*)buf_q4_pleemb.mapped;
                    const size_t old = q4d_frames.size();
                    q4d_frames.resize(old + (size_t)B * q4d_frame);
                    for (uint32_t b = 0; b < B; ++b) {
                        float* fr = base + (size_t)b * q4d_frame;
                        std::memcpy(fr + q4d_off_pleemb, pemb + (size_t)b * 2048u, 2048u * sizeof(float));
                        std::memcpy(fr + q4d_off_hcinit, rep.data() + (size_t)b * 8192u, 8192u * sizeof(float));
                        std::memcpy(q4d_frames.data() + old + (size_t)b * q4d_frame, fr, (size_t)q4d_frame * sizeof(float));
                    }
                    q4d_ntok += B;
                }
                if (logits) read_logits();
            }
            if (route_forcing) q4_route_phase = route_phase_prev;
            return;
        }

        uint32_t last_l = 0;
        for (uint32_t l = 0; l < cfg.n_layers; ++l) if (!lg[l].skip_layer) last_l = l;
        auto first_cpu_tok = [&](uint32_t l, bool logits, uint32_t len) { return l != last_l ? 0u : logits ? len - 1u : len; };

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
        const uint32_t hcm = std::thread::hardware_concurrency();
        prefill_pool.start(std::max(eng.n_threads, hcm > 2u ? hcm - 2u : 1u));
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
                try { run_cpu_experts(eng, prefill_pool, ln[z].job_l, (uint32_t)ln[z].len, ln[z].jobs, ln[z].toks,
                                      (const float*)buf_moe_rb[z].mapped, (float*)buf_cpu_add[z].mapped, false); }
                catch (...) { err = std::current_exception(); }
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
        auto xfer = [&](const VkBuf& src, VkDeviceSize soff, const VkBuf& dst, VkDeviceSize doff, VkDeviceSize bytes) {
            vk.cmd_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            VkBufferCopy cp{soff, doff, bytes};
            vk.vkCmdCopyBuffer(vk.cmd, src.buffer, dst.buffer, 1, &cp);
            vk.cmd_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        };
        int resident = -1;
        auto bind_lane = [&](int z) {
            B = (uint32_t)ln[z].len;
            cur_pos = pos0 + (uint32_t)ln[z].off;
            q4_route_pos0 = cur_pos;
            const VkDeviceSize rbytes = (VkDeviceSize)B * 8192u * sizeof(float);
            if (ln[z].fresh) xfer(buf_moe_rb[z], 0, buf_q4_R, 0, rbytes);
            else if (resident != z) xfer(buf_h_park[z], 0, buf_q4_R, 0, rbytes);
            resident = z;
            ln[z].fresh = false;
            if (!ln[z].pending) return;
            HcCombinePC cp{256u, 8192u, 2048u, 260u};
            vk.cmd_dispatch(p_hcomb, vk.pipe_layout, ds_q4_comb_cpu_l[z], &cp, sizeof(cp), 8, B, 1);
            vk.cmd_barrier();
            ln[z].pending = false;
        };
        auto park_lane = [&](int z) {
            vk.cmd_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            VkBufferCopy c0{0, 0, (VkDeviceSize)B * 8192u * sizeof(float)};
            vk.vkCmdCopyBuffer(vk.cmd, buf_q4_R.buffer, buf_h_park[z].buffer, 1, &c0);
            VkBufferCopy c1{0, (VkDeviceSize)Q4_LOPARK_FLOATS * sizeof(float), (VkDeviceSize)B * 260u * sizeof(float)};
            vk.vkCmdCopyBuffer(vk.cmd, buf_q4_lo.buffer, buf_h_park[z].buffer, 1, &c1);
            vk.cmd_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        };
        auto record_step = [&](int z, uint32_t l) {
            const auto& g = lg[l];
            if ((int32_t)l == cfg.ple_layer) record_ple(z);
            hc_mix_b(g.q4_hc_attn_norm_off, g.ds_q4_down_a, g.ds_q4_up_ab, 260u,
                     l * Q4D_LSTRIDE + Q4D_XN_A, l * Q4D_LSTRIDE + Q4D_LO_A, l * Q4D_LSTRIDE + Q4D_MIX_A);
            record_attention(l);
            hc_combine_b(l * Q4D_LSTRIDE + Q4D_COMB_A);
            hc_mix_b(g.q4_hc_ffn_norm_off, g.ds_q4_down_f, g.ds_q4_up_fb, 260u,
                     l * Q4D_LSTRIDE + Q4D_XN_F, l * Q4D_LSTRIDE + Q4D_LO_F, l * Q4D_LSTRIDE + Q4D_MIX_F);
            record_moe_in(l);
            hyb_readback(eng, B, z);
            record_moe(l);
            hc_combine_b(l * Q4D_LSTRIDE + Q4D_COMB_F);
            park_lane(z);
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
            hyb_collect(eng, st.l, (uint32_t)a.len, st.z, first_cpu_tok(st.l, a.logits, (uint32_t)a.len));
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
                a.off = next_c * (size_t)Q4_PREFILL_B;
                a.len = std::min<size_t>(Q4_PREFILL_B, n - a.off);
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
                    B = (uint32_t)a.len;
                    cur_pos = pos0 + (uint32_t)a.off;
                    stage_tokens(a.off, (uint32_t)a.len,
                                 (float*)buf_moe_rb[z].mapped,
                                 (float*)buf_q4_pleemb.mapped + (size_t)z * Q4_PREFILL_B * 2048u);
                }
                vk.begin_batch();
                bind_lane(z);
                record_step(z, l);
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
        if (route_forcing) q4_route_phase = route_phase_prev;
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
