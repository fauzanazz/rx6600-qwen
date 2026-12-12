#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <list>
#include <string>
#include <thread>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <immintrin.h>

#include "gguf.hpp"
#include "quants.hpp"
#include "vk_backend.hpp"

namespace q35 {

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus(float x) { return (x > 20.0f) ? x : std::log1p(std::exp(x)); }

inline void rms_norm(float* out, const float* x, const float* w, uint32_t n, float eps, bool zero_centered = false) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / (float)n + eps);
    if (zero_centered) {
        for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * inv * (1.0f + w[i]);
    } else {
        for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
    }
}

struct GpuTensor {
    VkBuf buf;
    GgmlType type = GgmlType::F32;
    uint32_t M = 0;
    uint32_t K = 0;
};

struct ExpertCacheSlot {
    int32_t expert_id = -1;
    uint64_t last_use = 0;
    size_t gate_off = 0;
    size_t up_off = 0;
    size_t down_off = 0;
};

struct LayerWeights {
    bool is_full_attn = false;
    const float* attn_norm = nullptr;
    const float* post_attn_norm = nullptr;

    GpuTensor attn_q, attn_k, attn_v, attn_output;
    const float* attn_q_norm = nullptr;
    const float* attn_k_norm = nullptr;

    GpuTensor attn_qkv, attn_gate, ssm_out;
    const float* ssm_alpha = nullptr;
    const float* ssm_beta  = nullptr;
    const float* ssm_conv1d = nullptr;
    const float* ssm_a = nullptr;
    const float* ssm_dt_bias = nullptr;
    const float* ssm_norm = nullptr;

    const float* ffn_gate_inp = nullptr;
    const float* ffn_gate_inp_shexp = nullptr;
    GpuTensor ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;

    TensorInfo gate_exps_cpu;
    TensorInfo up_exps_cpu;
    TensorInfo down_exps_cpu;
    size_t gate_exp_bytes = 0;
    size_t up_exp_bytes = 0;
    size_t down_exp_bytes = 0;

    VkBuf exp_cache_buf;
    uint32_t cache_slots = 0;
    std::vector<ExpertCacheSlot> slots;
    std::unordered_map<int32_t, uint32_t> exp_to_slot;
    GpuTensor ssm_beta_alpha;
    GpuTensor hc_attn_down_inject, hc_attn_up, hc_ffn_down_inject, hc_ffn_up;
    const float* hc_attn_norm = nullptr;
    const float* hc_ffn_norm = nullptr;
    GpuTensor index_q_proj, index_k_proj;
    const float* index_q_norm = nullptr;
    const float* index_k_norm = nullptr;
    GpuTensor ple_key, ple_value;
    const float* ple_norm_key = nullptr;
    const float* ple_norm_query = nullptr;
    const float* ple_norm_conv = nullptr;
    std::vector<float> ple_conv1d_f32;
};

struct LayerState {
    std::vector<float> k_cache;
    std::vector<float> v_cache;

    std::vector<float> conv_state;
    std::vector<float> ssm_state;
};

struct ThreadPool {
    static constexpr auto kSpin = std::chrono::milliseconds(3);
    std::vector<std::thread> workers;
    std::mutex mtx;
    std::condition_variable cv_work;
    std::function<void(size_t)> fn;
    size_t count = 0;
    std::atomic<size_t> next{0}, done{0};
    std::atomic<size_t> remaining{0};
    std::atomic<uint64_t> gen{0};
    std::atomic<int> sleepers{0};
    std::atomic<bool> stop{false};

    void run_tasks() {
        for (size_t idx; (idx = next.fetch_add(1, std::memory_order_relaxed)) < count;) { fn(idx); done.fetch_add(1); }
    }
    void start(uint32_t n) {
        if (!workers.empty()) return;
        for (uint32_t i = 0; i < n; ++i) {
            workers.emplace_back([this]() {
                uint64_t my_gen = 0;
                while (true) {
                    auto t0 = std::chrono::steady_clock::now();
                    for (uint32_t it = 1; gen.load() == my_gen && !stop.load(); ++it) {
                        _mm_pause();
                        if ((it & 1023u) == 0 && std::chrono::steady_clock::now() - t0 > kSpin) {
                            std::unique_lock<std::mutex> lk(mtx);
                            sleepers.fetch_add(1);
                            cv_work.wait(lk, [&]() { return stop.load() || gen.load() != my_gen; });
                            sleepers.fetch_sub(1);
                        }
                    }
                    if (stop.load()) return;
                    my_gen = gen.load();
                    run_tasks();
                    remaining.fetch_sub(1);
                }
            });
        }
    }
    void launch(size_t n, std::function<void(size_t)> f) {
        if (n == 0) return;
        while (remaining.load() != 0) _mm_pause();
        fn = std::move(f);
        count = n;
        next.store(0);
        done.store(0);
        remaining.store(workers.size());
        gen.fetch_add(1);
        if (sleepers.load() > 0) { std::lock_guard<std::mutex> lk(mtx); cv_work.notify_all(); }
    }
    void wait() {
        run_tasks();
        while (done.load() != count) _mm_pause();
    }
    ~ThreadPool() {
        { std::lock_guard<std::mutex> lk(mtx); stop.store(true); cv_work.notify_all(); }
        for (auto& w : workers) if (w.joinable()) w.join();
    }
};

struct Qwen35Engine {
    GgufFile gguf;
    VkBackend vk;
    ModelConfig cfg;
    uint32_t max_ctx = 4096;
    uint32_t n_threads = 8;
    ThreadPool pool;
    bool norm_zero_centered = false;
    bool ssm_a_is_neg_exp = true;

    const float* output_hc_norm = nullptr;
    GpuTensor output_hc_down, output_hc_up;
    TensorInfo per_layer_embd_cpu;
    TensorInfo token_embd_cpu;
    const float* output_norm = nullptr;
    GpuTensor output_weight;

    std::vector<LayerWeights> layers;
    std::vector<LayerState> states;

    uint32_t active_top_k = 0;
    bool gpu_only_experts = false;
    bool skip_cpu_state = false;
    bool track_exp_freq = false;
    std::vector<float> exp_freq;
    uint64_t reserve_vram_mb = 128;
    std::function<void(int32_t, uint32_t, std::vector<float>*)> custom_forward;
    std::function<void(const std::vector<int32_t>&, uint32_t, std::vector<float>*)> custom_prefill;
    std::function<void()> custom_reset;
    std::function<void(std::vector<uint8_t>&)> custom_save_state;
    std::function<void(const std::vector<uint8_t>&)> custom_restore_state;
    uint64_t cache_clock = 0;
    uint64_t exp_cache_hits = 0;
    uint64_t exp_cache_misses = 0;
    uint64_t exp_promotions = 0;
    double cpu_expert_ms = 0.0;
    double ms_lin = 0.0, ms_ful = 0.0, ms_moe = 0.0, ms_lm = 0.0;
    void load(const std::string& gguf_path, const std::string& shader_dir,
              uint64_t vram_limit_mb, uint32_t ctx_len, uint32_t threads) {
        max_ctx = ctx_len;
        n_threads = std::max(1u, threads);
        pool.start(n_threads);
        printf("[ENGINE] Opening GGUF: %s\n", gguf_path.c_str());
        gguf.open(gguf_path);
        cfg = gguf.cfg;
        printf("[ENGINE] Model: %u layers, hidden=%u, heads=%u/%u (dim=%u, rope=%u), experts=%u (top-%u), vocab=%u\n",
               cfg.n_layers, cfg.hidden_size, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.rope_dim,
               cfg.n_experts, cfg.n_experts_used, cfg.vocab_size);

        vk.init(shader_dir, vram_limit_mb);

        token_embd_cpu = gguf.req("token_embd.weight");
        if (!cfg.is_qwen4()) {
            output_norm = (const float*)gguf.req("output_norm.weight").data;
            double norm_mean = 0.0;
            for (uint32_t i = 0; i < cfg.hidden_size; ++i) norm_mean += output_norm[i];
            norm_mean /= cfg.hidden_size;
            norm_zero_centered = (std::abs(norm_mean) < 0.35);
            printf("[ENGINE] output_norm mean=%.4f -> zero_centered=%s\n",
                   norm_mean, norm_zero_centered ? "true (1+w)" : "false (w)");
        } else {
            output_hc_norm = (const float*)gguf.req("output_hc_norm.weight").data;
            output_hc_down = upload_tensor("output_hc_down.weight");
            output_hc_up   = upload_tensor("output_hc_up.weight");
            per_layer_embd_cpu = gguf.req("per_layer_token_embd.weight");
            printf("[ENGINE] qwen4exp: HC head mixer, PLE layer %d, no output_norm\n", cfg.ple_layer);
        }

        output_weight = upload_tensor("output.weight");

        layers.resize(cfg.n_layers);
        states.resize(cfg.n_layers);

        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            std::string p = "blk." + std::to_string(l) + ".";
            auto& lw = layers[l];
            auto& st = states[l];
            if (cfg.is_qwen4()) {
                lw.is_full_attn = cfg.recurrent_layers.empty() ? ((l + 1) % cfg.full_attn_interval == 0)
                                                               : !cfg.recurrent_layers[l];
                lw.hc_attn_norm = (const float*)gguf.req(p + "hc_attn_norm.weight").data;
                lw.hc_ffn_norm  = (const float*)gguf.req(p + "hc_ffn_norm.weight").data;
                lw.hc_attn_down_inject = upload_tensor(p + "hc_attn_down_inject.weight");
                lw.hc_attn_up          = upload_tensor(p + "hc_attn_up.weight");
                lw.hc_ffn_down_inject  = upload_tensor(p + "hc_ffn_down_inject.weight");
                lw.hc_ffn_up           = upload_tensor(p + "hc_ffn_up.weight");
            } else {
                lw.is_full_attn = ((l + 1) % cfg.full_attn_interval == 0);
                lw.attn_norm      = (const float*)gguf.req(p + "attn_norm.weight").data;
                lw.post_attn_norm = (const float*)gguf.req(p + "post_attention_norm.weight").data;
            }

            if (lw.is_full_attn) {
                lw.attn_q      = upload_tensor(p + "attn_q.weight");
                lw.attn_k      = upload_tensor(p + "attn_k.weight");
                lw.attn_v      = upload_tensor(p + "attn_v.weight");
                lw.attn_output = upload_tensor(p + "attn_output.weight");
                lw.attn_q_norm = (const float*)gguf.req(p + "attn_q_norm.weight").data;
                lw.attn_k_norm = (const float*)gguf.req(p + "attn_k_norm.weight").data;
                if (cfg.is_qwen4()) {
                    lw.index_q_proj = upload_tensor(p + "indexer.q_proj.weight");
                    lw.index_k_proj = upload_tensor(p + "indexer.k_proj.weight");
                    lw.index_q_norm = (const float*)gguf.req(p + "indexer.q_norm.weight").data;
                    lw.index_k_norm = (const float*)gguf.req(p + "indexer.k_norm.weight").data;
                }
                if (!skip_cpu_state) {
                    st.k_cache.assign((size_t)max_ctx * cfg.n_kv_heads * cfg.head_dim, 0.0f);
                    st.v_cache.assign((size_t)max_ctx * cfg.n_kv_heads * cfg.head_dim, 0.0f);
                }
            } else if (cfg.is_qwen4()) {
                lw.attn_qkv       = upload_tensor(p + "attn_qkv_gate.weight");
                lw.ssm_beta_alpha = upload_tensor(p + "ssm_beta_alpha.weight");
                lw.ssm_out        = upload_tensor(p + "ssm_out.weight");
                lw.ssm_conv1d     = (const float*)gguf.req(p + "ssm_conv1d.weight").data;
                lw.ssm_a          = (const float*)gguf.req(p + "ssm_a").data;
                lw.ssm_dt_bias    = (const float*)gguf.req(p + "ssm_dt.bias").data;
                lw.ssm_norm       = (const float*)gguf.req(p + "ssm_norm.weight").data;
                if (l == 0) {
                    ssm_a_is_neg_exp = (lw.ssm_a[0] < 0.0f);
                    printf("[ENGINE] blk.0.ssm_a[0]=%.4f -> ssm_a_is_neg_exp=%s\n",
                           lw.ssm_a[0], ssm_a_is_neg_exp ? "true" : "false");
                }
                if (!skip_cpu_state) {
                    uint32_t conv_dim = cfg.ssm_group_count * cfg.ssm_state_size * 2 + cfg.ssm_inner_size;
                    st.conv_state.assign((size_t)(cfg.ssm_conv_kernel - 1) * conv_dim, 0.0f);
                    st.ssm_state.assign((size_t)cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size, 0.0f);
                }
                if ((int32_t)l == cfg.ple_layer) {
                    lw.ple_key        = upload_tensor(p + "ple_key.weight");
                    lw.ple_value      = upload_tensor(p + "ple_value.weight");
                    lw.ple_norm_key   = (const float*)gguf.req(p + "ple_norm_key.weight").data;
                    lw.ple_norm_query = (const float*)gguf.req(p + "ple_norm_query.weight").data;
                    lw.ple_norm_conv  = (const float*)gguf.req(p + "ple_norm_conv.weight").data;
                    const auto& ct = gguf.req(p + "ple_conv1d.weight");
                    size_t nc = (size_t)ct.dims[0] * ct.dims[1];
                    lw.ple_conv1d_f32.resize(nc);
                    if (ct.type == GgmlType::F16) {
                        const uint16_t* src = (const uint16_t*)ct.data;
                        for (size_t z = 0; z < nc; ++z) lw.ple_conv1d_f32[z] = fp16_to_fp32(src[z]);
                    } else {
                        std::memcpy(lw.ple_conv1d_f32.data(), ct.data, nc * sizeof(float));
                    }
                }
            } else {
                lw.attn_qkv    = upload_tensor(p + "attn_qkv.weight");
                lw.attn_gate   = upload_tensor(p + "attn_gate.weight");
                lw.ssm_out     = upload_tensor(p + "ssm_out.weight");
                lw.ssm_alpha   = (const float*)gguf.req(p + "ssm_alpha.weight").data;
                lw.ssm_beta    = (const float*)gguf.req(p + "ssm_beta.weight").data;
                lw.ssm_conv1d  = (const float*)gguf.req(p + "ssm_conv1d.weight").data;
                lw.ssm_a       = (const float*)gguf.req(p + "ssm_a").data;
                lw.ssm_dt_bias = (const float*)gguf.req(p + "ssm_dt.bias").data;
                lw.ssm_norm    = (const float*)gguf.req(p + "ssm_norm.weight").data;
                if (l == 0) {
                    ssm_a_is_neg_exp = (lw.ssm_a[0] < 0.0f);
                    printf("[ENGINE] blk.0.ssm_a[0]=%.4f -> ssm_a_is_neg_exp=%s\n",
                           lw.ssm_a[0], ssm_a_is_neg_exp ? "true" : "false");
                }
                if (!skip_cpu_state) {
                    uint32_t conv_dim = cfg.ssm_group_count * cfg.ssm_state_size * 2 + cfg.ssm_inner_size;
                    st.conv_state.assign((size_t)(cfg.ssm_conv_kernel - 1) * conv_dim, 0.0f);
                    st.ssm_state.assign((size_t)cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size, 0.0f);
                }
            }

            lw.ffn_gate_inp       = (const float*)gguf.req(p + "ffn_gate_inp.weight").data;
            lw.ffn_gate_inp_shexp = (const float*)gguf.req(p + "ffn_gate_inp_shexp.weight").data;
            lw.ffn_gate_shexp     = upload_tensor(p + "ffn_gate_shexp.weight");
            lw.ffn_up_shexp       = upload_tensor(p + "ffn_up_shexp.weight");
            lw.ffn_down_shexp     = upload_tensor(p + "ffn_down_shexp.weight");

            lw.gate_exps_cpu = gguf.req(p + "ffn_gate_exps.weight");
            lw.up_exps_cpu   = gguf.req(p + "ffn_up_exps.weight");
            lw.down_exps_cpu = gguf.req(p + "ffn_down_exps.weight");
            lw.gate_exp_bytes = lw.gate_exps_cpu.row_bytes() * lw.gate_exps_cpu.dims[1];
            lw.up_exp_bytes   = lw.up_exps_cpu.row_bytes()   * lw.up_exps_cpu.dims[1];
            lw.down_exp_bytes = lw.down_exps_cpu.row_bytes() * lw.down_exps_cpu.dims[1];
        }

        std::vector<size_t> layer_slot_bytes(cfg.n_layers, 0);
        size_t slot_bytes = 0, sum_slot_bytes = 0;
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            layer_slot_bytes[l] = align16(layers[l].gate_exp_bytes) + align16(layers[l].up_exp_bytes) + align16(layers[l].down_exp_bytes);
            slot_bytes = std::max(slot_bytes, layer_slot_bytes[l]);
            sum_slot_bytes += layer_slot_bytes[l];
        }
        uint64_t res_bytes = reserve_vram_mb * 1024ULL * 1024ULL;
        VkDeviceSize avail = (vk.vram_limit_bytes > vk.vram_allocated + res_bytes)
            ? (vk.vram_limit_bytes - vk.vram_allocated - res_bytes) : 0;
        uint32_t slots_per_layer = cfg.is_qwen4()
            ? (uint32_t)std::min<uint64_t>(cfg.n_experts, sum_slot_bytes ? avail / sum_slot_bytes : 0)
            : (uint32_t)std::min<uint64_t>(cfg.n_experts, avail / (cfg.n_layers * slot_bytes));
        printf("[ENGINE] GPU Expert Cache: %u slots/layer (%u/%u experts cached = %.1f%%), %.1f MiB total\n",
               slots_per_layer, slots_per_layer, cfg.n_experts,
               100.0 * slots_per_layer / cfg.n_experts,
               (double)slots_per_layer * sum_slot_bytes / 1048576.0);

        if (slots_per_layer > 0) {
            for (uint32_t l = 0; l < cfg.n_layers; ++l) {
                auto& lw = layers[l];
                const size_t sb = cfg.is_qwen4() ? layer_slot_bytes[l] : slot_bytes;
                lw.cache_slots = slots_per_layer;
                lw.exp_cache_buf = vk.create_buffer((VkDeviceSize)slots_per_layer * sb,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
                lw.slots.resize(slots_per_layer);
                for (uint32_t s = 0; s < slots_per_layer; ++s) {
                    size_t base = (size_t)s * sb;
                    lw.slots[s].gate_off = base;
                    lw.slots[s].up_off   = base + align16(lw.gate_exp_bytes);
                    lw.slots[s].down_off = base + align16(lw.gate_exp_bytes) + align16(lw.up_exp_bytes);
                }
            }
        }

        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[ENGINE] Dense core + expert cache ready in %.2fs\n", load_s);
        vk.print_memory_budget();
    }

    void reset_state() {
        if (custom_reset) { custom_reset(); return; }
        for (auto& st : states) {
            std::fill(st.k_cache.begin(), st.k_cache.end(), 0.0f);
            std::fill(st.v_cache.begin(), st.v_cache.end(), 0.0f);
            std::fill(st.conv_state.begin(), st.conv_state.end(), 0.0f);
            std::fill(st.ssm_state.begin(), st.ssm_state.end(), 0.0f);
        }
    }

    bool run_gpu_self_test() {
        printf("[SELF-TEST] Verifying GPU shaders vs CPU reference across all quantized types...\n");
        std::vector<float> x(4096);
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin((float)i * 0.013f) * 0.25f;

        struct TestCase { const char* name; const GpuTensor* gpu; std::string tname; };
        std::vector<TestCase> cases = cfg.is_qwen4()
            ? std::vector<TestCase>{
                {"Q8_0 (blk.0.ssm_out)",      &layers[0].ssm_out,        "blk.0.ssm_out.weight"},
                {"Q6_K (blk.0.attn_qkv_gate)", &layers[0].attn_qkv,      "blk.0.attn_qkv_gate.weight"},
                {"Q8_0 (blk.0.ssm_beta_alpha)", &layers[0].ssm_beta_alpha, "blk.0.ssm_beta_alpha.weight"},
                {"Q8_0 (blk.3.attn_output)",  &layers[3].attn_output,    "blk.3.attn_output.weight"},
                {"Q8_0 (blk.3.attn_q)",       &layers[3].attn_q,         "blk.3.attn_q.weight"},
            }
            : std::vector<TestCase>{
                {"Q8_0 (blk.0.ssm_out)",      &layers[0].ssm_out,        "blk.0.ssm_out.weight"},
                {"IQ3_S (blk.0.attn_gate)",   &layers[0].attn_gate,      "blk.0.attn_gate.weight"},
                {"Q5_K (blk.0.attn_qkv)",     &layers[0].attn_qkv,       "blk.0.attn_qkv.weight"},
                {"Q4_K (blk.3.attn_output)",  &layers[3].attn_output,    "blk.3.attn_output.weight"},
                {"Q6_K (blk.3.attn_q)",       &layers[3].attn_q,         "blk.3.attn_q.weight"},
            };

        bool all_ok = true;
        for (const auto& tc : cases) {
            const auto& ti = gguf.req(tc.tname);
            uint32_t M = (uint32_t)ti.dims[1];
            uint32_t K = (uint32_t)ti.dims[0];
            uint32_t test_M = std::min(M, 128u);
            std::vector<float> y_gpu(test_M, 0.f), y_cpu(test_M, 0.f);

            vk.matvec(tc.gpu->type, tc.gpu->buf, 0, x.data(), y_gpu.data(), test_M, K);
            size_t rb = ti.row_bytes();
            for (uint32_t r = 0; r < test_M; ++r) {
                y_cpu[r] = vec_dot(ti.type, ti.data + r * rb, x.data(), K);
            }

            double max_err = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
            for (uint32_t r = 0; r < test_M; ++r) {
                max_err = std::max(max_err, (double)std::abs(y_gpu[r] - y_cpu[r]));
                dot += (double)y_gpu[r] * y_cpu[r];
                na  += (double)y_gpu[r] * y_gpu[r];
                nb  += (double)y_cpu[r] * y_cpu[r];
            }
            double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
            bool ok = (cos_sim > 0.99999 && max_err < 1e-3);
            printf("  %-26s: cos=%.7f  max_abs_err=%.2e  [%s]\n",
                   tc.name, cos_sim, max_err, ok ? "PASS" : "FAIL");
            all_ok &= ok;
        }
        return all_ok;
    }

    void save_recurrent_state(std::vector<uint8_t>& out) {
        if (custom_save_state) custom_save_state(out);
    }
    void restore_recurrent_state(const std::vector<uint8_t>& in) {
        if (custom_restore_state) custom_restore_state(in);
    }
    bool has_prefix_cache_support() const { return (bool)custom_save_state && (bool)custom_restore_state; }

    void forward_prefill(const std::vector<int32_t>& toks, uint32_t pos0, std::vector<float>* out_logits) {
        if (toks.empty()) return;
        if (custom_prefill) { custom_prefill(toks, pos0, out_logits); return; }
        for (size_t i = 0; i < toks.size(); ++i) {
            bool need = (out_logits != nullptr) && (i + 1 == toks.size());
            forward_token(toks[i], pos0 + (uint32_t)i, need ? out_logits : nullptr);
        }
    }
    void forward_token(int32_t token_id, uint32_t pos, std::vector<float>* out_logits) {
        if (custom_forward) { custom_forward(token_id, pos, out_logits); return; }
        const uint32_t H = cfg.hidden_size;
        std::vector<float> h(H), h_norm(H), attn_out(H), moe_out(H);

        dequantize_row(token_embd_cpu.type,
                       token_embd_cpu.data + (size_t)token_id * token_embd_cpu.row_bytes(),
                       h.data(), H);

        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            auto& lw = layers[l];
            auto& st = states[l];

            rms_norm(h_norm.data(), h.data(), lw.attn_norm, H, cfg.rms_eps, norm_zero_centered);

            auto ta0 = std::chrono::steady_clock::now();
            if (lw.is_full_attn) {
                run_full_attention(lw, st, h_norm.data(), pos, attn_out.data());
                ms_ful += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
            } else {
                run_linear_attention(lw, st, h_norm.data(), attn_out.data());
                ms_lin += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
            }
            for (uint32_t i = 0; i < H; ++i) h[i] += attn_out[i];

            rms_norm(h_norm.data(), h.data(), lw.post_attn_norm, H, cfg.rms_eps, norm_zero_centered);
            auto tm0 = std::chrono::steady_clock::now();
            run_moe(l, lw, h_norm.data(), moe_out.data());
            ms_moe += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
            for (uint32_t i = 0; i < H; ++i) h[i] += moe_out[i];
        }

        if (out_logits) {
            rms_norm(h_norm.data(), h.data(), output_norm, H, cfg.rms_eps, norm_zero_centered);
            out_logits->resize(cfg.vocab_size);
            vk.matvec(output_weight.type, output_weight.buf, 0,
                      h_norm.data(), out_logits->data(), cfg.vocab_size, H);
        }
    }

private:
    static size_t align16(size_t n) { return (n + 15) & ~15ULL; }

    GpuTensor upload_tensor(const std::string& name) {
        const auto& ti = gguf.req(name);
        GpuTensor gt;
        gt.type = ti.type;
        gt.K = (uint32_t)ti.dims[0];
        gt.M = (uint32_t)ti.dims[1];
        gt.buf = vk.upload_device_buffer(ti.data, ti.total_bytes());
        return gt;
    }

    void run_full_attention(const LayerWeights& lw, LayerState& st, const float* x, uint32_t pos, float* out) {
        const uint32_t H = cfg.hidden_size;
        const uint32_t n_heads = cfg.n_heads;
        const uint32_t n_kv = cfg.n_kv_heads;
        const uint32_t hd = cfg.head_dim;
        const uint32_t rdim = cfg.rope_dim;
        const uint32_t group = n_heads / n_kv;

        const uint32_t q_m = lw.attn_q.M, k_m = lw.attn_k.M, v_m = lw.attn_v.M;
        const size_t q_off = 0;
        const size_t k_off = VkBackend::align256(q_m * sizeof(float));
        const size_t v_off = k_off + VkBackend::align256(k_m * sizeof(float));
        std::memcpy(vk.buf_x.mapped, x, H * sizeof(float));
        vk.begin_batch();
        vk.cmd_matvec(lw.attn_q.type, lw.attn_q.buf, 0, vk.buf_x, 0, vk.buf_y, q_off, q_m, H);
        vk.cmd_matvec(lw.attn_k.type, lw.attn_k.buf, 0, vk.buf_x, 0, vk.buf_y, k_off, k_m, H);
        vk.cmd_matvec(lw.attn_v.type, lw.attn_v.buf, 0, vk.buf_x, 0, vk.buf_y, v_off, v_m, H);
        vk.submit_batch();
        vk.wait_batch();
        const float* q_all = (const float*)((const uint8_t*)vk.buf_y.mapped + q_off);
        std::vector<float> k_cur(k_m), v_cur(v_m);
        std::memcpy(k_cur.data(), (const uint8_t*)vk.buf_y.mapped + k_off, k_m * sizeof(float));
        std::memcpy(v_cur.data(), (const uint8_t*)vk.buf_y.mapped + v_off, v_m * sizeof(float));
        std::vector<float> q(n_heads * hd), gate(n_heads * hd);
        for (uint32_t h = 0; h < n_heads; ++h) {
            const float* src = q_all + h * hd * 2;
            rms_norm(q.data() + h * hd, src, lw.attn_q_norm, hd, cfg.rms_eps, norm_zero_centered);
            std::memcpy(gate.data() + h * hd, src + hd, hd * sizeof(float));
            apply_partial_rope(q.data() + h * hd, pos, rdim, cfg.rope_theta);
        }
        for (uint32_t h = 0; h < n_kv; ++h) {
            rms_norm(k_cur.data() + h * hd, k_cur.data() + h * hd, lw.attn_k_norm, hd, cfg.rms_eps, norm_zero_centered);
            apply_partial_rope(k_cur.data() + h * hd, pos, rdim, cfg.rope_theta);
        }

        uint32_t p = pos % max_ctx;
        std::memcpy(st.k_cache.data() + (size_t)p * n_kv * hd, k_cur.data(), n_kv * hd * sizeof(float));
        std::memcpy(st.v_cache.data() + (size_t)p * n_kv * hd, v_cur.data(), n_kv * hd * sizeof(float));

        uint32_t seq_len = std::min(pos + 1, max_ctx);
        float scale = 1.0f / std::sqrt((float)hd);
        std::vector<float> attn_res(n_heads * hd, 0.0f);
        std::vector<float> scores(seq_len);

        for (uint32_t h = 0; h < n_heads; ++h) {
            uint32_t kvh = h / group;
            const float* qh = q.data() + h * hd;
            float max_s = -1e30f;
            for (uint32_t t = 0; t < seq_len; ++t) {
                const float* kt = st.k_cache.data() + ((size_t)t * n_kv + kvh) * hd;
                float s = vec_dot(GgmlType::F32, (const uint8_t*)kt, qh, hd) * scale;
                scores[t] = s;
                if (s > max_s) max_s = s;
            }
            float sum_e = 0.0f;
            for (uint32_t t = 0; t < seq_len; ++t) {
                scores[t] = std::exp(scores[t] - max_s);
                sum_e += scores[t];
            }
            float inv_e = 1.0f / sum_e;
            float* oh = attn_res.data() + h * hd;
            for (uint32_t t = 0; t < seq_len; ++t) {
                float w = scores[t] * inv_e;
                const float* vt = st.v_cache.data() + ((size_t)t * n_kv + kvh) * hd;
                for (uint32_t d = 0; d < hd; ++d) oh[d] += w * vt[d];
            }
            const float* gh = gate.data() + h * hd;
            for (uint32_t d = 0; d < hd; ++d) oh[d] *= sigmoid(gh[d]);
        }

        vk.matvec(lw.attn_output.type, lw.attn_output.buf, 0, attn_res.data(), out, H, n_heads * hd);
    }

    static void apply_partial_rope(float* v, uint32_t pos, uint32_t rdim, float theta) {
        uint32_t half = rdim / 2;
        for (uint32_t i = 0; i < half; ++i) {
            float freq = 1.0f / std::pow(theta, (float)(2 * i) / (float)rdim);
            float ang = (float)pos * freq;
            float c = std::cos(ang), s = std::sin(ang);
            float x0 = v[i], x1 = v[i + half];
            v[i]        = x0 * c - x1 * s;
            v[i + half] = x1 * c + x0 * s;
        }
    }

    void run_linear_attention(const LayerWeights& lw, LayerState& st, const float* x, float* out) {
        const uint32_t H = cfg.hidden_size;
        const uint32_t nk = cfg.ssm_group_count;
        const uint32_t nv = cfg.ssm_time_step_rank;
        const uint32_t dk = cfg.ssm_state_size;
        const uint32_t dv = cfg.ssm_state_size;
        const uint32_t kdim = nk * dk;
        const uint32_t vdim = nv * dv;
        const uint32_t cdim = 2 * kdim + vdim;
        const uint32_t ck = cfg.ssm_conv_kernel;

        const size_t qkv_off = 0;
        const size_t z_off   = VkBackend::align256(cdim * sizeof(float));
        std::memcpy(vk.buf_x.mapped, x, H * sizeof(float));
        vk.begin_batch();
        vk.cmd_matvec(lw.attn_qkv.type,  lw.attn_qkv.buf,  0, vk.buf_x, 0, vk.buf_y, qkv_off, cdim, H);
        vk.cmd_matvec(lw.attn_gate.type, lw.attn_gate.buf, 0, vk.buf_x, 0, vk.buf_y, z_off,   vdim, H);
        vk.submit_batch();

        float alpha[32], beta_raw[32];
        for (uint32_t i = 0; i < nv; ++i) {
            alpha[i]    = vec_dot(GgmlType::F32, (const uint8_t*)(lw.ssm_alpha + (size_t)i * H), x, H);
            beta_raw[i] = vec_dot(GgmlType::F32, (const uint8_t*)(lw.ssm_beta  + (size_t)i * H), x, H);
        }
        vk.wait_batch();
        const float* qkv = (const float*)((const uint8_t*)vk.buf_y.mapped + qkv_off);
        const float* z   = (const float*)((const uint8_t*)vk.buf_y.mapped + z_off);
        std::vector<float> conv_out(cdim);
        const uint32_t slen = ck - 1;
        for (uint32_t c = 0; c < cdim; ++c) {
            const float* w = lw.ssm_conv1d + (size_t)c * ck;
            float acc = 0.0f;
            for (uint32_t k = 0; k < slen; ++k) acc += w[k] * st.conv_state[(size_t)k * cdim + c];
            acc += w[slen] * qkv[c];
            conv_out[c] = silu(acc);
        }
        for (uint32_t k = 0; k + 1 < slen; ++k) {
            std::memcpy(st.conv_state.data() + (size_t)k * cdim,
                        st.conv_state.data() + (size_t)(k + 1) * cdim, cdim * sizeof(float));
        }
        std::memcpy(st.conv_state.data() + (size_t)(slen - 1) * cdim, qkv, cdim * sizeof(float));

        const float* Q = conv_out.data();
        const float* K = conv_out.data() + kdim;
        const float* V = conv_out.data() + 2 * kdim;

        std::vector<float> qn(kdim), kn(kdim);
        float q_scale = 1.0f / std::sqrt((float)dk);
        for (uint32_t h = 0; h < nk; ++h) {
            float sq = 0.f, sk = 0.f;
            for (uint32_t d = 0; d < dk; ++d) {
                sq += Q[h * dk + d] * Q[h * dk + d];
                sk += K[h * dk + d] * K[h * dk + d];
            }
            float iq = q_scale / std::sqrt(sq + 1e-6f);
            float ik = 1.0f / std::sqrt(sk + 1e-6f);
            for (uint32_t d = 0; d < dk; ++d) {
                qn[h * dk + d] = Q[h * dk + d] * iq;
                kn[h * dk + d] = K[h * dk + d] * ik;
            }
        }

        std::vector<float> core_out(vdim, 0.0f);
        pool.launch(nv, [&](size_t vh_idx) {
            uint32_t vh = (uint32_t)vh_idx;
            uint32_t kh = vh % nk;
            const float* qh = qn.data() + kh * dk;
            const float* khp = kn.data() + kh * dk;
            const float* vh_in = V + vh * dv;
            float* S = st.ssm_state.data() + (size_t)vh * dk * dv;

            float beta = sigmoid(beta_raw[vh]);
            float a_coeff = ssm_a_is_neg_exp ? lw.ssm_a[vh] : -std::exp(lw.ssm_a[vh]);
            float g = a_coeff * softplus(alpha[vh] + lw.ssm_dt_bias[vh]);
            float decay = std::exp(g);

            alignas(32) float kv_mem[128] = {};
            for (uint32_t i = 0; i < dk; ++i) {
                float* srow = S + i * dv;
                float ki = khp[i];
                for (uint32_t j = 0; j < dv; ++j) {
                    float sv = srow[j] * decay;
                    srow[j] = sv;
                    kv_mem[j] += sv * ki;
                }
            }
            alignas(32) float delta[128];
            for (uint32_t j = 0; j < dv; ++j) delta[j] = (vh_in[j] - kv_mem[j]) * beta;

            float* oh = core_out.data() + vh * dv;
            for (uint32_t i = 0; i < dk; ++i) {
                float* srow = S + i * dv;
                float ki = khp[i], qi = qh[i];
                for (uint32_t j = 0; j < dv; ++j) {
                    float sv = srow[j] + ki * delta[j];
                    srow[j] = sv;
                    oh[j] += sv * qi;
                }
            }

            float ss = 0.f;
            for (uint32_t j = 0; j < dv; ++j) ss += oh[j] * oh[j];
            float inv = 1.0f / std::sqrt(ss / (float)dv + cfg.rms_eps);
            const float* zh = z + vh * dv;
            for (uint32_t j = 0; j < dv; ++j) {
                oh[j] = lw.ssm_norm[j] * (oh[j] * inv) * silu(zh[j]);
            }
        });
        pool.wait();

        vk.matvec(lw.ssm_out.type, lw.ssm_out.buf, 0, core_out.data(), out, H, vdim);
    }

    void cpu_expert_ffn(const LayerWeights& lw, int32_t e, const float* x, float* out, float weight) {
        const uint32_t H = cfg.hidden_size;
        const uint32_t I = cfg.moe_inter;
        const uint8_t* gptr = lw.gate_exps_cpu.data + (size_t)e * lw.gate_exp_bytes;
        const uint8_t* uptr = lw.up_exps_cpu.data   + (size_t)e * lw.up_exp_bytes;
        const uint8_t* dptr = lw.down_exps_cpu.data + (size_t)e * lw.down_exp_bytes;
        size_t grb = lw.gate_exps_cpu.row_bytes();
        size_t urb = lw.up_exps_cpu.row_bytes();
        size_t drb = lw.down_exps_cpu.row_bytes();

        alignas(32) float act[512];
        for (uint32_t r = 0; r < I; ++r) {
            float gv = vec_dot(lw.gate_exps_cpu.type, gptr + r * grb, x, H);
            float uv = vec_dot(lw.up_exps_cpu.type,   uptr + r * urb, x, H);
            act[r] = silu(gv) * uv;
        }
        for (uint32_t r = 0; r < H; ++r) {
            out[r] += weight * vec_dot(lw.down_exps_cpu.type, dptr + r * drb, act, I);
        }
    }

    uint32_t promote_expert_to_gpu(LayerWeights& lw, int32_t e) {
        uint32_t best = 0;
        uint64_t best_ts = UINT64_MAX;
        for (uint32_t s = 0; s < lw.cache_slots; ++s) {
            if (lw.slots[s].expert_id < 0) { best = s; break; }
            if (lw.slots[s].last_use < best_ts) { best_ts = lw.slots[s].last_use; best = s; }
        }
        if (lw.slots[best].expert_id >= 0) lw.exp_to_slot.erase(lw.slots[best].expert_id);

        auto& sl = lw.slots[best];
        vk.upload_to_offset(lw.exp_cache_buf, sl.gate_off, lw.gate_exps_cpu.data + (size_t)e * lw.gate_exp_bytes, lw.gate_exp_bytes);
        vk.upload_to_offset(lw.exp_cache_buf, sl.up_off,   lw.up_exps_cpu.data   + (size_t)e * lw.up_exp_bytes,   lw.up_exp_bytes);
        vk.upload_to_offset(lw.exp_cache_buf, sl.down_off, lw.down_exps_cpu.data + (size_t)e * lw.down_exp_bytes, lw.down_exp_bytes);
        sl.expert_id = e;
        sl.last_use = ++cache_clock;
        lw.exp_to_slot[e] = best;
        exp_promotions++;
        return best;
    }

    void run_moe(uint32_t layer_idx, LayerWeights& lw, const float* x, float* out) {
        const uint32_t H = cfg.hidden_size;
        const uint32_t I = cfg.moe_inter;
        std::fill(out, out + H, 0.0f);

        float rlogits[256];
        float max_l = -1e30f;
        for (uint32_t e = 0; e < cfg.n_experts; ++e) {
            float v = vec_dot(GgmlType::F32, (const uint8_t*)(lw.ffn_gate_inp + (size_t)e * H), x, H);
            rlogits[e] = v;
            if (v > max_l) max_l = v;
        }
        float sum_e = 0.0f;
        for (uint32_t e = 0; e < cfg.n_experts; ++e) {
            rlogits[e] = std::exp(rlogits[e] - max_l);
            sum_e += rlogits[e];
        }
        for (uint32_t e = 0; e < cfg.n_experts; ++e) rlogits[e] /= sum_e;

        const uint32_t K_use = (active_top_k > 0 && active_top_k <= cfg.n_experts_used) ? active_top_k : cfg.n_experts_used;
        const bool filter_gpu = gpu_only_experts && lw.cache_slots >= K_use && lw.exp_to_slot.size() >= lw.cache_slots;
        std::pair<float, int32_t> topk[8];
        for (uint32_t k = 0; k < K_use; ++k) topk[k] = {-1.0f, -1};
        for (uint32_t e = 0; e < cfg.n_experts; ++e) {
            if (filter_gpu && !lw.exp_to_slot.count((int32_t)e)) continue;
            if (rlogits[e] > topk[K_use - 1].first) {
                topk[K_use - 1] = {rlogits[e], (int32_t)e};
                for (int k = (int)K_use - 1; k > 0 && topk[k].first > topk[k - 1].first; --k)
                    std::swap(topk[k], topk[k - 1]);
            }
        }
        float top_sum = 0.0f;
        for (uint32_t k = 0; k < K_use; ++k) top_sum += topk[k].first;
        if (top_sum > 0.0f) for (uint32_t k = 0; k < K_use; ++k) topk[k].first /= top_sum;
        if (track_exp_freq) {
            if (exp_freq.size() != (size_t)cfg.n_layers * cfg.n_experts)
                exp_freq.assign((size_t)cfg.n_layers * cfg.n_experts, 0.0f);
            for (uint32_t k = 0; k < K_use; ++k)
                if (topk[k].second >= 0) exp_freq[(size_t)layer_idx * cfg.n_experts + (uint32_t)topk[k].second] += topk[k].first;
        }
        std::vector<std::pair<uint32_t, float>> gpu_hits;
        std::vector<std::pair<int32_t, float>> cpu_misses;
        for (uint32_t k = 0; k < K_use; ++k) {
            int32_t e = topk[k].second;
            float w = topk[k].first;
            auto it = lw.exp_to_slot.find(e);
            if (it != lw.exp_to_slot.end()) {
                lw.slots[it->second].last_use = ++cache_clock;
                gpu_hits.push_back({it->second, w});
                exp_cache_hits++;
            } else {
                cpu_misses.push_back({e, w});
                exp_cache_misses++;
            }
        }

        float sh_scale = sigmoid(vec_dot(GgmlType::F32, (const uint8_t*)lw.ffn_gate_inp_shexp, x, H));
        std::memcpy(vk.buf_x.mapped, x, H * sizeof(float));
        const size_t mid_stride = VkBackend::align256(I * sizeof(float));
        const size_t y_stride   = VkBackend::align256(H * sizeof(float));
        const bool can_fused_sh  = (vk.fused_pipelines.count((uint32_t)lw.ffn_gate_shexp.type) > 0 &&
                                    lw.ffn_gate_shexp.type == lw.ffn_up_shexp.type);
        const bool can_fused_exp = (vk.fused_pipelines.count((uint32_t)lw.gate_exps_cpu.type) > 0 &&
                                    lw.gate_exps_cpu.type == lw.up_exps_cpu.type);

        vk.begin_batch();
        if (can_fused_sh) {
            vk.cmd_fused_swiglu(lw.ffn_gate_shexp.type,
                                lw.ffn_gate_shexp.buf, 0, lw.ffn_up_shexp.buf, 0,
                                vk.buf_x, 0, vk.buf_mid, 0, I, H);
        }
        if (can_fused_exp) {
            for (size_t gi = 0; gi < gpu_hits.size(); ++gi) {
                const auto& sl = lw.slots[gpu_hits[gi].first];
                vk.cmd_fused_swiglu(lw.gate_exps_cpu.type,
                                    lw.exp_cache_buf, (uint32_t)sl.gate_off,
                                    lw.exp_cache_buf, (uint32_t)sl.up_off,
                                    vk.buf_x, 0, vk.buf_mid, (gi + 1) * mid_stride, I, H);
            }
        }
        vk.cmd_barrier();
        if (can_fused_sh) {
            vk.cmd_matvec(lw.ffn_down_shexp.type, lw.ffn_down_shexp.buf, 0,
                          vk.buf_mid, 0, vk.buf_y, 0, H, I, sh_scale, false);
        }
        if (can_fused_exp) {
            for (size_t gi = 0; gi < gpu_hits.size(); ++gi) {
                const auto& sl = lw.slots[gpu_hits[gi].first];
                vk.cmd_matvec(lw.down_exps_cpu.type, lw.exp_cache_buf, (uint32_t)sl.down_off,
                              vk.buf_mid, (gi + 1) * mid_stride,
                              vk.buf_y, (gi + 1) * y_stride, H, I, gpu_hits[gi].second, false);
            }
        }
        if (lw.cache_slots > 0 && !cpu_misses.empty() && lw.exp_to_slot.size() < lw.cache_slots) {
            int32_t pe = cpu_misses[0].first;
            uint32_t best = 0;
            for (uint32_t s = 0; s < lw.cache_slots; ++s) {
                if (lw.slots[s].expert_id < 0) { best = s; break; }
            }
            auto& sl = lw.slots[best];
            vk.cmd_copy_staged(lw.exp_cache_buf, sl.gate_off, lw.gate_exps_cpu.data + (size_t)pe * lw.gate_exp_bytes, lw.gate_exp_bytes);
            vk.cmd_copy_staged(lw.exp_cache_buf, sl.up_off,   lw.up_exps_cpu.data   + (size_t)pe * lw.up_exp_bytes,   lw.up_exp_bytes);
            vk.cmd_copy_staged(lw.exp_cache_buf, sl.down_off, lw.down_exps_cpu.data + (size_t)pe * lw.down_exp_bytes, lw.down_exp_bytes);
            sl.expert_id = pe;
            sl.last_use = ++cache_clock;
            lw.exp_to_slot[pe] = best;
            exp_promotions++;
        }
        vk.submit_batch();

        auto t_cpu0 = std::chrono::steady_clock::now();
        std::vector<float> cpu_out(H, 0.0f);
        if (!cpu_misses.empty()) {
            const size_t nm = cpu_misses.size();
            const size_t grb = lw.gate_exps_cpu.row_bytes();
            const size_t urb = lw.up_exps_cpu.row_bytes();
            const size_t drb = lw.down_exps_cpu.row_bytes();
            std::vector<float> acts(nm * I);

            const uint32_t tile = 128;
            const size_t n_tiles = (I + tile - 1) / tile;
            pool.launch(nm * n_tiles, [&](size_t task_id) {
                size_t idx = task_id / n_tiles;
                uint32_t r0 = (uint32_t)((task_id % n_tiles) * tile);
                uint32_t r1 = std::min(r0 + tile, I);
                int32_t e = cpu_misses[idx].first;
                const uint8_t* gptr = lw.gate_exps_cpu.data + (size_t)e * lw.gate_exp_bytes;
                const uint8_t* uptr = lw.up_exps_cpu.data   + (size_t)e * lw.up_exp_bytes;
                float* act = acts.data() + idx * I;
                for (uint32_t r = r0; r < r1; ++r) {
                    float gv = vec_dot(lw.gate_exps_cpu.type, gptr + r * grb, x, H);
                    float uv = vec_dot(lw.up_exps_cpu.type,   uptr + r * urb, x, H);
                    act[r] = silu(gv) * uv;
                }
            });
            pool.wait();

            const size_t chunks = std::max<size_t>(1, n_threads);
            const uint32_t rpt = (H + (uint32_t)chunks - 1) / (uint32_t)chunks;
            pool.launch(chunks, [&](size_t tid) {
                uint32_t r0 = (uint32_t)(tid * rpt);
                uint32_t r1 = std::min(r0 + rpt, H);
                for (size_t idx = 0; idx < nm; ++idx) {
                    int32_t e = cpu_misses[idx].first;
                    float w = cpu_misses[idx].second;
                    const uint8_t* dptr = lw.down_exps_cpu.data + (size_t)e * lw.down_exp_bytes;
                    const float* act = acts.data() + idx * I;
                    for (uint32_t r = r0; r < r1; ++r) {
                        cpu_out[r] += w * vec_dot(lw.down_exps_cpu.type, dptr + r * drb, act, I);
                    }
                }
            });
            pool.wait();
        }
        cpu_expert_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();

        vk.wait_batch();
        const size_t n_gpu_vecs = 1 + gpu_hits.size();
        for (uint32_t i = 0; i < H; ++i) out[i] = cpu_out[i];
        for (size_t gi = 0; gi < n_gpu_vecs; ++gi) {
            const float* gp = (const float*)((const uint8_t*)vk.buf_y.mapped + gi * y_stride);
            for (uint32_t i = 0; i < H; ++i) out[i] += gp[i];
        }
    }
};

}
