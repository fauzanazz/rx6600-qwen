#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
#include "qwen35_engine.hpp"
#include "http_server.hpp"
#include "gpu_graph.hpp"
#include "ppl_eval.hpp"

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string model_path;
    std::string shader_dir = "build";
    std::string prompt = "The capital of France is";
    std::string dump_logits_path;
    uint32_t n_predict = 32;
    uint32_t ctx_len = 2048;
    uint64_t vram_limit_mb = 6200;
    uint32_t threads = 8;
    bool self_test_only = false;
    bool no_self_test = false;
    bool serve = false;
    std::string host = "127.0.0.1";
    int port = 8085;
    uint32_t top_k = 0;
    bool gpu_only_experts = false;
    bool use_gpu_graph = false;
    bool fast_q4 = false;
    uint32_t drop_layers = 0;
    float moe_cpu_thr = -1.0f;
    uint32_t moe_swap = 4;
    std::string calibrate_path, cache_map_path = "models/expert_freq.bin";
    bool test_kv_grow = false, test_batch_equiv = false, test_prefix_cache = false, test_moe_kl = false, prompt_from_file = false;
    std::string ppl_path, kld_base_path;
    int ppl_ctx = 512, ppl_chunks = -1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--shaders" && i + 1 < argc) shader_dir = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--prompt-file" && i + 1 < argc) { std::ifstream pf(argv[++i], std::ios::binary); prompt.assign(std::istreambuf_iterator<char>(pf), {}); prompt_from_file = true; }
        else if (a == "--n-predict" && i + 1 < argc) n_predict = (uint32_t)std::atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) ctx_len = (uint32_t)std::atoi(argv[++i]);
        else if (a == "--vram-limit-mb" && i + 1 < argc) vram_limit_mb = (uint64_t)std::atoll(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = (uint32_t)std::atoi(argv[++i]);
        else if (a == "--dump-logits" && i + 1 < argc) dump_logits_path = argv[++i];
        else if (a == "--self-test-only") self_test_only = true;
        else if (a == "--no-self-test") no_self_test = true;
        else if (a == "--serve") serve = true;
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) top_k = (uint32_t)std::atoi(argv[++i]);
        else if (a == "--gpu-only-experts") gpu_only_experts = true;
        else if (a == "--gpu-graph") use_gpu_graph = true;
        else if (a == "--fast-q4") fast_q4 = true;
        else if (a == "--drop-layers" && i + 1 < argc) drop_layers = (uint32_t)std::atoi(argv[++i]);
        else if (a == "--calibrate-cache" && i + 1 < argc) calibrate_path = argv[++i];
        else if (a == "--cache-map" && i + 1 < argc) cache_map_path = argv[++i];
        else if (a == "--moe-cpu-thr" && i + 1 < argc) moe_cpu_thr = (float)std::atof(argv[++i]);
        else if (a == "--moe-swap" && i + 1 < argc) moe_swap = (uint32_t)std::atoi(argv[++i]);
        else if (a == "--test-kv-grow") test_kv_grow = true;
        else if (a == "--test-batch-equiv") test_batch_equiv = true;
        else if (a == "--test-prefix-cache") test_prefix_cache = true;
        else if (a == "--test-moe-kl") test_moe_kl = true;
        else if (a == "--ppl" && i + 1 < argc) ppl_path = argv[++i];
        else if (a == "--ppl-ctx" && i + 1 < argc) ppl_ctx = std::atoi(argv[++i]);
        else if (a == "--ppl-chunks" && i + 1 < argc) ppl_chunks = std::atoi(argv[++i]);
        else if (a == "--kld-base" && i + 1 < argc) kld_base_path = argv[++i];
    }
    if (model_path.empty()) {
        fprintf(stderr, "Usage: qwen35vk --model <path.gguf> [--shaders build] [--prompt \"...\"] [--n-predict 32] [--vram-limit-mb 6200]\n");
        return 1;
    }

    try {
        q35::Qwen35Engine eng;
        q35::GpuGraph graph;
        graph.moe_swap = moe_swap;
        eng.active_top_k = top_k;
        eng.gpu_only_experts = gpu_only_experts;
        if (use_gpu_graph) {
            eng.skip_cpu_state = true;
            uint32_t init_kv = std::min<uint32_t>(ctx_len, 8192u);
            uint64_t kv_mb = ((uint64_t)10 * 2 * init_kv * 72 * 4) / (1024 * 1024);
            uint64_t scratch_mb = ((uint64_t)(q35::GpuGraph::PREFILL_B - 64u) * 64300u * 4u + (1u << 20) - 1u) >> 20;
            uint64_t base_res = 276 + kv_mb + scratch_mb;
            eng.reserve_vram_mb = (fast_q4 && base_res > 320) ? (base_res - 320) : (fast_q4 ? 0 : base_res);
        }
        if (!calibrate_path.empty()) eng.track_exp_freq = true;
        eng.load(model_path, shader_dir, vram_limit_mb, ctx_len, threads);
        if (moe_cpu_thr < 0.0f) moe_cpu_thr = eng.cfg.is_qwen4() ? 0.12f : 0.15f;
        graph.moe_cpu_thr = calibrate_path.empty() ? moe_cpu_thr : 0.0f;
        if (eng.cfg.is_qwen4() && cache_map_path == "models/expert_freq.bin") {
            std::ifstream q4f("models/expert_freq_qwen4.bin", std::ios::binary);
            cache_map_path = q4f.good() ? "models/expert_freq_qwen4.bin" : "";
        }
        if (use_gpu_graph) {
            graph.init(eng, ctx_len, fast_q4, drop_layers, cache_map_path);
            eng.custom_forward = [&](int32_t tok, uint32_t pos, std::vector<float>* out) {
                graph.forward_token(eng, tok, pos, out);
            };
            static const bool seq_prefill = getenv("QWENVK_SEQ_PREFILL") != nullptr;
            eng.custom_prefill = [&](const std::vector<int32_t>& toks, uint32_t pos0, std::vector<float>* out) {
                if (!seq_prefill) { eng.cfg.is_qwen4() ? graph.forward_batch_q4(eng, toks, pos0, out) : graph.forward_batch(eng, toks, pos0, out); return; }
                for (size_t i = 0; i < toks.size(); ++i)
                    graph.forward_token(eng, toks[i], pos0 + (uint32_t)i, (i + 1 == toks.size()) ? out : nullptr);
            };
            eng.custom_reset = [&]() { graph.reset_state(eng); };
            eng.custom_save_state = [&](std::vector<uint8_t>& out) { graph.save_recurrent_state(eng, out); };
            eng.custom_restore_state = [&](const std::vector<uint8_t>& in) { graph.restore_recurrent_state(eng, in); };
        }
        if (test_prefix_cache && use_gpu_graph) {
            auto base_t = eng.gguf.encode("Vulkan compute shaders process matrices in tiled shared-memory blocks to maximize GPU arithmetic intensity and L2 cache hit rate. ");
            std::vector<int32_t> turn1;
            while (turn1.size() < 512) turn1.insert(turn1.end(), base_t.begin(), base_t.end());
            turn1.resize(512);
            auto suf_a = eng.gguf.encode("Now summarize the main bottleneck in one sentence.");
            auto suf_b = eng.gguf.encode("Instead, list three Vulkan memory heap types.");
            std::vector<int32_t> turn2a = turn1; turn2a.insert(turn2a.end(), suf_a.begin(), suf_a.end());
            std::vector<int32_t> turn2b = turn1; turn2b.insert(turn2b.end(), suf_b.begin(), suf_b.end());

            auto cmp = [](const char* tag, const std::vector<float>& a, const std::vector<float>& b, bool gated = true) {
                double dot = 0, na = 0, nb = 0, mx = 0; int32_t aa = 0, ab = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    dot += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i];
                    mx = std::max(mx, std::abs((double)a[i] - (double)b[i]));
                    if (a[i] > a[aa]) aa = (int32_t)i;
                    if (b[i] > b[ab]) ab = (int32_t)i;
                }
                double cos_s = dot / (std::sqrt(na * nb) + 1e-12);
                const bool bitwise = !a.empty() && a.size() == b.size() && mx == 0.0 && std::isfinite(cos_s);
                printf("[PREFIX-TEST] %-22s: cos=%.7f max_err=%.2e top1=(%d vs %d) [%s]\n",
                       tag, cos_s, mx, aa, ab, !gated ? "INFO" : bitwise ? "PASS" : "FAIL");
                return bitwise;
            };

            auto two_step = [&](const std::vector<int32_t>& full, std::vector<float>& out) {
                eng.reset_state();
                eng.forward_prefill(turn1, 0, nullptr);
                eng.forward_prefill(std::vector<int32_t>(full.begin() + turn1.size(), full.end()), (uint32_t)turn1.size(), &out);
            };
            std::vector<float> ref_2a, ref_2b, l1, l2a, l2b, one_shot, one_shot_again;
            two_step(turn2a, ref_2a);
            two_step(turn2b, ref_2b);
            eng.reset_state(); eng.forward_prefill(turn2a, 0, &one_shot);
            eng.reset_state(); eng.forward_prefill(turn2a, 0, &one_shot_again);
            bool ok = cmp("one-shot repeat", one_shot, one_shot_again);
            cmp("one-shot vs two-step", one_shot, ref_2a, false);

            q35::PrefixCache pc;
            auto t0 = std::chrono::steady_clock::now();
            uint32_t h1 = pc.prefill(eng, turn1, l1);
            double d1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("[PREFIX-TEST] Turn 1 (cold 512 tok): cached=%u in %.3fs (%.1f tok/s)\n", h1, d1, turn1.size() / d1);

            t0 = std::chrono::steady_clock::now();
            uint32_t h2a = pc.prefill(eng, turn2a, l2a);
            double d2a = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("[PREFIX-TEST] Turn 2a (512+suffix): cached=%u/%zu in %.3fs (eff=%.1f tok/s)\n", h2a, turn2a.size(), d2a, turn2a.size() / d2a);

            t0 = std::chrono::steady_clock::now();
            uint32_t h2b = pc.prefill(eng, turn2b, l2b);
            double d2b = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("[PREFIX-TEST] Turn 2b (rollback+new): cached=%u/%zu in %.3fs (eff=%.1f tok/s)\n", h2b, turn2b.size(), d2b, turn2b.size() / d2b);

            ok = cmp("Turn 2a vs two-step", ref_2a, l2a) & cmp("Turn 2b rollback", ref_2b, l2b) & ok;
            return ok ? 0 : 5;
        }
        if (test_moe_kl && use_gpu_graph) {
            auto toks = eng.gguf.encode(prompt);
            if (toks.size() > 256) toks.resize(256);
            const size_t n = toks.size(), V = eng.cfg.vocab_size;
            std::vector<float> ref(n * V), lg;
            for (float thr : {0.0f, 0.15f, 1.0f, 0.3f, 0.2f, 0.1f, 0.05f}) {
                graph.moe_cpu_thr = thr;
                graph.moe_swap = thr == 0.0f ? 0u : moe_swap;
                graph.reset_state(eng);
                double kl = 0.0;
                size_t agree = 0;
                for (size_t i = 0; i < n; ++i) {
                    graph.forward_token(eng, toks[i], (uint32_t)i, &lg);
                    const float m = *std::max_element(lg.begin(), lg.end());
                    double s = 0.0;
                    for (float x : lg) s += std::exp((double)x - m);
                    const float lse = m + (float)std::log(s);
                    for (float& x : lg) x -= lse;
                    float* r = ref.data() + i * V;
                    if (thr == 0.0f) { std::copy(lg.begin(), lg.end(), r); continue; }
                    for (size_t v = 0; v < V; ++v) kl += std::exp((double)r[v]) * ((double)r[v] - lg[v]);
                    agree += (std::max_element(r, r + V) - r) == (std::max_element(lg.begin(), lg.end()) - lg.begin());
                }
                graph.print_hyb_stats("kl");
                if (thr != 0.0f) printf("[MOE-KL] thr=%.2f mean KL=%.5f top1 agree=%.1f%% over %zu positions\n", thr, kl / n, 100.0 * agree / n, n);
            }
            return 0;
        }
        if (test_batch_equiv && use_gpu_graph) {
            std::string tp;
            for (uint32_t r = 0; r < 10u * q35::GpuGraph::PREFILL_B / 256u; ++r) tp += "Explain how a modern GPU memory hierarchy works, including registers, shared memory, L1 and L2 caches, and GDDR6 VRAM bandwidth. ";
            auto toks = eng.gguf.encode(tp);
            printf("[BATCH-TEST] Checking numerical equivalence on %zu tokens (forward_token vs forward_batch)...\n", toks.size());
            std::vector<float> ref_l, bat_l;
            graph.reset_state(eng);
            auto ts0 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < toks.size(); ++i)
                graph.forward_token(eng, toks[i], (uint32_t)i, (i + 1 == toks.size()) ? &ref_l : nullptr);
            double seq_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
            graph.print_hyb_stats("seq");

            graph.reset_state(eng);
            auto tb0 = std::chrono::steady_clock::now();
            eng.cfg.is_qwen4() ? graph.forward_batch_q4(eng, toks, 0, &bat_l) : graph.forward_batch(eng, toks, 0, &bat_l);
            double bat_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
            graph.print_hyb_stats("batch");

            double dot = 0, na = 0, nb = 0, max_err = 0;
            int32_t arg_r = 0, arg_b = 0;
            for (size_t i = 0; i < ref_l.size(); ++i) {
                dot += (double)ref_l[i] * bat_l[i]; na += (double)ref_l[i] * ref_l[i]; nb += (double)bat_l[i] * bat_l[i];
                max_err = std::max(max_err, std::abs((double)ref_l[i] - (double)bat_l[i]));
                if (ref_l[i] > ref_l[arg_r]) arg_r = (int32_t)i;
                if (bat_l[i] > bat_l[arg_b]) arg_b = (int32_t)i;
            }
            double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
            printf("[BATCH-TEST] cos=%.7f  max_err=%.2e  top1=(%d vs %d) | seq=%.1f tok/s vs batch=%.1f tok/s (%.2fx)\n",
                   cos_sim, max_err, arg_r, arg_b, toks.size() / seq_s, toks.size() / bat_s, seq_s / bat_s);
            for (uint32_t ntok : {128u, 512u, 2048u}) {
                if (eng.cfg.is_qwen4() && getenv("QWENVK_Q4_FORCE_ROUTES") && ntok > toks.size()) continue;
                std::vector<int32_t> bench_toks(ntok);
                for (uint32_t i = 0; i < ntok; ++i) bench_toks[i] = toks[i % toks.size()];
                graph.reset_state(eng);
                auto t0 = std::chrono::steady_clock::now();
                eng.cfg.is_qwen4() ? graph.forward_batch_q4(eng, bench_toks, 0, &bat_l) : graph.forward_batch(eng, bench_toks, 0, &bat_l);
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                printf("[BATCH-BENCH] prefill %4u tokens in %.2fs -> %.2f tok/s\n", ntok, dt, ntok / dt);
                graph.print_hyb_stats("bench");
            }
            return (cos_sim > 0.9999 && arg_r == arg_b) ? 0 : 4;
        }
        if (test_kv_grow && use_gpu_graph) {
            printf("[TEST] Exercising dynamic KV cache growth: %u -> 32768 -> 131072 -> %u\n", graph.kv_cap, graph.graph_max_ctx);
            if (graph.moe_cpu_thr < 1.0f) graph.moe_cpu_thr = 0.0f;
            auto t0 = eng.gguf.encode("Explain how a modern GPU memory hierarchy works, including registers, shared memory, L1 and L2 caches, and GDDR6 VRAM bandwidth.");
            const size_t h = t0.size() / 2;
            const std::vector<int32_t> first(t0.begin(), t0.begin() + h), rest(t0.begin() + h, t0.end());
            std::vector<float> ref, got;
            eng.reset_state();
            eng.forward_prefill(first, 0, nullptr);
            eng.forward_prefill(rest, (uint32_t)h, &ref);
            eng.reset_state();
            eng.forward_prefill(first, 0, nullptr);
            auto snap = [&]() {
                std::vector<uint8_t> s;
                const size_t tb = (size_t)graph.kv_tok_u32 * 4u, sl = h * tb;
                for (uint32_t f = 0; f < graph.ful_layers * 2u; ++f) {
                    s.resize(s.size() + sl);
                    eng.vk.download_from_offset(graph.buf_kv_cache, (size_t)f * graph.kv_cap * tb, s.data() + s.size() - sl, sl);
                }
                if (graph.q4_qsa) {
                    const size_t stride = (size_t)128u * graph.pool_pairs;
                    std::vector<uint32_t> pl(stride);
                    for (uint32_t f = 0; f < graph.ful_layers; ++f) {
                        eng.vk.download_from_offset(graph.buf_qsa_pooled, (size_t)f * stride * 4u, pl.data(), stride * 4u);
                        for (uint32_t d = 0; d < 128u; ++d)
                            for (uint32_t p = 0; p < (h + 3u) / 4u; ++p) {
                                const uint32_t v = pl[d * graph.pool_pairs + p / 2u] >> ((p & 1u) * 16u);
                                s.push_back((uint8_t)v);
                                s.push_back((uint8_t)(v >> 8));
                            }
                    }
                }
                return s;
            };
            const auto kv0 = snap();
            const uint32_t slots0 = eng.layers[0].cache_slots;
            for (uint32_t cap : {32768u, 131072u, graph.graph_max_ctx}) {
                if (cap <= graph.kv_cap) continue;
                try { graph.grow_kv_cache(eng, cap, (uint32_t)h); }
                catch (const q35::KvGrowError& e) { printf("[TEST] %s\n", e.what()); }
            }
            const bool kv_same = snap() == kv0;
            eng.forward_prefill(rest, (uint32_t)h, &got);
            double dot = 0, na = 0, nb = 0, max_err = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                dot += (double)ref[i] * got[i]; na += (double)ref[i] * ref[i]; nb += (double)got[i] * got[i];
                max_err = std::max(max_err, (double)std::fabs(ref[i] - got[i]));
            }
            const double cos_s = dot / (std::sqrt(na * nb) + 1e-12);
            const int top_r = (int)(std::max_element(ref.begin(), ref.end()) - ref.begin());
            const int top_g = (int)(std::max_element(got.begin(), got.end()) - got.begin());
            const bool slots_same = eng.layers[0].cache_slots == slots0;
            const bool ok = kv_same && top_r == top_g && (cos_s > 0.999 || !slots_same);
            printf("[TEST] KV grow: kv+pool bytes %s (%zu B); logits vs reference (thr=%.2f): cos=%.7f max_err=%.2e top1=(%d vs %d) kv_cap=%u slots=%u->%u [%s]\n",
                   kv_same ? "preserved" : "CHANGED", kv0.size(), graph.moe_cpu_thr, cos_s, max_err, top_r, top_g, graph.kv_cap,
                   slots0, eng.layers[0].cache_slots, ok ? "PASS" : "FAIL");
            eng.vk.print_memory_budget();
            return ok ? 0 : 6;
        }
        if (!ppl_path.empty() || !kld_base_path.empty()) {
            if (!use_gpu_graph) { fprintf(stderr, "[ERROR] --ppl/--kld-base require --gpu-graph\n"); return 1; }
            ppl_eval::run(eng, ppl_path, ppl_ctx, ppl_chunks, kld_base_path);
            return 0;
        }
        if (!calibrate_path.empty()) {
            const char* corpus =
                "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n"
                "<|im_start|>user\nExplain how a modern GPU memory hierarchy works, including registers, shared memory, L1/L2 cache, and VRAM bandwidth.<|im_end|>\n"
                "<|im_start|>assistant\nA GPU memory hierarchy balances latency and bandwidth across registers, SRAM shared memory, L1/L2 caches, and global GDDR6 VRAM. "
                "Coalesced warp loads maximize bus utilization while minimizing bank conflicts.<|im_end|>\n"
                "<|im_start|>user\nWrite a Python function for binary search and a C++20 thread pool example.<|im_end|>\n"
                "<|im_start|>assistant\n```python\ndef binary_search(arr, target):\n"
                "    lo, hi = 0, len(arr) - 1\n"
                "    while lo <= hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        if arr[mid] == target: return mid\n"
                "        elif arr[mid] < target: lo = mid + 1\n"
                "        else: hi = mid - 1\n"
                "    return -1\n```\n"
                "In C++20, use `std::mutex`, `std::condition_variable`, and `std::jthread` for safe worker synchronization.<|im_end|>\n"
                "<|im_start|>user\nSolve 3x + 7 = 28 and summarize why Mixture-of-Experts models scale efficiently.<|im_end|>\n"
                "<|im_start|>assistant\nSubtract 7 from both sides to get 3x = 21, so x = 7. "
                "Mixture-of-Experts activates only top-K experts per token, keeping FLOPs small while scaling total parameter capacity.<|im_end|>\n";
            auto ctoks = eng.gguf.encode(prompt_from_file ? prompt : std::string(corpus));
            printf("[CALIBRATE] Running exact 256-expert forward pass over %zu diverse tokens...\n", ctoks.size());
            auto tc0 = std::chrono::steady_clock::now();
            eng.forward_prefill(ctoks, 0, nullptr);
            double cs = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
            if (eng.exp_freq.size() != (size_t)eng.cfg.n_layers * 256u) {
                fprintf(stderr, "[ERROR] calibration recorded no expert counts\n");
                return 1;
            }
            std::ofstream of(calibrate_path, std::ios::binary);
            of.write((const char*)eng.exp_freq.data(), eng.exp_freq.size() * sizeof(float));
            double tot_mass = 0.0, top58 = 0.0, top80 = 0.0, l2_80 = 0.0;
            for (uint32_t l = 0; l < eng.cfg.n_layers; ++l) {
                std::vector<float> v(eng.exp_freq.begin() + l * 256, eng.exp_freq.begin() + (l + 1) * 256);
                std::vector<std::pair<float, int>> l2(256);
                for (int e = 0; e < 256; ++e) {
                    float n2 = 0; const float* rw = eng.layers[l].ffn_gate_inp + (size_t)e * eng.cfg.hidden_size;
                    for (uint32_t i = 0; i < eng.cfg.hidden_size; ++i) n2 += rw[i] * rw[i];
                    l2[e] = {n2, e};
                }
                std::sort(l2.begin(), l2.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
                for (int k = 0; k < 80; ++k) l2_80 += v[l2[k].second];
                std::sort(v.begin(), v.end(), std::greater<float>());
                for (int k = 0; k < 256; ++k) {
                    tot_mass += v[k];
                    if (k < 58) top58 += v[k];
                    if (k < 80) top80 += v[k];
                }
            }
            printf("[CALIBRATE] Saved %s (%zu bytes) in %.1fs | Probability mass coverage: L2-norm top-80 = %.1f%% -> Freq-calibrated top-58 = %.1f%%, top-80 = %.1f%%\n",
                   calibrate_path.c_str(), eng.exp_freq.size() * sizeof(float), cs,
                   100.0 * l2_80 / std::max(tot_mass, 1e-9),
                   100.0 * top58 / std::max(tot_mass, 1e-9),
                   100.0 * top80 / std::max(tot_mass, 1e-9));
            return 0;
        }
        if (!no_self_test) {
            if (!eng.run_gpu_self_test()) {
                fprintf(stderr, "[FATAL] GPU shader self-test FAILED!\n");
                return 2;
            }
        }
        if (self_test_only) return 0;
        if (serve) {
            q35::run_openai_server(eng, host, port);
            return 0;
        }
        auto tokens = eng.gguf.encode(prompt);
        printf("\n[PROMPT] \"%s\" (%zu tokens:", prompt.c_str(), tokens.size());
        for (auto t : tokens) printf(" %d", t);
        printf(")\n");

        std::vector<float> logits;
        auto t_pre0 = std::chrono::steady_clock::now();
        eng.forward_prefill(tokens, 0, &logits);
        double prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pre0).count();
        if (use_gpu_graph) graph.q4_dump_flush(eng);
        printf("[PREFILL] %zu tokens in %.2fs (%.2f tok/s, TTFT=%.2fs)\n",
               tokens.size(), prefill_s, tokens.size() / std::max(prefill_s, 1e-6), prefill_s);
        if (use_gpu_graph) graph.print_hyb_stats("prefill");

        if (!dump_logits_path.empty() && !logits.empty()) {
            std::ofstream f(dump_logits_path, std::ios::binary);
            f.write((const char*)logits.data(), logits.size() * sizeof(float));
            printf("[DUMP] Wrote %zu float32 logits to %s\n", logits.size(), dump_logits_path.c_str());
        }

        int bad = 0;
        for (float v : logits) if (!std::isfinite(v)) bad++;
        if (bad > 0) {
            fprintf(stderr, "[ERROR] Found %d NaN/Inf logits!\n", bad);
            return 3;
        }

        printf("[OUTPUT] %s", prompt.c_str());
        fflush(stdout);

        auto argmax = [](const std::vector<float>& v) -> int32_t {
            int32_t best = 0;
            for (size_t i = 1; i < v.size(); ++i) if (v[i] > v[best]) best = (int32_t)i;
            return best;
        };

        auto t_dec0 = std::chrono::steady_clock::now();
        uint32_t generated = 0;
        uint32_t pos = (uint32_t)tokens.size();
        FILE* tokstream = getenv("QWENVK_TOKSTREAM") ? fopen(getenv("QWENVK_TOKSTREAM"), "wb") : nullptr;
        for (uint32_t step = 0; step < n_predict; ++step) {
            int32_t next_tok = argmax(logits);
            if (next_tok == eng.cfg.eos_token_id) break;
            std::string piece = eng.gguf.decode_token(next_tok);
            if (tokstream) {
                int32_t plen = (int32_t)piece.size();
                fwrite(&next_tok, sizeof(int32_t), 1, tokstream);
                fwrite(&plen, sizeof(int32_t), 1, tokstream);
                fwrite(piece.data(), 1, piece.size(), tokstream);
                fflush(tokstream);
            }
            printf("%s", piece.c_str());
            fflush(stdout);
            generated++;
            if (step + 1 < n_predict) {
                eng.forward_token(next_tok, pos++, &logits);
                for (float v : logits) if (!std::isfinite(v)) bad++;
            }
        }
        double decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        printf("\n\n=== METRICS ===\n");
        printf("Generated:        %u tokens in %.2fs (%.2f tok/s)\n",
               generated, decode_s, generated / std::max(decode_s, 1e-6));
        if (use_gpu_graph) graph.print_hyb_stats("decode");
        printf("NaN/Inf count:    %d\n", bad);
        printf("GPU dispatches:   %llu across %llu submits (total GPU kernel time: %.1f ms)\n",
               (unsigned long long)eng.vk.total_dispatches, (unsigned long long)eng.vk.total_submits, eng.vk.total_gpu_ms);
        printf("Expert cache:     hits=%llu, misses=%llu (hit rate %.1f%%), promotions=%llu\n",
               (unsigned long long)eng.exp_cache_hits, (unsigned long long)eng.exp_cache_misses,
               100.0 * eng.exp_cache_hits / std::max<uint64_t>(1, eng.exp_cache_hits + eng.exp_cache_misses),
               (unsigned long long)eng.exp_promotions);
        printf("CPU cold experts: %.1f ms wall (overlapped with GPU)\n", eng.cpu_expert_ms);
        printf("Stage wall time:  lin=%.1f ms | ful=%.1f ms | moe=%.1f ms | total=%.1f ms\n",
               eng.ms_lin, eng.ms_ful, eng.ms_moe, eng.ms_lin + eng.ms_ful + eng.ms_moe);
        eng.vk.print_memory_budget();
        return (bad == 0) ? 0 : 3;
    } catch (const std::exception& e) {
        fprintf(stderr, "[ERROR] %s\n", e.what());
        return 1;
    }
}
