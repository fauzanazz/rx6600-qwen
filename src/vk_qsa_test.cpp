#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "quants.hpp"
#include "qsa_ref.hpp"
#include "vk_backend.hpp"

using namespace q35;

struct TensorBin {
    std::array<int64_t, 4> ne{};
    std::vector<float> data;
};

static TensorBin load_tensor_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("missing tensor " + path);
    TensorBin t;
    f.read((char*)t.ne.data(), 32);
    size_t n = size_t(t.ne[0]) * size_t(t.ne[1]) * size_t(t.ne[2]) * size_t(t.ne[3]);
    t.data.resize(n);
    f.read((char*)t.data.data(), n * 4);
    if (!f) throw std::runtime_error("short tensor " + path);
    return t;
}

static std::vector<float> load_tensor_f32(GgufFile& gf, const std::string& name) {
    const TensorInfo& ti = gf.req(name);
    size_t n = size_t(ti.dims[0]) * ti.dims[1] * ti.dims[2] * ti.dims[3];
    std::vector<float> out(n);
    size_t rows = n / ti.dims[0];
    for (size_t r = 0; r < rows; ++r) {
        dequantize_row(ti.type, ti.data + r * ti.row_bytes(), out.data() + r * ti.dims[0], ti.dims[0]);
    }
    return out;
}

struct Stats {
    double cos = 0.0;
    double maxrel = 0.0;
    double maxabs = 0.0;
};

static Stats compare_vec(const std::vector<float>& a, const std::vector<float>& b, size_t n = 0) {
    if (n == 0) n = std::min(a.size(), b.size());
    double dot = 0.0, na = 0.0, nb = 0.0, maxrel = 0.0, maxabs = 0.0, scale = 1e-30;
    for (size_t i = 0; i < n; ++i) scale = std::max(scale, (double)std::fabs(b[i]));
    for (size_t i = 0; i < n; ++i) {
        dot += double(a[i]) * b[i];
        na += double(a[i]) * a[i];
        nb += double(b[i]) * b[i];
        double diff = std::fabs(double(a[i]) - b[i]);
        maxabs = std::max(maxabs, diff);
        maxrel = std::max(maxrel, diff / std::max(std::fabs((double)b[i]), 1e-3 * scale));
    }
    return {dot / (std::sqrt(na * nb) + 1e-12), maxrel, maxabs};
}

static Stats compare_score_rows(const std::vector<float>& gpu, const std::vector<float>& ref,
                                uint32_t rows, uint32_t stride, uint32_t pos0) {
    std::vector<float> a, b;
    for (uint32_t bt = 0; bt < rows; ++bt) {
        uint32_t nvis = (pos0 + bt + 1) / qsa::KPOOL;
        for (uint32_t p = 0; p < nvis; ++p) {
            float rv = ref[size_t(bt) * stride + p];
            if (std::isfinite(rv)) {
                a.push_back(gpu[size_t(bt) * stride + p]);
                b.push_back(rv);
            }
        }
    }
    return compare_vec(a, b);
}

struct SelCmp {
    int bad = 0;
    int ties = 0;
};

static SelCmp compare_selection(const uint32_t* gpu, const std::vector<int32_t>& cpu,
                                const float* scores, uint32_t nvis) {
    uint32_t n = std::min(nvis, qsa::TOP_POOLS);
    std::set<int32_t> gs, cs;
    for (uint32_t i = 0; i < n; ++i) {
        gs.insert(int32_t(gpu[i]));
        cs.insert(cpu[i]);
    }
    std::vector<int32_t> gonly, conly;
    std::set_difference(gs.begin(), gs.end(), cs.begin(), cs.end(), std::back_inserter(gonly));
    std::set_difference(cs.begin(), cs.end(), gs.begin(), gs.end(), std::back_inserter(conly));
    float cutoff = n ? scores[cpu[n - 1]] : 0.0f;
    SelCmp r;
    for (int32_t x : gonly) {
        if (scores[x] == cutoff) ++r.ties;
        else ++r.bad;
    }
    for (int32_t x : conly) {
        if (scores[x] == cutoff) ++r.ties;
        else ++r.bad;
    }
    return r;
}

static VkPipeline load_pipe(const VkBackend& vk, const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("missing SPIR-V " + path);
    size_t sz = size_t(f.tellg());
    f.seekg(0);
    std::vector<uint32_t> code(sz / 4);
    f.read((char*)code.data(), sz);
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = sz;
    smci.pCode = code.data();
    VkShaderModule sm = VK_NULL_HANDLE;
    VK_CHECK(vk.vkCreateShaderModule(vk.device, &smci, nullptr, &sm));
    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = vk.pipe_layout_fused;
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vk.vkCreateComputePipelines(vk.device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));
    vk.vkDestroyShaderModule(vk.device, sm, nullptr);
    return pipe;
}

struct Pipes {
    VkPipeline kvwrite = VK_NULL_HANDLE;
    VkPipeline query = VK_NULL_HANDLE;
    VkPipeline score = VK_NULL_HANDLE;
    VkPipeline topk = VK_NULL_HANDLE;
    VkPipeline attn = VK_NULL_HANDLE;
    VkPipeline attn_merge = VK_NULL_HANDLE;
    VkPipeline qprep = VK_NULL_HANDLE;
    VkPipeline attn_tile = VK_NULL_HANDLE;
    VkPipeline pool = VK_NULL_HANDLE;
    VkPipeline tail = VK_NULL_HANDLE;
};

static Pipes load_pipes(VkBackend& vk, const std::string& dir) {
    Pipes p;
    p.kvwrite = load_pipe(vk, dir + "/qsa_kv_write.spv");
    p.query = load_pipe(vk, dir + "/qsa_index_query.spv");
    p.score = load_pipe(vk, dir + "/qsa_score.spv");
    p.topk = load_pipe(vk, dir + "/qsa_topk.spv");
    p.attn = load_pipe(vk, dir + "/qsa_sparse_attn_part.spv");
    p.attn_merge = load_pipe(vk, dir + "/qsa_sparse_attn_merge.spv");
    p.qprep = load_pipe(vk, dir + "/qsa_q_prep.spv");
    p.attn_tile = load_pipe(vk, dir + "/qsa_attn_tile.spv");
    p.pool = load_pipe(vk, dir + "/qsa_pool_write.spv");
    p.tail = load_pipe(vk, dir + "/qsa_tail_write.spv");
    return p;
}

static VkBuf device_buffer(VkBackend& vk, size_t bytes) {
    return vk.create_buffer(bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
}

static VkBuf uploaded_buffer(VkBackend& vk, const void* data, size_t bytes) {
    VkBuf b = device_buffer(vk, bytes);
    vk.upload_to_offset(b, 0, data, bytes);
    return b;
}

static void destroy_all(VkBackend& vk, std::initializer_list<VkBuf*> bs) {
    for (VkBuf* b : bs) vk.destroy_buffer(*b, true);
}

constexpr uint32_t HAD = 1;

struct FullPC {
    uint32_t pos0, max_ctx, k_off, v_off, kv_off, norm_off;
    float eps, theta;
    uint32_t had;
    uint32_t nb;
};

struct QueryPC {
    uint32_t pos0, nb;
    float eps, theta;
};

struct ScorePC {
    uint32_t pos0, pool_cap, pool_pairs, score_stride;
};

struct TopkPC {
    uint32_t pos0, pool_cap, score_stride, sel_stride;
};

struct AttnPC {
    uint32_t pos0, max_ctx, k_off, v_off, kv_off, norm_off;
    float eps, theta;
    uint32_t nb, sel_off, out_off, pool_cap, nsplit, part_off, had;
};

static uint32_t attention_splits(uint32_t nb) {
    if (nb >= 128) return 1;
    if (nb >= 16) return 4;
    return 32;
}

struct CaseInput {
    uint32_t ctx = 0;
    uint32_t pos0 = 0;
    uint32_t nb = 1;
    uint32_t pool_cap = 0;
    qsa::PoolState pools;
    std::vector<uint32_t> kv;
    std::vector<float> qkv;
    std::vector<float> rawq;
    std::vector<float> attn_norms;
    std::vector<float> idx_qnorm;
    float eps = 1e-6f;
    float theta = 1e7f;
};

struct CaseResult {
    std::vector<float> qprep;
    std::vector<float> scores;
    std::vector<uint32_t> sel;
    std::vector<float> out;
    std::vector<uint32_t> kv_ref;
    double query_ms_decode = 0, score_ms_decode = 0, topk_ms_decode = 0, attn_ms_decode = 0;
    double query_ms_batch = 0, score_ms_batch = 0, topk_ms_batch = 0, attn_ms_batch = 0;
};

static void cpu_write_kv(CaseInput& in) {
    uint32_t max_ctx = in.ctx;
    for (uint32_t bt = 0; bt < in.nb; ++bt) {
        uint32_t pos = in.pos0 + bt;
        const float* token = in.qkv.data() + size_t(bt) * qsa::QKV_STRIDE;
        for (uint32_t kvh = 0; kvh < qsa::N_KV_HEADS; ++kvh) {
            std::array<float, qsa::HEAD_DIM> k{}, v{};
            for (uint32_t d = 0; d < qsa::HEAD_DIM; ++d) {
                k[d] = token[8192 + kvh * 256 + d];
                v[d] = token[8704 + kvh * 256 + d];
            }
            qsa::rms_norm(k.data(), qsa::HEAD_DIM, in.attn_norms.data() + 256, in.eps);
            qsa::rope_neox64(k.data(), qsa::HEAD_DIM, pos, in.theta);
            if (HAD) {
                qsa::rot_k_had(k.data());
                qsa::rot_v_had(v.data());
            }
            qsa::write_q4_64(in.kv.data() + size_t(pos) * 72 + kvh * 36, k.data());
            qsa::write_q4_64(in.kv.data() + (size_t(max_ctx) + pos) * 72 + kvh * 36, v.data());
        }
    }
}

static double bench_kernel(VkBackend& vk, int reps, const std::function<void()>& record) {
    vk.begin_batch();
    record();
    vk.submit_batch();
    vk.drain();
    auto t0 = std::chrono::steady_clock::now();
    vk.begin_batch();
    for (int i = 0; i < reps; ++i) {
        record();
        vk.cmd_barrier();
    }
    vk.submit_batch();
    vk.drain();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
}

static CaseResult run_gpu_case(VkBackend& vk, const Pipes& pipes, CaseInput in, bool bench) {
    cpu_write_kv(in);
    uint32_t pool_pairs = (in.pool_cap + 1) / 2;
    std::vector<uint32_t> packed(size_t(128) * pool_pairs, 0);
    for (uint32_t d = 0; d < qsa::IDX_DIM; ++d) {
        for (uint32_t pp = 0; pp < pool_pairs; ++pp) {
            uint32_t w = in.pools.pooled[size_t(d) * in.pool_cap + pp * 2];
            if (pp * 2 + 1 < in.pool_cap) w |= uint32_t(in.pools.pooled[size_t(d) * in.pool_cap + pp * 2 + 1]) << 16;
            packed[size_t(d) * pool_pairs + pp] = w;
        }
    }

    uint32_t sel_words = in.nb * qsa::TOP_POOLS;
    uint32_t out_words = in.nb * 4096;
    uint32_t nsplit = attention_splits(in.nb);
    uint32_t part_words = in.nb * 2 * nsplit * 2064;
    size_t io_bytes = size_t(sel_words + out_words + part_words) * 4;
    std::vector<uint32_t> zeros32((io_bytes + 3) / 4, 0);
    std::vector<float> zerosf(std::max<size_t>(128, size_t(in.nb) * in.pool_cap), 0.0f);
    std::vector<float> tailzero(128, 0.0f);

    VkBuf qkv_b = uploaded_buffer(vk, in.qkv.data(), in.qkv.size() * 4);
    VkBuf kv_b = uploaded_buffer(vk, in.kv.data(), in.kv.size() * 4);
    VkBuf norms_b = uploaded_buffer(vk, in.attn_norms.data(), in.attn_norms.size() * 4);
    VkBuf rawq_b = uploaded_buffer(vk, in.rawq.data(), in.rawq.size() * 4);
    VkBuf idxn_b = uploaded_buffer(vk, in.idx_qnorm.data(), in.idx_qnorm.size() * 4);
    VkBuf qprep_b = device_buffer(vk, in.rawq.size() * 4);
    VkBuf pool_b = uploaded_buffer(vk, packed.data(), packed.size() * 4);
    VkBuf score_b = device_buffer(vk, size_t(in.nb) * in.pool_cap * 4);
    VkBuf io_b = uploaded_buffer(vk, zeros32.data(), io_bytes);
    VkBuf state_b = uploaded_buffer(vk, tailzero.data(), tailzero.size() * 4);

    VkDescriptorSet ds_kv = vk.alloc_ds4(qkv_b, 0, kv_b, 0, norms_b, 0, io_b, 0);
    VkDescriptorSet ds_query = vk.alloc_ds4(rawq_b, 0, idxn_b, 0, qprep_b, 0, state_b, 0);
    VkDescriptorSet ds_score = vk.alloc_ds4(qprep_b, 0, pool_b, 0, score_b, 0, state_b, 0);
    VkDescriptorSet ds_topk = vk.alloc_ds4(score_b, 0, io_b, 0, state_b, 0, state_b, 0);
    VkDescriptorSet ds_attn = vk.alloc_ds4(qkv_b, 0, kv_b, 0, norms_b, 0, io_b, 0);

    FullPC fpc{in.pos0, in.ctx, 8192, 8704, 0, 0, in.eps, in.theta, HAD, in.nb};
    QueryPC qpc{in.pos0, in.nb, in.eps, in.theta};
    ScorePC spc{in.pos0, in.pool_cap, pool_pairs, in.pool_cap};
    TopkPC tpc{in.pos0, in.pool_cap, in.pool_cap, qsa::TOP_POOLS};
    AttnPC apc{in.pos0, in.ctx, 8192, 8704, 0, 0, in.eps, in.theta, in.nb,
               0, sel_words, in.pool_cap, nsplit, sel_words + out_words, HAD};

    // batch rows use the engine's prefill kernels (q prep + tiled attention), decode the per-head kernel
    auto attn_part = [&](const AttnPC& x, uint32_t nb, uint32_t ns) {
        if (nb > 1) {
            vk.cmd_dispatch(pipes.qprep, vk.pipe_layout_fused, ds_attn, &x, sizeof(x), 2, nb, 1);
            vk.cmd_barrier();
            vk.cmd_dispatch(pipes.attn_tile, vk.pipe_layout_fused, ds_attn, &x, sizeof(x), 2, nb, ns);
        } else {
            vk.cmd_dispatch(pipes.attn, vk.pipe_layout_fused, ds_attn, &x, sizeof(x), 2, nb, ns);
        }
    };

    vk.begin_batch();
    vk.cmd_dispatch(pipes.kvwrite, vk.pipe_layout_fused, ds_kv, &fpc, sizeof(fpc), 2, in.nb, 1);
    vk.cmd_barrier();
    vk.cmd_dispatch(pipes.query, vk.pipe_layout_fused, ds_query, &qpc, sizeof(qpc), 4, in.nb, 1);
    vk.cmd_barrier();
    vk.cmd_dispatch(pipes.score, vk.pipe_layout_fused, ds_score, &spc, sizeof(spc), (pool_pairs + 255) / 256, in.nb, 1);
    vk.cmd_barrier();
    vk.cmd_dispatch(pipes.topk, vk.pipe_layout_fused, ds_topk, &tpc, sizeof(tpc), in.nb, 1, 1);
    vk.cmd_barrier();
    attn_part(apc, in.nb, nsplit);
    vk.cmd_barrier();
    vk.cmd_dispatch(pipes.attn_merge, vk.pipe_layout_fused, ds_attn, &apc, sizeof(apc), 2, in.nb, 1);
    vk.cmd_barrier();
    vk.submit_batch();
    vk.drain();

    CaseResult r;
    r.kv_ref.resize(in.kv.size());
    r.qprep.resize(in.rawq.size());
    r.scores.resize(size_t(in.nb) * in.pool_cap);
    r.sel.resize(sel_words);
    r.out.resize(out_words);
    vk.download_from_offset(qprep_b, 0, r.qprep.data(), r.qprep.size() * 4);
    vk.download_from_offset(score_b, 0, r.scores.data(), r.scores.size() * 4);
    vk.download_from_offset(io_b, 0, r.sel.data(), r.sel.size() * 4);
    vk.download_from_offset(io_b, size_t(sel_words) * 4, r.out.data(), r.out.size() * 4);
    vk.download_from_offset(kv_b, 0, r.kv_ref.data(), r.kv_ref.size() * 4);

    if (bench) {
        int reps = in.ctx >= 131072 ? 5 : 7;
        r.query_ms_decode = bench_kernel(vk, reps, [&] {
            QueryPC x{in.pos0, 1, in.eps, in.theta};
            vk.cmd_dispatch(pipes.query, vk.pipe_layout_fused, ds_query, &x, sizeof(x), 4, 1, 1);
        });
        r.score_ms_decode = bench_kernel(vk, reps, [&] {
            vk.cmd_dispatch(pipes.score, vk.pipe_layout_fused, ds_score, &spc, sizeof(spc), (pool_pairs + 255) / 256, 1, 1);
        });
        r.topk_ms_decode = bench_kernel(vk, reps, [&] {
            vk.cmd_dispatch(pipes.topk, vk.pipe_layout_fused, ds_topk, &tpc, sizeof(tpc), 1, 1, 1);
        });
        r.attn_ms_decode = bench_kernel(vk, reps, [&] {
            AttnPC x = apc;
            x.nb = 1;
            x.nsplit = 32;
            vk.cmd_dispatch(pipes.attn, vk.pipe_layout_fused, ds_attn, &x, sizeof(x), 2, 1, 32);
            vk.cmd_barrier();
            vk.cmd_dispatch(pipes.attn_merge, vk.pipe_layout_fused, ds_attn, &x, sizeof(x), 2, 1, 1);
        });
        r.query_ms_batch = bench_kernel(vk, reps, [&] {
            vk.cmd_dispatch(pipes.query, vk.pipe_layout_fused, ds_query, &qpc, sizeof(qpc), 4, in.nb, 1);
        });
        r.score_ms_batch = bench_kernel(vk, reps, [&] {
            vk.cmd_dispatch(pipes.score, vk.pipe_layout_fused, ds_score, &spc, sizeof(spc), (pool_pairs + 255) / 256, in.nb, 1);
        });
        r.topk_ms_batch = bench_kernel(vk, reps, [&] {
            vk.cmd_dispatch(pipes.topk, vk.pipe_layout_fused, ds_topk, &tpc, sizeof(tpc), in.nb, 1, 1);
        });
        r.attn_ms_batch = bench_kernel(vk, reps, [&] {
            attn_part(apc, in.nb, nsplit);
            vk.cmd_barrier();
            vk.cmd_dispatch(pipes.attn_merge, vk.pipe_layout_fused, ds_attn, &apc, sizeof(apc), 2, in.nb, 1);
        });
    }

    destroy_all(vk, {&qkv_b, &kv_b, &norms_b, &rawq_b, &idxn_b, &qprep_b, &pool_b, &score_b, &io_b, &state_b});
    return r;
}

static std::vector<uint32_t> patterned_kv(uint32_t ctx) {
    std::vector<uint32_t> kv(size_t(ctx) * 2 * 72);
    for (size_t row = 0; row < size_t(ctx) * 2; ++row) {
        for (uint32_t u = 0; u < 72; ++u) {
            uint32_t x;
            if ((u % 9) == 0) {
                x = 0x30003000u;
            } else {
                x = 0x12345678u ^ uint32_t(row * 0x9e3779b9u) ^ (u * 0x85ebca6bu);
            }
            kv[row * 72 + u] = x;
        }
    }
    return kv;
}

static CaseInput random_case(uint32_t ctx, uint32_t nb, uint32_t seed,
                             const std::vector<float>& attn_norms, const std::vector<float>& idx_qnorm) {
    if (nb > ctx) throw std::runtime_error("batch larger than context");
    CaseInput in;
    in.ctx = ctx;
    in.nb = nb;
    in.pos0 = ctx - nb;
    in.pool_cap = (ctx + 3) / 4;
    in.attn_norms = attn_norms;
    in.idx_qnorm = idx_qnorm;
    in.pools.init(in.pool_cap);
    in.kv = patterned_kv(ctx);
    in.qkv.resize(size_t(nb) * qsa::QKV_STRIDE);
    in.rawq.resize(size_t(nb) * 512);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.65f);
    for (float& x : in.qkv) x = nd(rng);
    for (float& x : in.rawq) x = nd(rng);
    std::uniform_real_distribution<float> ud(-0.8f, 0.8f);
    for (uint32_t d = 0; d < qsa::IDX_DIM; ++d) {
        for (uint32_t p = 0; p < in.pool_cap; ++p) in.pools.set_pooled(d, p, ud(rng));
    }
    return in;
}

struct PoolPC {
    uint32_t pos0, nb, first_pool, pool_cap, pool_pairs;
    float eps, theta;
};

struct TailPC {
    uint32_t pos0, nb;
};

static bool test_random_pool_cases(VkBackend& vk, const Pipes& pipes, const std::vector<float>& idx_knorm) {
    bool ok = true;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    const uint32_t pool_cap = 16, pool_pairs = 8;
    struct Spec { uint32_t pos0, nb; };
    const Spec specs[] = {{2, 17}, {5, 2}, {6, 7}, {3, 1}, {1, 31}};
    for (const Spec& spec : specs) {
        qsa::PoolState cpu;
        cpu.init(pool_cap);
        std::vector<float> acc0(128);
        if ((spec.pos0 & 3u) != 0) {
            for (float& x : acc0) x = nd(rng);
            std::copy(acc0.begin(), acc0.end(), cpu.acc.begin());
        } else {
            std::fill(acc0.begin(), acc0.end(), 0.0f);
        }
        std::vector<float> raw(size_t(spec.nb) * 128);
        for (float& x : raw) x = nd(rng);
        qsa::ingest_keys(cpu, raw.data(), spec.pos0, spec.nb, idx_knorm.data(), 1e-6f, 1e7f);

        std::vector<uint32_t> packed(size_t(128) * pool_pairs, 0);
        VkBuf raw_b = uploaded_buffer(vk, raw.data(), raw.size() * 4);
        VkBuf pool_b = uploaded_buffer(vk, packed.data(), packed.size() * 4);
        VkBuf norm_b = uploaded_buffer(vk, idx_knorm.data(), idx_knorm.size() * 4);
        VkBuf state_b = uploaded_buffer(vk, acc0.data(), acc0.size() * 4);
        VkDescriptorSet ds = vk.alloc_ds4(raw_b, 0, pool_b, 0, norm_b, 0, state_b, 0);
        uint32_t first_pool = spec.pos0 / 4;
        uint32_t n_new = (spec.pos0 + spec.nb) / 4 - spec.pos0 / 4;
        PoolPC ppc{spec.pos0, spec.nb, first_pool, pool_cap, pool_pairs, 1e-6f, 1e7f};
        TailPC tpc{spec.pos0, spec.nb};
        vk.begin_batch();
        if (n_new) vk.cmd_dispatch(pipes.pool, vk.pipe_layout_fused, ds, &ppc, sizeof(ppc), n_new, 1, 1);
        vk.cmd_barrier();
        vk.cmd_dispatch(pipes.tail, vk.pipe_layout_fused, ds, &tpc, sizeof(tpc), 1, 1, 1);
        vk.cmd_barrier();
        vk.submit_batch();
        vk.drain();
        vk.download_from_offset(pool_b, 0, packed.data(), packed.size() * 4);
        std::vector<float> accgpu(128);
        vk.download_from_offset(state_b, 0, accgpu.data(), accgpu.size() * 4);

        std::vector<float> gv, cv;
        for (uint32_t p = first_pool; p < first_pool + n_new; ++p) {
            for (uint32_t d = 0; d < 128; ++d) {
                uint32_t w = packed[size_t(d) * pool_pairs + p / 2];
                uint16_t h = uint16_t((w >> ((p & 1u) * 16u)) & 0xffffu);
                gv.push_back(qsa::f16_to_f32(h));
                cv.push_back(cpu.pooled_at(d, p));
            }
        }
        Stats ps = gv.empty() ? Stats{} : compare_vec(gv, cv);
        Stats as = compare_vec(accgpu, std::vector<float>(cpu.acc.begin(), cpu.acc.end()));
        bool one = (gv.empty() || (ps.cos > 0.99999 && ps.maxrel < 2e-3)) && as.maxabs < 1e-5;
        ok &= one;
        printf("pool pos0=%u B=%u new=%u cos=%.7f maxrel=%.2e tail_abs=%.2e [%s]\n",
               spec.pos0, spec.nb, n_new, ps.cos, ps.maxrel, as.maxabs, one ? "PASS" : "FAIL");
        destroy_all(vk, {&raw_b, &pool_b, &norm_b, &state_b});
    }
    return ok;
}

static bool test_random_case(VkBackend& vk, const Pipes& pipes, uint32_t ctx, uint32_t nb,
                             const std::vector<float>& attn_norms, const std::vector<float>& idx_qnorm,
                             bool dense_check, bool bench) {
    CaseInput in = random_case(ctx, nb, uint32_t(1000 + ctx + nb), attn_norms, idx_qnorm);
    CaseResult gpu = run_gpu_case(vk, pipes, in, bench);
    uint32_t check_tokens = std::min(nb, 4u);
    bool ok = true;

    std::vector<float> qref(gpu.qprep.size());
    qsa::prepare_queries(in.rawq.data(), in.pos0, nb, idx_qnorm.data(), in.eps, in.theta, qref.data());
    Stats qs = compare_vec(gpu.qprep, qref);
    bool qok = qs.cos > 0.99999 && qs.maxrel < 1e-3;
    ok &= qok;
    printf("ctx=%u B=%u query cos=%.7f maxrel=%.2e maxabs=%.2e [%s]\n", ctx, nb, qs.cos, qs.maxrel, qs.maxabs, qok ? "PASS" : "FAIL");

    double worst_cos = 1.0, worst_rel = 0.0, worst_abs = 0.0;
    int sel_bad = 0, sel_ties = 0;
    for (uint32_t ci = 0; ci < check_tokens; ++ci) {
        uint32_t bt = nb - check_tokens + ci;
        uint32_t pos = in.pos0 + bt;
        uint32_t nvis = (pos + 1) / qsa::KPOOL;
        std::vector<float> rowref(in.pool_cap, -std::numeric_limits<float>::infinity());
        for (uint32_t p = 0; p < nvis; ++p) {
            rowref[p] = qsa::score_pool(in.pools, gpu.qprep.data() + size_t(bt) * 512, p);
        }
        std::vector<float> gpu_score_row(gpu.scores.begin() + size_t(bt) * in.pool_cap,
                                         gpu.scores.begin() + size_t(bt + 1) * in.pool_cap);
        Stats ss = compare_score_rows(gpu_score_row, rowref, 1, in.pool_cap, pos);
        worst_cos = std::min(worst_cos, ss.cos);
        worst_rel = std::max(worst_rel, ss.maxrel);
        worst_abs = std::max(worst_abs, ss.maxabs);
        std::vector<int32_t> cpu_sel = qsa::select_top(rowref.data(), nvis);
        SelCmp sc = compare_selection(gpu.sel.data() + size_t(bt) * 512, cpu_sel, rowref.data(), nvis);
        sel_bad += sc.bad;
        sel_ties += sc.ties;
    }
    bool sok = worst_cos > 0.99999 && sel_bad == 0;
    ok &= sok;
    printf("ctx=%u B=%u score cos=%.7f maxrel=%.2e maxabs=%.2e sel_bad=%d ties=%d [%s]\n",
           ctx, nb, worst_cos, worst_rel, worst_abs, sel_bad, sel_ties, sok ? "PASS" : "FAIL");

    double attn_cos = 1.0, attn_rel = 0.0, attn_abs = 0.0, dense_cos = 1.0, dense_rel = 0.0;
    for (uint32_t ci = 0; ci < check_tokens; ++ci) {
        uint32_t bt = nb - check_tokens + ci;
        uint32_t pos = in.pos0 + bt;
        uint32_t nvis = (pos + 1) / qsa::KPOOL;
        uint32_t nsel = std::min(nvis, qsa::TOP_POOLS);
        std::vector<int32_t> sel(512);
        for (uint32_t i = 0; i < 512; ++i) sel[i] = int32_t(gpu.sel[size_t(bt) * 512 + i]);
        std::vector<float> refout(4096);
        qsa::attention_sparse(in.qkv.data() + size_t(bt) * qsa::QKV_STRIDE, gpu.kv_ref.data(), ctx,
                              pos, sel.data(), nsel, attn_norms.data(), in.eps, in.theta, refout.data(), HAD != 0);
        std::vector<float> gpu_out_row(gpu.out.begin() + size_t(bt) * 4096,
                                       gpu.out.begin() + size_t(bt + 1) * 4096);
        Stats st = compare_vec(gpu_out_row, refout, 4096);
        attn_cos = std::min(attn_cos, st.cos);
        attn_rel = std::max(attn_rel, st.maxrel);
        attn_abs = std::max(attn_abs, st.maxabs);
        if (dense_check) {
            std::vector<float> denseout(4096);
            qsa::attention_dense(in.qkv.data() + size_t(bt) * qsa::QKV_STRIDE, gpu.kv_ref.data(), ctx,
                                 pos, attn_norms.data(), in.eps, in.theta, denseout.data(), HAD != 0);
            std::vector<float> gpu_dense_row(gpu.out.begin() + size_t(bt) * 4096,
                                             gpu.out.begin() + size_t(bt + 1) * 4096);
            Stats ds = compare_vec(gpu_dense_row, denseout, 4096);
            dense_cos = std::min(dense_cos, ds.cos);
            dense_rel = std::max(dense_rel, ds.maxrel);
        }
    }
    bool aok = attn_cos > 0.99999 && attn_rel < 1e-3;
    bool dok = !dense_check || (dense_cos > 0.99999 && dense_rel < 1e-3);
    ok &= aok && dok;
    printf("ctx=%u B=%u attn cos=%.7f maxrel=%.2e maxabs=%.2e [%s]", ctx, nb, attn_cos, attn_rel, attn_abs, aok ? "PASS" : "FAIL");
    if (dense_check) printf(" dense cos=%.7f maxrel=%.2e [%s]", dense_cos, dense_rel, dok ? "PASS" : "FAIL");
    printf("\n");
    if (bench) {
        printf("ctx=%u decode ms query=%.3f score=%.3f topk=%.3f attn=%.3f\n",
               ctx, gpu.query_ms_decode, gpu.score_ms_decode, gpu.topk_ms_decode, gpu.attn_ms_decode);
        printf("ctx=%u batch%u ms query=%.3f score=%.3f topk=%.3f attn=%.3f\n",
               ctx, nb, gpu.query_ms_batch, gpu.score_ms_batch, gpu.topk_ms_batch, gpu.attn_ms_batch);
    }
    return ok;
}

static bool test_golden_pool(VkBackend& vk, const Pipes& pipes, const std::vector<float>& idx_knorm) {
    TensorBin raw = load_tensor_bin("toktest_tmp/q4ref/short/indexer_k_raw-3.0.bin");
    TensorBin golden = load_tensor_bin("toktest_tmp/q4ref/short/indexer_pool_k_new-3.0.bin");
    uint32_t nb = 30, pool_cap = 8, pool_pairs = 4;
    qsa::PoolState cpu;
    cpu.init(pool_cap);
    qsa::ingest_keys(cpu, raw.data.data(), 0, nb, idx_knorm.data(), 1e-6f, 1e7f);

    std::vector<uint32_t> packed(128 * pool_pairs, 0);
    std::vector<float> acc0(128, 0.0f);
    VkBuf raw_b = uploaded_buffer(vk, raw.data.data(), raw.data.size() * 4);
    VkBuf pool_b = uploaded_buffer(vk, packed.data(), packed.size() * 4);
    VkBuf norm_b = uploaded_buffer(vk, idx_knorm.data(), idx_knorm.size() * 4);
    VkBuf state_b = uploaded_buffer(vk, acc0.data(), acc0.size() * 4);
    VkDescriptorSet ds = vk.alloc_ds4(raw_b, 0, pool_b, 0, norm_b, 0, state_b, 0);
    PoolPC ppc{0, nb, 0, pool_cap, pool_pairs, 1e-6f, 1e7f};
    TailPC tpc{0, nb};
    vk.begin_batch();
    vk.cmd_dispatch(pipes.pool, vk.pipe_layout_fused, ds, &ppc, sizeof(ppc), 7, 1, 1);
    vk.cmd_barrier();
    vk.cmd_dispatch(pipes.tail, vk.pipe_layout_fused, ds, &tpc, sizeof(tpc), 1, 1, 1);
    vk.cmd_barrier();
    vk.submit_batch();
    vk.drain();
    vk.download_from_offset(pool_b, 0, packed.data(), packed.size() * 4);
    std::vector<float> accgpu(128);
    vk.download_from_offset(state_b, 0, accgpu.data(), accgpu.size() * 4);

    std::vector<float> gpuvals, cpuvals, goldvals;
    for (uint32_t p = 0; p < 7; ++p) {
        for (uint32_t d = 0; d < 128; ++d) {
            uint32_t w = packed[size_t(d) * pool_pairs + p / 2];
            uint16_t h = uint16_t((w >> ((p & 1) * 16)) & 0xffffu);
            gpuvals.push_back(qsa::f16_to_f32(h));
            cpuvals.push_back(cpu.pooled_at(d, p));
            goldvals.push_back(golden.data[size_t(p) * 128 + d]);
        }
    }
    Stats gc = compare_vec(gpuvals, cpuvals);
    Stats gg = compare_vec(cpuvals, goldvals);
    Stats ac = compare_vec(accgpu, std::vector<float>(cpu.acc.begin(), cpu.acc.end()));
    bool ok = gc.cos > 0.99999 && gc.maxrel < 1e-3 && gg.cos > 0.9999 && ac.maxabs < 1e-5;
    printf("golden pool gpu/cpu cos=%.7f maxrel=%.2e cpu/golden cos=%.7f maxrel=%.2e tail_abs=%.2e [%s]\n",
           gc.cos, gc.maxrel, gg.cos, gg.maxrel, ac.maxabs, ok ? "PASS" : "FAIL");
    destroy_all(vk, {&raw_b, &pool_b, &norm_b, &state_b});
    return ok;
}

static SelCmp compare_gpu_golden_selection(const uint32_t* gpu, const float* golden,
                                           const float* scores, uint32_t nvis) {
    uint32_t n = std::min(nvis, qsa::TOP_POOLS);
    std::set<int32_t> gs, rs;
    for (uint32_t i = 0; i < n; ++i) {
        gs.insert(int32_t(gpu[i]));
        rs.insert(int32_t(std::lround(golden[i])));
    }
    std::vector<float> ordered(scores, scores + nvis);
    std::sort(ordered.begin(), ordered.end(), std::greater<float>());
    float cutoff = n ? ordered[n - 1] : 0.0f;
    std::vector<int32_t> gonly, ronly;
    std::set_difference(gs.begin(), gs.end(), rs.begin(), rs.end(), std::back_inserter(gonly));
    std::set_difference(rs.begin(), rs.end(), gs.begin(), gs.end(), std::back_inserter(ronly));
    SelCmp r;
    for (int32_t x : gonly) {
        if (scores[x] == cutoff) ++r.ties;
        else ++r.bad;
    }
    for (int32_t x : ronly) {
        if (scores[x] == cutoff) ++r.ties;
        else ++r.bad;
    }
    return r;
}

static bool test_golden_indexer(VkBackend& vk, const Pipes& pipes) {
    TensorBin tk = load_tensor_bin("toktest_tmp/q4ref/long/indexer_k-3.0.bin");
    TensorBin tq = load_tensor_bin("toktest_tmp/q4ref/long/indexer_q-3.0.bin");
    TensorBin ts = load_tensor_bin("toktest_tmp/q4ref/long/indexer_score-3.0.bin");
    TensorBin tt = load_tensor_bin("toktest_tmp/q4ref/long/indexer_top_k-3.0.bin");
    TensorBin tm = load_tensor_bin("toktest_tmp/q4ref/long/kq_mask_qsa-3.0.bin");
    uint32_t pool_cap = 1152, pool_pairs = 576, nb = 4, pos0 = 4533;
    qsa::PoolState cpu;
    cpu.init(pool_cap);
    for (uint32_t p = 0; p < pool_cap; ++p) {
        for (uint32_t d = 0; d < 128; ++d) cpu.set_pooled(d, p, tk.data[size_t(p) * 128 + d]);
    }
    std::vector<uint32_t> packed(128 * pool_pairs, 0);
    for (uint32_t d = 0; d < 128; ++d) {
        for (uint32_t pp = 0; pp < pool_pairs; ++pp) {
            packed[size_t(d) * pool_pairs + pp] =
                uint32_t(cpu.pooled[size_t(d) * pool_cap + pp * 2]) |
                (uint32_t(cpu.pooled[size_t(d) * pool_cap + pp * 2 + 1]) << 16);
        }
    }
    uint32_t sel_words = nb * 512;
    std::vector<uint32_t> io0(sel_words, 0);
    VkBuf q_b = uploaded_buffer(vk, tq.data.data(), tq.data.size() * 4);
    VkBuf pool_b = uploaded_buffer(vk, packed.data(), packed.size() * 4);
    VkBuf score_b = device_buffer(vk, size_t(nb) * pool_cap * 4);
    VkBuf io_b = uploaded_buffer(vk, io0.data(), io0.size() * 4);
    VkDescriptorSet ds_score = vk.alloc_ds4(q_b, 0, pool_b, 0, score_b, 0, io_b, 0);
    VkDescriptorSet ds_topk = vk.alloc_ds4(score_b, 0, io_b, 0, io_b, 0, io_b, 0);
    ScorePC spc{pos0, pool_cap, pool_pairs, pool_cap};
    TopkPC tpc{pos0, pool_cap, pool_cap, 512};
    vk.begin_batch();
    vk.cmd_dispatch(pipes.score, vk.pipe_layout_fused, ds_score, &spc, sizeof(spc), (pool_pairs + 255) / 256, nb, 1);
    vk.cmd_barrier();
    vk.cmd_dispatch(pipes.topk, vk.pipe_layout_fused, ds_topk, &tpc, sizeof(tpc), nb, 1, 1);
    vk.cmd_barrier();
    vk.submit_batch();
    vk.drain();
    std::vector<float> gpu_score(size_t(nb) * pool_cap);
    std::vector<uint32_t> gpu_sel(sel_words);
    vk.download_from_offset(score_b, 0, gpu_score.data(), gpu_score.size() * 4);
    vk.download_from_offset(io_b, 0, gpu_sel.data(), gpu_sel.size() * 4);

    double worst_gpu_cos = 1.0, worst_gpu_rel = 0.0, worst_cpu_cos = 1.0;
    int bad = 0, ties = 0, mask_bad = 0;
    for (uint32_t bt = 0; bt < nb; ++bt) {
        uint32_t pos = pos0 + bt;
        uint32_t nvis = (pos + 1) / 4;
        std::vector<float> rowcpu(pool_cap, -std::numeric_limits<float>::infinity());
        for (uint32_t p = 0; p < nvis; ++p) rowcpu[p] = qsa::score_pool(cpu, tq.data.data() + size_t(bt) * 512, p);
        std::vector<float> grow(gpu_score.begin() + size_t(bt) * pool_cap, gpu_score.begin() + size_t(bt + 1) * pool_cap);
        std::vector<float> ggold(ts.data.begin() + size_t(bt) * pool_cap, ts.data.begin() + size_t(bt + 1) * pool_cap);
        Stats sg = compare_score_rows(grow, ggold, 1, pool_cap, pos);
        Stats sc = compare_score_rows(rowcpu, ggold, 1, pool_cap, pos);
        worst_gpu_cos = std::min(worst_gpu_cos, sg.cos);
        worst_gpu_rel = std::max(worst_gpu_rel, sg.maxrel);
        worst_cpu_cos = std::min(worst_cpu_cos, sc.cos);
        SelCmp cmp = compare_gpu_golden_selection(gpu_sel.data() + size_t(bt) * 512,
                                                  tt.data.data() + size_t(bt) * 512, rowcpu.data(), nvis);
        bad += cmp.bad;
        ties += cmp.ties;
        uint32_t nsp = std::min(nvis, qsa::TOP_POOLS);
        std::set<int32_t> want, got;
        for (uint32_t i = 0; i < nsp; ++i) {
            int32_t pool = int32_t(gpu_sel[size_t(bt) * 512 + i]);
            for (uint32_t k = 0; k < 4; ++k) want.insert(pool * 4 + int32_t(k));
        }
        for (uint32_t k = 0; k < qsa::tail_len(pos); ++k) want.insert(int32_t(pos - k));
        for (uint32_t cell = 0; cell < 4608; ++cell) {
            if (tm.data[size_t(bt) * 4608 + cell] == 0.0f) got.insert(int32_t(cell));
        }
        std::vector<int32_t> only_want, only_got;
        std::set_difference(want.begin(), want.end(), got.begin(), got.end(), std::back_inserter(only_want));
        std::set_difference(got.begin(), got.end(), want.begin(), want.end(), std::back_inserter(only_got));
        mask_bad += int(only_want.size() + only_got.size());
    }
    bool ok = worst_gpu_cos > 0.9999 && worst_gpu_rel < 1e-3 && bad == 0 && mask_bad == 0;
    printf("golden indexer gpu/golden cos=%.7f maxrel=%.2e cpu/golden cos=%.7f sel_bad=%d ties=%d mask_bad=%d [%s]\n",
           worst_gpu_cos, worst_gpu_rel, worst_cpu_cos, bad, ties, mask_bad, ok ? "PASS" : "FAIL");
    destroy_all(vk, {&q_b, &pool_b, &score_b, &io_b});
    return ok;
}

static void attention_dense_float_batch(const std::vector<float>& qkv, uint32_t nb,
                                        const float* norms, float eps, float theta,
                                        std::vector<float>& out) {
    out.assign(size_t(nb) * 4096, 0.0f);
    for (uint32_t bt = 0; bt < nb; ++bt) {
        uint32_t pos = bt;
        const float* token = qkv.data() + size_t(bt) * qsa::QKV_STRIDE;
        std::array<float, 4096> qrot{};
        qsa::prepare_attention_q(token, norms, pos, eps, theta, qrot.data());
        for (uint32_t h = 0; h < qsa::N_HEADS; ++h) {
            uint32_t kvh = h / 8;
            std::array<float, qsa::HEAD_DIM> acc{};
            float m = -1e30f, l = 0.0f;
            for (uint32_t cell = 0; cell <= pos; ++cell) {
                const float* ksrc = qkv.data() + size_t(cell) * qsa::QKV_STRIDE + 8192 + kvh * 256;
                const float* vsrc = qkv.data() + size_t(cell) * qsa::QKV_STRIDE + 8704 + kvh * 256;
                std::array<float, qsa::HEAD_DIM> key{};
                std::copy_n(ksrc, qsa::HEAD_DIM, key.data());
                qsa::rms_norm(key.data(), qsa::HEAD_DIM, norms + 256, eps);
                qsa::rope_neox64(key.data(), qsa::HEAD_DIM, cell, theta);
                float dot = 0.0f;
                for (uint32_t d = 0; d < qsa::HEAD_DIM; ++d) dot += qrot[h * 256 + d] * key[d];
                float score = dot * 0.0625f;
                float mx = std::max(m, score);
                float rescale = std::exp(m - mx);
                l *= rescale;
                for (uint32_t d = 0; d < qsa::HEAD_DIM; ++d) acc[d] *= rescale;
                m = mx;
                float p = std::exp(score - m);
                l += p;
                for (uint32_t d = 0; d < qsa::HEAD_DIM; ++d) acc[d] += p * vsrc[d];
            }
            for (uint32_t d = 0; d < qsa::HEAD_DIM; ++d) {
                float gate = token[h * 512 + 256 + d];
                float sig = 1.0f / (1.0f + std::exp(-gate));
                out[size_t(bt) * 4096 + h * 256 + d] = acc[d] / l * sig;
            }
        }
    }
}

static bool test_golden_attention(VkBackend& vk, const Pipes& pipes,
                                  const std::vector<float>& attn_norms, const std::vector<float>& idx_qnorm) {
    TensorBin qfull = load_tensor_bin("toktest_tmp/q4ref/short/Qcur_full-3.0.bin");
    TensorBin kcur = load_tensor_bin("toktest_tmp/q4ref/short/Kcur-3.0.bin");
    TensorBin vcur = load_tensor_bin("toktest_tmp/q4ref/short/Vcur-3.0.bin");
    TensorBin golden = load_tensor_bin("toktest_tmp/q4ref/short/attn_gated-3.0.bin");
    uint32_t ctx = 32, nb = 30;
    CaseInput in;
    in.ctx = ctx;
    in.nb = nb;
    in.pos0 = 0;
    in.pool_cap = 8;
    in.attn_norms = attn_norms;
    in.idx_qnorm = idx_qnorm;
    in.pools.init(in.pool_cap);
    in.kv = patterned_kv(ctx);
    in.qkv.assign(size_t(nb) * qsa::QKV_STRIDE, 0.0f);
    in.rawq.assign(size_t(nb) * 512, 0.0f);
    std::mt19937 rng(19);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    for (float& x : in.rawq) x = ud(rng);
    for (uint32_t d = 0; d < 128; ++d) {
        for (uint32_t p = 0; p < in.pool_cap; ++p) in.pools.set_pooled(d, p, ud(rng));
    }
    for (uint32_t bt = 0; bt < nb; ++bt) {
        float* dst = in.qkv.data() + size_t(bt) * qsa::QKV_STRIDE;
        std::memcpy(dst, qfull.data.data() + size_t(bt) * 8192, 8192 * 4);
        std::memcpy(dst + 8192, kcur.data.data() + size_t(bt) * 512, 512 * 4);
        std::memcpy(dst + 8704, vcur.data.data() + size_t(bt) * 512, 512 * 4);
    }
    CaseResult gpu = run_gpu_case(vk, pipes, in, false);
    double acos = 1.0, arel = 0.0, gcos = 1.0, grel = 0.0, gabs = 0.0;
    for (uint32_t bt = 0; bt < nb; ++bt) {
        uint32_t pos = bt;
        uint32_t nvis = (pos + 1) / 4;
        std::vector<int32_t> sel(512);
        for (uint32_t i = 0; i < 512; ++i) sel[i] = int32_t(gpu.sel[size_t(bt) * 512 + i]);
        std::vector<float> refout(4096);
        qsa::attention_sparse(in.qkv.data() + size_t(bt) * qsa::QKV_STRIDE, gpu.kv_ref.data(), ctx,
                              pos, sel.data(), nvis, attn_norms.data(), in.eps, in.theta, refout.data(), HAD != 0);
        std::vector<float> grow(gpu.out.begin() + size_t(bt) * 4096, gpu.out.begin() + size_t(bt + 1) * 4096);
        Stats st = compare_vec(grow, refout, 4096);
        acos = std::min(acos, st.cos);
        arel = std::max(arel, st.maxrel);
        std::vector<float> goldrow(golden.data.begin() + size_t(bt) * 4096, golden.data.begin() + size_t(bt + 1) * 4096);
        Stats gt = compare_vec(grow, goldrow, 4096);
        gcos = std::min(gcos, gt.cos);
        grel = std::max(grel, gt.maxrel);
        gabs = std::max(gabs, gt.maxabs);
    }
    std::vector<float> floatout;
    attention_dense_float_batch(in.qkv, nb, attn_norms.data(), in.eps, in.theta, floatout);
    Stats fs = compare_vec(floatout, golden.data, golden.data.size());
    bool ok = acos > 0.99999 && arel < 1.5e-3;
    printf("golden attention gpu/cpu-q4 cos=%.7f maxrel=%.2e [%s] gpu/llama-f16 cos=%.7f maxrel=%.2e maxabs=%.2e cpu-float/llama cos=%.7f maxrel=%.2e maxabs=%.2e\n",
           acos, arel, ok ? "PASS" : "FAIL", gcos, grel, gabs, fs.cos, fs.maxrel, fs.maxabs);
    return ok;
}

int main(int argc, char** argv) {
    const char* shaders = argc > 1 ? argv[1] : "build_dev";
    const char* model = argc > 2 ? argv[2] : "C:/Users/mfauz/qwen4-models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf";
    try {
        VkBackend vk;
        vk.init(shaders, 420);
        Pipes pipes = load_pipes(vk, shaders);
        GgufFile gf;
        gf.open(model);
        std::vector<float> attn_qnorm = load_tensor_f32(gf, "blk.3.attn_q_norm.weight");
        std::vector<float> attn_knorm = load_tensor_f32(gf, "blk.3.attn_k_norm.weight");
        std::vector<float> idx_qnorm = load_tensor_f32(gf, "blk.3.indexer.q_norm.weight");
        std::vector<float> idx_knorm = load_tensor_f32(gf, "blk.3.indexer.k_norm.weight");
        std::vector<float> attn_norms(512);
        std::copy(attn_qnorm.begin(), attn_qnorm.end(), attn_norms.begin());
        std::copy(attn_knorm.begin(), attn_knorm.end(), attn_norms.begin() + 256);

        bool ok = true;
        ok &= test_golden_pool(vk, pipes, idx_knorm);
        ok &= test_random_pool_cases(vk, pipes, idx_knorm);
        ok &= test_golden_indexer(vk, pipes);
        ok &= test_golden_attention(vk, pipes, attn_norms, idx_qnorm);
        ok &= test_random_case(vk, pipes, 100, 8, attn_norms, idx_qnorm, true, false);
        ok &= test_random_case(vk, pipes, 1024, 1024, attn_norms, idx_qnorm, true, false);
        ok &= test_random_case(vk, pipes, 2051, 1, attn_norms, idx_qnorm, true, false);
        ok &= test_random_case(vk, pipes, 2051, 8, attn_norms, idx_qnorm, true, false);
        ok &= test_random_case(vk, pipes, 4537, 8, attn_norms, idx_qnorm, false, false);
        ok &= test_random_case(vk, pipes, 40000, 1, attn_norms, idx_qnorm, false, false);
        ok &= test_random_case(vk, pipes, 40000, 8, attn_norms, idx_qnorm, false, false);
        ok &= test_random_case(vk, pipes, 32768, 8, attn_norms, idx_qnorm, false, true);
        ok &= test_random_case(vk, pipes, 131072, 8, attn_norms, idx_qnorm, false, true);
        ok &= test_random_case(vk, pipes, 262144, 8, attn_norms, idx_qnorm, false, true);
        printf("QSA test %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "vk_qsa_test error: %s\n", e.what());
        return 1;
    }
}
