#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "quants.hpp"
#include "vk_backend.hpp"

using namespace q35;

static constexpr uint32_t HID = 2048;
static constexpr uint32_t HC = 4;
static constexpr uint32_t RLEN = 8192;
static constexpr uint32_t LO_N = 256;
static constexpr uint32_t M_INJ = 260;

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

static VkPipeline load_pipe(const VkBackend& vk, const std::string& path, bool fused) {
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
    cpci.layout = fused ? vk.pipe_layout_fused : vk.pipe_layout;
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vk.vkCreateComputePipelines(vk.device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));
    vk.vkDestroyShaderModule(vk.device, sm, nullptr);
    return pipe;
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

struct Q8Tensor {
    uint32_t M = 0, K = 0;
    std::vector<uint8_t> packed;
    std::vector<float> deq;
};

static Q8Tensor load_q8_tensor(GgufFile& gf, const std::string& name) {
    const TensorInfo& ti = gf.req(name);
    if (ti.type != GgmlType::Q8_0) throw std::runtime_error(name + " is not Q8_0");
    Q8Tensor t;
    t.K = uint32_t(ti.dims[0]);
    t.M = uint32_t(ti.dims[1]);
    t.packed.resize(ti.total_bytes());
    std::memcpy(t.packed.data(), ti.data, t.packed.size());
    t.deq.resize(size_t(t.M) * t.K);
    size_t rb = ti.row_bytes();
    for (uint32_t r = 0; r < t.M; ++r)
        dequantize_row(ti.type, ti.data + size_t(r) * rb, t.deq.data() + size_t(r) * t.K, t.K);
    return t;
}

static std::vector<float> load_f32_tensor(GgufFile& gf, const std::string& name) {
    const TensorInfo& ti = gf.req(name);
    if (ti.type != GgmlType::F32) throw std::runtime_error(name + " is not F32");
    size_t n = size_t(ti.dims[0]) * ti.dims[1] * ti.dims[2] * ti.dims[3];
    std::vector<float> out(n);
    std::memcpy(out.data(), ti.data, n * sizeof(float));
    return out;
}

static float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static float silu(float x) { return x / (1.0f + std::exp(-x)); }

static void cpu_hc_mix(const std::vector<float>& res, const std::vector<float>& normw,
                       const Q8Tensor& down, const Q8Tensor& up, uint32_t B,
                       std::vector<float>& xn, std::vector<float>& lo, std::vector<float>& mixed) {
    xn.assign(size_t(B) * RLEN, 0.0f);
    lo.assign(size_t(B) * down.M, 0.0f);
    mixed.assign(size_t(B) * HID, 0.0f);
    for (uint32_t bt = 0; bt < B; ++bt) {
        float* xnbt = xn.data() + size_t(bt) * RLEN;
        const float* rbt = res.data() + size_t(bt) * RLEN;
        for (uint32_t s = 0; s < HC; ++s) {
            double ss = 0.0;
            for (uint32_t i = 0; i < HID; ++i) {
                float v = rbt[s * HID + i];
                ss += double(v) * v;
            }
            float inv = 1.0f / std::sqrt(float(ss / HID + 1e-6));
            for (uint32_t i = 0; i < HID; ++i)
                xnbt[s * HID + i] = rbt[s * HID + i] * inv * normw[s * HID + i];
        }
        float* lobt = lo.data() + size_t(bt) * down.M;
        for (uint32_t r = 0; r < down.M; ++r) {
            const float* w = down.deq.data() + size_t(r) * down.K;
            float acc = 0.0f;
            for (uint32_t k = 0; k < down.K; ++k) acc += w[k] * xnbt[k];
            acc *= 0.25f;
            lobt[r] = r < LO_N ? silu(acc) : acc;
        }
        float* mbt = mixed.data() + size_t(bt) * HID;
        for (uint32_t s = 0; s < HC; ++s) {
            for (uint32_t i = 0; i < HID; ++i) {
                uint32_t row = s * HID + i;
                const float* w = up.deq.data() + size_t(row) * up.K;
                float acc = 0.0f;
                for (uint32_t k = 0; k < up.K; ++k) acc += w[k] * lobt[k];
                mbt[i] += xnbt[row] * sigmoid(acc) * 0.25f;
            }
        }
    }
}

struct NormPC { uint32_t w_off; float eps; uint32_t r_stride; uint32_t pad; };
struct SplitPC { uint32_t M, K, w_off, x_stride, split, chunk_blocks, pad0, w_bytes; };
struct ReducePC { uint32_t M, split, lo_n; float scale; uint32_t y_stride, pad0, pad1, pad2; };
struct UpPC { uint32_t K, w_off, xn_stride, y_stride, hidden, lo_stride, pad1, w_bytes; };
struct CombPC { uint32_t inj_off, r_stride, b_stride, inj_stride; };
struct DownBatchPC { uint32_t M, K, B, y_stride, x_stride, w_off; float scale; uint32_t lo_n; };
struct DownBatchSplitPC { uint32_t M, K, B, x_stride, w_off, split, chunk_blocks, pad; };
struct CollectPC { uint32_t xn_stride, gate_stride, y_stride, compact_rows; };
struct GemmPC { uint32_t M, K, B, y_stride, x_stride, add_mode, w_off, pad; };

static double time_op(VkBackend& vk, uint32_t iters, const std::function<void()>& record) {
    auto run = [&]() {
        vk.begin_batch();
        for (uint32_t i = 0; i < iters; ++i) {
            record();
            vk.cmd_barrier();
        }
        vk.submit_batch();
        vk.wait_batch();
    };
    run();
    auto t0 = std::chrono::steady_clock::now();
    run();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}

static void print_stat(const char* name, const Stats& s, bool ok) {
    printf("%s cos=%.7f maxrel=%.2e maxabs=%.2e [%s]\n", name, s.cos, s.maxrel, s.maxabs, ok ? "PASS" : "FAIL");
}

int main(int argc, char** argv) {
    const char* shaders = argc > 1 ? argv[1] : "build_dev";
    const char* model = argc > 2 ? argv[2] : "C:/Users/mfauz/qwen4-models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf";
    try {
        VkBackend vk;
        vk.init(shaders, 420);
        const std::string dir = shaders;

        VkPipeline p_norm = load_pipe(vk, dir + "/hc_norm.spv", false);
        VkPipeline p_split = load_pipe(vk, dir + "/hc_down_split_q8p.spv", false);
        VkPipeline p_reduce = load_pipe(vk, dir + "/hc_down_reduce.spv", false);
        VkPipeline p_upmix = load_pipe(vk, dir + "/hc_upmix_q8p.spv", true);
        VkPipeline p_comb = load_pipe(vk, dir + "/hc_combine.spv", false);
        VkPipeline p_down_bs = load_pipe(vk, dir + "/hc_down_batch_split_q8p.spv", false);
        VkPipeline p_gemm_hc = load_pipe(vk, dir + "/hc_down_batch_q8p.spv", false);
        VkPipeline p_collect = load_pipe(vk, dir + "/hc_collect.spv", false);
        VkPipeline p_old_norm = vk.op_pipes.at("q4_hc_norm");
        VkPipeline p_old_lo = vk.op_pipes.at("q4_hc_lo");
        VkPipeline p_old_coll = vk.op_pipes.at("q4_hc_coll");
        VkPipeline p_mvq8 = vk.pipelines.at((uint32_t)GgmlType::Q8_0);
        VkPipeline p_gemm_q8 = vk.op_pipes.at("gemm_q8_0");
        VkPipeline p_gemm_i8 = vk.op_pipes.at("gemm_i8_q8_0");

        GgufFile gf;
        gf.open(model);
        Q8Tensor down = load_q8_tensor(gf, "blk.0.hc_attn_down_inject.weight");
        Q8Tensor up = load_q8_tensor(gf, "blk.0.hc_attn_up.weight");
        std::vector<float> normw = load_f32_tensor(gf, "blk.0.hc_attn_norm.weight");
        Q8Tensor head_down = load_q8_tensor(gf, "output_hc_down.weight");
        Q8Tensor head_up = load_q8_tensor(gf, "output_hc_up.weight");
        std::vector<float> head_normw = load_f32_tensor(gf, "output_hc_norm.weight");
        if (down.M != M_INJ || down.K != RLEN || up.M != RLEN || up.K != LO_N || normw.size() != RLEN ||
            head_down.M != LO_N || head_down.K != RLEN || head_up.M != RLEN || head_up.K != LO_N || head_normw.size() != RLEN)
            throw std::runtime_error("unexpected HC tensor shape");

        constexpr uint32_t MAXB = 1024;
        constexpr uint32_t DSPLIT = 4;
        constexpr uint32_t BSPLIT = 16;
        std::mt19937 rng(12345);
        std::uniform_real_distribution<float> ud(-0.7f, 0.7f);
        std::vector<float> res0(size_t(MAXB) * RLEN), xn0(size_t(MAXB) * RLEN), lo0(size_t(MAXB) * M_INJ), blk0(size_t(MAXB) * HID);
        for (float& x : res0) x = ud(rng);
        for (float& x : xn0) x = ud(rng) * 0.2f;
        for (float& x : lo0) x = ud(rng) * 0.3f;
        for (float& x : blk0) x = ud(rng) * 0.4f;

        auto pack_q8 = [](const std::vector<uint8_t>& src, uint32_t rows, uint32_t K) {
            uint32_t nb = K / 32;
            std::vector<uint8_t> out(src.size());
            size_t rb = size_t(nb) * 34;
            for (uint32_t r = 0; r < rows; ++r) {
                const uint8_t* sr = src.data() + size_t(r) * rb;
                uint8_t* dr = out.data() + size_t(r) * rb;
                for (uint32_t ib = 0; ib < nb; ++ib) {
                    std::memcpy(dr + ib * 2, sr + ib * 34, 2);
                    std::memcpy(dr + nb * 2 + ib * 32, sr + ib * 34 + 2, 32);
                }
            }
            return out;
        };
        std::vector<uint8_t> upcomp(up.packed.size());
        const size_t uprb = size_t(up.K / 32) * 34;
        for (uint32_t i = 0; i < HID; ++i) for (uint32_t s = 0; s < HC; ++s)
            std::memcpy(upcomp.data() + (size_t(i) * 4 + s) * uprb,
                        up.packed.data() + (size_t(s) * HID + i) * uprb, uprb);
        std::vector<uint8_t> downpack = pack_q8(down.packed, down.M, down.K);
        std::vector<uint8_t> uppackc = pack_q8(upcomp, up.M, up.K);
        std::vector<uint8_t> head_upcomp(head_up.packed.size());
        for (uint32_t i = 0; i < HID; ++i) for (uint32_t st = 0; st < HC; ++st)
            std::memcpy(head_upcomp.data() + (size_t(i) * 4 + st) * uprb,
                        head_up.packed.data() + (size_t(st) * HID + i) * uprb, uprb);
        std::vector<uint8_t> head_downpack = pack_q8(head_down.packed, head_down.M, head_down.K);
        std::vector<uint8_t> head_uppackc = pack_q8(head_upcomp, head_up.M, head_up.K);

        VkBuf wdown = uploaded_buffer(vk, down.packed.data(), down.packed.size());
        VkBuf wup = uploaded_buffer(vk, up.packed.data(), up.packed.size());
        VkBuf wdownpack = uploaded_buffer(vk, downpack.data(), downpack.size());
        VkBuf wuppackc = uploaded_buffer(vk, uppackc.data(), uppackc.size());
        VkBuf whdownpack = uploaded_buffer(vk, head_downpack.data(), head_downpack.size());
        VkBuf whuppackc = uploaded_buffer(vk, head_uppackc.data(), head_uppackc.size());
        VkBuf wnorm = uploaded_buffer(vk, normw.data(), normw.size() * 4);
        VkBuf whnorm = uploaded_buffer(vk, head_normw.data(), head_normw.size() * 4);
        VkBuf resb = uploaded_buffer(vk, res0.data(), res0.size() * 4);
        VkBuf xnb = uploaded_buffer(vk, xn0.data(), xn0.size() * 4);
        VkBuf lob = uploaded_buffer(vk, lo0.data(), lo0.size() * 4);
        VkBuf mixedb = device_buffer(vk, size_t(MAXB) * HID * 4);
        VkBuf blkb = uploaded_buffer(vk, blk0.data(), blk0.size() * 4);
        VkBuf partb = device_buffer(vk, size_t(MAXB) * BSPLIT * M_INJ * 4);
        VkBuf gateb = device_buffer(vk, size_t(MAXB) * RLEN * 4);

        VkDescriptorSet ds_norm = vk.alloc_ds3(resb, 0, wnorm, 0, xnb, 0);
        VkDescriptorSet ds_hnorm = vk.alloc_ds3(resb, 0, whnorm, 0, xnb, 0);
        VkDescriptorSet ds_split = vk.alloc_ds3(wdownpack, 0, xnb, 0, partb, 0);
        VkDescriptorSet ds_reduce = vk.alloc_ds3(partb, 0, partb, 0, lob, 0);
        VkDescriptorSet ds_upmix = vk.alloc_ds4(wuppackc, 0, lob, 0, xnb, 0, mixedb, 0);
        VkDescriptorSet ds_comb = vk.alloc_ds3(resb, 0, blkb, 0, lob, 0);
        VkDescriptorSet ds_old_down = vk.alloc_ds3(wdown, 0, xnb, 0, lob, 0);
        VkDescriptorSet ds_old_up = vk.alloc_ds3(wup, 0, lob, 0, gateb, 0);
        VkDescriptorSet ds_old_lo = vk.alloc_ds3(lob, 0, lob, 0, lob, 0);
        VkDescriptorSet ds_old_coll = vk.alloc_ds3(xnb, 0, gateb, 0, mixedb, 0);
        VkDescriptorSet ds_gate = vk.alloc_ds3(wuppackc, 0, lob, 0, gateb, 0);
        VkDescriptorSet ds_hsplit = vk.alloc_ds3(whdownpack, 0, xnb, 0, partb, 0);
        VkDescriptorSet ds_hupmix = vk.alloc_ds4(whuppackc, 0, lob, 0, xnb, 0, mixedb, 0);
        VkDescriptorSet ds_collect = vk.alloc_ds3(xnb, 0, gateb, 0, mixedb, 0);

        NormPC npc{0, 1e-6f, RLEN, 0};
        SplitPC spc{down.M, down.K, 0, RLEN, DSPLIT, (down.K / 32 + DSPLIT - 1) / DSPLIT, 0, uint32_t(downpack.size())};
        ReducePC rpc{down.M, DSPLIT, LO_N, 0.25f, down.M, 0, 0, 0};
        UpPC upc{up.K, 0, RLEN, HID, HID, down.M, 0, uint32_t(uppackc.size())};

        bool ok = true;
        std::vector<float> cpu_xn, cpu_lo, cpu_mix;
        cpu_hc_mix(res0, normw, down, up, 1, cpu_xn, cpu_lo, cpu_mix);

        // Decode validation: final split/fused chain against the CPU reference.
        vk.begin_batch();
        vk.cmd_dispatch(p_norm, vk.pipe_layout, ds_norm, &npc, sizeof(npc), 4, 1, 1);
        vk.cmd_barrier();
        vk.cmd_dispatch(p_split, vk.pipe_layout, ds_split, &spc, sizeof(spc), (down.M * DSPLIT + 3) / 4, 1, 1);
        vk.cmd_barrier();
        vk.cmd_dispatch(p_reduce, vk.pipe_layout, ds_reduce, &rpc, sizeof(rpc), (down.M + 255) / 256, 1, 1);
        vk.cmd_barrier();
        vk.cmd_dispatch(p_upmix, vk.pipe_layout_fused, ds_upmix, &upc, sizeof(upc), HID / 16, 1, 1);
        vk.cmd_barrier();
        vk.submit_batch();
        vk.drain();
        std::vector<float> gpu_xn(RLEN), gpu_lo(down.M), gpu_mix(HID);
        vk.download_from_offset(xnb, 0, gpu_xn.data(), gpu_xn.size() * 4);
        vk.download_from_offset(lob, 0, gpu_lo.data(), gpu_lo.size() * 4);
        vk.download_from_offset(mixedb, 0, gpu_mix.data(), gpu_mix.size() * 4);
        Stats sxn = compare_vec(gpu_xn, cpu_xn), slo = compare_vec(gpu_lo, cpu_lo), smix = compare_vec(gpu_mix, cpu_mix);
        bool vok = sxn.cos > 0.99999 && sxn.maxrel < 1e-3 && slo.cos > 0.99999 && slo.maxrel < 1e-3 && smix.cos > 0.99999 && smix.maxrel < 1e-3;
        ok &= vok;
        print_stat("decode xn", sxn, vok);
        print_stat("decode lo", slo, vok);
        print_stat("decode mixed", smix, vok);
        const std::vector<float> new_mix = gpu_mix;

        // Validate the M=256 output-head shape as well.
        std::vector<float> cpu_hxn, cpu_hlo, cpu_hmix;
        cpu_hc_mix(res0, head_normw, head_down, head_up, 1, cpu_hxn, cpu_hlo, cpu_hmix);
        SplitPC hspc{head_down.M, head_down.K, 0, RLEN, DSPLIT, (head_down.K / 32 + DSPLIT - 1) / DSPLIT, 0, uint32_t(head_downpack.size())};
        ReducePC hrpc{head_down.M, DSPLIT, LO_N, 0.25f, head_down.M, 0, 0, 0};
        UpPC hupc{head_up.K, 0, RLEN, HID, HID, head_down.M, 0, uint32_t(head_uppackc.size())};
        vk.begin_batch();
        vk.cmd_dispatch(p_norm, vk.pipe_layout, ds_hnorm, &npc, sizeof(npc), 4, 1, 1);
        vk.cmd_barrier();
        vk.cmd_dispatch(p_split, vk.pipe_layout, ds_hsplit, &hspc, sizeof(hspc), (head_down.M * DSPLIT + 3) / 4, 1, 1);
        vk.cmd_barrier();
        vk.cmd_dispatch(p_reduce, vk.pipe_layout, ds_reduce, &hrpc, sizeof(hrpc), (head_down.M + 255) / 256, 1, 1);
        vk.cmd_barrier();
        vk.cmd_dispatch(p_upmix, vk.pipe_layout_fused, ds_hupmix, &hupc, sizeof(hupc), HID / 16, 1, 1);
        vk.cmd_barrier();
        vk.submit_batch();
        vk.drain();
        vk.download_from_offset(mixedb, 0, gpu_mix.data(), gpu_mix.size() * 4);
        Stats shmix = compare_vec(gpu_mix, cpu_hmix);
        bool hok = shmix.cos > 0.99999 && shmix.maxrel < 1e-3;
        ok &= hok;
        print_stat("decode head mixed", shmix, hok);

        // Compare the final mixed vector with the current shader sequence.
        MatvecPC mvdown{down.M, down.K, 0, 0.25f, 0};
        MatvecPC mvup{up.M, up.K, 0, 1.0f, 0};
        struct HcOldNormPC { uint32_t w_off; float eps; } onpc{0, 1e-6f};
        uint32_t nlo = LO_N, dummy = 0;
        vk.begin_batch();
        vk.cmd_dispatch(p_old_norm, vk.pipe_layout, ds_norm, &onpc, sizeof(onpc), 4, 1, 1);
        vk.cmd_barrier();
        vk.cmd_dispatch(p_mvq8, vk.pipe_layout, ds_old_down, &mvdown, sizeof(mvdown), (down.M + 3) / 4, 1, 1);
        vk.cmd_barrier();
        vk.cmd_dispatch(p_old_lo, vk.pipe_layout, ds_old_lo, &nlo, sizeof(nlo), 1, 1, 1);
        vk.cmd_barrier();
        vk.cmd_dispatch(p_mvq8, vk.pipe_layout, ds_old_up, &mvup, sizeof(mvup), up.M / 4, 1, 1);
        vk.cmd_barrier();
        vk.cmd_dispatch(p_old_coll, vk.pipe_layout, ds_old_coll, &dummy, sizeof(dummy), 8, 1, 1);
        vk.cmd_barrier();
        vk.submit_batch();
        vk.drain();
        std::vector<float> old_mix(HID);
        vk.download_from_offset(mixedb, 0, old_mix.data(), old_mix.size() * 4);
        Stats sold = compare_vec(new_mix, old_mix);
        bool ook = sold.cos > 0.99999 && sold.maxrel < 1e-3;
        ok &= ook;
        print_stat("decode new-vs-current mixed", sold, ook);

        // Combine validation on four tokens. It mutates R, so restore R afterwards.
        const uint32_t CB = 4;
        vk.upload_to_offset(lob, 0, lo0.data(), lo0.size() * 4);
        CombPC cpc{LO_N, RLEN, HID, down.M};
        vk.begin_batch();
        vk.cmd_dispatch(p_comb, vk.pipe_layout, ds_comb, &cpc, sizeof(cpc), 8, CB, 1);
        vk.cmd_barrier();
        vk.submit_batch();
        vk.drain();
        std::vector<float> gpu_res(size_t(CB) * RLEN), cpu_res(res0.begin(), res0.begin() + size_t(CB) * RLEN);
        vk.download_from_offset(resb, 0, gpu_res.data(), gpu_res.size() * 4);
        for (uint32_t bt = 0; bt < CB; ++bt) {
            for (uint32_t s = 0; s < HC; ++s) {
                float w = 2.0f * sigmoid(lo0[size_t(bt) * down.M + LO_N + s]);
                for (uint32_t i = 0; i < HID; ++i)
                    cpu_res[size_t(bt) * RLEN + s * HID + i] += blk0[size_t(bt) * HID + i] * w;
            }
        }
        Stats scmb = compare_vec(gpu_res, cpu_res);
        bool cok = scmb.cos > 0.99999 && scmb.maxrel < 1e-3;
        ok &= cok;
        print_stat("combine B4", scmb, cok);
        vk.upload_to_offset(resb, 0, res0.data(), res0.size() * 4);

        // Batch validation of the full prefill chain at B=64.
        const uint32_t BV = 64;
        cpu_hc_mix(res0, normw, down, up, BV, cpu_xn, cpu_lo, cpu_mix);
        DownBatchSplitPC dbspc{down.M, down.K, BV, RLEN, 0, BSPLIT, (down.K / 32 + BSPLIT - 1) / BSPLIT, 0};
        ReducePC brpc{down.M, BSPLIT, LO_N, 0.25f, down.M, 0, 0, 0};
        DownBatchPC ugate{up.M, up.K, BV, up.M, down.M, 0, 1.0f, 0};
        CollectPC clc{RLEN, up.M, HID, 1};
        vk.begin_batch();
        vk.cmd_dispatch(p_norm, vk.pipe_layout, ds_norm, &npc, sizeof(npc), 4, BV, 1);
        vk.cmd_barrier();
        vk.cmd_dispatch(p_down_bs, vk.pipe_layout, ds_split, &dbspc, sizeof(dbspc), (down.M + 63) / 64, (BV + 31) / 32, BSPLIT);
        vk.cmd_barrier();
        vk.cmd_dispatch(p_reduce, vk.pipe_layout, ds_reduce, &brpc, sizeof(brpc), (down.M + 255) / 256, BV, 1);
        vk.cmd_barrier();
        vk.cmd_dispatch(p_gemm_hc, vk.pipe_layout, ds_gate, &ugate, sizeof(ugate), (up.M + 63) / 64, (BV + 31) / 32, 1);
        vk.cmd_barrier();
        vk.cmd_dispatch(p_collect, vk.pipe_layout, ds_collect, &clc, sizeof(clc), 8, BV, 1);
        vk.cmd_barrier();
        vk.submit_batch();
        vk.drain();
        std::vector<float> gpu_blo(size_t(BV) * down.M), gpu_bmix(size_t(BV) * HID);
        vk.download_from_offset(lob, 0, gpu_blo.data(), gpu_blo.size() * 4);
        vk.download_from_offset(mixedb, 0, gpu_bmix.data(), gpu_bmix.size() * 4);
        Stats sblo = compare_vec(gpu_blo, cpu_lo), sbmix = compare_vec(gpu_bmix, cpu_mix);
        bool bok = sblo.cos > 0.99999 && sblo.maxrel < 1e-3 && sbmix.cos > 0.99999 && sbmix.maxrel < 1e-3;
        ok &= bok;
        print_stat("batch64 lo", sblo, bok);
        print_stat("batch64 mixed", sbmix, bok);

        printf("\ndecode timings (ms/dispatch or ms/chain):\n");
        auto old_down_rec = [&]() { vk.cmd_dispatch(p_mvq8, vk.pipe_layout, ds_old_down, &mvdown, sizeof(mvdown), (down.M + 3) / 4, 1, 1); };
        auto new_down_rec = [&]() {
            vk.cmd_dispatch(p_split, vk.pipe_layout, ds_split, &spc, sizeof(spc), (down.M * DSPLIT + 3) / 4, 1, 1);
            vk.cmd_barrier();
            vk.cmd_dispatch(p_reduce, vk.pipe_layout, ds_reduce, &rpc, sizeof(rpc), (down.M + 255) / 256, 1, 1);
        };
        auto old_up_rec = [&]() { vk.cmd_dispatch(p_mvq8, vk.pipe_layout, ds_old_up, &mvup, sizeof(mvup), up.M / 4, 1, 1); };
        auto new_up_rec = [&]() { vk.cmd_dispatch(p_upmix, vk.pipe_layout_fused, ds_upmix, &upc, sizeof(upc), HID / 16, 1, 1); };
        double t_old_down = time_op(vk, 100, old_down_rec);
        double t_new_down = time_op(vk, 100, new_down_rec);
        double t_old_up = time_op(vk, 100, old_up_rec);
        double t_new_up = time_op(vk, 100, new_up_rec);
        double t_norm = time_op(vk, 200, [&]() { vk.cmd_dispatch(p_norm, vk.pipe_layout, ds_norm, &npc, sizeof(npc), 4, 1, 1); });
        double t_comb = time_op(vk, 200, [&]() { vk.cmd_dispatch(p_comb, vk.pipe_layout, ds_comb, &cpc, sizeof(cpc), 8, CB, 1); });
        printf("TIME decode down_8192x260 old=%.4f new_split+reduce=%.4f speedup=%.2fx\n", t_old_down, t_new_down, t_old_down / t_new_down);
        printf("TIME decode up_256x8192 old_matvec=%.4f new_fused=%.4f\n", t_old_up, t_new_up);
        printf("TIME decode norm=%.4f combine_B4=%.4f\n", t_norm, t_comb);

        auto old_chain = [&]() {
            vk.cmd_dispatch(p_old_norm, vk.pipe_layout, ds_norm, &onpc, sizeof(onpc), 4, 1, 1);
            vk.cmd_barrier();
            vk.cmd_dispatch(p_mvq8, vk.pipe_layout, ds_old_down, &mvdown, sizeof(mvdown), (down.M + 3) / 4, 1, 1);
            vk.cmd_barrier();
            vk.cmd_dispatch(p_old_lo, vk.pipe_layout, ds_old_lo, &nlo, sizeof(nlo), 1, 1, 1);
            vk.cmd_barrier();
            vk.cmd_dispatch(p_mvq8, vk.pipe_layout, ds_old_up, &mvup, sizeof(mvup), up.M / 4, 1, 1);
            vk.cmd_barrier();
            vk.cmd_dispatch(p_old_coll, vk.pipe_layout, ds_old_coll, &dummy, sizeof(dummy), 8, 1, 1);
        };
        auto new_chain = [&]() {
            vk.cmd_dispatch(p_norm, vk.pipe_layout, ds_norm, &npc, sizeof(npc), 4, 1, 1);
            vk.cmd_barrier();
            vk.cmd_dispatch(p_split, vk.pipe_layout, ds_split, &spc, sizeof(spc), (down.M * DSPLIT + 3) / 4, 1, 1);
            vk.cmd_barrier();
            vk.cmd_dispatch(p_reduce, vk.pipe_layout, ds_reduce, &rpc, sizeof(rpc), (down.M + 255) / 256, 1, 1);
            vk.cmd_barrier();
            vk.cmd_dispatch(p_upmix, vk.pipe_layout_fused, ds_upmix, &upc, sizeof(upc), HID / 16, 1, 1);
        };
        double t_old_chain = time_op(vk, 100, old_chain);
        double t_new_chain = time_op(vk, 100, new_chain);
        printf("TIME decode mix_chain old=%.4f new=%.4f speedup=%.2fx\n", t_old_chain, t_new_chain, t_old_chain / t_new_chain);

        printf("\nbatch timings (ms per kernel or two-kernel chain at B):\n");
        size_t xq_down_elems = size_t(MAXB) * (down.K / 32) * 8;
        size_t xq_up_elems = size_t(MAXB) * (up.K / 32) * 8;
        size_t xq_down_total = xq_down_elems + size_t(MAXB) * (down.K / 32) * 2 + 16;
        size_t xq_up_total = xq_up_elems + size_t(MAXB) * (up.K / 32) * 2 + 16;
        VkBuf xqdown = device_buffer(vk, xq_down_total * 4);
        VkBuf xqup = device_buffer(vk, xq_up_total * 4);
        VkBuf gemmy = device_buffer(vk, size_t(MAXB) * RLEN * 4);
        VkDescriptorSet ds_gdown = vk.alloc_ds3(wdown, 0, xnb, 0, gemmy, 0);
        VkDescriptorSet ds_gup = vk.alloc_ds3(wup, 0, lob, 0, gemmy, 0);
        VkDescriptorSet ds_idown = vk.alloc_ds3(wdown, 0, xqdown, 0, gemmy, 0);
        VkDescriptorSet ds_iup = vk.alloc_ds3(wup, 0, xqup, 0, gemmy, 0);

        for (uint32_t B : {64u, 256u, 1024u}) {
            GemmPC gd{down.M, down.K, B, down.M, RLEN, 0, 0, 0};
            GemmPC gu{up.M, up.K, B, up.M, down.M, 0, 0, 0};
            GemmPC gid{down.M, down.K, B, down.M, RLEN, 0, 0, uint32_t(xq_down_elems)};
            GemmPC giu{up.M, up.K, B, up.M, down.M, 0, 0, uint32_t(xq_up_elems)};
            DownBatchSplitPC nds{down.M, down.K, B, RLEN, 0, BSPLIT, (down.K / 32 + BSPLIT - 1) / BSPLIT, 0};
            ReducePC nrd{down.M, BSPLIT, LO_N, 0.25f, down.M, 0, 0, 0};
            DownBatchPC ug{up.M, up.K, B, up.M, down.M, 0, 1.0f, 0};
            CollectPC ccp{RLEN, up.M, HID, 1}, cco{RLEN, up.M, HID, 0};
            uint32_t iters = B == 64 ? 20u : B == 256 ? 8u : 3u;
            double ogd = time_op(vk, iters, [&]() { vk.cmd_dispatch(p_gemm_q8, vk.pipe_layout, ds_gdown, &gd, sizeof(gd), (down.M + 63) / 64, (B + 7) / 8, 1); });
            double nid = time_op(vk, iters, [&]() { vk.cmd_dispatch(p_gemm_i8, vk.pipe_layout, ds_idown, &gid, sizeof(gid), (down.M + 63) / 64, (B + 63) / 64, 1); });
            double nwd = time_op(vk, iters, [&]() {
                vk.cmd_dispatch(p_down_bs, vk.pipe_layout, ds_split, &nds, sizeof(nds), (down.M + 63) / 64, (B + 31) / 32, BSPLIT);
                vk.cmd_barrier();
                vk.cmd_dispatch(p_reduce, vk.pipe_layout, ds_reduce, &nrd, sizeof(nrd), (down.M + 255) / 256, B, 1);
            });
            double ogu = time_op(vk, iters, [&]() {
                vk.cmd_dispatch(p_gemm_q8, vk.pipe_layout, ds_gup, &gu, sizeof(gu), (up.M + 63) / 64, (B + 7) / 8, 1);
                vk.cmd_barrier();
                vk.cmd_dispatch(p_collect, vk.pipe_layout, ds_collect, &cco, sizeof(cco), 8, B, 1);
            });
            double niu = time_op(vk, iters, [&]() { vk.cmd_dispatch(p_gemm_i8, vk.pipe_layout, ds_iup, &giu, sizeof(giu), (up.M + 63) / 64, (B + 63) / 64, 1); });
            double nwu = time_op(vk, iters, [&]() {
                vk.cmd_dispatch(p_gemm_hc, vk.pipe_layout, ds_gate, &ug, sizeof(ug), (up.M + 63) / 64, (B + 31) / 32, 1);
                vk.cmd_barrier();
                vk.cmd_dispatch(p_collect, vk.pipe_layout, ds_collect, &ccp, sizeof(ccp), 8, B, 1);
            });
            printf("TIME batch B=%u down gemm_q8=%.4f gemm_i8_ref=%.4f new=%.4f | up gemm_q8+collect=%.4f gemm_i8_ref=%.4f new_tile+collect=%.4f\n",
                   B, ogd, nid, nwd, ogu, niu, nwu);
        }

        double saved_mix = std::max(0.0, t_old_chain - t_new_chain);
        printf("\nPROJECTION decode_saved_per_mix_ms=%.4f per_token_ms=%.3f (80 mixes/token)\n", saved_mix, saved_mix * 80.0);
        printf("HC test %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "vk_hc_test error: %s\n", e.what());
        return 1;
    }
}
