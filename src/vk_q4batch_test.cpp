#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "quants.hpp"
#include "vk_backend.hpp"

using namespace q35;

static std::string g_shader_dir = "build_dev";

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

static std::vector<float> load_tensor_f32(GgufFile& gf, const std::string& name) {
    const TensorInfo& ti = gf.req(name);
    size_t n = size_t(ti.dims[0]) * ti.dims[1] * ti.dims[2] * ti.dims[3];
    std::vector<float> out(n);
    size_t rows = n / ti.dims[0];
    for (size_t r = 0; r < rows; ++r)
        dequantize_row(ti.type, ti.data + r * ti.row_bytes(), out.data() + r * ti.dims[0], ti.dims[0]);
    return out;
}

static void copy_region(VkBackend& vk, const VkBuf& src, size_t src_off, const VkBuf& dst, size_t dst_off, size_t bytes) {
    VkBufferCopy cp{src_off, dst_off, bytes};
    vk.vkCmdCopyBuffer(vk.cmd, src.buffer, dst.buffer, 1, &cp);
}

static void shader_read_barrier(VkBackend& vk) {
    vk.cmd_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                   VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

static void transfer_to_shader_barrier(VkBackend& vk) {
    vk.cmd_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

static void shader_to_transfer_barrier(VkBackend& vk) {
    vk.cmd_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                   VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
}

struct TimedRun {
    double wall_ms = 0.0;
    double gpu_ms = 0.0;
};

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void gather_ple_batch(const GgufFile& gf, const std::vector<int32_t>& hist,
                             uint32_t pos0, uint32_t B, std::vector<float>& out) {
    const auto& cfg = gf.cfg;
    const TensorInfo& pt = gf.req("per_layer_token_embd.weight");
    const size_t rb = pt.row_bytes();
    out.resize((size_t)B * 2048u);
    for (uint32_t b = 0; b < B; ++b) {
        uint32_t pos = pos0 + b;
        const int64_t eos = cfg.ple_eos_token_id;
        int64_t ctx[3] = {hist[pos], 0, 0};
        bool cut = false;
        for (int64_t s = 1; s < 3; ++s) {
            int64_t t = cut ? -1 : ((pos >= (uint32_t)s) ? hist[pos - (uint32_t)s] : -1);
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        uint32_t rows[16];
        for (int64_t n = 2; n <= 3; ++n) {
            uint64_t mixed = (uint64_t)ctx[0] * cfg.ple_multipliers[0];
            for (int64_t j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * cfg.ple_multipliers[j];
            const int64_t base = (n - 2) * 8;
            for (int64_t g = 0; g < 8; ++g) {
                const int64_t h = base + g;
                rows[h] = (uint32_t)(mixed % cfg.ple_head_vocab_sizes[h] + cfg.ple_head_offsets[h]);
            }
        }
        for (int h = 0; h < 16; ++h)
            dequantize_row(pt.type, pt.data + (size_t)rows[h] * rb,
                           out.data() + (size_t)b * 2048u + h * 128u, 128);
    }
}

struct PleCaseResult {
    bool ok = false;
    Stats kv, r, st;
    double ref_wall = 0.0, ref_gpu = 0.0;
    double bat_wall = 0.0, bat_gpu = 0.0;
};

struct PleKvPC {
    uint32_t M, K, B, y_stride, x_stride, add_mode, key_rows, pad;
};

struct PleGatePC {
    float eps;
    uint32_t B, kv_stride, r_stride, gate_off;
};

struct PleConvPC {
    uint32_t B, kv_stride, r_stride, gate_off;
};

static constexpr uint32_t PLE_KV_STRIDE = 26632u;
static constexpr uint32_t PLE_R_STRIDE = 8192u;

static PleCaseResult test_ple_case(VkBackend& vk, GgufFile& gf, uint32_t B, uint32_t pos0, uint32_t seed) {
    const std::string lp = "blk." + std::to_string(gf.cfg.ple_layer) + ".";
    const TensorInfo& keyti = gf.req(lp + "ple_key.weight");
    const TensorInfo& valti = gf.req(lp + "ple_value.weight");
    if (keyti.type != GgmlType::BF16 || valti.type != GgmlType::BF16) throw std::runtime_error("PLE weights are not BF16");
    VkBuf wkey = uploaded_buffer(vk, keyti.data, keyti.total_bytes());
    VkBuf wval = uploaded_buffer(vk, valti.data, valti.total_bytes());

    std::vector<float> nk = load_tensor_f32(gf, lp + "ple_norm_key.weight");
    std::vector<float> nq = load_tensor_f32(gf, lp + "ple_norm_query.weight");
    std::vector<float> nc = load_tensor_f32(gf, lp + "ple_norm_conv.weight");
    std::vector<float> cw = load_tensor_f32(gf, lp + "ple_conv1d.weight");
    std::vector<float> plew;
    plew.reserve(nk.size() + nq.size() + nc.size() + cw.size());
    plew.insert(plew.end(), nk.begin(), nk.end());
    plew.insert(plew.end(), nq.begin(), nq.end());
    plew.insert(plew.end(), nc.begin(), nc.end());
    plew.insert(plew.end(), cw.begin(), cw.end());
    VkBuf wple = uploaded_buffer(vk, plew.data(), plew.size() * sizeof(float));

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int32_t> tidist(1, (int32_t)gf.cfg.vocab_size - 1);
    std::vector<int32_t> hist(pos0 + B);
    for (int32_t& t : hist) t = tidist(rng);
    if (pos0 >= 2 && (seed & 1u)) hist[pos0 - 2] = gf.cfg.ple_eos_token_id;
    std::vector<float> emb;
    gather_ple_batch(gf, hist, pos0, B, emb);

    std::uniform_real_distribution<float> ur(-0.7f, 0.7f);
    std::uniform_real_distribution<float> us(-0.15f, 0.15f);
    std::vector<float> r0((size_t)B * PLE_R_STRIDE);
    std::vector<float> st0((size_t)9 * 8192u);
    for (float& x : r0) x = ur(rng);
    for (float& x : st0) x = us(rng);

    VkBuf emb_b = uploaded_buffer(vk, emb.data(), emb.size() * sizeof(float));
    VkBuf r_ref = device_buffer(vk, r0.size() * sizeof(float));
    VkBuf r_bat = device_buffer(vk, r0.size() * sizeof(float));
    VkBuf kv_ref = device_buffer(vk, (size_t)B * PLE_KV_STRIDE * sizeof(float));
    VkBuf kv_bat = device_buffer(vk, ((size_t)B * PLE_KV_STRIDE + (size_t)B * 8u + 16u) * sizeof(float));
    VkBuf st_ref = device_buffer(vk, st0.size() * sizeof(float));
    VkBuf st_bat = device_buffer(vk, st0.size() * sizeof(float));
    VkBuf tok_emb = device_buffer(vk, 2048u * sizeof(float));
    VkBuf tok_r = device_buffer(vk, 8192u * sizeof(float));
    VkBuf tok_kv = device_buffer(vk, 26628u * sizeof(float));

    VkPipeline p_mv = vk.op_pipes.at("matvec_bf16");
    VkPipeline p_ref = vk.op_pipes.at("q4_ple_step");
    VkPipeline p_bkv = load_pipe(vk, g_shader_dir + "/q4b_plekv.spv");
    VkPipeline p_bg = load_pipe(vk, g_shader_dir + "/q4b_ple_gate.spv");
    VkPipeline p_bc = load_pipe(vk, g_shader_dir + "/q4b_ple_conv.spv");

    VkDescriptorSet ds_mk = vk.alloc_ds3(wkey, 0, tok_emb, 0, tok_kv, 0);
    VkDescriptorSet ds_mv = vk.alloc_ds3(wval, 0, tok_emb, 0, tok_kv, 8192u * sizeof(float));
    VkDescriptorSet ds_step = vk.alloc_ds4(tok_kv, 0, tok_r, 0, wple, 0, st_ref, 0);
    VkDescriptorSet ds_bkv = vk.alloc_ds4(wkey, 0, wval, 0, emb_b, 0, kv_bat, 0);
    VkDescriptorSet ds_bg = vk.alloc_ds4(kv_bat, 0, r_bat, 0, wple, 0, st_bat, 0);
    VkDescriptorSet ds_bc = vk.alloc_ds4(kv_bat, 0, r_bat, 0, wple, 0, st_bat, 0);

    vk.upload_to_offset(r_ref, 0, r0.data(), r0.size() * sizeof(float));
    vk.upload_to_offset(st_ref, 0, st0.data(), st0.size() * sizeof(float));
    double gpu0 = vk.total_gpu_ms;
    double t0 = now_ms();
    for (uint32_t b = 0; b < B; ++b) {
        vk.begin_batch();
        copy_region(vk, emb_b, (size_t)b * 2048u * 4u, tok_emb, 0, 2048u * 4u);
        copy_region(vk, r_ref, (size_t)b * PLE_R_STRIDE * 4u, tok_r, 0, PLE_R_STRIDE * 4u);
        transfer_to_shader_barrier(vk);
        MatvecPC pck{8192u, 2048u, 0, 1.0f, 0};
        vk.cmd_dispatch(p_mv, vk.pipe_layout, ds_mk, &pck, sizeof(pck), 8192u / 4u);
        MatvecPC pcv{2048u, 2048u, 0, 1.0f, 0};
        vk.cmd_dispatch(p_mv, vk.pipe_layout, ds_mv, &pcv, sizeof(pcv), 2048u / 4u);
        shader_read_barrier(vk);
        struct { float eps; } ppc{gf.cfg.rms_eps};
        vk.cmd_dispatch(p_ref, vk.pipe_layout_fused, ds_step, &ppc, sizeof(ppc), 4);
        shader_to_transfer_barrier(vk);
        copy_region(vk, tok_kv, 0, kv_ref, (size_t)b * PLE_KV_STRIDE * 4u, 26628u * 4u);
        copy_region(vk, tok_r, 0, r_ref, (size_t)b * PLE_R_STRIDE * 4u, PLE_R_STRIDE * 4u);
        vk.submit_batch();
        vk.wait_batch();
    }
    PleCaseResult res;
    res.ref_wall = now_ms() - t0;
    res.ref_gpu = vk.total_gpu_ms - gpu0;

    vk.upload_to_offset(r_bat, 0, r0.data(), r0.size() * sizeof(float));
    vk.upload_to_offset(st_bat, 0, st0.data(), st0.size() * sizeof(float));
    gpu0 = vk.total_gpu_ms;
    t0 = now_ms();
    vk.begin_batch();
    PleKvPC kpc{10240u, 2048u, B, PLE_KV_STRIDE, 2048u, 0, 8192u, 0};
    vk.cmd_dispatch(p_bkv, vk.pipe_layout_fused, ds_bkv, &kpc, sizeof(kpc), 160u, (B + 31u) / 32u);
    shader_read_barrier(vk);
    uint32_t gate_off = 0;
    PleGatePC gpc{gf.cfg.rms_eps, B, PLE_KV_STRIDE, PLE_R_STRIDE, gate_off};
    vk.cmd_dispatch(p_bg, vk.pipe_layout_fused, ds_bg, &gpc, sizeof(gpc), 4, B);
    shader_read_barrier(vk);
    PleConvPC cpc{B, PLE_KV_STRIDE, PLE_R_STRIDE, gate_off};
    vk.cmd_dispatch(p_bc, vk.pipe_layout_fused, ds_bc, &cpc, sizeof(cpc), 8192u / 64u);
    vk.submit_batch();
    vk.wait_batch();
    res.bat_wall = now_ms() - t0;
    res.bat_gpu = vk.total_gpu_ms - gpu0;

    std::vector<float> kva((size_t)B * PLE_KV_STRIDE), kvb((size_t)B * PLE_KV_STRIDE);
    std::vector<float> ra(r0.size()), rb(r0.size());
    std::vector<float> sa(st0.size()), sb(st0.size());
    vk.download_from_offset(kv_ref, 0, kva.data(), kva.size() * 4u);
    vk.download_from_offset(kv_bat, 0, kvb.data(), kvb.size() * 4u);
    vk.download_from_offset(r_ref, 0, ra.data(), ra.size() * 4u);
    vk.download_from_offset(r_bat, 0, rb.data(), rb.size() * 4u);
    vk.download_from_offset(st_ref, 0, sa.data(), sa.size() * 4u);
    vk.download_from_offset(st_bat, 0, sb.data(), sb.size() * 4u);
    std::vector<float> pa((size_t)B * 26628u), pb((size_t)B * 26628u);
    for (uint32_t b = 0; b < B; ++b) {
        std::memcpy(pa.data() + (size_t)b * 26628u, kva.data() + (size_t)b * PLE_KV_STRIDE, 26628u * sizeof(float));
        std::memcpy(pb.data() + (size_t)b * 26628u, kvb.data() + (size_t)b * PLE_KV_STRIDE, 26628u * sizeof(float));
    }
    res.kv = compare_vec(pb, pa);
    res.r = compare_vec(rb, ra);
    res.st = compare_vec(sb, sa);
    res.ok = res.kv.cos > 0.99999 && res.kv.maxrel < 1e-3 &&
             res.r.cos > 0.99999 && res.r.maxrel < 1e-3 &&
             res.st.cos > 0.99999 && res.st.maxrel < 1e-3;

    destroy_all(vk, {&wkey, &wval, &wple, &emb_b, &r_ref, &r_bat, &kv_ref, &kv_bat, &st_ref, &st_bat, &tok_emb, &tok_r, &tok_kv});
    return res;
}

struct GdnCaseResult {
    bool ok = false;
    Stats out, conv_st, ssm_st;
    double ref_wall = 0.0, ref_gpu = 0.0;
    double bat_wall = 0.0, bat_gpu = 0.0;
};

struct ConvPC {
    uint32_t cdim, w_off, st_off;
};

struct ConvBPC {
    uint32_t cdim, w_off, st_off, B, in_stride, out_stride;
};

struct GdnPC {
    uint32_t st_off, par_off, z_off, ab_off;
    float eps;
    uint32_t neg_exp;
};

struct GdnBPC {
    uint32_t st_off, par_off, z_off, ab_off;
    float eps;
    uint32_t neg_exp, B, in_stride;
};

static GdnCaseResult test_gdn_case(VkBackend& vk, GgufFile& gf, uint32_t B, uint32_t seed) {
    std::vector<float> convw = load_tensor_f32(gf, "blk.0.ssm_conv1d.weight");
    std::vector<float> ssm_a = load_tensor_f32(gf, "blk.0.ssm_a");
    std::vector<float> dt = load_tensor_f32(gf, "blk.0.ssm_dt.bias");
    std::vector<float> norm = load_tensor_f32(gf, "blk.0.ssm_norm.weight");
    std::vector<float> par;
    par.reserve(ssm_a.size() + dt.size() + norm.size());
    par.insert(par.end(), ssm_a.begin(), ssm_a.end());
    par.insert(par.end(), dt.begin(), dt.end());
    par.insert(par.end(), norm.begin(), norm.end());
    uint32_t neg_exp = ssm_a[0] < 0.0f ? 1u : 0u;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ux(-0.5f, 0.5f);
    std::uniform_real_distribution<float> uz(-2.0f, 2.0f);
    std::uniform_real_distribution<float> us(-0.03f, 0.03f);
    std::vector<float> inp0((size_t)B * 16384u, 0.0f);
    for (uint32_t b = 0; b < B; ++b) {
        float* p = inp0.data() + (size_t)b * 16384u;
        for (uint32_t i = 0; i < 8192u; ++i) p[i] = ux(rng);
        for (uint32_t i = 8192u; i < 12288u; ++i) p[i] = uz(rng);
        for (uint32_t i = 12288u; i < 12352u; ++i) p[i] = uz(rng);
    }
    std::vector<float> conv0((size_t)3 * 8192u);
    std::vector<float> ssm0((size_t)32 * 128 * 128);
    for (float& x : conv0) x = us(rng);
    for (float& x : ssm0) x = us(rng);

    VkBuf wconv = uploaded_buffer(vk, convw.data(), convw.size() * sizeof(float));
    VkBuf wpar = uploaded_buffer(vk, par.data(), par.size() * sizeof(float));
    VkBuf qkv_ref = device_buffer(vk, inp0.size() * sizeof(float));
    VkBuf qkv_bat = device_buffer(vk, inp0.size() * sizeof(float));
    VkBuf inp_ref = device_buffer(vk, inp0.size() * sizeof(float));
    VkBuf inp_bat = device_buffer(vk, inp0.size() * sizeof(float));
    VkBuf out_ref = device_buffer(vk, (size_t)B * 4096u * sizeof(float));
    VkBuf out_bat = device_buffer(vk, (size_t)B * 4096u * sizeof(float));
    VkBuf cst_ref = device_buffer(vk, conv0.size() * sizeof(float));
    VkBuf cst_bat = device_buffer(vk, conv0.size() * sizeof(float));
    VkBuf sst_ref = device_buffer(vk, ssm0.size() * sizeof(float));
    VkBuf sst_bat = device_buffer(vk, ssm0.size() * sizeof(float));
    VkBuf tok_qkv = device_buffer(vk, 16384u * sizeof(float));
    VkBuf tok_inp = device_buffer(vk, 16384u * sizeof(float));
    VkBuf tok_out = device_buffer(vk, 4096u * sizeof(float));
    vk.upload_to_offset(qkv_ref, 0, inp0.data(), inp0.size() * sizeof(float));
    vk.upload_to_offset(qkv_bat, 0, inp0.data(), inp0.size() * sizeof(float));
    vk.upload_to_offset(inp_ref, 0, inp0.data(), inp0.size() * sizeof(float));
    vk.upload_to_offset(inp_bat, 0, inp0.data(), inp0.size() * sizeof(float));

    VkPipeline p_conv = vk.op_pipes.at("op_conv1d_silu");
    VkPipeline p_gdn = vk.op_pipes.at("op_gdn_step_q4");
    VkPipeline p_conv_b = vk.op_pipes.at("op_conv1d_silu_batch");
    VkPipeline p_step_b = vk.op_pipes.at("op_gdn_step_batch");
    VkPipeline p_prep_q4 = load_pipe(vk, g_shader_dir + "/q4b_gdn_prep.spv");
    VkPipeline p_out_q4 = load_pipe(vk, g_shader_dir + "/q4b_gdn_out.spv");

    VkDescriptorSet ds_conv_ref = vk.alloc_ds4(wconv, 0, cst_ref, 0, tok_qkv, 0, tok_inp, 0);
    VkDescriptorSet ds_gdn_ref = vk.alloc_ds4(tok_inp, 0, sst_ref, 0, wpar, 0, tok_out, 0);
    VkDescriptorSet ds_conv_bat = vk.alloc_ds4(wconv, 0, cst_bat, 0, qkv_bat, 0, inp_bat, 0);
    VkDescriptorSet ds_gdn_bat = vk.alloc_ds4(inp_bat, 0, sst_bat, 0, wpar, 0, out_bat, 0);

    vk.upload_to_offset(cst_ref, 0, conv0.data(), conv0.size() * sizeof(float));
    vk.upload_to_offset(sst_ref, 0, ssm0.data(), ssm0.size() * sizeof(float));
    double gpu0 = vk.total_gpu_ms;
    double t0 = now_ms();
    for (uint32_t b = 0; b < B; ++b) {
        vk.begin_batch();
        copy_region(vk, qkv_ref, (size_t)b * 16384u * 4u, tok_qkv, 0, 16384u * 4u);
        copy_region(vk, inp_ref, (size_t)b * 16384u * 4u, tok_inp, 0, 16384u * 4u);
        transfer_to_shader_barrier(vk);
        ConvPC cpc{8192u, 0, 0};
        vk.cmd_dispatch(p_conv, vk.pipe_layout_fused, ds_conv_ref, &cpc, sizeof(cpc), 8192u / 64u);
        shader_read_barrier(vk);
        GdnPC gpc{0, 0, 8192u, 12288u, gf.cfg.rms_eps, neg_exp};
        vk.cmd_dispatch(p_gdn, vk.pipe_layout_fused, ds_gdn_ref, &gpc, sizeof(gpc), 32);
        shader_to_transfer_barrier(vk);
        copy_region(vk, tok_out, 0, out_ref, (size_t)b * 4096u * 4u, 4096u * 4u);
        vk.submit_batch();
        vk.wait_batch();
    }
    GdnCaseResult res;
    res.ref_wall = now_ms() - t0;
    res.ref_gpu = vk.total_gpu_ms - gpu0;

    vk.upload_to_offset(cst_bat, 0, conv0.data(), conv0.size() * sizeof(float));
    vk.upload_to_offset(sst_bat, 0, ssm0.data(), ssm0.size() * sizeof(float));
    gpu0 = vk.total_gpu_ms;
    t0 = now_ms();
    vk.begin_batch();
    ConvBPC cpc{8192u, 0, 0, B, 16384u, 16384u};
    vk.cmd_dispatch(p_conv_b, vk.pipe_layout_fused, ds_conv_bat, &cpc, sizeof(cpc), 8192u / 64u);
    shader_read_barrier(vk);
    GdnBPC gpc{0, 0, 8192u, 12288u, gf.cfg.rms_eps, neg_exp, B, 16384u};
    vk.cmd_dispatch(p_prep_q4, vk.pipe_layout_fused, ds_gdn_bat, &gpc, sizeof(gpc), 16, B);
    shader_read_barrier(vk);
    vk.cmd_dispatch(p_step_b, vk.pipe_layout_fused, ds_gdn_bat, &gpc, sizeof(gpc), 32, 128u / 64u);
    shader_read_barrier(vk);
    vk.cmd_dispatch(p_out_q4, vk.pipe_layout_fused, ds_gdn_bat, &gpc, sizeof(gpc), 32, B);
    vk.submit_batch();
    vk.wait_batch();
    res.bat_wall = now_ms() - t0;
    res.bat_gpu = vk.total_gpu_ms - gpu0;

    std::vector<float> oa((size_t)B * 4096u), ob((size_t)B * 4096u);
    std::vector<float> ca(conv0.size()), cb(conv0.size());
    std::vector<float> sa(ssm0.size()), sb(ssm0.size());
    vk.download_from_offset(out_ref, 0, oa.data(), oa.size() * 4u);
    vk.download_from_offset(out_bat, 0, ob.data(), ob.size() * 4u);
    vk.download_from_offset(cst_ref, 0, ca.data(), ca.size() * 4u);
    vk.download_from_offset(cst_bat, 0, cb.data(), cb.size() * 4u);
    vk.download_from_offset(sst_ref, 0, sa.data(), sa.size() * 4u);
    vk.download_from_offset(sst_bat, 0, sb.data(), sb.size() * 4u);
    res.out = compare_vec(ob, oa);
    res.conv_st = compare_vec(cb, ca);
    res.ssm_st = compare_vec(sb, sa);
    res.ok = res.out.cos > 0.99999 && res.out.maxrel < 1e-3 &&
             res.conv_st.cos > 0.99999 && res.conv_st.maxrel < 1e-3 &&
             res.ssm_st.cos > 0.99999 && res.ssm_st.maxrel < 1e-3;

    destroy_all(vk, {&wconv, &wpar, &qkv_ref, &qkv_bat, &inp_ref, &inp_bat, &out_ref, &out_bat,
                     &cst_ref, &cst_bat, &sst_ref, &sst_bat, &tok_qkv, &tok_inp, &tok_out});
    return res;
}

int main(int argc, char** argv) {
    const char* shaders = argc > 1 ? argv[1] : "build_dev";
    const char* model = argc > 2 ? argv[2] : "C:/Users/mfauz/qwen4-models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf";
    g_shader_dir = shaders;
    try {
        VkBackend vk;
        vk.init(shaders, 460);
        GgufFile gf;
        gf.open(model);
        if (!gf.cfg.is_qwen4()) throw std::runtime_error("model is not qwen4exp");
        bool ok = true;
        printf("B   PLE kv cos/maxrel      PLE R cos/maxrel      PLE state cos/maxrel    ref ms/gpu   batch ms/gpu\n");
        const uint32_t bs[] = {1u, 7u, 64u, 256u, 1024u};
        for (uint32_t i = 0; i < 5; ++i) {
            uint32_t B = bs[i];
            PleCaseResult r = test_ple_case(vk, gf, B, 37u, 1000u + B);
            ok &= r.ok;
            printf("%-4u %.7f/%.2e  %.7f/%.2e  %.7f/%.2e  %7.2f/%6.2f  %7.2f/%6.2f  %s\n",
                   B, r.kv.cos, r.kv.maxrel, r.r.cos, r.r.maxrel, r.st.cos, r.st.maxrel,
                   r.ref_wall, r.ref_gpu, r.bat_wall, r.bat_gpu, r.ok ? "PASS" : "FAIL");
        }
        printf("B   GDN out cos/maxrel     conv state cos/maxrel  ssm state cos/maxrel   ref ms/gpu   batch ms/gpu\n");
        for (uint32_t i = 0; i < 5; ++i) {
            uint32_t B = bs[i];
            GdnCaseResult r = test_gdn_case(vk, gf, B, 3000u + B);
            ok &= r.ok;
            printf("%-4u %.7f/%.2e  %.7f/%.2e  %.7f/%.2e  %7.2f/%6.2f  %7.2f/%6.2f  %s\n",
                   B, r.out.cos, r.out.maxrel, r.conv_st.cos, r.conv_st.maxrel, r.ssm_st.cos, r.ssm_st.maxrel,
                   r.ref_wall, r.ref_gpu, r.bat_wall, r.bat_gpu, r.ok ? "PASS" : "FAIL");
        }
        printf("Q4 batch test %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "vk_q4batch_test error: %s\n", e.what());
        return 1;
    }
}
