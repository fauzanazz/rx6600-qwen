#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>
#include <functional>

namespace qsa {

constexpr uint32_t IDX_DIM = 128;
constexpr uint32_t IDX_HEADS = 4;
constexpr uint32_t KPOOL = 4;
constexpr uint32_t TOP_POOLS = 512;
constexpr uint32_t HEAD_DIM = 256;
constexpr uint32_t N_HEADS = 16;
constexpr uint32_t N_KV_HEADS = 2;
constexpr uint32_t QKV_STRIDE = 16384;
constexpr float IDX_SCALE = 0.08838834764831845f;

inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = int((x >> 23) & 0xffu);
    uint32_t mant = x & 0x007fffffu;
    if (exp == 255) return uint16_t(sign | (mant ? 0x7e00u : 0x7c00u));
    exp -= 112;
    if (exp >= 31) return uint16_t(sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x00800000u;
        uint32_t shift = uint32_t(14 - exp);
        uint32_t val = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (val & 1u))) ++val;
        return uint16_t(sign | val);
    }
    uint32_t val = (uint32_t(exp) << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (val & 1u))) ++val;
    return uint16_t(sign | val);
}

inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            int e = -14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --e; }
            mant &= 0x03ffu;
            x = sign | (uint32_t(127 + e) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7f800000u | (mant << 13);
    } else {
        x = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

inline void rope_neox64(float* x, uint32_t n, uint32_t pos, float theta) {
    std::array<float, 64> first{};
    for (uint32_t i = 0; i < 64 && i < n; ++i) first[i] = x[i];
    for (uint32_t i = 0; i < 32; ++i) {
        float freq = 1.0f / std::pow(theta, float(2 * i) / 64.0f);
        float ang = float(pos) * freq;
        float c = std::cos(ang), s = std::sin(ang);
        float x0 = first[i], x1 = first[i + 32];
        x[i] = x0 * c - x1 * s;
        x[i + 32] = x0 * s + x1 * c;
    }
}

inline void rms_norm(float* x, uint32_t n, const float* w, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / float(n) + eps);
    for (uint32_t i = 0; i < n; ++i) x[i] *= inv * w[i];
}

struct PoolState {
    uint32_t pool_cap = 0;
    std::vector<uint16_t> pooled;
    std::array<float, IDX_DIM> acc{};

    void init(uint32_t cap) {
        pool_cap = cap;
        pooled.assign(size_t(IDX_DIM) * cap, 0);
        reset_tail();
    }

    void reset_tail() { acc.fill(0.0f); }

    float pooled_at(uint32_t dim, uint32_t pool) const {
        return f16_to_f32(pooled[size_t(dim) * pool_cap + pool]);
    }

    void set_pooled(uint32_t dim, uint32_t pool, float v) {
        pooled[size_t(dim) * pool_cap + pool] = f32_to_f16(v);
    }
};

inline void ingest_keys(PoolState& st, const float* raw_keys, uint32_t pos0, uint32_t nb,
                        const float* k_norm, float eps, float theta) {
    for (uint32_t bt = 0; bt < nb; ++bt) {
        uint32_t pos = pos0 + bt;
        if ((pos & 3u) == 0) st.reset_tail();
        for (uint32_t d = 0; d < IDX_DIM; ++d) st.acc[d] += raw_keys[size_t(bt) * IDX_DIM + d];
        if ((pos & 3u) == 3u) {
            std::array<float, IDX_DIM> key{};
            for (uint32_t d = 0; d < IDX_DIM; ++d) key[d] = st.acc[d] * 0.25f;
            rms_norm(key.data(), IDX_DIM, k_norm, eps);
            rope_neox64(key.data(), IDX_DIM, pos - 3, theta);
            uint32_t pool = pos >> 2;
            for (uint32_t d = 0; d < IDX_DIM; ++d) st.set_pooled(d, pool, key[d]);
            st.reset_tail();
        }
    }
}

inline void prepare_queries(const float* raw_q, uint32_t pos0, uint32_t nb, const float* q_norm,
                            float eps, float theta, float* qprep) {
    for (uint32_t bt = 0; bt < nb; ++bt) {
        for (uint32_t h = 0; h < IDX_HEADS; ++h) {
            std::array<float, IDX_DIM> q{};
            size_t src = size_t(bt) * IDX_HEADS * IDX_DIM + size_t(h) * IDX_DIM;
            std::copy_n(raw_q + src, IDX_DIM, q.data());
            rms_norm(q.data(), IDX_DIM, q_norm, eps);
            rope_neox64(q.data(), IDX_DIM, pos0 + bt, theta);
            std::copy_n(q.data(), IDX_DIM, qprep + src);
        }
    }
}

inline float score_pool(const PoolState& st, const float* qprep_token, uint32_t pool) {
    float total = 0.0f;
    for (uint32_t h = 0; h < IDX_HEADS; ++h) {
        float dot = 0.0f;
        for (uint32_t d = 0; d < IDX_DIM; ++d) {
            dot += qprep_token[size_t(h) * IDX_DIM + d] * st.pooled_at(d, pool);
        }
        total += std::max(dot, 0.0f);
    }
    return total * IDX_SCALE;
}

inline void score_visible(const PoolState& st, const float* qprep, uint32_t pos0, uint32_t nb,
                          uint32_t score_stride, float* scores) {
    for (uint32_t bt = 0; bt < nb; ++bt) {
        uint32_t pos = pos0 + bt;
        uint32_t nvis = (pos + 1) / KPOOL;
        for (uint32_t p = 0; p < score_stride; ++p) {
            float v = -std::numeric_limits<float>::infinity();
            if (p < nvis && p < st.pool_cap) v = score_pool(st, qprep + size_t(bt) * IDX_HEADS * IDX_DIM, p);
            scores[size_t(bt) * score_stride + p] = v;
        }
    }
}

inline std::vector<int32_t> select_top(const float* score_row, uint32_t nvis) {
    uint32_t n = std::min(nvis, TOP_POOLS);
    std::vector<uint32_t> ord(nvis);
    std::iota(ord.begin(), ord.end(), 0);
    auto better = [&](uint32_t a, uint32_t b) {
        float sa = score_row[a], sb = score_row[b];
        if (sa != sb) return sa > sb;
        return a < b;
    };
    if (nvis > n) std::partial_sort(ord.begin(), ord.begin() + n, ord.end(), better);
    else std::sort(ord.begin(), ord.end(), better);
    std::vector<int32_t> sel(TOP_POOLS, -1);
    for (uint32_t i = 0; i < n; ++i) sel[i] = int32_t(ord[i]);
    return sel;
}

inline uint32_t tail_len(uint32_t pos) { return (pos + 1) & 3u; }

inline void append_selected_cells(uint32_t pos, const int32_t* sel, uint32_t nsel, std::vector<int32_t>& cells) {
    for (uint32_t i = 0; i < nsel; ++i) {
        if (sel[i] < 0) continue;
        int32_t base = sel[i] * int32_t(KPOOL);
        for (uint32_t k = 0; k < KPOOL; ++k) cells.push_back(base + int32_t(k));
    }
    uint32_t nt = tail_len(pos);
    for (uint32_t k = 0; k < nt; ++k) cells.push_back(int32_t(pos - k));
}

inline void fwht_inplace(float* x, uint32_t n) {
    std::vector<float> tmp(n);
    for (uint32_t s = 1; s < n; s <<= 1) {
        for (uint32_t d = 0; d < n; ++d) {
            float a = x[d], b = x[d ^ s];
            tmp[d] = (d & s) ? (b - a) : (a + b);
        }
        std::copy_n(tmp.data(), n, x);
    }
}

inline void rot_k_had(float* x) {
    fwht_inplace(x, HEAD_DIM);
    for (uint32_t d = 0; d < HEAD_DIM; ++d) x[d] *= 0.0625f;
}

inline void rot_v_had(float* x) {
    for (uint32_t c = 0; c < HEAD_DIM / 64; ++c) {
        fwht_inplace(x + c * 64, 64);
        for (uint32_t d = 0; d < 64; ++d) x[c * 64 + d] *= 0.125f;
    }
}

inline void write_q4_64(uint32_t* dst, const float* x) {
    float scales[8];
    uint32_t qs[256];
    for (uint32_t g = 0; g < 8; ++g) {
        float am = 0.0f;
        for (uint32_t i = 0; i < 32; ++i) am = std::max(am, std::fabs(x[g * 32 + i]));
        scales[g] = am / 7.0f;
    }
    for (uint32_t b = 0; b < 4; ++b) {
        dst[b * 9] = (uint32_t)f32_to_f16(scales[b * 2]) | (uint32_t(f32_to_f16(scales[b * 2 + 1])) << 16);
    }
    for (uint32_t d = 0; d < 256; ++d) {
        float sc = scales[d >> 5];
        int q = sc > 0.0f ? int(std::round(x[d] / sc)) + 8 : 8;
        qs[d] = uint32_t(std::clamp(q, 0, 15));
    }
    for (uint32_t b = 0; b < 4; ++b) {
        for (uint32_t w = 0; w < 8; ++w) {
            uint32_t packed = 0;
            for (uint32_t k = 0; k < 8; ++k) packed |= qs[b * 64 + w * 8 + k] << (k * 4);
            dst[b * 9 + 1 + w] = packed;
        }
    }
}

inline float read_q4_64(const uint32_t* src, uint32_t d) {
    uint32_t blk = d >> 6;
    uint32_t local = d & 63u;
    uint32_t scw = src[blk * 9];
    uint16_t h = uint16_t((local < 32 ? scw : (scw >> 16)) & 0xffffu);
    float scale = f16_to_f32(h);
    uint32_t word = src[blk * 9 + 1 + (local >> 3)];
    uint32_t nib = (word >> ((local & 7u) * 4u)) & 15u;
    return (float(nib) - 8.0f) * scale;
}

inline float read_kv_q4(const uint32_t* kv_layer, uint32_t max_ctx, uint32_t pos, uint32_t kvh, uint32_t dim, bool value) {
    const uint32_t* base = kv_layer + (value ? size_t(max_ctx) * 72u : 0u);
    return read_q4_64(base + size_t(pos) * 72u + kvh * 36u, dim);
}

inline void prepare_attention_q(const float* qkv_token, const float* q_norm, uint32_t pos,
                                float eps, float theta, float* qrot, bool had = false) {
    for (uint32_t h = 0; h < N_HEADS; ++h) {
        std::array<float, HEAD_DIM> q{};
        for (uint32_t d = 0; d < HEAD_DIM; ++d) q[d] = qkv_token[h * 512 + d];
        rms_norm(q.data(), HEAD_DIM, q_norm, eps);
        rope_neox64(q.data(), HEAD_DIM, pos, theta);
        if (had) rot_k_had(q.data());
        std::copy_n(q.data(), HEAD_DIM, qrot + h * HEAD_DIM);
    }
}

inline void attend_cells(const float* qkv_token, const uint32_t* kv_layer, uint32_t max_ctx,
                         uint32_t pos, const int32_t* cells, uint32_t ncells,
                         const float* q_norm, float eps, float theta, float* out_token, bool had = false) {
    std::array<float, N_HEADS * HEAD_DIM> qrot{};
    prepare_attention_q(qkv_token, q_norm, pos, eps, theta, qrot.data(), had);
    for (uint32_t h = 0; h < N_HEADS; ++h) {
        uint32_t kvh = h / 8;
        std::array<float, HEAD_DIM> acc{};
        float m = -1e30f, l = 0.0f;
        for (uint32_t ci = 0; ci < ncells; ++ci) {
            uint32_t cell = uint32_t(cells[ci]);
            float dot = 0.0f;
            for (uint32_t d = 0; d < HEAD_DIM; ++d) {
                dot += qrot[h * HEAD_DIM + d] * read_kv_q4(kv_layer, max_ctx, cell, kvh, d, false);
            }
            float score = dot * 0.0625f;
            float mx = std::max(m, score);
            float rescale = std::exp(m - mx);
            l *= rescale;
            for (uint32_t d = 0; d < HEAD_DIM; ++d) acc[d] *= rescale;
            m = mx;
            float p = std::exp(score - m);
            l += p;
            for (uint32_t d = 0; d < HEAD_DIM; ++d) {
                acc[d] += p * read_kv_q4(kv_layer, max_ctx, cell, kvh, d, true);
            }
        }
        float invl = l > 0.0f ? 1.0f / l : 0.0f;
        for (uint32_t d = 0; d < HEAD_DIM; ++d) acc[d] *= invl;
        if (had) rot_v_had(acc.data());
        for (uint32_t d = 0; d < HEAD_DIM; ++d) {
            float gate = qkv_token[h * 512 + 256 + d];
            float sig = 1.0f / (1.0f + std::exp(-gate));
            out_token[h * HEAD_DIM + d] = acc[d] * sig;
        }
    }
}

inline void attention_sparse(const float* qkv_token, const uint32_t* kv_layer, uint32_t max_ctx,
                             uint32_t pos, const int32_t* sel, uint32_t nsel,
                             const float* q_norm, float eps, float theta, float* out_token, bool had = false) {
    std::vector<int32_t> cells;
    cells.reserve(nsel * KPOOL + KPOOL - 1);
    append_selected_cells(pos, sel, nsel, cells);
    attend_cells(qkv_token, kv_layer, max_ctx, pos, cells.data(), uint32_t(cells.size()), q_norm, eps, theta, out_token, had);
}

inline void attention_dense(const float* qkv_token, const uint32_t* kv_layer, uint32_t max_ctx,
                            uint32_t pos, const float* q_norm, float eps, float theta, float* out_token, bool had = false) {
    std::vector<int32_t> cells(pos + 1);
    std::iota(cells.begin(), cells.end(), 0);
    attend_cells(qkv_token, kv_layer, max_ctx, pos, cells.data(), uint32_t(cells.size()), q_norm, eps, theta, out_token, had);
}

}
