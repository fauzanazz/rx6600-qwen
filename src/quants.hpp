#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include "gguf.hpp"
#include "iq3s_grid.hpp"

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace q35 {

inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(float));
    return out;
}

inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float out;
    std::memcpy(&out, &u, sizeof(float));
    return out;
}

// GGML block structs (packed to exact GGML layout)
#pragma pack(push, 1)
struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    uint16_t d;
};
struct BlockIQ3_S {
    uint16_t d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t signs[32];
    uint8_t scales[4];
};
#pragma pack(pop)

static_assert(sizeof(BlockQ8_0)  == 34,  "BlockQ8_0 size");
static_assert(sizeof(BlockQ4_K)  == 144, "BlockQ4_K size");
static_assert(sizeof(BlockQ5_K)  == 176, "BlockQ5_K size");
static_assert(sizeof(BlockQ6_K)  == 210, "BlockQ6_K size");
static_assert(sizeof(BlockIQ3_S) == 110, "BlockIQ3_S size");

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

// Dequantize a single row of n elements into float* y
inline void dequantize_row(GgmlType type, const uint8_t* src, float* y, size_t n) {
    switch (type) {
        case GgmlType::F32:
            std::memcpy(y, src, n * sizeof(float));
            return;
        case GgmlType::F16: {
            const uint16_t* p = (const uint16_t*)src;
            for (size_t i = 0; i < n; ++i) y[i] = fp16_to_fp32(p[i]);
            return;
        }
        case GgmlType::BF16: {
            const uint16_t* p = (const uint16_t*)src;
            for (size_t i = 0; i < n; ++i) y[i] = bf16_to_fp32(p[i]);
            return;
        }
        case GgmlType::Q8_0: {
            const BlockQ8_0* b = (const BlockQ8_0*)src;
            size_t nb = n / 32;
            for (size_t i = 0; i < nb; ++i) {
                float d = fp16_to_fp32(b[i].d);
                for (int j = 0; j < 32; ++j) y[i * 32 + j] = b[i].qs[j] * d;
            }
            return;
        }
        case GgmlType::Q4_K: {
            const BlockQ4_K* b = (const BlockQ4_K*)src;
            size_t nb = n / 256;
            for (size_t i = 0; i < nb; ++i) {
                float d    = fp16_to_fp32(b[i].d);
                float dmin = fp16_to_fp32(b[i].dmin);
                const uint8_t* q = b[i].qs;
                int is = 0;
                float* out = y + i * 256;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, b[i].scales, sc1, m1);
                    get_scale_min_k4(is + 1, b[i].scales, sc2, m2);
                    float d1 = d * sc1, min1 = dmin * m1;
                    float d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) out[j + l]      = d1 * (q[l] & 0xF) - min1;
                    for (int l = 0; l < 32; ++l) out[j + 32 + l] = d2 * (q[l] >> 4)  - min2;
                    q += 32;
                    is += 2;
                }
            }
            return;
        }
        case GgmlType::Q5_K: {
            const BlockQ5_K* b = (const BlockQ5_K*)src;
            size_t nb = n / 256;
            for (size_t i = 0; i < nb; ++i) {
                float d    = fp16_to_fp32(b[i].d);
                float dmin = fp16_to_fp32(b[i].dmin);
                const uint8_t* ql = b[i].qs;
                const uint8_t* qh = b[i].qh;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                float* out = y + i * 256;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, b[i].scales, sc1, m1);
                    get_scale_min_k4(is + 1, b[i].scales, sc2, m2);
                    float d1 = d * sc1, min1 = dmin * m1;
                    float d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) out[j + l]      = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - min1;
                    for (int l = 0; l < 32; ++l) out[j + 32 + l] = d2 * ((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - min2;
                    ql += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return;
        }
        case GgmlType::Q6_K: {
            const BlockQ6_K* b = (const BlockQ6_K*)src;
            size_t nb = n / 256;
            for (size_t i = 0; i < nb; ++i) {
                float d = fp16_to_fp32(b[i].d);
                const uint8_t* ql = b[i].ql;
                const uint8_t* qh = b[i].qh;
                const int8_t*  sc = b[i].scales;
                float* out = y + i * 256;
                for (int n128 = 0; n128 < 256; n128 += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        int8_t q3 = (int8_t)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                        int8_t q4 = (int8_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                        out[n128 + l +  0] = d * sc[is + 0] * q1;
                        out[n128 + l + 32] = d * sc[is + 2] * q2;
                        out[n128 + l + 64] = d * sc[is + 4] * q3;
                        out[n128 + l + 96] = d * sc[is + 6] * q4;
                    }
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return;
        }
        case GgmlType::IQ3_S: {
            static constexpr uint8_t kmask[8] = {1, 2, 4, 8, 16, 32, 64, 128};
            const BlockIQ3_S* b = (const BlockIQ3_S*)src;
            size_t nb = n / 256;
            for (size_t i = 0; i < nb; ++i) {
                float d = fp16_to_fp32(b[i].d);
                const uint8_t* qs = b[i].qs;
                const uint8_t* qh = b[i].qh;
                const uint8_t* signs = b[i].signs;
                float* out = y + i * 256;
                for (int ib32 = 0; ib32 < 8; ib32 += 2) {
                    float db1 = d * (1 + 2 * (b[i].scales[ib32 / 2] & 0xF));
                    float db2 = d * (1 + 2 * (b[i].scales[ib32 / 2] >> 4));
                    for (int l = 0; l < 4; ++l) {
                        uint32_t g1 = iq3s_grid[qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)];
                        uint32_t g2 = iq3s_grid[qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)];
                        const uint8_t* p1 = (const uint8_t*)&g1;
                        const uint8_t* p2 = (const uint8_t*)&g2;
                        for (int j = 0; j < 4; ++j) {
                            out[j + 0] = db1 * p1[j] * ((signs[l] & kmask[j + 0]) ? -1.f : 1.f);
                            out[j + 4] = db1 * p2[j] * ((signs[l] & kmask[j + 4]) ? -1.f : 1.f);
                        }
                        out += 8;
                    }
                    qs += 8; signs += 4;
                    for (int l = 0; l < 4; ++l) {
                        uint32_t g1 = iq3s_grid[qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)];
                        uint32_t g2 = iq3s_grid[qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)];
                        const uint8_t* p1 = (const uint8_t*)&g1;
                        const uint8_t* p2 = (const uint8_t*)&g2;
                        for (int j = 0; j < 4; ++j) {
                            out[j + 0] = db2 * p1[j] * ((signs[l] & kmask[j + 0]) ? -1.f : 1.f);
                            out[j + 4] = db2 * p2[j] * ((signs[l] & kmask[j + 4]) ? -1.f : 1.f);
                        }
                        out += 8;
                    }
                    qh += 2; qs += 8; signs += 4;
                }
            }
            return;
        }
        default:
            throw std::runtime_error("dequantize_row: unsupported type");
    }
}

// Fast fused dot product: dot(quantized_row, fp32_x) — used for CPU AVX2 cold experts & fallback
inline float vec_dot(GgmlType type, const uint8_t* w, const float* x, size_t n) {
    if (type == GgmlType::F32) {
        const float* wf = (const float*)w;
#ifdef __AVX2__
        __m256 acc = _mm256_setzero_ps();
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(wf + i), _mm256_loadu_ps(x + i), acc);
        }
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        float sum = _mm_cvtss_f32(s);
        for (; i < n; ++i) sum += wf[i] * x[i];
        return sum;
#else
        float sum = 0.f;
        for (size_t i = 0; i < n; ++i) sum += wf[i] * x[i];
        return sum;
#endif
    }
    if (type == GgmlType::IQ3_S) {
#ifdef __AVX2__
        alignas(32) static float sign_lut[256][8];
        static bool lut_init = false;
        if (!lut_init) {
            for (int m = 0; m < 256; ++m)
                for (int j = 0; j < 8; ++j)
                    sign_lut[m][j] = (m & (1 << j)) ? -1.0f : 1.0f;
            lut_init = true;
        }
        const BlockIQ3_S* b = (const BlockIQ3_S*)w;
        size_t nb = n / 256;
        __m256 vtot = _mm256_setzero_ps();
        for (size_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32(b[i].d);
            const uint8_t* qs = b[i].qs;
            const uint8_t* qh = b[i].qh;
            const uint8_t* signs = b[i].signs;
            const float* xp = x + i * 256;
            for (int ib32 = 0; ib32 < 8; ib32 += 2) {
                __m256 vdb1 = _mm256_set1_ps(d * (1 + 2 * (b[i].scales[ib32 / 2] & 0xF)));
                __m256 vdb2 = _mm256_set1_ps(d * (1 + 2 * (b[i].scales[ib32 / 2] >> 4)));
                __m256 s1 = _mm256_setzero_ps();
                for (int l = 0; l < 4; ++l) {
                    uint64_t g12 = (uint64_t)iq3s_grid[qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)]
                                 | ((uint64_t)iq3s_grid[qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)] << 32);
                    __m256 vg = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)g12)));
                    __m256 vs = _mm256_load_ps(sign_lut[signs[l]]);
                    __m256 vx = _mm256_loadu_ps(xp);
                    s1 = _mm256_fmadd_ps(_mm256_mul_ps(vg, vs), vx, s1);
                    xp += 8;
                }
                qs += 8; signs += 4;
                __m256 s2 = _mm256_setzero_ps();
                for (int l = 0; l < 4; ++l) {
                    uint64_t g12 = (uint64_t)iq3s_grid[qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)]
                                 | ((uint64_t)iq3s_grid[qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)] << 32);
                    __m256 vg = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)g12)));
                    __m256 vs = _mm256_load_ps(sign_lut[signs[l]]);
                    __m256 vx = _mm256_loadu_ps(xp);
                    s2 = _mm256_fmadd_ps(_mm256_mul_ps(vg, vs), vx, s2);
                    xp += 8;
                }
                vtot = _mm256_fmadd_ps(vdb1, s1, vtot);
                vtot = _mm256_fmadd_ps(vdb2, s2, vtot);
                qh += 2; qs += 8; signs += 4;
            }
        }
        __m128 hi = _mm256_extractf128_ps(vtot, 1);
        __m128 lo = _mm256_castps256_ps128(vtot);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
#else
        static constexpr uint8_t kmask[8] = {1, 2, 4, 8, 16, 32, 64, 128};
        const BlockIQ3_S* b = (const BlockIQ3_S*)w;
        size_t nb = n / 256;
        float total = 0.f;
        for (size_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32(b[i].d);
            const uint8_t* qs = b[i].qs;
            const uint8_t* qh = b[i].qh;
            const uint8_t* signs = b[i].signs;
            const float* xp = x + i * 256;
            for (int ib32 = 0; ib32 < 8; ib32 += 2) {
                float db1 = d * (1 + 2 * (b[i].scales[ib32 / 2] & 0xF));
                float db2 = d * (1 + 2 * (b[i].scales[ib32 / 2] >> 4));
                float s1 = 0.f, s2 = 0.f;
                for (int l = 0; l < 4; ++l) {
                    uint32_t g1 = iq3s_grid[qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)];
                    uint32_t g2 = iq3s_grid[qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)];
                    const uint8_t* p1 = (const uint8_t*)&g1;
                    const uint8_t* p2 = (const uint8_t*)&g2;
                    uint8_t sg = signs[l];
                    for (int j = 0; j < 4; ++j) {
                        s1 += ((sg & kmask[j + 0]) ? -xp[j + 0] : xp[j + 0]) * (float)p1[j];
                        s1 += ((sg & kmask[j + 4]) ? -xp[j + 4] : xp[j + 4]) * (float)p2[j];
                    }
                    xp += 8;
                }
                qs += 8; signs += 4;
                for (int l = 0; l < 4; ++l) {
                    uint32_t g1 = iq3s_grid[qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)];
                    uint32_t g2 = iq3s_grid[qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)];
                    const uint8_t* p1 = (const uint8_t*)&g1;
                    const uint8_t* p2 = (const uint8_t*)&g2;
                    uint8_t sg = signs[l];
                    for (int j = 0; j < 4; ++j) {
                        s2 += ((sg & kmask[j + 0]) ? -xp[j + 0] : xp[j + 0]) * (float)p1[j];
                        s2 += ((sg & kmask[j + 4]) ? -xp[j + 4] : xp[j + 4]) * (float)p2[j];
                    }
                    xp += 8;
                }
                total += db1 * s1 + db2 * s2;
                qh += 2; qs += 8; signs += 4;
            }
        }
        return total;
#endif
    }
    if (type == GgmlType::Q4_K) {
        const BlockQ4_K* b = (const BlockQ4_K*)w;
        size_t nb = n / 256;
#ifdef __AVX2__
        __m256 vtot = _mm256_setzero_ps();
        const __m128i mask_lo = _mm_set1_epi8(0x0F);
        for (size_t i = 0; i < nb; ++i) {
            float d    = fp16_to_fp32(b[i].d);
            float dmin = fp16_to_fp32(b[i].dmin);
            const uint8_t* q = b[i].qs;
            const float* xp = x + i * 256;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4(is + 0, b[i].scales, sc1, m1);
                get_scale_min_k4(is + 1, b[i].scales, sc2, m2);
                __m256 vd1 = _mm256_set1_ps(d * sc1), vm1 = _mm256_set1_ps(-dmin * m1);
                __m256 vd2 = _mm256_set1_ps(d * sc2), vm2 = _mm256_set1_ps(-dmin * m2);
                __m256 qx1 = _mm256_setzero_ps(), sx1 = _mm256_setzero_ps();
                __m256 qx2 = _mm256_setzero_ps(), sx2 = _mm256_setzero_ps();
                for (int l = 0; l < 32; l += 8) {
                    __m128i qb = _mm_loadl_epi64((const __m128i*)(q + l));
                    __m128i qlo = _mm_and_si128(qb, mask_lo);
                    __m128i qhi = _mm_and_si128(_mm_srli_epi16(qb, 4), mask_lo);
                    __m256 fq1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qlo));
                    __m256 fq2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qhi));
                    __m256 vx1 = _mm256_loadu_ps(xp + j + l);
                    __m256 vx2 = _mm256_loadu_ps(xp + j + 32 + l);
                    qx1 = _mm256_fmadd_ps(fq1, vx1, qx1); sx1 = _mm256_add_ps(sx1, vx1);
                    qx2 = _mm256_fmadd_ps(fq2, vx2, qx2); sx2 = _mm256_add_ps(sx2, vx2);
                }
                vtot = _mm256_fmadd_ps(vd1, qx1, vtot);
                vtot = _mm256_fmadd_ps(vm1, sx1, vtot);
                vtot = _mm256_fmadd_ps(vd2, qx2, vtot);
                vtot = _mm256_fmadd_ps(vm2, sx2, vtot);
                q += 32; is += 2;
            }
        }
        __m128 hi = _mm256_extractf128_ps(vtot, 1);
        __m128 lo = _mm256_castps256_ps128(vtot);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
#else
        float total = 0.f;
        for (size_t i = 0; i < nb; ++i) {
            float d    = fp16_to_fp32(b[i].d);
            float dmin = fp16_to_fp32(b[i].dmin);
            const uint8_t* q = b[i].qs;
            const float* xp = x + i * 256;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4(is + 0, b[i].scales, sc1, m1);
                get_scale_min_k4(is + 1, b[i].scales, sc2, m2);
                float d1 = d * sc1, min1 = dmin * m1;
                float d2 = d * sc2, min2 = dmin * m2;
                float qx1 = 0.f, sx1 = 0.f, qx2 = 0.f, sx2 = 0.f;
                for (int l = 0; l < 32; ++l) {
                    float v1 = xp[j + l], v2 = xp[j + 32 + l];
                    qx1 += (float)(q[l] & 0xF) * v1; sx1 += v1;
                    qx2 += (float)(q[l] >> 4)  * v2; sx2 += v2;
                }
                total += d1 * qx1 - min1 * sx1 + d2 * qx2 - min2 * sx2;
                q += 32; is += 2;
            }
        }
        return total;
#endif
    }
    // General fallback: stack dequantize per 256-elem chunk
    alignas(32) float buf[256];
    size_t bs = ggml_type_block_size(type);
    size_t bbytes = ggml_type_byte_size(type);
    size_t chunk = (bs == 1) ? 256 : bs;
    float sum = 0.f;
    for (size_t i = 0; i < n; i += chunk) {
        size_t len = (i + chunk <= n) ? chunk : (n - i);
        dequantize_row(type, w + (i / bs) * bbytes, buf, len);
        sum += vec_dot(GgmlType::F32, (const uint8_t*)buf, x + i, len);
    }
    return sum;
}

} // namespace q35
