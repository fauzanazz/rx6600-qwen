#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include "gguf.hpp"
#include "iq3s_grid.hpp"
#include "iq_tables.hpp"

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
struct BlockIQ3_XXS {
    uint16_t d;
    uint8_t qs[96];
};
struct BlockIQ4_NL {
    uint16_t d;
    uint8_t qs[16];
};
struct BlockIQ4_XS {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
#pragma pack(pop)

static_assert(sizeof(BlockQ8_0)  == 34,  "BlockQ8_0 size");
static_assert(sizeof(BlockQ4_K)  == 144, "BlockQ4_K size");
static_assert(sizeof(BlockQ5_K)  == 176, "BlockQ5_K size");
static_assert(sizeof(BlockQ6_K)  == 210, "BlockQ6_K size");
static_assert(sizeof(BlockIQ3_S) == 110, "BlockIQ3_S size");
static_assert(sizeof(BlockIQ3_XXS) == 98,  "BlockIQ3_XXS size");
static_assert(sizeof(BlockIQ4_NL)  == 18,  "BlockIQ4_NL size");
static_assert(sizeof(BlockIQ4_XS)  == 136, "BlockIQ4_XS size");

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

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
        case GgmlType::IQ3_XXS: {
            static constexpr uint8_t kmask[8] = {1, 2, 4, 8, 16, 32, 64, 128};
            const BlockIQ3_XXS* b = (const BlockIQ3_XXS*)src;
            size_t nb = n / 256;
            for (size_t i = 0; i < nb; ++i) {
                float d = fp16_to_fp32(b[i].d);
                const uint8_t* qs = b[i].qs;
                const uint8_t* scales_and_signs = qs + 64;
                float* out = y + i * 256;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    uint32_t aux32;
                    std::memcpy(&aux32, scales_and_signs + 4 * ib32, 4);
                    float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
                    for (int l = 0; l < 4; ++l) {
                        uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
                        uint32_t g1 = iq3xxs_grid[qs[2 * l + 0]];
                        uint32_t g2 = iq3xxs_grid[qs[2 * l + 1]];
                        const uint8_t* p1 = (const uint8_t*)&g1;
                        const uint8_t* p2 = (const uint8_t*)&g2;
                        for (int j = 0; j < 4; ++j) {
                            out[j + 0] = db * p1[j] * ((signs & kmask[j + 0]) ? -1.f : 1.f);
                            out[j + 4] = db * p2[j] * ((signs & kmask[j + 4]) ? -1.f : 1.f);
                        }
                        out += 8;
                    }
                    qs += 8;
                }
            }
            return;
        }
        case GgmlType::IQ4_NL: {
            const BlockIQ4_NL* b = (const BlockIQ4_NL*)src;
            size_t nb = n / 32;
            for (size_t i = 0; i < nb; ++i) {
                float d = fp16_to_fp32(b[i].d);
                float* out = y + i * 32;
                for (int j = 0; j < 16; ++j) {
                    out[j +  0] = d * kvalues_iq4nl[b[i].qs[j] & 0xF];
                    out[j + 16] = d * kvalues_iq4nl[b[i].qs[j] >> 4];
                }
            }
            return;
        }
        case GgmlType::IQ4_XS: {
            const BlockIQ4_XS* b = (const BlockIQ4_XS*)src;
            size_t nb = n / 256;
            for (size_t i = 0; i < nb; ++i) {
                float d = fp16_to_fp32(b[i].d);
                const uint8_t* qs = b[i].qs;
                float* out = y + i * 256;
                for (int ib = 0; ib < 8; ++ib) {
                    int ls = ((b[i].scales_l[ib / 2] >> 4 * (ib % 2)) & 0xF) | (((b[i].scales_h >> 2 * ib) & 3) << 4);
                    float dl = d * (ls - 32);
                    for (int j = 0; j < 16; ++j) {
                        out[j +  0] = dl * kvalues_iq4nl[qs[j] & 0xF];
                        out[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
                    }
                    out += 32;
                    qs += 16;
                }
            }
            return;
        }
        default:
            throw std::runtime_error("dequantize_row: unsupported type");
    }
}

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
    if (type == GgmlType::IQ3_XXS) {
        static constexpr uint8_t kmask[8] = {1, 2, 4, 8, 16, 32, 64, 128};
        const BlockIQ3_XXS* b = (const BlockIQ3_XXS*)w;
        size_t nb = n / 256;
        float total = 0.f;
        for (size_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32(b[i].d);
            const uint8_t* qs = b[i].qs;
            const uint8_t* gas = qs + 64;
            const float* xp = x + i * 256;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint32_t aux32;
                std::memcpy(&aux32, gas + 4 * ib32, 4);
                float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
                float s = 0.f;
                for (int l = 0; l < 4; ++l) {
                    uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
                    uint32_t g1 = iq3xxs_grid[qs[2 * l + 0]];
                    uint32_t g2 = iq3xxs_grid[qs[2 * l + 1]];
                    const uint8_t* p1 = (const uint8_t*)&g1;
                    const uint8_t* p2 = (const uint8_t*)&g2;
                    for (int j = 0; j < 4; ++j) {
                        s += ((signs & kmask[j + 0]) ? -xp[j + 0] : xp[j + 0]) * (float)p1[j];
                        s += ((signs & kmask[j + 4]) ? -xp[j + 4] : xp[j + 4]) * (float)p2[j];
                    }
                    xp += 8;
                }
                total += db * s;
                qs += 8;
            }
        }
        return total;
    }
    if (type == GgmlType::IQ4_NL) {
        const BlockIQ4_NL* b = (const BlockIQ4_NL*)w;
        size_t nb = n / 32;
        float total = 0.f;
        for (size_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32(b[i].d);
            const float* xp = x + i * 32;
            float s = 0.f;
            for (int j = 0; j < 16; ++j) {
                s += xp[j]      * (float)kvalues_iq4nl[b[i].qs[j] & 0xF];
                s += xp[j + 16] * (float)kvalues_iq4nl[b[i].qs[j] >> 4];
            }
            total += d * s;
        }
        return total;
    }
    if (type == GgmlType::IQ4_XS) {
        const BlockIQ4_XS* b = (const BlockIQ4_XS*)w;
        size_t nb = n / 256;
        float total = 0.f;
        for (size_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32(b[i].d);
            const uint8_t* qs = b[i].qs;
            const float* xp = x + i * 256;
            for (int ib = 0; ib < 8; ++ib) {
                int ls = ((b[i].scales_l[ib / 2] >> 4 * (ib % 2)) & 0xF) | (((b[i].scales_h >> 2 * ib) & 3) << 4);
                float dl = d * (ls - 32);
                float s = 0.f;
                for (int j = 0; j < 16; ++j) {
                    s += xp[j]      * (float)kvalues_iq4nl[qs[j] & 0xF];
                    s += xp[j + 16] * (float)kvalues_iq4nl[qs[j] >> 4];
                }
                total += dl * s;
                xp += 32;
                qs += 16;
            }
        }
        return total;
    }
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

struct BlockQ8K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};

inline void quantize_row_q8k(const float* x, BlockQ8K* y, size_t n) {
    for (size_t i = 0; i < n / 256; ++i, x += 256) {
        float amax = 0.f;
        for (int j = 0; j < 256; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float id = amax > 0.f ? 127.f / amax : 0.f;
        y[i].d = amax / 127.f;
#ifdef __AVX2__
        const __m256 vid = _mm256_set1_ps(id);
        const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for (int j = 0; j < 256; j += 32) {
            __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + j +  0), vid));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + j +  8), vid));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + j + 16), vid));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + j + 24), vid));
            i0 = _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
            _mm256_storeu_si256((__m256i*)(y[i].qs + j), _mm256_permutevar8x32_epi32(i0, perm));
        }
#else
        for (int j = 0; j < 256; ++j) y[i].qs[j] = (int8_t)std::nearbyint(x[j] * id);
#endif
        for (int g = 0; g < 16; ++g) {
            int s = 0;
            for (int j = 0; j < 16; ++j) s += y[i].qs[16 * g + j];
            y[i].bsums[g] = (int16_t)s;
        }
    }
}

#ifdef __AVX2__
inline float hsum_f32x8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}
#endif

#ifdef __AVX2__
inline void iq3s_decode64(const BlockIQ3_S& b, int p, __m256i& g1, __m256i& g2, __m256i& s1, __m256i& s2) {
    alignas(32) static constexpr uint8_t k_mask1[32] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                                        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
    alignas(32) static constexpr uint8_t k_mask2[32] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
                                                        1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const __m256i mask1 = _mm256_load_si256((const __m256i*)k_mask1);
    const __m256i mask2 = _mm256_load_si256((const __m256i*)k_mask2);
    const __m256i idx_shift = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
    const __m256i idx_mask = _mm256_set1_epi32(256);
    alignas(32) uint32_t idx[16];
    const __m256i idx_l = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(b.qs + 16 * p)));
    const __m256i h0 = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(b.qh[2 * p + 0]), idx_shift), idx_mask);
    const __m256i h1 = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(b.qh[2 * p + 1]), idx_shift), idx_mask);
    _mm256_store_si256((__m256i*)idx,       _mm256_or_si256(h0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(idx_l))));
    _mm256_store_si256((__m256i*)(idx + 8), _mm256_or_si256(h1, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(idx_l, 1))));
    g1 = _mm256_set_epi32(iq3s_grid[idx[7]], iq3s_grid[idx[6]], iq3s_grid[idx[5]], iq3s_grid[idx[4]],
                          iq3s_grid[idx[3]], iq3s_grid[idx[2]], iq3s_grid[idx[1]], iq3s_grid[idx[0]]);
    g2 = _mm256_set_epi32(iq3s_grid[idx[15]], iq3s_grid[idx[14]], iq3s_grid[idx[13]], iq3s_grid[idx[12]],
                          iq3s_grid[idx[11]], iq3s_grid[idx[10]], iq3s_grid[idx[9]], iq3s_grid[idx[8]]);
    uint32_t s4;
    std::memcpy(&s4, b.signs + 8 * p, 4);
    s1 = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)s4), mask1), mask2), mask2);
    std::memcpy(&s4, b.signs + 8 * p + 4, 4);
    s2 = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)s4), mask1), mask2), mask2);
}
#endif

inline float vec_dot_q8k(GgmlType type, const uint8_t* w, const BlockQ8K* y, size_t n) {
    const size_t nb = n / 256;
#ifdef __AVX2__
    if (type == GgmlType::IQ3_S) {
        const BlockIQ3_S* x = (const BlockIQ3_S*)w;
        __m256 accf = _mm256_setzero_ps();
        for (size_t i = 0; i < nb; ++i) {
            __m256i sumi = _mm256_setzero_si256();
            for (int p = 0; p < 4; ++p) {
                __m256i g1, g2, s1, s2;
                iq3s_decode64(x[i], p, g1, g2, s1, s2);
                const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)(y[i].qs + 64 * p));
                const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)(y[i].qs + 64 * p + 32));
                const int16_t ls1 = (int16_t)(2 * (x[i].scales[p] & 0xF) + 1);
                const int16_t ls2 = (int16_t)(2 * (x[i].scales[p] >> 4) + 1);
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_maddubs_epi16(g1, _mm256_sub_epi8(_mm256_xor_si256(s1, q8_1), s1)), _mm256_set1_epi16(ls1)));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_maddubs_epi16(g2, _mm256_sub_epi8(_mm256_xor_si256(s2, q8_2), s2)), _mm256_set1_epi16(ls2)));
            }
            accf = _mm256_fmadd_ps(_mm256_set1_ps(fp16_to_fp32(x[i].d) * y[i].d), _mm256_cvtepi32_ps(sumi), accf);
        }
        return hsum_f32x8(accf);
    }
    if (type == GgmlType::Q4_K) {
        const __m256i m4 = _mm256_set1_epi8(0xF);
        const BlockQ4_K* x = (const BlockQ4_K*)w;
        __m256 acc = _mm256_setzero_ps();
        float accm = 0.f;
        for (size_t i = 0; i < nb; ++i) {
            const uint8_t* q4 = x[i].qs;
            const int8_t* q8 = y[i].qs;
            const int16_t* bs = y[i].bsums;
            __m256i sumi = _mm256_setzero_si256();
            int summ = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4(2 * j + 0, x[i].scales, sc1, m1);
                get_scale_min_k4(2 * j + 1, x[i].scales, sc2, m2);
                summ += m1 * (bs[4 * j + 0] + bs[4 * j + 1]) + m2 * (bs[4 * j + 2] + bs[4 * j + 3]);
                const __m256i q4b = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
                const __m256i pl = _mm256_maddubs_epi16(_mm256_and_si256(q4b, m4), _mm256_loadu_si256((const __m256i*)q8)); q8 += 32;
                const __m256i ph = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q4b, 4), m4), _mm256_loadu_si256((const __m256i*)q8)); q8 += 32;
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(pl, _mm256_set1_epi16(sc1)));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(ph, _mm256_set1_epi16(sc2)));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(fp16_to_fp32(x[i].d) * y[i].d), _mm256_cvtepi32_ps(sumi), acc);
            accm += fp16_to_fp32(x[i].dmin) * y[i].d * (float)summ;
        }
        return hsum_f32x8(acc) - accm;
    }
    if (type == GgmlType::IQ3_XXS) {
        const BlockIQ3_XXS* x = (const BlockIQ3_XXS*)w;
        uint32_t aux32[2];
        __m256 accumf = _mm256_setzero_ps();
        for (size_t i = 0; i < nb; ++i) {
            const float d = fp16_to_fp32(x[i].d) * y[i].d;
            const uint8_t* q3 = x[i].qs;
            const uint8_t* gas = x[i].qs + 64;
            const int8_t*  q8 = y[i].qs;
            __m256i sumi1 = _mm256_setzero_si256();
            __m256i sumi2 = _mm256_setzero_si256();
            for (int ib32 = 0; ib32 < 8; ib32 += 2) {
                const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                const __m256i q2_1 = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                                      iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
                q3 += 8;
                const __m256i q2_2 = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                                      iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
                q3 += 8;
                std::memcpy(aux32, gas, 8); gas += 8;
                const __m256i s2_1 = _mm256_set_epi64x((long long)keven_signs_q2xs_u64[(aux32[0] >> 21) & 127], (long long)keven_signs_q2xs_u64[(aux32[0] >> 14) & 127],
                                                       (long long)keven_signs_q2xs_u64[(aux32[0] >>  7) & 127], (long long)keven_signs_q2xs_u64[(aux32[0] >>  0) & 127]);
                const __m256i s2_2 = _mm256_set_epi64x((long long)keven_signs_q2xs_u64[(aux32[1] >> 21) & 127], (long long)keven_signs_q2xs_u64[(aux32[1] >> 14) & 127],
                                                       (long long)keven_signs_q2xs_u64[(aux32[1] >>  7) & 127], (long long)keven_signs_q2xs_u64[(aux32[1] >>  0) & 127]);
                const __m256i q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
                const __m256i q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
                const __m256i dot1  = _mm256_maddubs_epi16(q2_1, q8s_1);
                const __m256i dot2  = _mm256_maddubs_epi16(q2_2, q8s_2);
                const uint16_t ls1 = aux32[0] >> 28;
                const uint16_t ls2 = aux32[1] >> 28;
                const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2 * ls1 + 1));
                const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2 * ls2 + 1));
                sumi1 = _mm256_add_epi32(sumi1, p1);
                sumi2 = _mm256_add_epi32(sumi2, p2);
            }
            accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
        }
        return 0.25f * hsum_f32x8(accumf);
    }
    if (type == GgmlType::IQ4_XS) {
        const __m128i values128 = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
        const __m128i m4b = _mm_set1_epi8(0x0F);
        const BlockIQ4_XS* x = (const BlockIQ4_XS*)w;
        __m256 accum = _mm256_setzero_ps();
        for (size_t ibl = 0; ibl < nb; ++ibl) {
            const uint8_t* qs = x[ibl].qs;
            const int8_t*  q8 = y[ibl].qs;
            uint16_t sh = x[ibl].scales_h;
            __m256i sumi1 = _mm256_setzero_si256();
            __m256i sumi2 = _mm256_setzero_si256();
            for (int ib = 0; ib < 8; ib += 2) {
                const __m128i q4bits_1 = _mm_loadu_si128((const __m128i*)qs);  qs += 16;
                const __m128i q4bits_2 = _mm_loadu_si128((const __m128i*)qs);  qs += 16;
                const __m256i q8b_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                const __m256i q8b_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                const __m256i q4b_1 = _mm256_set_m128i(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b)),
                                                      _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b)));
                const __m256i q4b_2 = _mm256_set_m128i(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b)),
                                                      _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b)));
                const __m256i p16_1 = _mm256_maddubs_epi16(_mm256_sign_epi8(q4b_1, q4b_1), _mm256_sign_epi8(q8b_1, q4b_1));
                const __m256i p16_2 = _mm256_maddubs_epi16(_mm256_sign_epi8(q4b_2, q4b_2), _mm256_sign_epi8(q8b_2, q4b_2));
                const int16_t ls1 = ((x[ibl].scales_l[ib / 2] & 0xF) | ((sh << 4) & 0x30)) - 32;
                const int16_t ls2 = ((x[ibl].scales_l[ib / 2] >>  4) | ((sh << 2) & 0x30)) - 32;
                sh >>= 4;
                sumi1 = _mm256_add_epi32(_mm256_madd_epi16(p16_1, _mm256_set1_epi16(ls1)), sumi1);
                sumi2 = _mm256_add_epi32(_mm256_madd_epi16(p16_2, _mm256_set1_epi16(ls2)), sumi2);
            }
            accum = _mm256_fmadd_ps(_mm256_set1_ps(fp16_to_fp32(x[ibl].d) * y[ibl].d),
                    _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accum);
        }
        return hsum_f32x8(accum);
    }
#else
    if (type == GgmlType::IQ3_XXS) {
        static constexpr uint8_t kmask[8] = {1, 2, 4, 8, 16, 32, 64, 128};
        const BlockIQ3_XXS* x = (const BlockIQ3_XXS*)w;
        uint32_t aux32;
        float sumf = 0.f;
        for (size_t i = 0; i < nb; ++i) {
            const float d = fp16_to_fp32(x[i].d) * y[i].d;
            const uint8_t* q3 = x[i].qs;
            const uint8_t* gas = x[i].qs + 64;
            const int8_t*  q8 = y[i].qs;
            int32_t bsum = 0;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                std::memcpy(&aux32, gas, 4); gas += 4;
                const uint32_t ls = 2 * (aux32 >> 28) + 1;
                int32_t sumi = 0;
                for (int l = 0; l < 4; ++l) {
                    uint32_t g1 = iq3xxs_grid[q3[2 * l + 0]];
                    uint32_t g2 = iq3xxs_grid[q3[2 * l + 1]];
                    const uint8_t* p1 = (const uint8_t*)&g1;
                    const uint8_t* p2 = (const uint8_t*)&g2;
                    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
                    for (int j = 0; j < 4; ++j) {
                        sumi += p1[j] * q8[j + 0] * ((signs & kmask[j + 0]) ? -1 : 1);
                        sumi += p2[j] * q8[j + 4] * ((signs & kmask[j + 4]) ? -1 : 1);
                    }
                    q8 += 8;
                }
                q3 += 8;
                bsum += sumi * ls;
            }
            sumf += d * bsum;
        }
        return 0.25f * sumf;
    }
    if (type == GgmlType::IQ4_XS) {
        const BlockIQ4_XS* x = (const BlockIQ4_XS*)w;
        float sumf = 0.f;
        for (size_t ibl = 0; ibl < nb; ++ibl) {
            const float d4d8 = fp16_to_fp32(x[ibl].d) * y[ibl].d;
            uint16_t h = x[ibl].scales_h;
            const uint8_t* qs = x[ibl].qs;
            const int8_t*  q8 = y[ibl].qs;
            for (int ib = 0; ib < 8; ib += 2) {
                const uint8_t ls1 = (x[ibl].scales_l[ib / 2] & 0xF) | ((h << 4) & 0x30);
                const uint8_t ls2 = (x[ibl].scales_l[ib / 2] >>  4) | ((h << 2) & 0x30);
                h >>= 4;
                const float d1 = d4d8 * (ls1 - 32);
                const float d2 = d4d8 * (ls2 - 32);
                int sumi1 = 0, sumi2 = 0;
                for (int j = 0; j < 16; ++j) {
                    sumi1 += q8[j +  0] * kvalues_iq4nl[qs[j] & 0xF];
                    sumi2 += q8[j + 16] * kvalues_iq4nl[qs[j] >>  4];
                }
                sumf += d1 * (sumi1 + sumi2);
                qs += 16;
                q8 += 32;
                sumi1 = sumi2 = 0;
                for (int j = 0; j < 16; ++j) {
                    sumi1 += q8[j +  0] * kvalues_iq4nl[qs[j] & 0xF];
                    sumi2 += q8[j + 16] * kvalues_iq4nl[qs[j] >>  4];
                }
                sumf += d2 * (sumi1 + sumi2);
                qs += 16;
                q8 += 32;
            }
        }
        return sumf;
    }
#endif
    alignas(32) float buf[256];
    const size_t bb = ggml_type_byte_size(type) * (256 / ggml_type_block_size(type));
    float sum = 0.f;
    for (size_t i = 0; i < nb; ++i) {
        dequantize_row(type, w + i * bb, buf, 256);
        float s = 0.f;
        for (int j = 0; j < 256; ++j) s += buf[j] * (float)y[i].qs[j];
        sum += s * y[i].d;
    }
    return sum;
}

struct BlockQ4S {
    float d;
    int8_t ls[8];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ4S) == 140, "BlockQ4S size");

inline void transcode_iq3s_q4s(const BlockIQ3_S* x, BlockQ4S* y, size_t nb) {
    for (size_t i = 0; i < nb; ++i) {
        const BlockIQ3_S& b = x[i];
        BlockQ4S& o = y[i];
        o.d = fp16_to_fp32(b.d);
        for (int ib = 0; ib < 8; ++ib) o.ls[ib] = (int8_t)(1 + 2 * ((b.scales[ib / 2] >> 4 * (ib & 1)) & 0xF));
#ifdef __AVX2__
        const __m256i m7 = _mm256_set1_epi8(7), m8 = _mm256_set1_epi8(8), m15 = _mm256_set1_epi8(15);
        for (int p = 0; p < 4; ++p) {
            __m256i g1, g2, s1, s2;
            iq3s_decode64(b, p, g1, g2, s1, s2);
            const __m256i q1 = _mm256_xor_si256(_mm256_xor_si256(_mm256_and_si256(_mm256_srli_epi16(g1, 1), m7), m8), _mm256_and_si256(s1, m15));
            const __m256i q2 = _mm256_xor_si256(_mm256_xor_si256(_mm256_and_si256(_mm256_srli_epi16(g2, 1), m7), m8), _mm256_and_si256(s2, m15));
            _mm256_storeu_si256((__m256i*)(o.qs + 32 * p), _mm256_or_si256(q1, _mm256_slli_epi16(q2, 4)));
        }
#else
        int8_t v[256];
        for (int ib = 0; ib < 8; ++ib)
            for (int l = 0; l < 4; ++l)
                for (int h = 0; h < 2; ++h) {
                    const uint32_t g = iq3s_grid[b.qs[8 * ib + 2 * l + h] | ((b.qh[ib] << (8 - 2 * l - h)) & 256)];
                    for (int j = 0; j < 4; ++j) {
                        const int m = (int)((g >> 8 * j) & 0xFF);
                        v[32 * ib + 8 * l + 4 * h + j] = (int8_t)(((b.signs[4 * ib + l] >> (4 * h + j)) & 1) ? -m : m);
                    }
                }
        for (int p = 0; p < 4; ++p)
            for (int k = 0; k < 32; ++k)
                o.qs[32 * p + k] = (uint8_t)(((v[64 * p + k] + 15) >> 1) | (((v[64 * p + 32 + k] + 15) >> 1) << 4));
#endif
    }
}

inline void transcode_iq3xxs_q4x(const BlockIQ3_XXS* x, BlockQ4S* y, size_t nb) {
    for (size_t i = 0; i < nb; ++i) {
        const BlockIQ3_XXS& b = x[i];
        BlockQ4S& o = y[i];
        o.d = 0.25f * fp16_to_fp32(b.d);
        uint32_t aux[8];
        std::memcpy(aux, b.qs + 64, sizeof(aux));
        for (int ib = 0; ib < 8; ++ib) o.ls[ib] = (int8_t)(2 * (aux[ib] >> 28) + 1);
#ifdef __AVX2__
        const __m256i m7 = _mm256_set1_epi8(7), m8 = _mm256_set1_epi8(8);
        auto code32 = [&](const uint8_t* q3, uint32_t a) {
            const __m256i g = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                               iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
            const __m256i s = _mm256_set_epi64x((long long)keven_signs_q2xs_u64[(a >> 21) & 127], (long long)keven_signs_q2xs_u64[(a >> 14) & 127],
                                                (long long)keven_signs_q2xs_u64[(a >> 7) & 127], (long long)keven_signs_q2xs_u64[a & 127]);
            return _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(g, 3), m7), _mm256_and_si256(s, m8));
        };
        for (int p = 0; p < 4; ++p) {
            const __m256i c1 = code32(b.qs + 16 * p, aux[2 * p]), c2 = code32(b.qs + 16 * p + 8, aux[2 * p + 1]);
            _mm256_storeu_si256((__m256i*)(o.qs + 32 * p), _mm256_or_si256(c1, _mm256_slli_epi16(c2, 4)));
        }
#else
        uint8_t c[256];
        for (int ib = 0; ib < 8; ++ib)
            for (int l = 0; l < 4; ++l) {
                const uint8_t sg = ksigns_iq2xs[(aux[ib] >> 7 * l) & 127];
                for (int h = 0; h < 2; ++h) {
                    const uint32_t g = iq3xxs_grid[b.qs[8 * ib + 2 * l + h]];
                    for (int j = 0; j < 4; ++j)
                        c[32 * ib + 8 * l + 4 * h + j] = (uint8_t)(((g >> 8 * j) & 0xFF) >> 3 | ((sg >> (4 * h + j)) & 1) << 3);
                }
            }
        for (int p = 0; p < 4; ++p)
            for (int k = 0; k < 32; ++k) o.qs[32 * p + k] = (uint8_t)(c[64 * p + k] | c[64 * p + 32 + k] << 4);
#endif
    }
}

inline constexpr int8_t kq4x_mag[16] = {4, 12, 20, 28, 36, 44, 52, 62, 4, 12, 20, 28, 36, 44, 52, 62};

inline float vec_dot_q4x_q8k(const BlockQ4S* x, const BlockQ8K* y, size_t nb) {
    float sum = 0.f;
    for (size_t i = 0; i < nb; ++i) {
        int32_t si = 0;
        for (int p = 0; p < 4; ++p)
            for (int h = 0; h < 2; ++h) {
                int32_t s = 0;
                for (int k = 0; k < 32; ++k) {
                    const int c = (x[i].qs[32 * p + k] >> 4 * h) & 15;
                    s += (c & 8 ? -kq4x_mag[c] : kq4x_mag[c]) * y[i].qs[64 * p + 32 * h + k];
                }
                si += s * x[i].ls[2 * p + h];
            }
        sum += x[i].d * y[i].d * (float)si;
    }
    return sum;
}

inline float vec_dot_q4s_q8k(const BlockQ4S* x, const BlockQ8K* y, size_t nb) {
#ifdef __AVX2__
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m256 accf = _mm256_setzero_ps();
    for (size_t i = 0; i < nb; ++i) {
        __m256i acc = _mm256_setzero_si256();
        for (int p = 0; p < 4; ++p) {
            const __m256i q = _mm256_loadu_si256((const __m256i*)(x[i].qs + 32 * p));
            const __m256i y1 = _mm256_loadu_si256((const __m256i*)(y[i].qs + 64 * p));
            const __m256i y2 = _mm256_loadu_si256((const __m256i*)(y[i].qs + 64 * p + 32));
            const __m256i p1 = _mm256_maddubs_epi16(_mm256_and_si256(q, m4), y1);
            const __m256i p2 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q, 4), m4), y2);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p1, _mm256_set1_epi16(x[i].ls[2 * p])));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p2, _mm256_set1_epi16(x[i].ls[2 * p + 1])));
        }
        const __m128i ls = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i*)x[i].ls));
        const __m256i lsd = _mm256_set_m128i(_mm_unpackhi_epi16(ls, ls), _mm_unpacklo_epi16(ls, ls));
        const __m256i corr = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)y[i].bsums), lsd);
        const __m256i v = _mm256_sub_epi32(_mm256_slli_epi32(acc, 1), _mm256_sub_epi32(_mm256_slli_epi32(corr, 4), corr));
        accf = _mm256_fmadd_ps(_mm256_set1_ps(x[i].d * y[i].d), _mm256_cvtepi32_ps(v), accf);
    }
    return hsum_f32x8(accf);
#else
    float sum = 0.f;
    for (size_t i = 0; i < nb; ++i) {
        int32_t si = 0;
        for (int p = 0; p < 4; ++p)
            for (int k = 0; k < 32; ++k) {
                const uint8_t q = x[i].qs[32 * p + k];
                si += x[i].ls[2 * p] * (2 * (q & 15) - 15) * y[i].qs[64 * p + k];
                si += x[i].ls[2 * p + 1] * (2 * (q >> 4) - 15) * y[i].qs[64 * p + 32 + k];
            }
        sum += x[i].d * y[i].d * (float)si;
    }
    return sum;
#endif
}

struct RowDot {
    GgmlType type = GgmlType::F32;
    const uint8_t* src = nullptr;
    size_t n = 0;
    bool unpacked = false;
    std::vector<int8_t> w;
    std::vector<int16_t> ls;
    std::vector<float> d;
    const BlockQ4S* q4 = nullptr;

    void set_q4s(const BlockQ4S* x, size_t n_, bool reuse) {
        q4 = x; n = n_; unpacked = reuse;
        if (!reuse) return;
        w.resize(n); ls.resize(n / 32); d.resize(n / 256);
        for (size_t i = 0; i < n / 256; ++i) {
            d[i] = x[i].d;
            for (int k = 0; k < 8; ++k) ls[8 * i + k] = x[i].ls[k];
#ifdef __AVX2__
            const __m256i m4 = _mm256_set1_epi8(15);
            for (int p = 0; p < 4; ++p) {
                const __m256i q = _mm256_loadu_si256((const __m256i*)(x[i].qs + 32 * p));
                const __m256i lo = _mm256_and_si256(q, m4), hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
                _mm256_storeu_si256((__m256i*)(w.data() + 256 * i + 64 * p),      _mm256_sub_epi8(_mm256_add_epi8(lo, lo), m4));
                _mm256_storeu_si256((__m256i*)(w.data() + 256 * i + 64 * p + 32), _mm256_sub_epi8(_mm256_add_epi8(hi, hi), m4));
            }
#else
            for (int p = 0; p < 4; ++p)
                for (int k = 0; k < 32; ++k) {
                    const uint8_t q = x[i].qs[32 * p + k];
                    w[256 * i + 64 * p + k]      = (int8_t)(2 * (q & 15) - 15);
                    w[256 * i + 64 * p + 32 + k] = (int8_t)(2 * (q >> 4) - 15);
                }
#endif
        }
    }

    void set(GgmlType t, const uint8_t* s, size_t n_, bool reuse) {
        type = t; src = s; n = n_; q4 = nullptr;
        unpacked = reuse && t == GgmlType::IQ3_S;
        if (!unpacked) return;
        w.resize(n); ls.resize(n / 32); d.resize(n / 256);
        const BlockIQ3_S* x = (const BlockIQ3_S*)s;
        for (size_t i = 0; i < n / 256; ++i) {
            d[i] = fp16_to_fp32(x[i].d);
            for (int p = 0; p < 4; ++p) {
                ls[8 * i + 2 * p + 0] = (int16_t)(2 * (x[i].scales[p] & 0xF) + 1);
                ls[8 * i + 2 * p + 1] = (int16_t)(2 * (x[i].scales[p] >> 4) + 1);
#ifdef __AVX2__
                __m256i g1, g2, s1, s2;
                iq3s_decode64(x[i], p, g1, g2, s1, s2);
                _mm256_storeu_si256((__m256i*)(w.data() + 256 * i + 64 * p),      _mm256_sub_epi8(_mm256_xor_si256(s1, g1), s1));
                _mm256_storeu_si256((__m256i*)(w.data() + 256 * i + 64 * p + 32), _mm256_sub_epi8(_mm256_xor_si256(s2, g2), s2));
#else
                for (int h = 0; h < 2; ++h) {
                    const int sb = 2 * p + h;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* qs = x[i].qs + 8 * sb + 2 * l;
                        const uint32_t g[2] = {iq3s_grid[qs[0] | ((x[i].qh[sb] << (8 - 2 * l)) & 256)],
                                               iq3s_grid[qs[1] | ((x[i].qh[sb] << (7 - 2 * l)) & 256)]};
                        const uint8_t sg = x[i].signs[4 * sb + l];
                        for (int j = 0; j < 8; ++j)
                            w[256 * i + 32 * sb + 8 * l + j] = (int8_t)(((g[j / 4] >> (8 * (j % 4))) & 0xFF) * ((sg >> j) & 1 ? -1 : 1));
                    }
                }
#endif
            }
        }
    }

    float dot(const BlockQ8K* y) const {
        if (!unpacked) return q4 ? vec_dot_q4s_q8k(q4, y, n / 256) : vec_dot_q8k(type, src, y, n);
        float sum = 0.f;
#ifdef __AVX2__
        __m256 acc = _mm256_setzero_ps();
        for (size_t i = 0; i < n / 256; ++i) {
            __m256i sumi = _mm256_setzero_si256();
            for (int k = 0; k < 8; ++k) {
                const __m256i wv = _mm256_loadu_si256((const __m256i*)(w.data() + 256 * i + 32 * k));
                const __m256i qv = _mm256_loadu_si256((const __m256i*)(y[i].qs + 32 * k));
                const __m256i p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(qv, wv));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p16, _mm256_set1_epi16(ls[8 * i + k])));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d[i] * y[i].d), _mm256_cvtepi32_ps(sumi), acc);
        }
        sum = hsum_f32x8(acc);
#else
        for (size_t i = 0; i < n / 256; ++i) {
            int si = 0;
            for (int k = 0; k < 8; ++k) {
                int t = 0;
                for (int j = 0; j < 32; ++j) t += w[256 * i + 32 * k + j] * y[i].qs[32 * k + j];
                si += t * ls[8 * i + k];
            }
            sum += d[i] * y[i].d * (float)si;
        }
#endif
        return sum;
    }
};

#ifdef __AVX2__
template <int N>
inline void dotn_q8k_acc(const BlockQ4S* x, const BlockQ8K* const* y, size_t nb, __m256* accf) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    for (int t = 0; t < N; ++t) accf[t] = _mm256_setzero_ps();
    for (size_t i = 0; i < nb; ++i) {
        __m256i acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm256_setzero_si256();
        for (int p = 0; p < 4; ++p) {
            const __m256i q = _mm256_loadu_si256((const __m256i*)(x[i].qs + 32 * p));
            const __m256i lo = _mm256_and_si256(q, m4), hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
            const __m256i s1 = _mm256_set1_epi16(x[i].ls[2 * p]), s2 = _mm256_set1_epi16(x[i].ls[2 * p + 1]);
            for (int t = 0; t < N; ++t) {
                const int8_t* yq = y[t][i].qs + 64 * p;
                const __m256i p1 = _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i*)yq));
                const __m256i p2 = _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i*)(yq + 32)));
                acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(p1, s1));
                acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(p2, s2));
            }
        }
        const __m128i ls = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i*)x[i].ls));
        const __m256i lsd = _mm256_set_m128i(_mm_unpackhi_epi16(ls, ls), _mm_unpacklo_epi16(ls, ls));
        for (int t = 0; t < N; ++t) {
            const __m256i corr = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)y[t][i].bsums), lsd);
            const __m256i v = _mm256_sub_epi32(_mm256_slli_epi32(acc[t], 1), _mm256_sub_epi32(_mm256_slli_epi32(corr, 4), corr));
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(x[i].d * y[t][i].d), _mm256_cvtepi32_ps(v), accf[t]);
        }
    }
}

template <int N>
inline void dotn_q8k_acc(const BlockQ4_K* x, const BlockQ8K* const* y, size_t nb, __m256* acc) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    float accm[N];
    for (int t = 0; t < N; ++t) { acc[t] = _mm256_setzero_ps(); accm[t] = 0.f; }
    for (size_t i = 0; i < nb; ++i) {
        uint8_t sc[8], m[8];
        for (int j = 0; j < 8; ++j) get_scale_min_k4(j, x[i].scales, sc[j], m[j]);
        __m256i sumi[N];
        int summ[N];
        for (int t = 0; t < N; ++t) {
            const int16_t* bs = y[t][i].bsums;
            sumi[t] = _mm256_setzero_si256();
            summ[t] = 0;
            for (int j = 0; j < 4; ++j)
                summ[t] += m[2 * j] * (bs[4 * j + 0] + bs[4 * j + 1]) + m[2 * j + 1] * (bs[4 * j + 2] + bs[4 * j + 3]);
        }
        for (int j = 0; j < 4; ++j) {
            const __m256i q = _mm256_loadu_si256((const __m256i*)(x[i].qs + 32 * j));
            const __m256i lo = _mm256_and_si256(q, m4), hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
            const __m256i s1 = _mm256_set1_epi16(sc[2 * j]), s2 = _mm256_set1_epi16(sc[2 * j + 1]);
            for (int t = 0; t < N; ++t) {
                const int8_t* yq = y[t][i].qs + 64 * j;
                const __m256i pl = _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i*)yq));
                const __m256i ph = _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i*)(yq + 32)));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(pl, s1));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(ph, s2));
            }
        }
        const float d = fp16_to_fp32(x[i].d), dmin = fp16_to_fp32(x[i].dmin);
        for (int t = 0; t < N; ++t) {
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
            accm[t] += dmin * y[t][i].d * (float)summ[t];
        }
    }
    for (int t = 0; t < N; ++t) acc[t] = _mm256_sub_ps(acc[t], _mm256_setr_ps(accm[t], 0, 0, 0, 0, 0, 0, 0));
}

template <int N>
inline void dotn_q8k_acc(const BlockIQ3_XXS* x, const BlockQ8K* const* y, size_t nb, __m256* accf) {
    for (int t = 0; t < N; ++t) accf[t] = _mm256_setzero_ps();
    uint32_t aux32[2];
    for (size_t i = 0; i < nb; ++i) {
        const float d = 0.25f * fp16_to_fp32(x[i].d);
        const uint8_t* q3 = x[i].qs;
        const uint8_t* gas = x[i].qs + 64;
        __m256i sumi[N];
        for (int t = 0; t < N; ++t) sumi[t] = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < 8; ib32 += 2) {
            const __m256i g1 = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                                 iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
            q3 += 8;
            const __m256i g2 = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                                 iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
            q3 += 8;
            std::memcpy(aux32, gas, 8); gas += 8;
            const __m256i s1 = _mm256_set_epi64x((long long)keven_signs_q2xs_u64[(aux32[0] >> 21) & 127], (long long)keven_signs_q2xs_u64[(aux32[0] >> 14) & 127],
                                                 (long long)keven_signs_q2xs_u64[(aux32[0] >>  7) & 127], (long long)keven_signs_q2xs_u64[(aux32[0] >>  0) & 127]);
            const __m256i s2 = _mm256_set_epi64x((long long)keven_signs_q2xs_u64[(aux32[1] >> 21) & 127], (long long)keven_signs_q2xs_u64[(aux32[1] >> 14) & 127],
                                                 (long long)keven_signs_q2xs_u64[(aux32[1] >>  7) & 127], (long long)keven_signs_q2xs_u64[(aux32[1] >>  0) & 127]);
            const __m256i l1 = _mm256_set1_epi16((int16_t)(2 * (aux32[0] >> 28) + 1)), l2 = _mm256_set1_epi16((int16_t)(2 * (aux32[1] >> 28) + 1));
            for (int t = 0; t < N; ++t) {
                const int8_t* q8 = y[t][i].qs + 32 * ib32;
                const __m256i p1 = _mm256_maddubs_epi16(g1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)q8), s1));
                const __m256i p2 = _mm256_maddubs_epi16(g2, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(q8 + 32)), s2));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_madd_epi16(p1, l1), _mm256_madd_epi16(p2, l2)));
            }
        }
        for (int t = 0; t < N; ++t)
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), accf[t]);
    }
}

template <int N>
inline void dotn_q8k_acc(const BlockIQ4_XS* x, const BlockQ8K* const* y, size_t nb, __m256* accf) {
    const __m128i values128 = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
    const __m128i m4b = _mm_set1_epi8(0x0F);
    for (int t = 0; t < N; ++t) accf[t] = _mm256_setzero_ps();
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t* qs = x[i].qs;
        uint16_t sh = x[i].scales_h;
        __m256i sumi[N];
        for (int t = 0; t < N; ++t) sumi[t] = _mm256_setzero_si256();
        for (int ib = 0; ib < 8; ib += 2) {
            const __m128i b1 = _mm_loadu_si128((const __m128i*)qs); qs += 16;
            const __m128i b2 = _mm_loadu_si128((const __m128i*)qs); qs += 16;
            const __m256i w1 = _mm256_set_m128i(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(b1, 4), m4b)), _mm_shuffle_epi8(values128, _mm_and_si128(b1, m4b)));
            const __m256i w2 = _mm256_set_m128i(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(b2, 4), m4b)), _mm_shuffle_epi8(values128, _mm_and_si128(b2, m4b)));
            const __m256i a1 = _mm256_sign_epi8(w1, w1), a2 = _mm256_sign_epi8(w2, w2);
            const __m256i l1 = _mm256_set1_epi16((int16_t)(((x[i].scales_l[ib / 2] & 0xF) | ((sh << 4) & 0x30)) - 32));
            const __m256i l2 = _mm256_set1_epi16((int16_t)(((x[i].scales_l[ib / 2] >>  4) | ((sh << 2) & 0x30)) - 32));
            sh >>= 4;
            for (int t = 0; t < N; ++t) {
                const int8_t* q8 = y[t][i].qs + 32 * ib;
                const __m256i p1 = _mm256_maddubs_epi16(a1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)q8), w1));
                const __m256i p2 = _mm256_maddubs_epi16(a2, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(q8 + 32)), w2));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_madd_epi16(p1, l1), _mm256_madd_epi16(p2, l2)));
            }
        }
        for (int t = 0; t < N; ++t)
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(fp16_to_fp32(x[i].d) * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), accf[t]);
    }
}

template <int N>
inline void dotn_q8k_acc_q4x(const BlockQ4S* x, const BlockQ8K* const* y, size_t nb, __m256* accf) {
    alignas(32) static constexpr int8_t ksgn[16] = {1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1};
    const __m256i lmag = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kq4x_mag));
    const __m256i lsgn = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)ksgn));
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    for (int t = 0; t < N; ++t) accf[t] = _mm256_setzero_ps();
    for (size_t i = 0; i < nb; ++i) {
        __m256i sumi[N];
        for (int t = 0; t < N; ++t) sumi[t] = _mm256_setzero_si256();
        for (int p = 0; p < 4; ++p) {
            const __m256i q = _mm256_loadu_si256((const __m256i*)(x[i].qs + 32 * p));
            const __m256i lo = _mm256_and_si256(q, m4), hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
            const __m256i g1 = _mm256_shuffle_epi8(lmag, lo), s1 = _mm256_shuffle_epi8(lsgn, lo);
            const __m256i g2 = _mm256_shuffle_epi8(lmag, hi), s2 = _mm256_shuffle_epi8(lsgn, hi);
            const __m256i l1 = _mm256_set1_epi16(x[i].ls[2 * p]), l2 = _mm256_set1_epi16(x[i].ls[2 * p + 1]);
            for (int t = 0; t < N; ++t) {
                const int8_t* q8 = y[t][i].qs + 64 * p;
                const __m256i p1 = _mm256_maddubs_epi16(g1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)q8), s1));
                const __m256i p2 = _mm256_maddubs_epi16(g2, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(q8 + 32)), s2));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_madd_epi16(p1, l1), _mm256_madd_epi16(p2, l2)));
            }
        }
        for (int t = 0; t < N; ++t)
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(x[i].d * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), accf[t]);
    }
}

template <int N, class X>
inline void dotn_q8k_t(const X* x, const BlockQ8K* const* y, size_t nb, float* out) {
    __m256 accf[N];
    dotn_q8k_acc<N>(x, y, nb, accf);
    for (int t = 0; t < N; ++t) out[t] = hsum_f32x8(accf[t]);
}

inline __m256 hsum8_f32x8(const __m256* v, size_t stride) {
    const __m256 h0 = _mm256_hadd_ps(v[0], v[stride]), h1 = _mm256_hadd_ps(v[2 * stride], v[3 * stride]);
    const __m256 h2 = _mm256_hadd_ps(v[4 * stride], v[5 * stride]), h3 = _mm256_hadd_ps(v[6 * stride], v[7 * stride]);
    const __m256 h4 = _mm256_hadd_ps(h0, h1), h5 = _mm256_hadd_ps(h2, h3);
    return _mm256_add_ps(_mm256_permute2f128_ps(h4, h5, 0x20), _mm256_permute2f128_ps(h4, h5, 0x31));
}

template <int N, class X>
inline void dotn_q8k_rows8_t(const X* x, size_t nb, const BlockQ8K* const* y, const uint32_t* tok, const float* w, float* acc, size_t stride) {
    alignas(32) __m256 part[8][4];
    for (int k = 0; k < 8; ++k) dotn_q8k_acc<N>(x + (size_t)k * nb, y, nb, part[k]);
    for (int t = 0; t < N; ++t) {
        float* a = acc + (size_t)tok[t] * stride;
        _mm256_storeu_ps(a, _mm256_fmadd_ps(_mm256_set1_ps(w[t]), hsum8_f32x8(&part[0][t], 4), _mm256_loadu_ps(a)));
    }
}
#endif

inline void dotn_q8k(const BlockQ4S* x, const BlockQ8K* const* y, int n, size_t nb, float* out) {
#ifdef __AVX2__
    switch (n) {
        case 1: dotn_q8k_t<1>(x, y, nb, out); return;
        case 2: dotn_q8k_t<2>(x, y, nb, out); return;
        case 3: dotn_q8k_t<3>(x, y, nb, out); return;
        default: dotn_q8k_t<4>(x, y, nb, out); return;
    }
#else
    for (int t = 0; t < n; ++t) out[t] = vec_dot_q4s_q8k(x, y[t], nb);
#endif
}

inline void dotn_q8k(const BlockQ4_K* x, const BlockQ8K* const* y, int n, size_t nb, float* out) {
#ifdef __AVX2__
    switch (n) {
        case 1: dotn_q8k_t<1>(x, y, nb, out); return;
        case 2: dotn_q8k_t<2>(x, y, nb, out); return;
        case 3: dotn_q8k_t<3>(x, y, nb, out); return;
        default: dotn_q8k_t<4>(x, y, nb, out); return;
    }
#else
    for (int t = 0; t < n; ++t) out[t] = vec_dot_q8k(GgmlType::Q4_K, (const uint8_t*)x, y[t], nb * 256);
#endif
}

template <class X, GgmlType T>
inline void dotn_q8k_iq(const X* x, const BlockQ8K* const* y, int n, size_t nb, float* out) {
#ifdef __AVX2__
    switch (n) {
        case 1: dotn_q8k_t<1>(x, y, nb, out); return;
        case 2: dotn_q8k_t<2>(x, y, nb, out); return;
        case 3: dotn_q8k_t<3>(x, y, nb, out); return;
        default: dotn_q8k_t<4>(x, y, nb, out); return;
    }
#else
    for (int t = 0; t < n; ++t) out[t] = vec_dot_q8k(T, (const uint8_t*)x, y[t], nb * 256);
#endif
}
inline void dotn_q8k(const BlockIQ3_XXS* x, const BlockQ8K* const* y, int n, size_t nb, float* out) { dotn_q8k_iq<BlockIQ3_XXS, GgmlType::IQ3_XXS>(x, y, n, nb, out); }
inline void dotn_q8k(const BlockIQ4_XS* x, const BlockQ8K* const* y, int n, size_t nb, float* out) { dotn_q8k_iq<BlockIQ4_XS, GgmlType::IQ4_XS>(x, y, n, nb, out); }

inline void dotn_q8k_q4x(const BlockQ4S* x, const BlockQ8K* const* y, int n, size_t nb, float* out) {
#ifdef __AVX2__
    __m256 accf[4];
    switch (n) {
        case 1: dotn_q8k_acc_q4x<1>(x, y, nb, accf); break;
        case 2: dotn_q8k_acc_q4x<2>(x, y, nb, accf); break;
        case 3: dotn_q8k_acc_q4x<3>(x, y, nb, accf); break;
        default: dotn_q8k_acc_q4x<4>(x, y, nb, accf); n = 4; break;
    }
    for (int t = 0; t < n; ++t) out[t] = hsum_f32x8(accf[t]);
#else
    for (int t = 0; t < n; ++t) out[t] = vec_dot_q4x_q8k(x, y[t], nb);
#endif
}

template <class X>
inline void dotn_q8k_rows8(const X* x, size_t nb, const BlockQ8K* const* y, int n, const uint32_t* tok, const float* w, float* acc, size_t stride) {
#ifdef __AVX2__
    switch (n) {
        case 1: dotn_q8k_rows8_t<1>(x, nb, y, tok, w, acc, stride); return;
        case 2: dotn_q8k_rows8_t<2>(x, nb, y, tok, w, acc, stride); return;
        case 3: dotn_q8k_rows8_t<3>(x, nb, y, tok, w, acc, stride); return;
        default: dotn_q8k_rows8_t<4>(x, nb, y, tok, w, acc, stride); return;
    }
#else
    for (int t = 0; t < n; ++t)
        for (size_t k = 0; k < 8; ++k) {
            float s;
            dotn_q8k(x + k * nb, y + t, 1, nb, &s);
            acc[(size_t)tok[t] * stride + k] += w[t] * s;
        }
#endif
}

}
