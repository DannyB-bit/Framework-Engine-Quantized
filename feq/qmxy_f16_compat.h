#ifndef QMXY_F16_COMPAT_H
#define QMXY_F16_COMPAT_H

#include <stdint.h>
#include <string.h>

#if defined(__AVX2__) && defined(__F16C__) && !defined(QMXY_FORCE_SCALAR)
#include <immintrin.h>
static inline float qmxy_f16_to_f32(uint16_t h) { return _cvtsh_ss(h); }
static inline uint16_t qmxy_f32_to_f16(float f) { return _cvtss_sh(f, 0); }
#elif defined(__ARM_FP16_FORMAT_IEEE) && !defined(QMXY_FORCE_SCALAR)
static inline float qmxy_f16_to_f32(uint16_t h) {
    __fp16 v;
    memcpy(&v, &h, 2);
    return (float)v;
}
static inline uint16_t qmxy_f32_to_f16(float f) {
    __fp16 v = (__fp16)f;
    uint16_t h;
    memcpy(&h, &v, 2);
    return h;
}
#else
// Exact branchless-friendly IEEE-754 binary16 <-> binary32 conversion (zero ISA deps).
static inline float qmxy_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline uint16_t qmxy_f32_to_f16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        if (((bits >> 23) & 0xFFu) == 0xFFu && mant != 0)
            return (uint16_t)(sign | 0x7E00u);
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t r = mant + 0x00001000u;
    if (r & 0x00800000u) { r = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (r >> 13));
}
#endif

#if defined(__AVX2__) && !defined(QMXY_FORCE_SCALAR)
#include <immintrin.h>
#define QMXY_PAUSE() _mm_pause()
#elif defined(__aarch64__) || defined(_M_ARM64)
#define QMXY_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#else
#define QMXY_PAUSE() do {} while (0)
#endif

#endif
