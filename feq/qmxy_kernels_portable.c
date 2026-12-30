// Portable NEON (ARM64 Apple Silicon / Linux ARM64) + C11 scalar SIMD backends
// Included directly by qmxy_kernels.c when !__AVX2__ or QMXY_FORCE_SCALAR is set.
// Keeps qmxy_parallel_run(), expert LRU cache, and QD=8..32 I/O pool 100% shared!

#include "qmxy_f16_compat.h"

#if defined(__ARM_NEON) && !defined(QMXY_FORCE_SCALAR)
#include <arm_neon.h>
#define QMXY_USE_NEON 1
#endif

#if defined(__APPLE__) && defined(__ARM_NEON) && defined(QMXY_USE_ACCELERATE) && !defined(QMXY_FORCE_SCALAR)
#include <Accelerate/Accelerate.h>
#define QMXY_ACCEL_F16 1
#endif

void qmxy_fwht256_inplace(float *x) {
    for (int len = 1; len < 256; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < 256; i += step) {
#ifdef QMXY_USE_NEON
            if (len >= 4) {
                for (int j = 0; j < len; j += 4) {
                    float32x4_t a = vld1q_f32(x + i + j);
                    float32x4_t b = vld1q_f32(x + i + j + len);
                    vst1q_f32(x + i + j, vaddq_f32(a, b));
                    vst1q_f32(x + i + j + len, vsubq_f32(a, b));
                }
            } else
#endif
            {
                for (int j = 0; j < len; j++) {
                    float a = x[i + j];
                    float b = x[i + j + len];
                    x[i + j] = a + b;
                    x[i + j + len] = a - b;
                }
            }
        }
    }
#ifdef QMXY_USE_NEON
    float32x4_t vs = vdupq_n_f32(0.0625f);
    for (int i = 0; i < 256; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vs));
#else
    for (int i = 0; i < 256; i++) x[i] *= 0.0625f;
#endif
}

void qmxy_fwht_rows_inplace(float *x, size_t n_elems) {
    for (size_t i = 0; i + 256 <= n_elems; i += 256) qmxy_fwht256_inplace(x + i);
}

void qmxy_quantize_x_i8(const float *x_rot, size_t cols, int8_t *x_q, float *x_sc, int32_t *x_sum) {
    size_t n_grp = cols / 32;
    for (size_t g = 0; g < n_grp; g++) {
        const float *xg = x_rot + g * 32;
        float amax = 0.0f;
#ifdef QMXY_USE_NEON
        float32x4_t vm = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 4) vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(xg + i)));
        amax = vmaxvq_f32(vm);
#else
        for (int i = 0; i < 32; i++) { float a = fabsf(xg[i]); if (a > amax) amax = a; }
#endif
        float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
        float inv = 1.0f / sc;
        int32_t s = 0;
        for (int i = 0; i < 32; i++) {
            float v = xg[i] * inv;
            if (v > 127.0f) v = 127.0f;
            if (v < -127.0f) v = -127.0f;
            int q = (int)lrintf(v);
            x_q[g * 32 + i] = (int8_t)q;
            s += q;
        }
        x_sc[g] = sc;
        x_sum[g] = s;
    }
}

void qmxy_quantize_x_q4_256(const float *x_rot, size_t cols, int8_t *x_q, float *x_sc256, int32_t *x_sum256) {
    size_t n_blk = cols / 256;
    for (size_t b = 0; b < n_blk; b++) {
        const float *xb = x_rot + b * 256;
        float amax = 0.0f;
#ifdef QMXY_USE_NEON
        float32x4_t vm = vdupq_n_f32(0.0f);
        for (int i = 0; i < 256; i += 4) vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(xb + i)));
        amax = vmaxvq_f32(vm);
#else
        for (int i = 0; i < 256; i++) { float a = fabsf(xb[i]); if (a > amax) amax = a; }
#endif
        float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
        float inv = 1.0f / sc;
        int32_t s = 0;
        for (int i = 0; i < 256; i++) {
            float v = xb[i] * inv;
            if (v > 127.0f) v = 127.0f;
            if (v < -127.0f) v = -127.0f;
            int q = (int)lrintf(v);
            x_q[b * 256 + i] = (int8_t)q;
            s += q;
        }
        x_sc256[b] = sc;
        x_sum256[b] = s;
    }
}

#ifdef QMXY_USE_NEON
static inline int32_t neon_dot_u8_s8_16(uint8x16_t u, int8x16_t s) {
    int16x8_t lo = vmull_s8(vreinterpret_s8_u8(vget_low_u8(u)), vget_low_s8(s));
    int16x8_t hi = vmull_s8(vreinterpret_s8_u8(vget_high_u8(u)), vget_high_s8(s));
    int32x4_t acc = vpaddlq_s16(lo);
    acc = vpadalq_s16(acc, hi);
    return vaddvq_s32(acc);
}
#endif

float qmxy_q4_0_dot_row(const uint8_t *row, size_t cols, const int8_t *x_q, const float *x_sc, const int32_t *x_sum) {
    size_t n_grp = cols / 32;
    float acc = 0.0f;
    for (size_t g = 0; g < n_grp; g++) {
        const uint8_t *gb = row + g * QMXY_Q4_GRP_BYTES;
        int32_t s = 0;
#ifdef QMXY_USE_NEON
        uint8x16_t pk = vld1q_u8(gb);
        uint8x16_t m0f = vdupq_n_u8(0x0F);
        uint8x16_t u_lo = vandq_u8(pk, m0f);
        uint8x16_t u_hi = vshrq_n_u8(pk, 4);
        s = neon_dot_u8_s8_16(u_lo, vld1q_s8(x_q + g * 32))
          + neon_dot_u8_s8_16(u_hi, vld1q_s8(x_q + g * 32 + 16));
#else
        for (int j = 0; j < 16; j++) {
            uint8_t pk = gb[j];
            s += (int32_t)(pk & 0x0F) * (int32_t)x_q[g * 32 + j];
            s += (int32_t)(pk >> 4)   * (int32_t)x_q[g * 32 + 16 + j];
        }
#endif
        int32_t exact = s - 8 * x_sum[g];
        uint16_t h; memcpy(&h, gb + 16, 2);
        acc += qmxy_f16_to_f32(h) * x_sc[g] * (float)exact;
    }
    return acc;
}

float qmxy_q4_256_dot_row(const uint8_t *row, size_t cols, const int8_t *x_q, const float *x_sc256, const int32_t *x_sum256) {
    size_t n_blk = cols / 256;
    float acc = 0.0f;
    for (size_t b = 0; b < n_blk; b++) {
        const uint8_t *bp = row + b * QMXY_Q4_256_BYTES;
        int32_t s = 0;
#ifdef QMXY_USE_NEON
        uint8x16_t m0f = vdupq_n_u8(0x0F);
        for (int k = 0; k < 8; k++) {
            uint8x16_t pk = vld1q_u8(bp + k * 16);
            s += neon_dot_u8_s8_16(vandq_u8(pk, m0f), vld1q_s8(x_q + b * 256 + k * 32));
            s += neon_dot_u8_s8_16(vshrq_n_u8(pk, 4), vld1q_s8(x_q + b * 256 + k * 32 + 16));
        }
#else
        for (int k = 0; k < 8; k++) {
            const uint8_t *pkp = bp + k * 16;
            const int8_t *xq = x_q + b * 256 + k * 32;
            for (int j = 0; j < 16; j++) {
                uint8_t pk = pkp[j];
                s += (int32_t)(pk & 0x0F) * (int32_t)xq[j];
                s += (int32_t)(pk >> 4)   * (int32_t)xq[16 + j];
            }
        }
#endif
        int32_t exact = s - 8 * x_sum256[b];
        uint16_t h; memcpy(&h, bp + 128, 2);
        acc += qmxy_f16_to_f32(h) * x_sc256[b] * (float)exact;
    }
    return acc;
}

typedef struct {
    const uint8_t *W;
    size_t rows, cols;
    const int8_t *xq;
    const float *xsc;
    const int32_t *xsum;
    const float *xrot;
    const float (*cb)[8];
    float *y;
} p_ctx_t;

static void p_q4_0_slice(int tid, int nt, void *v) {
    const p_ctx_t *c = (const p_ctx_t *)v;
    size_t ch = (c->rows + (size_t)nt - 1) / (size_t)nt;
    size_t r0 = (size_t)tid * ch; if (r0 >= c->rows) return;
    size_t r1 = r0 + ch; if (r1 > c->rows) r1 = c->rows;
    size_t rb = (c->cols / 32) * QMXY_Q4_GRP_BYTES;
    for (size_t r = r0; r < r1; r++) c->y[r] = qmxy_q4_0_dot_row(c->W + r * rb, c->cols, c->xq, c->xsc, c->xsum);
}

void qmxy_q4_0_matvec_preq_1t(const uint8_t *W, size_t out_rows, size_t cols,
                                const int8_t *x_q, const float *x_sc, const int32_t *x_sum, float *y_out) {
    p_ctx_t c = { W, out_rows, cols, x_q, x_sc, x_sum, NULL, NULL, y_out };
    p_q4_0_slice(0, 1, &c);
}
void qmxy_q4_0_matvec_preq_mt(const uint8_t *W, size_t out_rows, size_t cols,
                                const int8_t *x_q, const float *x_sc, const int32_t *x_sum,
                                float *y_out, int num_threads) {
    p_ctx_t c = { W, out_rows, cols, x_q, x_sc, x_sum, NULL, NULL, y_out };
    qmxy_parallel_run((out_rows < 64) ? 1 : num_threads, p_q4_0_slice, &c);
}
void qmxy_q4_0_matvec_mt(const uint8_t *W, size_t out_rows, size_t cols,
                         const float *x_rot, float *y_out, int num_threads) {
    size_t n_grp = cols / 32;
    int8_t *xq = (int8_t *)malloc(cols);
    float *xsc = (float *)malloc(n_grp * sizeof(float));
    int32_t *xsum = (int32_t *)malloc(n_grp * sizeof(int32_t));
    qmxy_quantize_x_i8(x_rot, cols, xq, xsc, xsum);
    qmxy_q4_0_matvec_preq_mt(W, out_rows, cols, xq, xsc, xsum, y_out, num_threads);
    free(xq); free(xsc); free(xsum);
}

typedef struct {
    const qmxy_q4_proj_t *projs;
    int n_projs, K;
    size_t cols, tot;
    const int8_t *xq;
    const float *xsc;
    const int32_t *xsum;
    const int8_t *const *xq_k;
    const float *xsc_t8;
    const int32_t *xsum_t8;
    float *const *y_all_k;
} p_grp_t;

static void p_q4_0_grp_slice(int tid, int nt, void *v) {
    const p_grp_t *g = (const p_grp_t *)v;
    size_t ch = (g->tot + (size_t)nt - 1) / (size_t)nt;
    size_t r0 = (size_t)tid * ch; if (r0 >= g->tot) return;
    size_t r1 = r0 + ch; if (r1 > g->tot) r1 = g->tot;
    size_t rb = (g->cols / 32) * QMXY_Q4_GRP_BYTES;
    size_t off = 0;
    for (int p = 0; p < g->n_projs; p++) {
        size_t nr = g->projs[p].out_rows, pe = off + nr;
        size_t lo = (r0 > off) ? r0 : off;
        size_t hi = (r1 < pe) ? r1 : pe;
        if (lo < hi) {
            for (size_t r = lo - off; r < hi - off; r++)
                g->projs[p].y_out[r] = qmxy_q4_0_dot_row(g->projs[p].W + r * rb, g->cols, g->xq, g->xsc, g->xsum);
        }
        off = pe;
    }
}
void qmxy_q4_0_matvec_group_mt(const qmxy_q4_proj_t *projs, int n_projs, size_t cols,
                               const int8_t *x_q, const float *x_sc, const int32_t *x_sum, int num_threads) {
    size_t tot = 0; for (int i = 0; i < n_projs; i++) tot += projs[i].out_rows;
    p_grp_t g = { projs, n_projs, 1, cols, tot, x_q, x_sc, x_sum, NULL, NULL, NULL, NULL };
    qmxy_parallel_run((tot < 64) ? 1 : num_threads, p_q4_0_grp_slice, &g);
}
void qmxy_q4_0_matvec_batch_mt(const uint8_t *W, size_t out_rows, size_t cols, int K,
                               const int8_t *const *xq_k, const float *const *xsc_k,
                               const int32_t *const *xsum_k, float *const *y_k, int num_threads) {
    for (int t = 0; t < K; t++)
        qmxy_q4_0_matvec_preq_mt(W, out_rows, cols, xq_k[t], xsc_k[t], xsum_k[t], y_k[t], num_threads);
}

static void p_q4_256_slice(int tid, int nt, void *v) {
    const p_ctx_t *c = (const p_ctx_t *)v;
    size_t ch = (c->rows + (size_t)nt - 1) / (size_t)nt;
    size_t r0 = (size_t)tid * ch; if (r0 >= c->rows) return;
    size_t r1 = r0 + ch; if (r1 > c->rows) r1 = c->rows;
    size_t rb = (c->cols / 256) * QMXY_Q4_256_BYTES;
    for (size_t r = r0; r < r1; r++) c->y[r] = qmxy_q4_256_dot_row(c->W + r * rb, c->cols, c->xq, c->xsc, c->xsum);
}
void qmxy_q4_256_matvec_preq_1t(const uint8_t *W, size_t out_rows, size_t cols,
                                const int8_t *x_q, const float *x_sc256, const int32_t *x_sum256, float *y_out) {
    p_ctx_t c = { W, out_rows, cols, x_q, x_sc256, x_sum256, NULL, NULL, y_out };
    p_q4_256_slice(0, 1, &c);
}
void qmxy_q4_256_matvec_preq_mt(const uint8_t *W, size_t out_rows, size_t cols,
                                const int8_t *x_q, const float *x_sc256, const int32_t *x_sum256,
                                float *y_out, int num_threads) {
    p_ctx_t c = { W, out_rows, cols, x_q, x_sc256, x_sum256, NULL, NULL, y_out };
    qmxy_parallel_run((out_rows < 64) ? 1 : num_threads, p_q4_256_slice, &c);
}
void qmxy_q4_256_matvec_mt(const uint8_t *W, size_t out_rows, size_t cols,
                           const float *x_rot, float *y_out, int num_threads) {
    size_t n_blk = cols / 256;
    int8_t *xq = (int8_t *)malloc(cols);
    float *xsc = (float *)malloc(n_blk * sizeof(float));
    int32_t *xsum = (int32_t *)malloc(n_blk * sizeof(int32_t));
    qmxy_quantize_x_q4_256(x_rot, cols, xq, xsc, xsum);
    qmxy_q4_256_matvec_preq_mt(W, out_rows, cols, xq, xsc, xsum, y_out, num_threads);
    free(xq); free(xsc); free(xsum);
}

static void q4_256_batch_rows_p(const uint8_t *W, size_t r0, size_t r1, size_t cols, int K,
                                const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                                float *const *y_k) {
    size_t n_blk = cols / 256, rb = n_blk * QMXY_Q4_256_BYTES;
    for (size_t r = r0; r < r1; r++) {
        const uint8_t *row = W + r * rb;
        float acc[8] = {0};
        for (size_t b = 0; b < n_blk; b++) {
            const uint8_t *bp = row + b * QMXY_Q4_256_BYTES;
            uint16_t h; memcpy(&h, bp + 128, 2);
            float wsc = qmxy_f16_to_f32(h);
            int32_t dot[8] = {0};
#ifdef QMXY_USE_NEON
            uint8x16_t m0f = vdupq_n_u8(0x0F);
            for (int k = 0; k < 8; k++) {
                uint8x16_t pk = vld1q_u8(bp + k * 16);
                uint8x16_t lo = vandq_u8(pk, m0f), hi = vshrq_n_u8(pk, 4);
                size_t xo = b * 256 + k * 32;
                for (int t = 0; t < K; t++) {
                    dot[t] += neon_dot_u8_s8_16(lo, vld1q_s8(xq_k[t] + xo));
                    dot[t] += neon_dot_u8_s8_16(hi, vld1q_s8(xq_k[t] + xo + 16));
                }
            }
#else
            for (int k = 0; k < 8; k++) {
                const uint8_t *pkp = bp + k * 16;
                size_t xo = b * 256 + k * 32;
                for (int j = 0; j < 16; j++) {
                    int32_t w0 = (int32_t)(pkp[j] & 0x0F), w1 = (int32_t)(pkp[j] >> 4);
                    for (int t = 0; t < K; t++) {
                        const int8_t *xq = xq_k[t] + xo;
                        dot[t] += w0 * (int32_t)xq[j] + w1 * (int32_t)xq[16 + j];
                    }
                }
            }
#endif
            for (int t = 0; t < K; t++) {
                int32_t ex = dot[t] - 8 * xsum_t8[b * 8 + t];
                acc[t] += wsc * xsc_t8[b * 8 + t] * (float)ex;
            }
        }
        for (int t = 0; t < K; t++) y_k[t][r] = acc[t];
    }
}

void qmxy_q4_256_matvec_batch_1t(const uint8_t *W, size_t out_rows, size_t cols, int K,
                                 const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                                 float *const *y_k) {
    if (K < 1) return; else if (K > 8) K = 8;
    q4_256_batch_rows_p(W, 0, out_rows, cols, K, xq_k, xsc_t8, xsum_t8, y_k);
}

typedef struct {
    const uint8_t *W;
    size_t rows, cols;
    int K;
    const int8_t *const *xq_k;
    const float *xsc_t8;
    const int32_t *xsum_t8;
    float *const *y_k;
} p_b256_t;

static void p_q4_256_b_slice(int tid, int nt, void *v) {
    const p_b256_t *c = (const p_b256_t *)v;
    size_t ch = (c->rows + (size_t)nt - 1) / (size_t)nt;
    size_t r0 = (size_t)tid * ch; if (r0 >= c->rows) return;
    size_t r1 = r0 + ch; if (r1 > c->rows) r1 = c->rows;
    q4_256_batch_rows_p(c->W, r0, r1, c->cols, c->K, c->xq_k, c->xsc_t8, c->xsum_t8, c->y_k);
}
void qmxy_q4_256_matvec_batch_mt(const uint8_t *W, size_t out_rows, size_t cols, int K,
                                 const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                                 float *const *y_k, int num_threads) {
    if (K < 1) return; else if (K > 8) K = 8;
    p_b256_t c = { W, out_rows, cols, K, xq_k, xsc_t8, xsum_t8, y_k };
    qmxy_parallel_run((out_rows < 64) ? 1 : num_threads, p_q4_256_b_slice, &c);
}

void qmxy_q4_256_gemm_group_mt(const qmxy_q4_gemm_proj_t *projs, int n_projs, size_t cols, int T,
                               const int8_t *xq_flat, const float *xsc_flat, const int32_t *xsum_flat,
                               int num_threads) {
    size_t n_blk = cols / 256;
    for (int t0 = 0; t0 < T; t0 += 8) {
        int tk = (T - t0 >= 8) ? 8 : (T - t0);
        const int8_t *xqk[8]; float xsc_t8[32 * 8]; int32_t xsum_t8[32 * 8];
        for (int m = 0; m < tk; m++) {
            xqk[m] = xq_flat + (size_t)(t0 + m) * cols;
            for (size_t b = 0; b < n_blk; b++) {
                xsc_t8[b * 8 + m] = xsc_flat[(size_t)(t0 + m) * n_blk + b];
                xsum_t8[b * 8 + m] = xsum_flat[(size_t)(t0 + m) * n_blk + b];
            }
        }
        for (int p = 0; p < n_projs; p++) {
            float *yk[8];
            for (int m = 0; m < tk; m++) yk[m] = projs[p].y_flat + (size_t)(t0 + m) * projs[p].y_stride;
            qmxy_q4_256_matvec_batch_mt(projs[p].W, projs[p].out_rows, cols, tk, xqk, xsc_t8, xsum_t8, yk, num_threads);
        }
    }
}

void qmxy_q4_256_gemm_mt(const uint8_t *W, size_t out_rows, size_t cols, int T,
                         const int8_t *xq_flat, const float *xsc_flat, const int32_t *xsum_flat,
                         float *y_flat, size_t y_stride, int num_threads) {
    qmxy_q4_gemm_proj_t p = { W, out_rows, y_flat, y_stride };
    qmxy_q4_256_gemm_group_mt(&p, 1, cols, T, xq_flat, xsc_flat, xsum_flat, num_threads);
}

static void p_q4_256_grp_slice(int tid, int nt, void *v) {
    const p_grp_t *g = (const p_grp_t *)v;
    size_t ch = (g->tot + (size_t)nt - 1) / (size_t)nt;
    size_t r0 = (size_t)tid * ch; if (r0 >= g->tot) return;
    size_t r1 = r0 + ch; if (r1 > g->tot) r1 = g->tot;
    size_t rb = (g->cols / 256) * QMXY_Q4_256_BYTES, off = 0;
    for (int p = 0; p < g->n_projs; p++) {
        size_t nr = g->projs[p].out_rows, pe = off + nr;
        size_t lo = (r0 > off) ? r0 : off;
        size_t hi = (r1 < pe) ? r1 : pe;
        if (lo < hi) {
            for (size_t r = lo - off; r < hi - off; r++)
                g->projs[p].y_out[r] = qmxy_q4_256_dot_row(g->projs[p].W + r * rb, g->cols, g->xq, g->xsc, g->xsum);
        }
        off = pe;
    }
}
void qmxy_q4_256_matvec_group_mt(const qmxy_q4_proj_t *projs, int n_projs, size_t cols,
                                 const int8_t *x_q, const float *x_sc256, const int32_t *x_sum256, int num_threads) {
    size_t tot = 0; for (int i = 0; i < n_projs; i++) tot += projs[i].out_rows;
    p_grp_t g = { projs, n_projs, 1, cols, tot, x_q, x_sc256, x_sum256, NULL, NULL, NULL, NULL };
    qmxy_parallel_run((tot < 64) ? 1 : num_threads, p_q4_256_grp_slice, &g);
}

static void p_q4_256_gb_slice(int tid, int nt, void *v) {
    const p_grp_t *g = (const p_grp_t *)v;
    size_t ch = (g->tot + (size_t)nt - 1) / (size_t)nt;
    size_t r0 = (size_t)tid * ch; if (r0 >= g->tot) return;
    size_t r1 = r0 + ch; if (r1 > g->tot) r1 = g->tot;
    size_t off = 0;
    for (int p = 0; p < g->n_projs; p++) {
        size_t nr = g->projs[p].out_rows, pe = off + nr;
        size_t lo = (r0 > off) ? r0 : off;
        size_t hi = (r1 < pe) ? r1 : pe;
        if (lo < hi) {
            q4_256_batch_rows_p(g->projs[p].W, lo - off, hi - off, g->cols, g->K, g->xq_k, g->xsc_t8, g->xsum_t8, g->y_all_k + p * 8);
        }
        off = pe;
    }
}
void qmxy_q4_256_matvec_group_batch_mt(const qmxy_q4_proj_t *projs, int n_projs, size_t cols, int K,
                                       const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                                       float *const *y_all_k, int num_threads) {
    if (K < 1) return; else if (K > 8) K = 8;
    size_t tot = 0; for (int i = 0; i < n_projs; i++) tot += projs[i].out_rows;
    p_grp_t g = { projs, n_projs, K, cols, tot, NULL, NULL, NULL, xq_k, xsc_t8, xsum_t8, y_all_k };
    qmxy_parallel_run((tot < 64) ? 1 : num_threads, p_q4_256_gb_slice, &g);
}

// ---- VQ4_256 portable 1 KiB quantized LUT + ACT-LUT kernels ----
static uint8_t g_vq4_u8[256][4];
static float g_vq4_u32_sc = 1.0f;
static int g_vq4_u32_bits = 7;

void qmxy_vq4_init_u32_lut_bits(const float (*lut)[4], int bits) {
    if (bits != 4 && bits != 5 && bits != 7) bits = 7;
    g_vq4_u32_bits = bits;
    int bias = 1 << (bits - 1);
    int hi = (1 << bits) - 1;
    float amax = 0.0f;
    for (int i = 0; i < 128; i++)
        for (int j = 0; j < 4; j++) { float a = fabsf(lut[i][j]); if (a > amax) amax = a; }
    g_vq4_u32_sc = (amax > 1e-12f) ? (amax / (float)(bias - 1)) : 1.0f;
    float inv = 1.0f / g_vq4_u32_sc;
    for (int i = 0; i < 256; i++) {
        int base = i & 0x7F;
        float sgn = (i & 0x80) ? -1.0f : 1.0f;
        for (int j = 0; j < 4; j++) {
            int q = (int)lrintf((sgn * lut[base][j]) * inv) + bias;
            if (q < 0) q = 0; else if (q > hi) q = hi;
            g_vq4_u8[i][j] = (uint8_t)q;
        }
    }
}
void qmxy_vq4_init_u32_lut(const float (*lut)[4]) { qmxy_vq4_init_u32_lut_bits(lut, 7); }

void qmxy_vq4_u32_batch_1t(const uint8_t *W, size_t out_rows, size_t cols, int K,
                           const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                           float *const *y_k) {
    if (K < 1) return; else if (K > 8) K = 8;
    const int bias = 1 << (g_vq4_u32_bits - 1);
    const size_t n_blk = cols / 256, rb = n_blk * QMXY_VQ4_BYTES;
    const float lsc = g_vq4_u32_sc;
    for (size_t r = 0; r < out_rows; r++) {
        const uint8_t *row = W + r * rb;
        float acc[8] = {0};
        for (size_t b = 0; b < n_blk; b++) {
            const uint8_t *cd = row + b * QMXY_VQ4_BYTES;
            uint16_t h; memcpy(&h, cd + 64, 2);
            float wsc = qmxy_f16_to_f32(h) * lsc;
            int32_t dot[8] = {0};
            for (int c = 0; c < 64; c++) {
                const uint8_t *u = g_vq4_u8[cd[c]];
                int32_t u0 = u[0], u1 = u[1], u2 = u[2], u3 = u[3];
                size_t xo = b * 256 + c * 4;
                for (int t = 0; t < K; t++) {
                    const int8_t *xq = xq_k[t] + xo;
                    dot[t] += u0 * xq[0] + u1 * xq[1] + u2 * xq[2] + u3 * xq[3];
                }
            }
            for (int t = 0; t < K; t++) {
                int32_t ex = dot[t] - bias * xsum_t8[b * 8 + t];
                acc[t] += wsc * xsc_t8[b * 8 + t] * (float)ex;
            }
        }
        for (int t = 0; t < K; t++) y_k[t][r] = acc[t];
    }
}

// ---- FEQ-NVQ2F-68 portable + ARM64 NEON vqtbl1q_u8 kernel ----
static uint8_t gp_nvq2f68_w0[16][16];
static uint8_t gp_nvq2f68_w1[16][16];
static float gp_nvq2f68_sc = 1.0f;

void qmxy_nvq2f68_init(const float (*cb)[16][2]) {
    float amax = 0.0f;
    for (int c = 0; c < 16; c++)
        for (int k = 0; k < 16; k++)
            for (int j = 0; j < 2; j++) { float a = fabsf(cb[c][k][j]); if (a > amax) amax = a; }
    gp_nvq2f68_sc = (amax > 1e-12f) ? (amax / 31.0f) : 1.0f;
    float inv = 1.0f / gp_nvq2f68_sc;
    for (int c = 0; c < 16; c++)
        for (int k = 0; k < 16; k++) {
            int q0 = (int)lrintf(cb[c][k][0] * inv) + 32;
            int q1 = (int)lrintf(cb[c][k][1] * inv) + 32;
            if (q0 < 0) q0 = 0; else if (q0 > 63) q0 = 63;
            if (q1 < 0) q1 = 0; else if (q1 > 63) q1 = 63;
            gp_nvq2f68_w0[c][k] = (uint8_t)q0;
            gp_nvq2f68_w1[c][k] = (uint8_t)q1;
        }
}

void qmxy_nvq2f68_batch_1t(const uint8_t *W, size_t out_rows, size_t cols, int K,
                           const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                           float *const *y_k) {
    if (K < 1) return; else if (K > 8) K = 8;
    const size_t n_blk = cols / 256, rb = n_blk * QMXY_NVQ2F68_BYTES;
    const float lsc = gp_nvq2f68_sc;
#ifdef QMXY_USE_NEON
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
#endif
    for (size_t r = 0; r < out_rows; r++) {
        const uint8_t *row = W + r * rb;
        float acc[8] = {0};
        for (size_t b = 0; b < n_blk; b++) {
            const uint8_t *pa = row + b * QMXY_NVQ2F68_BYTES;
            uint16_t h, cbm; memcpy(&h, pa, 2); memcpy(&cbm, pa + 2, 2);
            float wsc = qmxy_f16_to_f32(h) * lsc;
            const uint8_t *cd = pa + 4;
            int32_t dot[8] = {0};
            for (int g = 0; g < 4; g++) {
                int c = (cbm >> (g * 4)) & 0x0F;
                size_t xo = b * 256 + (size_t)g * 64;
#ifdef QMXY_USE_NEON
                uint8x16_t c16 = vld1q_u8(cd + g * 16);
                uint8x16_t il = vandq_u8(c16, m0f), ih = vshrq_n_u8(c16, 4);
                uint8x16_t t0 = vld1q_u8(gp_nvq2f68_w0[c]), t1 = vld1q_u8(gp_nvq2f68_w1[c]);
                int8x16_t w0l = vreinterpretq_s8_u8(vqtbl1q_u8(t0, il)), w0h = vreinterpretq_s8_u8(vqtbl1q_u8(t0, ih));
                int8x16_t w1l = vreinterpretq_s8_u8(vqtbl1q_u8(t1, il)), w1h = vreinterpretq_s8_u8(vqtbl1q_u8(t1, ih));
                for (int t = 0; t < K; t++) {
                    const int8_t *xp = xq_k[t] + xo;
                    // Overflow-safe accumulation: int16 lanes hold at most 4 products
                    // (|w|<=63, |x|<=128 => 4*63*128=32256 < 32767), then widen to
                    // int32 via vpaddlq_s16 before cross-group accumulation. The prior
                    // 8-deep vmlal_s8 chain wrapped int16 silently on large-magnitude
                    // activations (e.g. all-+127 inputs).
                    int32x4_t acc32 = vdupq_n_s32(0);
                    int16x8_t p = vmull_s8(vget_low_s8(w0l), vld1_s8(xp));
                    p = vmlal_s8(p, vget_high_s8(w0l), vld1_s8(xp + 8));
                    p = vmlal_s8(p, vget_low_s8(w0h), vld1_s8(xp + 16));
                    p = vmlal_s8(p, vget_high_s8(w0h), vld1_s8(xp + 24));
                    acc32 = vaddq_s32(acc32, vpaddlq_s16(p));
                    p = vmull_s8(vget_low_s8(w1l), vld1_s8(xp + 32));
                    p = vmlal_s8(p, vget_high_s8(w1l), vld1_s8(xp + 40));
                    p = vmlal_s8(p, vget_low_s8(w1h), vld1_s8(xp + 48));
                    p = vmlal_s8(p, vget_high_s8(w1h), vld1_s8(xp + 56));
                    acc32 = vaddq_s32(acc32, vpaddlq_s16(p));
                    dot[t] += vaddlvq_s32(acc32);
                }
#else
                const uint8_t *t0 = gp_nvq2f68_w0[c], *t1 = gp_nvq2f68_w1[c];
                for (int j = 0; j < 16; j++) {
                    uint8_t byte = cd[g * 16 + j];
                    int lo = byte & 15, hi = byte >> 4;
                    int32_t a0 = t0[lo], b0 = t1[lo], a1 = t0[hi], b1 = t1[hi];
                    for (int t = 0; t < K; t++) {
                        const int8_t *xp = xq_k[t] + xo;
                        dot[t] += a0 * xp[j] + b0 * xp[32 + j] + a1 * xp[16 + j] + b1 * xp[48 + j];
                    }
                }
#endif
            }
            for (int t = 0; t < K; t++) {
                int32_t ex = dot[t] - (xsum_t8[b * 8 + t] << 5);
                acc[t] += wsc * xsc_t8[b * 8 + t] * (float)ex;
            }
        }
        for (int t = 0; t < K; t++) y_k[t][r] = acc[t];
    }
}

void qmxy_vq4_build_actlut(const float *x_rot, size_t cols, const float (*lut)[4], float *act_lut) {
    size_t n_blk = cols / 256;
    for (size_t b = 0; b < n_blk; b++) {
        for (int c = 0; c < 64; c++) {
            const float *x4 = x_rot + b * 256 + c * 4;
            float *dst = act_lut + (b * 64 + c) * 128;
            for (int j = 0; j < 128; j++)
                dst[j] = x4[0]*lut[j][0] + x4[1]*lut[j][1] + x4[2]*lut[j][2] + x4[3]*lut[j][3];
        }
    }
}
void qmxy_vq4_matvec_actlut_1t(const uint8_t *W, size_t out_rows, size_t cols, const float *act_lut, float *y_out) {
    size_t n_blk = cols / 256, rb = n_blk * QMXY_VQ4_BYTES;
    for (size_t r = 0; r < out_rows; r++) {
        const uint8_t *row = W + r * rb;
        float acc = 0.0f;
        for (size_t b = 0; b < n_blk; b++) {
            const uint8_t *cd = row + b * QMXY_VQ4_BYTES;
            float bs = 0.0f;
            for (int c = 0; c < 64; c++) {
                uint8_t code = cd[c];
                float v = act_lut[(b * 64 + c) * 128 + (code & 0x7F)];
                bs += (code & 0x80) ? -v : v;
            }
            uint16_t h; memcpy(&h, cd + 64, 2);
            acc += qmxy_f16_to_f32(h) * bs;
        }
        y_out[r] = acc;
    }
}
typedef struct { const uint8_t *W; size_t rows, cols; int K; const float *const *luts; float *const *yk; } p_vqa_t;
static void p_vqa_slice(int tid, int nt, void *v) {
    const p_vqa_t *c = (const p_vqa_t *)v;
    size_t ch = (c->rows + (size_t)nt - 1) / (size_t)nt;
    size_t r0 = (size_t)tid * ch; if (r0 >= c->rows) return;
    size_t r1 = r0 + ch; if (r1 > c->rows) r1 = c->rows;
    size_t rb = (c->cols / 256) * QMXY_VQ4_BYTES;
    for (int t = 0; t < c->K; t++)
        qmxy_vq4_matvec_actlut_1t(c->W + r0 * rb, r1 - r0, c->cols, c->luts[t], c->yk[t] + r0);
}
void qmxy_vq4_matvec_actlut_mt(const uint8_t *W, size_t out_rows, size_t cols,
                               const float *act_lut, float *y_out, int num_threads) {
    const float *ls[1] = { act_lut }; float *ys[1] = { y_out };
    p_vqa_t c = { W, out_rows, cols, 1, ls, ys };
    qmxy_parallel_run((out_rows < 64) ? 1 : num_threads, p_vqa_slice, &c);
}
void qmxy_vq4_matvec_actlut_batch_mt(const uint8_t *W, size_t out_rows, size_t cols, int K,
                                     const float *const *act_luts, float *const *y_k, int num_threads) {
    p_vqa_t c = { W, out_rows, cols, K, act_luts, y_k };
    qmxy_parallel_run((out_rows < 64) ? 1 : num_threads, p_vqa_slice, &c);
}

// ---- FP16 matvec / batch matvec (optional Apple Accelerate/AMX GEMM on macOS ARM64!) ----
typedef struct { const uint16_t *W; size_t rows, cols; int K; const float *const *xk; float *const *yk; } p_f16_t;
static void p_f16_slice(int tid, int nt, void *v) {
    const p_f16_t *c = (const p_f16_t *)v;
    size_t ch = (c->rows + (size_t)nt - 1) / (size_t)nt;
    size_t r0 = (size_t)tid * ch; if (r0 >= c->rows) return;
    size_t r1 = r0 + ch; if (r1 > c->rows) r1 = c->rows;
    for (size_t r = r0; r < r1; r++) {
        const uint16_t *wr = c->W + r * c->cols;
        float acc[8] = {0};
        for (size_t j = 0; j < c->cols; j++) {
            float w = qmxy_f16_to_f32(wr[j]);
            for (int t = 0; t < c->K; t++) acc[t] += w * c->xk[t][j];
        }
        for (int t = 0; t < c->K; t++) c->yk[t][r] = acc[t];
    }
}
void qmxy_f16_matvec_mt(const uint16_t *W, size_t out_rows, size_t cols,
                        const float *x, float *y_out, int num_threads) {
    const float *xk[1] = { x }; float *yk[1] = { y_out };
    p_f16_t c = { W, out_rows, cols, 1, xk, yk };
    qmxy_parallel_run((out_rows < 32) ? 1 : num_threads, p_f16_slice, &c);
}
void qmxy_f16_matvec_batch_mt(const uint16_t *W, size_t out_rows, size_t cols, int K,
                              const float *const *x_k, float *const *y_k, int num_threads) {
    if (K < 1) return; else if (K > 8) K = 8;
#ifdef QMXY_ACCEL_F16
    if (K >= 2 && out_rows * cols <= 2048u * 2048u) {
        float *wf = (float *)malloc(out_rows * cols * sizeof(float));
        float *xb = (float *)malloc((size_t)K * cols * sizeof(float));
        float *yb = (float *)malloc((size_t)K * out_rows * sizeof(float));
        if (wf && xb && yb) {
            for (size_t i = 0; i < out_rows * cols; i++) wf[i] = qmxy_f16_to_f32(W[i]);
            for (int t = 0; t < K; t++) memcpy(xb + (size_t)t * cols, x_k[t], cols * sizeof(float));
            // Y[K x R] = X[K x C] * W[R x C]^T -> Accelerate routes automatically to Apple AMX!
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        K, (int)out_rows, (int)cols, 1.0f, xb, (int)cols, wf, (int)cols, 0.0f, yb, (int)out_rows);
            for (int t = 0; t < K; t++) memcpy(y_k[t], yb + (size_t)t * out_rows, out_rows * sizeof(float));
            free(wf); free(xb); free(yb);
            return;
        }
        free(wf); free(xb); free(yb);
    }
#endif
    p_f16_t c = { W, out_rows, cols, K, x_k, y_k };
    qmxy_parallel_run((out_rows < 32) ? 1 : num_threads, p_f16_slice, &c);
}

void qmxy_f16_gemm_mt(const uint16_t *W, size_t out_rows, size_t cols, int T,
                      const float *x_flat, size_t x_stride, float *y_flat, size_t y_stride, int num_threads) {
    for (int t0 = 0; t0 < T; t0 += 8) {
        int tk = (T - t0 >= 8) ? 8 : (T - t0);
        const float *xk[8]; float *yk[8];
        for (int m = 0; m < tk; m++) {
            xk[m] = x_flat + (size_t)(t0 + m) * x_stride;
            yk[m] = y_flat + (size_t)(t0 + m) * y_stride;
        }
        qmxy_f16_matvec_batch_mt(W, out_rows, cols, tk, xk, yk, num_threads);
    }
}

static inline uint32_t p_rvq_unpack11(const uint8_t *p, int idx) {
    int bit = idx * 11, byte = bit >> 3, sh = bit & 7;
    uint32_t v = (uint32_t)p[byte] | ((uint32_t)p[byte + 1] << 8);
    if (sh + 11 > 16) v |= (uint32_t)p[byte + 2] << 16;
    return (v >> sh) & 0x7FFu;
}
float qmxy_rvq92_dot_row(const uint8_t *row, size_t cols, const float (*cb)[8], const float *x_rot) {
    size_t n_blk = cols / 256;
    float acc = 0.0f;
    for (size_t b = 0; b < n_blk; b++) {
        const uint8_t *bp = row + b * QMXY_RVQ92_BYTES;
        uint16_t h1, h2; memcpy(&h1, bp, 2); memcpy(&h2, bp + 2, 2);
        float s1 = qmxy_f16_to_f32(h1), s2 = qmxy_f16_to_f32(h2);
        float a1 = 0.0f, a2 = 0.0f;
        for (int g = 0; g < 32; g++) {
            const float *c1 = cb[p_rvq_unpack11(bp + 4, g)];
            const float *c2 = cb[p_rvq_unpack11(bp + 48, g)];
            const float *xg = x_rot + b * 256 + g * 8;
            for (int j = 0; j < 8; j++) { a1 += c1[j] * xg[j]; a2 += c2[j] * xg[j]; }
        }
        acc += s1 * a1 + s2 * a2;
    }
    return acc;
}
static void p_rvq_slice(int tid, int nt, void *v) {
    const p_ctx_t *c = (const p_ctx_t *)v;
    size_t ch = (c->rows + (size_t)nt - 1) / (size_t)nt;
    size_t r0 = (size_t)tid * ch; if (r0 >= c->rows) return;
    size_t r1 = r0 + ch; if (r1 > c->rows) r1 = c->rows;
    size_t rb = (c->cols / 256) * QMXY_RVQ92_BYTES;
    for (size_t r = r0; r < r1; r++) c->y[r] = qmxy_rvq92_dot_row(c->W + r * rb, c->cols, c->cb, c->xrot);
}
void qmxy_rvq92_matvec_mt(const uint8_t *W, size_t out_rows, size_t cols,
                          const float (*cb)[8], const float *x_rot, float *y_out, int num_threads) {
    p_ctx_t c = { W, out_rows, cols, NULL, NULL, NULL, x_rot, cb, y_out };
    qmxy_parallel_run((out_rows < 64) ? 1 : num_threads, p_rvq_slice, &c);
}

static QMXY_ALIGN(32) float gp_rvq_cb1_sym10[1024][8];
static QMXY_ALIGN(32) float gp_rvq_cb2_sym10[1024][8];

void qmxy_rvq92_init_sym10(const float (*cb1)[8], const float (*cb2)[8]) {
    memcpy(gp_rvq_cb1_sym10, cb1, sizeof(gp_rvq_cb1_sym10));
    memcpy(gp_rvq_cb2_sym10, cb2, sizeof(gp_rvq_cb2_sym10));
}

void qmxy_rvq92_sym10_batch_1t(const uint8_t *W, size_t out_rows, size_t cols, int K,
                               const float *const *x_rot_k, float *const *y_k) {
    size_t n_blk = cols / 256, row_b = n_blk * QMXY_RVQ92_BYTES;
    if (K < 1) return;
    if (K > 8) K = 8;
    for (size_t r = 0; r < out_rows; r++) {
        const uint8_t *row = W + r * row_b;
        float acc[8] = {0};
        for (size_t b = 0; b < n_blk; b++) {
            const uint8_t *bp = row + b * QMXY_RVQ92_BYTES;
            uint16_t h1, h2; memcpy(&h1, bp, 2); memcpy(&h2, bp + 2, 2);
            float s1 = qmxy_f16_to_f32(h1), s2 = qmxy_f16_to_f32(h2);
            float a1[8] = {0}, a2[8] = {0};
            for (int g = 0; g < 32; g++) {
                uint32_t k1 = p_rvq_unpack11(bp + 4, g);
                uint32_t k2 = p_rvq_unpack11(bp + 48, g);
                const float *c1 = gp_rvq_cb1_sym10[k1 & 0x3FFu];
                const float *c2 = gp_rvq_cb2_sym10[k2 & 0x3FFu];
                float sg1 = (k1 & 0x400u) ? -1.0f : 1.0f;
                float sg2 = (k2 & 0x400u) ? -1.0f : 1.0f;
                size_t xo = b * 256 + (size_t)g * 8;
                for (int t = 0; t < K; t++) {
                    const float *xg = x_rot_k[t] + xo;
                    float d1 = 0.0f, d2 = 0.0f;
#ifdef QMXY_USE_NEON
                    float32x4_t v1l = vld1q_f32(c1), v1h = vld1q_f32(c1 + 4);
                    float32x4_t v2l = vld1q_f32(c2), v2h = vld1q_f32(c2 + 4);
                    float32x4_t xl = vld1q_f32(xg), xh = vld1q_f32(xg + 4);
                    d1 = vaddvq_f32(vmlaq_f32(vmulq_f32(v1l, xl), v1h, xh));
                    d2 = vaddvq_f32(vmlaq_f32(vmulq_f32(v2l, xl), v2h, xh));
#else
                    for (int j = 0; j < 8; j++) { d1 += c1[j] * xg[j]; d2 += c2[j] * xg[j]; }
#endif
                    a1[t] += sg1 * d1;
                    a2[t] += sg2 * d2;
                }
            }
            for (int t = 0; t < K; t++) acc[t] += s1 * a1[t] + s2 * a2[t];
        }
        for (int t = 0; t < K; t++) y_k[t][r] = acc[t];
    }
}
