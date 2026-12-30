#include "qmxy_platform.h"
#include "qmxy_kernels.h"
#include "qmxy_f16_compat.h"

#if defined(__AVX2__) && !defined(QMXY_FORCE_SCALAR)
#include <immintrin.h>
#define QMXY_HAVE_AVX2 1
#if defined(_MSC_VER) && !defined(__clang__)
static inline float _cvtsh_ss(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}
#endif
#endif
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef QMXY_HAVE_AVX2
// Fast normalized FWHT-256 butterfly (1/sqrt(256) = 0.0625f)
void qmxy_fwht256_inplace(float *x) {
    for (int len = 1; len < 256; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < 256; i += step) {
            if (len >= 8) {
                for (int j = 0; j < len; j += 8) {
                    __m256 a = _mm256_loadu_ps(x + i + j);
                    __m256 b = _mm256_loadu_ps(x + i + j + len);
                    _mm256_storeu_ps(x + i + j, _mm256_add_ps(a, b));
                    _mm256_storeu_ps(x + i + j + len, _mm256_sub_ps(a, b));
                }
            } else {
                for (int j = 0; j < len; j++) {
                    float a = x[i + j];
                    float b = x[i + j + len];
                    x[i + j] = a + b;
                    x[i + j + len] = a - b;
                }
            }
        }
    }
    const __m256 scale = _mm256_set1_ps(0.0625f);
    for (int i = 0; i < 256; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), scale));
    }
}

void qmxy_fwht_rows_inplace(float *x, size_t n_elems) {
    for (size_t i = 0; i + 256 <= n_elems; i += 256) {
        qmxy_fwht256_inplace(x + i);
    }
}

void qmxy_quantize_x_i8(const float *x_rot, size_t cols, int8_t *x_q, float *x_sc, int32_t *x_sum) {
    size_t n_grp = cols / 32;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vmin = _mm256_set1_ps(-127.0f), vmax = _mm256_set1_ps(127.0f);
    for (size_t g = 0; g < n_grp; g++) {
        const float *xg = x_rot + g * 32;
        __m256 x0 = _mm256_loadu_ps(xg);
        __m256 x1 = _mm256_loadu_ps(xg + 8);
        __m256 x2 = _mm256_loadu_ps(xg + 16);
        __m256 x3 = _mm256_loadu_ps(xg + 24);
        __m256 ab = _mm256_max_ps(
            _mm256_max_ps(_mm256_and_ps(x0, abs_mask), _mm256_and_ps(x1, abs_mask)),
            _mm256_max_ps(_mm256_and_ps(x2, abs_mask), _mm256_and_ps(x3, abs_mask)));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(ab), _mm256_extractf128_ps(ab, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float amax = _mm_cvtss_f32(m4);
        float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
        __m256 vinv = _mm256_set1_ps(1.0f / sc);
        __m256i q0 = _mm256_cvtps_epi32(_mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_mul_ps(x0, vinv))));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_mul_ps(x1, vinv))));
        __m256i q2 = _mm256_cvtps_epi32(_mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_mul_ps(x2, vinv))));
        __m256i q3 = _mm256_cvtps_epi32(_mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_mul_ps(x3, vinv))));
        __m256i s32 = _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3));
        __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
        s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
        s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
        // Exact contiguous pack: q0..q1 -> 16 i16 (lo=q0, hi=q1)
        __m128i p01 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
        __m128i p23 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
        __m128i p45 = _mm_packs_epi32(_mm256_castsi256_si128(q2), _mm256_extracti128_si256(q2, 1));
        __m128i p67 = _mm_packs_epi32(_mm256_castsi256_si128(q3), _mm256_extracti128_si256(q3, 1));
        _mm_storeu_si128((__m128i *)(x_q + g * 32),      _mm_packs_epi16(p01, p23));
        _mm_storeu_si128((__m128i *)(x_q + g * 32 + 16), _mm_packs_epi16(p45, p67));
        x_sc[g] = sc;
        x_sum[g] = _mm_cvtsi128_si32(s128);
    }
}

static inline int32_t hsum_epi32_256(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline float hsum_ps_256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

float qmxy_q4_0_dot_row(const uint8_t *row, size_t cols, const int8_t *x_q, const float *x_sc, const int32_t *x_sum) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    size_t n_grp = cols / 32;
    float acc = 0.0f;
    for (size_t g = 0; g < n_grp; g++) {
        const uint8_t *gb = row + g * QMXY_Q4_GRP_BYTES;
        __m128i pk = _mm_loadu_si128((const __m128i *)gb);
        __m256i wu = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk, 4), m0f), _mm_and_si128(pk, m0f));
        __m256i xi = _mm256_loadu_si256((const __m256i *)(x_q + g * 32));
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, xi), ones16);
        int32_t exact = hsum_epi32_256(p32) - 8 * x_sum[g];
        float wsc = _cvtsh_ss(*(const uint16_t *)(gb + 16));
        acc += wsc * x_sc[g] * (float)exact;
    }
    return acc;
}

// 4-row register-blocked Q4_0 AVX2 maddubs: loads x_q ONCE per 4 rows (cuts L1/decode overhead ~2.5x!)
static void q4_0_matvec_4row(const uint8_t *W, size_t r0, size_t r1, size_t cols,
                             const int8_t *x_q, const float *x_sc, const int32_t *x_sum, float *y) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    size_t n_grp = cols / 32;
    size_t row_b = n_grp * QMXY_Q4_GRP_BYTES;
    size_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t *p0 = W + r * row_b;
        const uint8_t *p1 = p0 + row_b;
        const uint8_t *p2 = p1 + row_b;
        const uint8_t *p3 = p2 + row_b;
        __m128 acc4 = _mm_setzero_ps();
        for (size_t g = 0; g < n_grp; g++) {
            size_t off = g * QMXY_Q4_GRP_BYTES;
            __m256i xi = _mm256_loadu_si256((const __m256i *)(x_q + g * 32));
            __m128i bias4 = _mm_set1_epi32(8 * x_sum[g]);
            __m128 xs4 = _mm_set1_ps(x_sc[g]);

            __m128i k0 = _mm_loadu_si128((const __m128i *)(p0 + off));
            __m128i k1 = _mm_loadu_si128((const __m128i *)(p1 + off));
            __m128i k2 = _mm_loadu_si128((const __m128i *)(p2 + off));
            __m128i k3 = _mm_loadu_si128((const __m128i *)(p3 + off));

            __m256i w0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(k0, 4), m0f), _mm_and_si128(k0, m0f));
            __m256i w1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(k1, 4), m0f), _mm_and_si128(k1, m0f));
            __m256i w2 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(k2, 4), m0f), _mm_and_si128(k2, m0f));
            __m256i w3 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(k3, 4), m0f), _mm_and_si128(k3, m0f));

            __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, xi), ones16);
            __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, xi), ones16);
            __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(w2, xi), ones16);
            __m256i s3 = _mm256_madd_epi16(_mm256_maddubs_epi16(w3, xi), ones16);

            // Fold 4 rows' 256-bit sums into ONE 128-bit 4-lane vector via hadd_epi32!
            __m128i r0 = _mm_add_epi32(_mm256_castsi256_si128(s0), _mm256_extracti128_si256(s0, 1));
            __m128i r1 = _mm_add_epi32(_mm256_castsi256_si128(s1), _mm256_extracti128_si256(s1, 1));
            __m128i r2 = _mm_add_epi32(_mm256_castsi256_si128(s2), _mm256_extracti128_si256(s2, 1));
            __m128i r3 = _mm_add_epi32(_mm256_castsi256_si128(s3), _mm256_extracti128_si256(s3, 1));
            __m128i h01 = _mm_hadd_epi32(r0, r1);
            __m128i h23 = _mm_hadd_epi32(r2, r3);
            __m128i dot4 = _mm_sub_epi32(_mm_hadd_epi32(h01, h23), bias4);

            __m128i ws16 = _mm_set_epi16(0, 0, 0, 0,
                                         *(const int16_t *)(p3 + off + 16),
                                         *(const int16_t *)(p2 + off + 16),
                                         *(const int16_t *)(p1 + off + 16),
                                         *(const int16_t *)(p0 + off + 16));
            __m128 sc4 = _mm_mul_ps(_mm_cvtph_ps(ws16), xs4);
            acc4 = _mm_fmadd_ps(sc4, _mm_cvtepi32_ps(dot4), acc4);
        }
        _mm_storeu_ps(y + r, acc4);
    }
    for (; r < r1; r++) y[r] = qmxy_q4_0_dot_row(W + r * row_b, cols, x_q, x_sc, x_sum);
}
#endif // QMXY_HAVE_AVX2

// ---- Low-latency persistent thread pool (lazy spawn up to 32 threads; spin + condvar fallback) ----

#define MAX_POOL_WORKERS 31

static qmxy_mutex_t     g_pmu = QMXY_MUTEX_INITIALIZER;
static qmxy_cond_t      g_pcv_go;
static qmxy_thread_t    g_pth[MAX_POOL_WORKERS];
static int              g_tids[MAX_POOL_WORKERS];
static int              g_pool_sync_init = 0;
static int              g_pool_spawned = 0;
static _Atomic int      g_pready = 0;
static _Atomic uint64_t g_pgen = 0;
static _Atomic int      g_pdone = 0;
static _Atomic int      g_psleeping = 0;
static qmxy_range_fn    g_pfn = NULL;
static void            *g_pctx = NULL;
static int              g_pnt = 4;

static void *pool_worker(void *arg) {
    int tid = *(int *)arg;
    int ncpu = qmxy_nproc();
    if (ncpu >= 4 && !getenv("QMXY_NO_PIN")) {
        qmxy_pin_thread_core(1 + ((tid - 1) % (ncpu - 1)));
    }
    uint64_t my_gen = atomic_load_explicit(&g_pgen, memory_order_acquire);
    atomic_fetch_add_explicit(&g_pready, 1, memory_order_release);
    for (;;) {
        uint64_t cur = atomic_load_explicit(&g_pgen, memory_order_acquire);
        if (cur == my_gen) {
            int spins = 0;
            while ((cur = atomic_load_explicit(&g_pgen, memory_order_acquire)) == my_gen && spins < 4000) {
                QMXY_PAUSE();
                spins++;
            }
            if (cur == my_gen) {
                qmxy_mutex_lock(&g_pmu);
                atomic_fetch_add_explicit(&g_psleeping, 1, memory_order_seq_cst);
                while ((cur = atomic_load_explicit(&g_pgen, memory_order_seq_cst)) == my_gen) {
                    qmxy_cond_wait(&g_pcv_go, &g_pmu);
                }
                atomic_fetch_sub_explicit(&g_psleeping, 1, memory_order_relaxed);
                qmxy_mutex_unlock(&g_pmu);
            }
        }
        my_gen = cur;
        if (tid < g_pnt && g_pfn) g_pfn(tid, g_pnt, g_pctx);
        atomic_fetch_add_explicit(&g_pdone, 1, memory_order_release);
    }
    return NULL;
}

static void pool_ensure_init(int num_threads) {
    if (!g_pool_sync_init) {
        g_pool_sync_init = 1;
        qmxy_mutex_init_safe(&g_pmu);
        qmxy_cond_init_safe(&g_pcv_go);
        for (int i = 0; i < MAX_POOL_WORKERS; i++) g_tids[i] = i + 1;
    }
    int need = num_threads - 1;
    if (need > MAX_POOL_WORKERS) need = MAX_POOL_WORKERS;
    if (need <= g_pool_spawned) return;
    while (g_pool_spawned < need) {
        int i = g_pool_spawned;
        if (qmxy_thread_create(&g_pth[i], pool_worker, &g_tids[i]) != 0) break;
        qmxy_thread_detach(&g_pth[i]);
        g_pool_spawned++;
    }
    while (atomic_load_explicit(&g_pready, memory_order_acquire) < g_pool_spawned) QMXY_PAUSE();
}

void qmxy_parallel_run(int num_threads, qmxy_range_fn fn, void *ctx) {
    if (num_threads <= 1) { fn(0, 1, ctx); return; }
    if (num_threads > MAX_POOL_WORKERS + 1) num_threads = MAX_POOL_WORKERS + 1;
    pool_ensure_init(num_threads);
    if (g_pool_spawned == 0) { fn(0, 1, ctx); return; }
    if (num_threads > g_pool_spawned + 1) num_threads = g_pool_spawned + 1;
    g_pfn = fn; g_pctx = ctx; g_pnt = num_threads;
    atomic_store_explicit(&g_pdone, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_pgen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&g_psleeping, memory_order_seq_cst) > 0) {
        qmxy_mutex_lock(&g_pmu);
        qmxy_cond_broadcast(&g_pcv_go);
        qmxy_mutex_unlock(&g_pmu);
    }
    fn(0, num_threads, ctx);
    while (atomic_load_explicit(&g_pdone, memory_order_acquire) < g_pool_spawned) QMXY_PAUSE();
}

#ifdef QMXY_HAVE_AVX2
typedef struct {
    const uint8_t *W;
    size_t rows, cols;
    const int8_t *xq;
    const float *xsc;
    const int32_t *xsum;
    const float *xrot;
    const float (*cb)[8];
    float *y;
} q4_ctx_t;

static void q4_slice_fn(int tid, int nt, void *v) {
    const q4_ctx_t *c = (const q4_ctx_t *)v;
    size_t ch = (c->rows + (size_t)nt - 1) / (size_t)nt;
    size_t r0 = (size_t)tid * ch;
    if (r0 >= c->rows) return;
    size_t r1 = r0 + ch; if (r1 > c->rows) r1 = c->rows;
    q4_0_matvec_4row(c->W, r0, r1, c->cols, c->xq, c->xsc, c->xsum, c->y);
}

void qmxy_q4_0_matvec_preq_1t(const uint8_t *W, size_t out_rows, size_t cols,
                              const int8_t *x_q, const float *x_sc, const int32_t *x_sum,
                              float *y_out) {
    q4_0_matvec_4row(W, 0, out_rows, cols, x_q, x_sc, x_sum, y_out);
}

void qmxy_q4_0_matvec_preq_mt(const uint8_t *W, size_t out_rows, size_t cols,
                              const int8_t *x_q, const float *x_sc, const int32_t *x_sum,
                              float *y_out, int num_threads) {
    q4_ctx_t ctx = { W, out_rows, cols, x_q, x_sc, x_sum, NULL, NULL, y_out };
    qmxy_parallel_run((out_rows < 64) ? 1 : num_threads, q4_slice_fn, &ctx);
}

void qmxy_q4_0_matvec_mt(const uint8_t *W, size_t out_rows, size_t cols,
                         const float *x_rot, float *y_out, int num_threads) {
    size_t n_grp = cols / 32;
    QMXY_ALIGN(32) int8_t xq_s[8192];
    QMXY_ALIGN(32) float xsc_s[256];
    QMXY_ALIGN(32) int32_t xsum_s[256];
    int heap = (cols > 8192);
    int8_t *xq = heap ? (int8_t *)qmxy_aligned_alloc(32, ((cols + 31) / 32) * 32) : xq_s;
    float *xsc = heap ? (float *)qmxy_aligned_alloc(32, ((n_grp * 4 + 31) / 32) * 32) : xsc_s;
    int32_t *xsum = heap ? (int32_t *)qmxy_aligned_alloc(32, ((n_grp * 4 + 31) / 32) * 32) : xsum_s;
    if (!xq || !xsc || !xsum) { if (heap) { qmxy_aligned_free(xq); qmxy_aligned_free(xsc); qmxy_aligned_free(xsum); } return; }
    qmxy_quantize_x_i8(x_rot, cols, xq, xsc, xsum);
    qmxy_q4_0_matvec_preq_mt(W, out_rows, cols, xq, xsc, xsum, y_out, num_threads);
    if (heap) { qmxy_aligned_free(xq); qmxy_aligned_free(xsc); qmxy_aligned_free(xsum); }
}

// ---- Fused multi-projection Q4_0 group (saves 190 spin barriers/token!) ----

typedef struct {
    const qmxy_q4_proj_t *projs;
    int n_projs;
    size_t total_rows;
    size_t cols;
    const int8_t *xq;
    const float *xsc;
    const int32_t *xsum;
} q4_grp_ctx_t;

static void q4_grp_slice_fn(int tid, int nt, void *v) {
    const q4_grp_ctx_t *c = (const q4_grp_ctx_t *)v;
    size_t base = 0;
    size_t ch = (c->total_rows + (size_t)nt - 1) / (size_t)nt;
    ch = ((ch + 3) / 4) * 4;
    size_t g0 = (size_t)tid * ch;
    size_t g1 = g0 + ch;
    if (g1 > c->total_rows) g1 = c->total_rows;
    for (int p = 0; p < c->n_projs; p++) {
        size_t pr = c->projs[p].out_rows;
        size_t p_end = base + pr;
        size_t lo = (g0 > base) ? g0 : base;
        size_t hi = (g1 < p_end) ? g1 : p_end;
        if (lo < hi) {
            q4_0_matvec_4row(c->projs[p].W, lo - base, hi - base, c->cols,
                             c->xq, c->xsc, c->xsum, c->projs[p].y_out);
        }
        base = p_end;
    }
}

void qmxy_q4_0_matvec_group_mt(const qmxy_q4_proj_t *projs, int n_projs, size_t cols,
                               const int8_t *x_q, const float *x_sc, const int32_t *x_sum,
                               int num_threads) {
    size_t tot = 0;
    for (int p = 0; p < n_projs; p++) tot += projs[p].out_rows;
    q4_grp_ctx_t ctx = { projs, n_projs, tot, cols, x_q, x_sc, x_sum };
    qmxy_parallel_run((tot < 64) ? 1 : num_threads, q4_grp_slice_fn, &ctx);
}

// ---- Batched K=2..4 Q4_0 matvec: reads each weight nibble ONCE for K tokens! ----

typedef struct {
    const uint8_t *W;
    size_t rows, cols;
    int K;
    const int8_t *const *xq_k;
    const float *const *xsc_k;
    const int32_t *const *xsum_k;
    float *const *y_k;
} q4_batch_ctx_t;

static void q4_batch_slice_fn(int tid, int nt, void *v) {
    const q4_batch_ctx_t *c = (const q4_batch_ctx_t *)v;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    size_t ch = (c->rows + (size_t)nt - 1) / (size_t)nt;
    size_t r0 = (size_t)tid * ch; if (r0 >= c->rows) return;
    size_t r1 = r0 + ch; if (r1 > c->rows) r1 = c->rows;
    size_t n_grp = c->cols / 32;
    size_t row_b = n_grp * QMXY_Q4_GRP_BYTES;
    int K = c->K;
    if (K == 4) {
        size_t r = r0;
        for (; r + 2 <= r1; r += 2) {
            const uint8_t *ra = c->W + r * row_b;
            const uint8_t *rb = ra + row_b;
            __m128 acca = _mm_setzero_ps(), accb = _mm_setzero_ps();
            for (size_t g = 0; g < n_grp; g++) {
                size_t off = g * QMXY_Q4_GRP_BYTES;
                __m256i x0 = _mm256_loadu_si256((const __m256i *)(c->xq_k[0] + g * 32));
                __m256i x1 = _mm256_loadu_si256((const __m256i *)(c->xq_k[1] + g * 32));
                __m256i x2 = _mm256_loadu_si256((const __m256i *)(c->xq_k[2] + g * 32));
                __m256i x3 = _mm256_loadu_si256((const __m256i *)(c->xq_k[3] + g * 32));
                __m128i bias4 = _mm_slli_epi32(_mm_set_epi32(c->xsum_k[3][g], c->xsum_k[2][g], c->xsum_k[1][g], c->xsum_k[0][g]), 3);
                __m128 xs4 = _mm_set_ps(c->xsc_k[3][g], c->xsc_k[2][g], c->xsc_k[1][g], c->xsc_k[0][g]);

                __m128i pka = _mm_loadu_si128((const __m128i *)(ra + off));
                __m256i wua = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pka, 4), m0f), _mm_and_si128(pka, m0f));
                __m256i a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(wua, x0), ones16);
                __m256i a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(wua, x1), ones16);
                __m256i a2 = _mm256_madd_epi16(_mm256_maddubs_epi16(wua, x2), ones16);
                __m256i a3 = _mm256_madd_epi16(_mm256_maddubs_epi16(wua, x3), ones16);
                __m128i da = _mm_hadd_epi32(
                    _mm_hadd_epi32(_mm_add_epi32(_mm256_castsi256_si128(a0), _mm256_extracti128_si256(a0, 1)),
                                   _mm_add_epi32(_mm256_castsi256_si128(a1), _mm256_extracti128_si256(a1, 1))),
                    _mm_hadd_epi32(_mm_add_epi32(_mm256_castsi256_si128(a2), _mm256_extracti128_si256(a2, 1)),
                                   _mm_add_epi32(_mm256_castsi256_si128(a3), _mm256_extracti128_si256(a3, 1))));
                acca = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(_cvtsh_ss(*(const uint16_t *)(ra + off + 16))), xs4),
                                    _mm_cvtepi32_ps(_mm_sub_epi32(da, bias4)), acca);

                __m128i pkb = _mm_loadu_si128((const __m128i *)(rb + off));
                __m256i wub = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pkb, 4), m0f), _mm_and_si128(pkb, m0f));
                __m256i b0 = _mm256_madd_epi16(_mm256_maddubs_epi16(wub, x0), ones16);
                __m256i b1 = _mm256_madd_epi16(_mm256_maddubs_epi16(wub, x1), ones16);
                __m256i b2 = _mm256_madd_epi16(_mm256_maddubs_epi16(wub, x2), ones16);
                __m256i b3 = _mm256_madd_epi16(_mm256_maddubs_epi16(wub, x3), ones16);
                __m128i db = _mm_hadd_epi32(
                    _mm_hadd_epi32(_mm_add_epi32(_mm256_castsi256_si128(b0), _mm256_extracti128_si256(b0, 1)),
                                   _mm_add_epi32(_mm256_castsi256_si128(b1), _mm256_extracti128_si256(b1, 1))),
                    _mm_hadd_epi32(_mm_add_epi32(_mm256_castsi256_si128(b2), _mm256_extracti128_si256(b2, 1)),
                                   _mm_add_epi32(_mm256_castsi256_si128(b3), _mm256_extracti128_si256(b3, 1))));
                accb = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(_cvtsh_ss(*(const uint16_t *)(rb + off + 16))), xs4),
                                    _mm_cvtepi32_ps(_mm_sub_epi32(db, bias4)), accb);
            }
            float ta[4], tb[4]; _mm_storeu_ps(ta, acca); _mm_storeu_ps(tb, accb);
            for (int t = 0; t < 4; t++) { c->y_k[t][r] = ta[t]; c->y_k[t][r + 1] = tb[t]; }
        }
        for (; r < r1; r++) {
            const uint8_t *row = c->W + r * row_b;
            __m128 acc4 = _mm_setzero_ps();
            for (size_t g = 0; g < n_grp; g++) {
                const uint8_t *gb = row + g * QMXY_Q4_GRP_BYTES;
                __m128i pk = _mm_loadu_si128((const __m128i *)gb);
                __m256i wu = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk, 4), m0f), _mm_and_si128(pk, m0f));
                __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(c->xq_k[0] + g * 32))), ones16);
                __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(c->xq_k[1] + g * 32))), ones16);
                __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(c->xq_k[2] + g * 32))), ones16);
                __m256i s3 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(c->xq_k[3] + g * 32))), ones16);
                __m128i dot4 = _mm_hadd_epi32(
                    _mm_hadd_epi32(_mm_add_epi32(_mm256_castsi256_si128(s0), _mm256_extracti128_si256(s0, 1)),
                                   _mm_add_epi32(_mm256_castsi256_si128(s1), _mm256_extracti128_si256(s1, 1))),
                    _mm_hadd_epi32(_mm_add_epi32(_mm256_castsi256_si128(s2), _mm256_extracti128_si256(s2, 1)),
                                   _mm_add_epi32(_mm256_castsi256_si128(s3), _mm256_extracti128_si256(s3, 1))));
                __m128i bias4 = _mm_slli_epi32(_mm_set_epi32(c->xsum_k[3][g], c->xsum_k[2][g], c->xsum_k[1][g], c->xsum_k[0][g]), 3);
                __m128 xs4 = _mm_set_ps(c->xsc_k[3][g], c->xsc_k[2][g], c->xsc_k[1][g], c->xsc_k[0][g]);
                acc4 = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(_cvtsh_ss(*(const uint16_t *)(gb + 16))), xs4),
                                    _mm_cvtepi32_ps(_mm_sub_epi32(dot4, bias4)), acc4);
            }
            float tmp[4]; _mm_storeu_ps(tmp, acc4);
            for (int t = 0; t < 4; t++) c->y_k[t][r] = tmp[t];
        }
        return;
    }
    if (K == 3) {
        for (size_t r = r0; r < r1; r++) {
            const uint8_t *row = c->W + r * row_b;
            __m128 acc4 = _mm_setzero_ps();
            for (size_t g = 0; g < n_grp; g++) {
                const uint8_t *gb = row + g * QMXY_Q4_GRP_BYTES;
                __m128i pk = _mm_loadu_si128((const __m128i *)gb);
                __m256i wu = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk, 4), m0f), _mm_and_si128(pk, m0f));
                __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(c->xq_k[0] + g * 32))), ones16);
                __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(c->xq_k[1] + g * 32))), ones16);
                __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(c->xq_k[2] + g * 32))), ones16);
                __m128i p2 = _mm_add_epi32(_mm256_castsi256_si128(s2), _mm256_extracti128_si256(s2, 1));
                __m128i dot4 = _mm_hadd_epi32(
                    _mm_hadd_epi32(_mm_add_epi32(_mm256_castsi256_si128(s0), _mm256_extracti128_si256(s0, 1)),
                                   _mm_add_epi32(_mm256_castsi256_si128(s1), _mm256_extracti128_si256(s1, 1))),
                    _mm_hadd_epi32(p2, _mm_setzero_si128()));
                __m128i bias4 = _mm_slli_epi32(_mm_set_epi32(0, c->xsum_k[2][g], c->xsum_k[1][g], c->xsum_k[0][g]), 3);
                __m128 xs4 = _mm_set_ps(0.0f, c->xsc_k[2][g], c->xsc_k[1][g], c->xsc_k[0][g]);
                acc4 = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(_cvtsh_ss(*(const uint16_t *)(gb + 16))), xs4),
                                    _mm_cvtepi32_ps(_mm_sub_epi32(dot4, bias4)), acc4);
            }
            float tmp[4]; _mm_storeu_ps(tmp, acc4);
            c->y_k[0][r] = tmp[0]; c->y_k[1][r] = tmp[1]; c->y_k[2][r] = tmp[2];
        }
        return;
    }
    if (K == 2) {
        size_t r = r0;
        for (; r + 2 <= r1; r += 2) {
            const uint8_t *ra = c->W + r * row_b, *rb = ra + row_b;
            __m128 acc4 = _mm_setzero_ps();
            for (size_t g = 0; g < n_grp; g++) {
                size_t off = g * QMXY_Q4_GRP_BYTES;
                __m256i x0 = _mm256_loadu_si256((const __m256i *)(c->xq_k[0] + g * 32));
                __m256i x1 = _mm256_loadu_si256((const __m256i *)(c->xq_k[1] + g * 32));
                __m128i pka = _mm_loadu_si128((const __m128i *)(ra + off));
                __m128i pkb = _mm_loadu_si128((const __m128i *)(rb + off));
                __m256i wua = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pka, 4), m0f), _mm_and_si128(pka, m0f));
                __m256i wub = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pkb, 4), m0f), _mm_and_si128(pkb, m0f));
                __m256i s00 = _mm256_madd_epi16(_mm256_maddubs_epi16(wua, x0), ones16);
                __m256i s01 = _mm256_madd_epi16(_mm256_maddubs_epi16(wua, x1), ones16);
                __m256i s10 = _mm256_madd_epi16(_mm256_maddubs_epi16(wub, x0), ones16);
                __m256i s11 = _mm256_madd_epi16(_mm256_maddubs_epi16(wub, x1), ones16);
                __m128i dot4 = _mm_hadd_epi32(
                    _mm_hadd_epi32(_mm_add_epi32(_mm256_castsi256_si128(s00), _mm256_extracti128_si256(s00, 1)),
                                   _mm_add_epi32(_mm256_castsi256_si128(s01), _mm256_extracti128_si256(s01, 1))),
                    _mm_hadd_epi32(_mm_add_epi32(_mm256_castsi256_si128(s10), _mm256_extracti128_si256(s10, 1)),
                                   _mm_add_epi32(_mm256_castsi256_si128(s11), _mm256_extracti128_si256(s11, 1))));
                __m128i bias4 = _mm_slli_epi32(_mm_set_epi32(c->xsum_k[1][g], c->xsum_k[0][g], c->xsum_k[1][g], c->xsum_k[0][g]), 3);
                float wa = _cvtsh_ss(*(const uint16_t *)(ra + off + 16));
                float wb = _cvtsh_ss(*(const uint16_t *)(rb + off + 16));
                __m128 sc4 = _mm_mul_ps(_mm_set_ps(wb, wb, wa, wa), _mm_set_ps(c->xsc_k[1][g], c->xsc_k[0][g], c->xsc_k[1][g], c->xsc_k[0][g]));
                acc4 = _mm_fmadd_ps(sc4, _mm_cvtepi32_ps(_mm_sub_epi32(dot4, bias4)), acc4);
            }
            float tmp[4]; _mm_storeu_ps(tmp, acc4);
            c->y_k[0][r] = tmp[0]; c->y_k[1][r] = tmp[1];
            c->y_k[0][r + 1] = tmp[2]; c->y_k[1][r + 1] = tmp[3];
        }
        for (; r < r1; r++) {
            const uint8_t *row = c->W + r * row_b;
            float a0 = 0.0f, a1 = 0.0f;
            for (size_t g = 0; g < n_grp; g++) {
                const uint8_t *gb = row + g * QMXY_Q4_GRP_BYTES;
                __m128i pk = _mm_loadu_si128((const __m128i *)gb);
                __m256i wu = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk, 4), m0f), _mm_and_si128(pk, m0f));
                float wsc = _cvtsh_ss(*(const uint16_t *)(gb + 16));
                a0 += (wsc * c->xsc_k[0][g]) * (float)(hsum_epi32_256(_mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(c->xq_k[0] + g * 32))), ones16)) - 8 * c->xsum_k[0][g]);
                a1 += (wsc * c->xsc_k[1][g]) * (float)(hsum_epi32_256(_mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(c->xq_k[1] + g * 32))), ones16)) - 8 * c->xsum_k[1][g]);
            }
            c->y_k[0][r] = a0; c->y_k[1][r] = a1;
        }
        return;
    }
    for (size_t r = r0; r < r1; r++) {
        const uint8_t *row = c->W + r * row_b;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (size_t g = 0; g < n_grp; g++) {
            const uint8_t *gb = row + g * QMXY_Q4_GRP_BYTES;
            __m128i pk = _mm_loadu_si128((const __m128i *)gb);
            __m256i wu = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk, 4), m0f), _mm_and_si128(pk, m0f));
            float wsc = _cvtsh_ss(*(const uint16_t *)(gb + 16));
            for (int t = 0; t < K; t++) {
                __m256i xi = _mm256_loadu_si256((const __m256i *)(c->xq_k[t] + g * 32));
                __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, xi), ones16);
                acc[t] += (wsc * c->xsc_k[t][g]) * (float)(hsum_epi32_256(p32) - 8 * c->xsum_k[t][g]);
            }
        }
        for (int t = 0; t < K; t++) c->y_k[t][r] = acc[t];
    }
}

void qmxy_q4_0_matvec_batch_mt(const uint8_t *W, size_t out_rows, size_t cols, int K,
                               const int8_t *const *xq_k, const float *const *xsc_k,
                               const int32_t *const *xsum_k, float *const *y_k, int num_threads) {
    if (K <= 1) { qmxy_q4_0_matvec_preq_mt(W, out_rows, cols, xq_k[0], xsc_k[0], xsum_k[0], y_k[0], num_threads); return; }
    if (K > 4) K = 4;
    q4_batch_ctx_t ctx = { W, out_rows, cols, K, xq_k, xsc_k, xsum_k, y_k };
    qmxy_parallel_run((out_rows < 64) ? 1 : num_threads, q4_batch_slice_fn, &ctx);
}

// ---- Ultra-Fast Q4_256_FWHT (130 B/256w, int16-safe 8-group maddubs, zero hadd_epi32, K=1..8!) ----

static inline __m128i tsum4_i32_256(__m256i s0, __m256i s1, __m256i s2, __m256i s3) {
    __m128i r0 = _mm_add_epi32(_mm256_castsi256_si128(s0), _mm256_extracti128_si256(s0, 1));
    __m128i r1 = _mm_add_epi32(_mm256_castsi256_si128(s1), _mm256_extracti128_si256(s1, 1));
    __m128i r2 = _mm_add_epi32(_mm256_castsi256_si128(s2), _mm256_extracti128_si256(s2, 1));
    __m128i r3 = _mm_add_epi32(_mm256_castsi256_si128(s3), _mm256_extracti128_si256(s3, 1));
    __m128i t0 = _mm_unpacklo_epi32(r0, r1);
    __m128i t1 = _mm_unpackhi_epi32(r0, r1);
    __m128i t2 = _mm_unpacklo_epi32(r2, r3);
    __m128i t3 = _mm_unpackhi_epi32(r2, r3);
    __m128i c0 = _mm_unpacklo_epi64(t0, t2);
    __m128i c1 = _mm_unpackhi_epi64(t0, t2);
    __m128i c2 = _mm_unpacklo_epi64(t1, t3);
    __m128i c3 = _mm_unpackhi_epi64(t1, t3);
    return _mm_add_epi32(_mm_add_epi32(c0, c1), _mm_add_epi32(c2, c3));
}

void qmxy_quantize_x_q4_256(const float *x_rot, size_t cols, int8_t *x_q, float *x_sc256, int32_t *x_sum256) {
    size_t n_blk = cols / 256;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vmin = _mm256_set1_ps(-127.0f), vmax = _mm256_set1_ps(127.0f);
    for (size_t b = 0; b < n_blk; b++) {
        const float *xb = x_rot + b * 256;
        __m256 ab = _mm256_setzero_ps();
        for (int i = 0; i < 256; i += 8) ab = _mm256_max_ps(ab, _mm256_and_ps(_mm256_loadu_ps(xb + i), abs_mask));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(ab), _mm256_extractf128_ps(ab, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float amax = _mm_cvtss_f32(m4);
        float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
        __m256 vinv = _mm256_set1_ps(1.0f / sc);
        __m256i s32 = _mm256_setzero_si256();
        for (int g = 0; g < 8; g++) {
            const float *xg = xb + g * 32;
            __m256i q0 = _mm256_cvtps_epi32(_mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_mul_ps(_mm256_loadu_ps(xg),      vinv))));
            __m256i q1 = _mm256_cvtps_epi32(_mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_mul_ps(_mm256_loadu_ps(xg + 8),  vinv))));
            __m256i q2 = _mm256_cvtps_epi32(_mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_mul_ps(_mm256_loadu_ps(xg + 16), vinv))));
            __m256i q3 = _mm256_cvtps_epi32(_mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_mul_ps(_mm256_loadu_ps(xg + 24), vinv))));
            s32 = _mm256_add_epi32(s32, _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3)));
            __m128i p01 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
            __m128i p23 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
            __m128i p45 = _mm_packs_epi32(_mm256_castsi256_si128(q2), _mm256_extracti128_si256(q2, 1));
            __m128i p67 = _mm_packs_epi32(_mm256_castsi256_si128(q3), _mm256_extracti128_si256(q3, 1));
            _mm_storeu_si128((__m128i *)(x_q + b * 256 + g * 32),      _mm_packs_epi16(p01, p23));
            _mm_storeu_si128((__m128i *)(x_q + b * 256 + g * 32 + 16), _mm_packs_epi16(p45, p67));
        }
        x_sc256[b] = sc;
        x_sum256[b] = hsum_epi32_256(s32);
    }
}

float qmxy_q4_256_dot_row(const uint8_t *row, size_t cols, const int8_t *x_q, const float *x_sc256, const int32_t *x_sum256) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    size_t n_blk = cols / 256;
    float acc = 0.0f;
    for (size_t b = 0; b < n_blk; b++) {
        const uint8_t *bp = row + b * QMXY_Q4_256_BYTES;
        __m256i s = _mm256_setzero_si256();
        for (int k = 0; k < 8; k++) {
            __m128i pk = _mm_loadu_si128((const __m128i *)(bp + k * 16));
            __m256i wu = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk, 4), m0f), _mm_and_si128(pk, m0f));
            s = _mm256_add_epi16(s, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(x_q + b * 256 + k * 32))));
        }
        int32_t exact = hsum_epi32_256(_mm256_madd_epi16(s, ones)) - 8 * x_sum256[b];
        acc += _cvtsh_ss(*(const uint16_t *)(bp + 128)) * x_sc256[b] * (float)exact;
    }
    return acc;
}

static void q4_256_matvec_4row(const uint8_t *W, size_t r0, size_t r1, size_t cols,
                               const int8_t *x_q, const float *x_sc256, const int32_t *x_sum256, float *y) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    size_t n_blk = cols / 256, row_b = n_blk * QMXY_Q4_256_BYTES;
    size_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t *p0 = W + r * row_b, *p1 = p0 + row_b, *p2 = p1 + row_b, *p3 = p2 + row_b;
        __m128 acc4 = _mm_setzero_ps();
        for (size_t b = 0; b < n_blk; b++) {
            size_t boff = b * QMXY_Q4_256_BYTES;
            __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
            __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
            for (int k = 0; k < 8; k++) {
                size_t o = boff + k * 16;
                __m256i xi = _mm256_loadu_si256((const __m256i *)(x_q + b * 256 + k * 32));
                __m128i k0 = _mm_loadu_si128((const __m128i *)(p0 + o));
                __m128i k1 = _mm_loadu_si128((const __m128i *)(p1 + o));
                __m128i k2 = _mm_loadu_si128((const __m128i *)(p2 + o));
                __m128i k3 = _mm_loadu_si128((const __m128i *)(p3 + o));
                s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(k0, 4), m0f), _mm_and_si128(k0, m0f)), xi));
                s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(k1, 4), m0f), _mm_and_si128(k1, m0f)), xi));
                s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(k2, 4), m0f), _mm_and_si128(k2, m0f)), xi));
                s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(k3, 4), m0f), _mm_and_si128(k3, m0f)), xi));
            }
            __m128i dot4 = _mm_sub_epi32(
                tsum4_i32_256(_mm256_madd_epi16(s0, ones), _mm256_madd_epi16(s1, ones),
                              _mm256_madd_epi16(s2, ones), _mm256_madd_epi16(s3, ones)),
                _mm_set1_epi32(8 * x_sum256[b]));
            __m128i ws16 = _mm_set_epi16(0, 0, 0, 0,
                                         *(const int16_t *)(p3 + boff + 128), *(const int16_t *)(p2 + boff + 128),
                                         *(const int16_t *)(p1 + boff + 128), *(const int16_t *)(p0 + boff + 128));
            acc4 = _mm_fmadd_ps(_mm_mul_ps(_mm_cvtph_ps(ws16), _mm_set1_ps(x_sc256[b])), _mm_cvtepi32_ps(dot4), acc4);
        }
        _mm_storeu_ps(y + r, acc4);
    }
    for (; r < r1; r++) y[r] = qmxy_q4_256_dot_row(W + r * row_b, cols, x_q, x_sc256, x_sum256);
}

static void q4_256_batch_rows(const uint8_t *W, size_t r0, size_t r1, size_t cols, int K,
                              const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                              float *const *y_k) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    size_t n_blk = cols / 256, row_b = n_blk * QMXY_Q4_256_BYTES;
    if (K == 8) {
        size_t r = r0;
        /* 3-row x 8-token register-blocked microkernel: loads xq_k[0..7] once per 3 rows (33% fewer L1 loads, bit-exact!) */
        for (; r + 2 < r1; r += 3) {
            const uint8_t *row0 = W + r * row_b, *row1 = row0 + row_b, *row2 = row1 + row_b;
            __m128 a00 = _mm_setzero_ps(), a01 = _mm_setzero_ps();
            __m128 a10 = _mm_setzero_ps(), a11 = _mm_setzero_ps();
            __m128 a20 = _mm_setzero_ps(), a21 = _mm_setzero_ps();
            for (size_t b = 0; b < n_blk; b++) {
                const uint8_t *bp0 = row0 + b * QMXY_Q4_256_BYTES;
                const uint8_t *bp1 = row1 + b * QMXY_Q4_256_BYTES;
                const uint8_t *bp2 = row2 + b * QMXY_Q4_256_BYTES;
                __m256i s00=_mm256_setzero_si256(), s01=_mm256_setzero_si256(), s02=_mm256_setzero_si256(), s03=_mm256_setzero_si256();
                __m256i s10=_mm256_setzero_si256(), s11=_mm256_setzero_si256(), s12=_mm256_setzero_si256(), s13=_mm256_setzero_si256();
                __m256i s20=_mm256_setzero_si256(), s21=_mm256_setzero_si256(), s22=_mm256_setzero_si256(), s23=_mm256_setzero_si256();
                QMXY_ALIGN(32) uint8_t wu0_b[256], wu1_b[256], wu2_b[256];
                for (int k = 0; k < 8; k++) {
                    size_t xo = b * 256 + (size_t)k * 32;
                    __m128i pk0 = _mm_loadu_si128((const __m128i *)(bp0 + k * 16));
                    __m128i pk1 = _mm_loadu_si128((const __m128i *)(bp1 + k * 16));
                    __m128i pk2 = _mm_loadu_si128((const __m128i *)(bp2 + k * 16));
                    __m256i w0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk0, 4), m0f), _mm_and_si128(pk0, m0f));
                    __m256i w1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk1, 4), m0f), _mm_and_si128(pk1, m0f));
                    __m256i w2 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk2, 4), m0f), _mm_and_si128(pk2, m0f));
                    _mm256_store_si256((__m256i *)(wu0_b + k * 32), w0);
                    _mm256_store_si256((__m256i *)(wu1_b + k * 32), w1);
                    _mm256_store_si256((__m256i *)(wu2_b + k * 32), w2);
                    __m256i x0 = _mm256_loadu_si256((const __m256i *)(xq_k[0] + xo));
                    __m256i x1 = _mm256_loadu_si256((const __m256i *)(xq_k[1] + xo));
                    __m256i x2 = _mm256_loadu_si256((const __m256i *)(xq_k[2] + xo));
                    __m256i x3 = _mm256_loadu_si256((const __m256i *)(xq_k[3] + xo));
                    s00 = _mm256_add_epi16(s00, _mm256_maddubs_epi16(w0, x0)); s01 = _mm256_add_epi16(s01, _mm256_maddubs_epi16(w0, x1));
                    s02 = _mm256_add_epi16(s02, _mm256_maddubs_epi16(w0, x2)); s03 = _mm256_add_epi16(s03, _mm256_maddubs_epi16(w0, x3));
                    s10 = _mm256_add_epi16(s10, _mm256_maddubs_epi16(w1, x0)); s11 = _mm256_add_epi16(s11, _mm256_maddubs_epi16(w1, x1));
                    s12 = _mm256_add_epi16(s12, _mm256_maddubs_epi16(w1, x2)); s13 = _mm256_add_epi16(s13, _mm256_maddubs_epi16(w1, x3));
                    s20 = _mm256_add_epi16(s20, _mm256_maddubs_epi16(w2, x0)); s21 = _mm256_add_epi16(s21, _mm256_maddubs_epi16(w2, x1));
                    s22 = _mm256_add_epi16(s22, _mm256_maddubs_epi16(w2, x2)); s23 = _mm256_add_epi16(s23, _mm256_maddubs_epi16(w2, x3));
                }
                __m128 wsc0 = _mm_set1_ps(_cvtsh_ss(*(const uint16_t *)(bp0 + 128)));
                __m128 wsc1 = _mm_set1_ps(_cvtsh_ss(*(const uint16_t *)(bp1 + 128)));
                __m128 wsc2 = _mm_set1_ps(_cvtsh_ss(*(const uint16_t *)(bp2 + 128)));
                __m128 xs0 = _mm_loadu_ps(xsc_t8 + b * 8);
                __m128i xm0 = _mm_slli_epi32(_mm_loadu_si128((const __m128i *)(xsum_t8 + b * 8)), 3);
                a00 = _mm_fmadd_ps(_mm_mul_ps(wsc0, xs0), _mm_cvtepi32_ps(_mm_sub_epi32(tsum4_i32_256(_mm256_madd_epi16(s00, ones), _mm256_madd_epi16(s01, ones), _mm256_madd_epi16(s02, ones), _mm256_madd_epi16(s03, ones)), xm0)), a00);
                a10 = _mm_fmadd_ps(_mm_mul_ps(wsc1, xs0), _mm_cvtepi32_ps(_mm_sub_epi32(tsum4_i32_256(_mm256_madd_epi16(s10, ones), _mm256_madd_epi16(s11, ones), _mm256_madd_epi16(s12, ones), _mm256_madd_epi16(s13, ones)), xm0)), a10);
                a20 = _mm_fmadd_ps(_mm_mul_ps(wsc2, xs0), _mm_cvtepi32_ps(_mm_sub_epi32(tsum4_i32_256(_mm256_madd_epi16(s20, ones), _mm256_madd_epi16(s21, ones), _mm256_madd_epi16(s22, ones), _mm256_madd_epi16(s23, ones)), xm0)), a20);

                s00=_mm256_setzero_si256(); s01=_mm256_setzero_si256(); s02=_mm256_setzero_si256(); s03=_mm256_setzero_si256();
                s10=_mm256_setzero_si256(); s11=_mm256_setzero_si256(); s12=_mm256_setzero_si256(); s13=_mm256_setzero_si256();
                s20=_mm256_setzero_si256(); s21=_mm256_setzero_si256(); s22=_mm256_setzero_si256(); s23=_mm256_setzero_si256();
                for (int k = 0; k < 8; k++) {
                    size_t xo = b * 256 + (size_t)k * 32;
                    __m256i w0 = _mm256_load_si256((const __m256i *)(wu0_b + k * 32));
                    __m256i w1 = _mm256_load_si256((const __m256i *)(wu1_b + k * 32));
                    __m256i w2 = _mm256_load_si256((const __m256i *)(wu2_b + k * 32));
                    __m256i x4 = _mm256_loadu_si256((const __m256i *)(xq_k[4] + xo));
                    __m256i x5 = _mm256_loadu_si256((const __m256i *)(xq_k[5] + xo));
                    __m256i x6 = _mm256_loadu_si256((const __m256i *)(xq_k[6] + xo));
                    __m256i x7 = _mm256_loadu_si256((const __m256i *)(xq_k[7] + xo));
                    s00 = _mm256_add_epi16(s00, _mm256_maddubs_epi16(w0, x4)); s01 = _mm256_add_epi16(s01, _mm256_maddubs_epi16(w0, x5));
                    s02 = _mm256_add_epi16(s02, _mm256_maddubs_epi16(w0, x6)); s03 = _mm256_add_epi16(s03, _mm256_maddubs_epi16(w0, x7));
                    s10 = _mm256_add_epi16(s10, _mm256_maddubs_epi16(w1, x4)); s11 = _mm256_add_epi16(s11, _mm256_maddubs_epi16(w1, x5));
                    s12 = _mm256_add_epi16(s12, _mm256_maddubs_epi16(w1, x6)); s13 = _mm256_add_epi16(s13, _mm256_maddubs_epi16(w1, x7));
                    s20 = _mm256_add_epi16(s20, _mm256_maddubs_epi16(w2, x4)); s21 = _mm256_add_epi16(s21, _mm256_maddubs_epi16(w2, x5));
                    s22 = _mm256_add_epi16(s22, _mm256_maddubs_epi16(w2, x6)); s23 = _mm256_add_epi16(s23, _mm256_maddubs_epi16(w2, x7));
                }
                __m128 xs1 = _mm_loadu_ps(xsc_t8 + b * 8 + 4);
                __m128i xm1 = _mm_slli_epi32(_mm_loadu_si128((const __m128i *)(xsum_t8 + b * 8 + 4)), 3);
                a01 = _mm_fmadd_ps(_mm_mul_ps(wsc0, xs1), _mm_cvtepi32_ps(_mm_sub_epi32(tsum4_i32_256(_mm256_madd_epi16(s00, ones), _mm256_madd_epi16(s01, ones), _mm256_madd_epi16(s02, ones), _mm256_madd_epi16(s03, ones)), xm1)), a01);
                a11 = _mm_fmadd_ps(_mm_mul_ps(wsc1, xs1), _mm_cvtepi32_ps(_mm_sub_epi32(tsum4_i32_256(_mm256_madd_epi16(s10, ones), _mm256_madd_epi16(s11, ones), _mm256_madd_epi16(s12, ones), _mm256_madd_epi16(s13, ones)), xm1)), a11);
                a21 = _mm_fmadd_ps(_mm_mul_ps(wsc2, xs1), _mm_cvtepi32_ps(_mm_sub_epi32(tsum4_i32_256(_mm256_madd_epi16(s20, ones), _mm256_madd_epi16(s21, ones), _mm256_madd_epi16(s22, ones), _mm256_madd_epi16(s23, ones)), xm1)), a21);
            }
            float t00[4], t01[4], t10[4], t11[4], t20[4], t21[4];
            _mm_storeu_ps(t00, a00); _mm_storeu_ps(t01, a01);
            _mm_storeu_ps(t10, a10); _mm_storeu_ps(t11, a11);
            _mm_storeu_ps(t20, a20); _mm_storeu_ps(t21, a21);
            for (int t = 0; t < 4; t++) {
                y_k[t][r] = t00[t]; y_k[t + 4][r] = t01[t];
                y_k[t][r + 1] = t10[t]; y_k[t + 4][r + 1] = t11[t];
                y_k[t][r + 2] = t20[t]; y_k[t + 4][r + 2] = t21[t];
            }
        }
        for (; r < r1; r++) {
            const uint8_t *row = W + r * row_b;
            __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
            for (size_t b = 0; b < n_blk; b++) {
                const uint8_t *bp = row + b * QMXY_Q4_256_BYTES;
                __m256i s0=_mm256_setzero_si256(), s1=_mm256_setzero_si256(), s2=_mm256_setzero_si256(), s3=_mm256_setzero_si256();
                __m256i s4=_mm256_setzero_si256(), s5=_mm256_setzero_si256(), s6=_mm256_setzero_si256(), s7=_mm256_setzero_si256();
                for (int k = 0; k < 8; k++) {
                    size_t xo = b * 256 + k * 32;
                    __m128i pk = _mm_loadu_si128((const __m128i *)(bp + k * 16));
                    __m256i wu = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk, 4), m0f), _mm_and_si128(pk, m0f));
                    s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[0] + xo))));
                    s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[1] + xo))));
                    s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[2] + xo))));
                    s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[3] + xo))));
                    s4 = _mm256_add_epi16(s4, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[4] + xo))));
                    s5 = _mm256_add_epi16(s5, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[5] + xo))));
                    s6 = _mm256_add_epi16(s6, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[6] + xo))));
                    s7 = _mm256_add_epi16(s7, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[7] + xo))));
                }
                __m128 wsc = _mm_set1_ps(_cvtsh_ss(*(const uint16_t *)(bp + 128)));
                __m128i d0 = tsum4_i32_256(_mm256_madd_epi16(s0, ones), _mm256_madd_epi16(s1, ones), _mm256_madd_epi16(s2, ones), _mm256_madd_epi16(s3, ones));
                __m128i d1 = tsum4_i32_256(_mm256_madd_epi16(s4, ones), _mm256_madd_epi16(s5, ones), _mm256_madd_epi16(s6, ones), _mm256_madd_epi16(s7, ones));
                acc0 = _mm_fmadd_ps(_mm_mul_ps(wsc, _mm_loadu_ps(xsc_t8 + b * 8)),     _mm_cvtepi32_ps(_mm_sub_epi32(d0, _mm_slli_epi32(_mm_loadu_si128((const __m128i *)(xsum_t8 + b * 8)),     3))), acc0);
                acc1 = _mm_fmadd_ps(_mm_mul_ps(wsc, _mm_loadu_ps(xsc_t8 + b * 8 + 4)), _mm_cvtepi32_ps(_mm_sub_epi32(d1, _mm_slli_epi32(_mm_loadu_si128((const __m128i *)(xsum_t8 + b * 8 + 4)), 3))), acc1);
            }
            float t0[4], t1[4]; _mm_storeu_ps(t0, acc0); _mm_storeu_ps(t1, acc1);
            for (int t = 0; t < 4; t++) { y_k[t][r] = t0[t]; y_k[t + 4][r] = t1[t]; }
        }
        return;
    }
    if (K == 1) {
        float xs[128]; int32_t xm[128];
        for (size_t b = 0; b < n_blk; b++) { xs[b] = xsc_t8[b * 8]; xm[b] = xsum_t8[b * 8]; }
        q4_256_matvec_4row(W, r0, r1, cols, xq_k[0], xs, xm, y_k[0]);
        return;
    }
    if (K <= 4) {
        for (size_t r = r0; r < r1; r++) {
            const uint8_t *row = W + r * row_b;
            __m128 acc0 = _mm_setzero_ps();
            for (size_t b = 0; b < n_blk; b++) {
                const uint8_t *bp = row + b * QMXY_Q4_256_BYTES;
                __m256i s0=_mm256_setzero_si256(), s1=_mm256_setzero_si256(), s2=_mm256_setzero_si256(), s3=_mm256_setzero_si256();
                for (int k = 0; k < 8; k++) {
                    size_t xo = b * 256 + k * 32;
                    __m128i pk = _mm_loadu_si128((const __m128i *)(bp + k * 16));
                    __m256i wu = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk, 4), m0f), _mm_and_si128(pk, m0f));
                    s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[0] + xo))));
                    if (K >= 2) s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[1] + xo))));
                    if (K >= 3) s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[2] + xo))));
                    if (K == 4) s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[3] + xo))));
                }
                __m128 wsc = _mm_set1_ps(_cvtsh_ss(*(const uint16_t *)(bp + 128)));
                __m128i d0 = tsum4_i32_256(_mm256_madd_epi16(s0, ones), _mm256_madd_epi16(s1, ones), _mm256_madd_epi16(s2, ones), _mm256_madd_epi16(s3, ones));
                acc0 = _mm_fmadd_ps(_mm_mul_ps(wsc, _mm_loadu_ps(xsc_t8 + b * 8)), _mm_cvtepi32_ps(_mm_sub_epi32(d0, _mm_slli_epi32(_mm_loadu_si128((const __m128i *)(xsum_t8 + b * 8)), 3))), acc0);
            }
            float t0[4]; _mm_storeu_ps(t0, acc0);
            for (int t = 0; t < K; t++) y_k[t][r] = t0[t];
        }
        return;
    }
    // K = 5, 6, 7: use full 8-lane path safely by checking t < K
    for (size_t r = r0; r < r1; r++) {
        const uint8_t *row = W + r * row_b;
        __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
        for (size_t b = 0; b < n_blk; b++) {
            const uint8_t *bp = row + b * QMXY_Q4_256_BYTES;
            __m256i s0=_mm256_setzero_si256(), s1=_mm256_setzero_si256(), s2=_mm256_setzero_si256(), s3=_mm256_setzero_si256();
            __m256i s4=_mm256_setzero_si256(), s5=_mm256_setzero_si256(), s6=_mm256_setzero_si256(), s7=_mm256_setzero_si256();
            for (int k = 0; k < 8; k++) {
                size_t xo = b * 256 + k * 32;
                __m128i pk = _mm_loadu_si128((const __m128i *)(bp + k * 16));
                __m256i wu = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk, 4), m0f), _mm_and_si128(pk, m0f));
                s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[0] + xo))));
                s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[1] + xo))));
                s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[2] + xo))));
                s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[3] + xo))));
                s4 = _mm256_add_epi16(s4, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[4] + xo))));
                if (K >= 6) s5 = _mm256_add_epi16(s5, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[5] + xo))));
                if (K >= 7) s6 = _mm256_add_epi16(s6, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[6] + xo))));
                if (K == 8) s7 = _mm256_add_epi16(s7, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[7] + xo))));
            }
            __m128 wsc = _mm_set1_ps(_cvtsh_ss(*(const uint16_t *)(bp + 128)));
            __m128i d0 = tsum4_i32_256(_mm256_madd_epi16(s0, ones), _mm256_madd_epi16(s1, ones), _mm256_madd_epi16(s2, ones), _mm256_madd_epi16(s3, ones));
            __m128i d1 = tsum4_i32_256(_mm256_madd_epi16(s4, ones), _mm256_madd_epi16(s5, ones), _mm256_madd_epi16(s6, ones), _mm256_madd_epi16(s7, ones));
            acc0 = _mm_fmadd_ps(_mm_mul_ps(wsc, _mm_loadu_ps(xsc_t8 + b * 8)),     _mm_cvtepi32_ps(_mm_sub_epi32(d0, _mm_slli_epi32(_mm_loadu_si128((const __m128i *)(xsum_t8 + b * 8)),     3))), acc0);
            acc1 = _mm_fmadd_ps(_mm_mul_ps(wsc, _mm_loadu_ps(xsc_t8 + b * 8 + 4)), _mm_cvtepi32_ps(_mm_sub_epi32(d1, _mm_slli_epi32(_mm_loadu_si128((const __m128i *)(xsum_t8 + b * 8 + 4)), 3))), acc1);
        }
        float t0[4], t1[4]; _mm_storeu_ps(t0, acc0); _mm_storeu_ps(t1, acc1);
        for (int t = 0; t < 4; t++) y_k[t][r] = t0[t];
        for (int t = 4; t < K; t++) y_k[t][r] = t1[t - 4];
    }
}

typedef struct { const uint8_t *W; size_t rows, cols; const int8_t *xq; const float *xsc; const int32_t *xsum; float *y; } q4_256_ctx_t;
static void q4_256_slice_fn(int tid, int nt, void *v) {
    const q4_256_ctx_t *c = (const q4_256_ctx_t *)v;
    size_t ch = ((c->rows + (size_t)nt - 1) / (size_t)nt + 3) & ~(size_t)3;
    size_t r0 = (size_t)tid * ch; if (r0 >= c->rows) return;
    size_t r1 = r0 + ch; if (r1 > c->rows) r1 = c->rows;
    q4_256_matvec_4row(c->W, r0, r1, c->cols, c->xq, c->xsc, c->xsum, c->y);
}
void qmxy_q4_256_matvec_preq_1t(const uint8_t *W, size_t out_rows, size_t cols,
                                const int8_t *x_q, const float *x_sc256, const int32_t *x_sum256, float *y_out) {
    q4_256_matvec_4row(W, 0, out_rows, cols, x_q, x_sc256, x_sum256, y_out);
}
void qmxy_q4_256_matvec_batch_1t(const uint8_t *W, size_t out_rows, size_t cols, int K,
                                 const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                                 float *const *y_k) {
    q4_256_batch_rows(W, 0, out_rows, cols, (K > 8 ? 8 : (K < 1 ? 1 : K)), xq_k, xsc_t8, xsum_t8, y_k);
}

// ---- Ultra-Fast VQ4_256 1 KiB L1d-pinned 7-bit packed uint32_t maddubs (2.9x K=1, 7.9x K=4+, SNR 37.3 dB!) ----
// Encodes each signed 4D centroid into 4 x uint8 [0..127] (bias=64) packed in 1 uint32_t (1 KiB total for all 256 codes).
// Proof of zero int16 overflow: max pair = 2 * 127 * 127 = 32,258 <= 32,767; min = -32,258 >= -32,768!
static QMXY_ALIGN(32) uint32_t g_vq4_u32[256];
static float g_vq4_u32_sc = 1.0f;
static int g_vq4_u32_bits = 7;

void qmxy_vq4_init_u32_lut_bits(const float (*lut)[4], int bits) {
    if (bits != 4 && bits != 5 && bits != 7) bits = 7;
    g_vq4_u32_bits = bits;
    int bias = 1 << (bits - 1);   // 7->64, 5->16, 4->8
    int hi   = (1 << bits) - 1;   // 7->127, 5->31, 4->15
    float amax = 0.0f;
    for (int i = 0; i < 128; i++)
        for (int j = 0; j < 4; j++) {
            float a = fabsf(lut[i][j]);
            if (a > amax) amax = a;
        }
    g_vq4_u32_sc = (amax > 1e-12f) ? (amax / (float)(bias - 1)) : 1.0f;
    float inv = 1.0f / g_vq4_u32_sc;
    for (int i = 0; i < 256; i++) {
        int base = i & 0x7F;
        float sgn = (i & 0x80) ? -1.0f : 1.0f;
        uint32_t packed = 0;
        for (int j = 0; j < 4; j++) {
            int q = (int)lrintf((sgn * lut[base][j]) * inv) + bias;
            if (q < 0) q = 0;
            if (q > hi) q = hi;
            packed |= ((uint32_t)q) << (j * 8);
        }
        g_vq4_u32[i] = packed;
    }
}
void qmxy_vq4_init_u32_lut(const float (*lut)[4]) { qmxy_vq4_init_u32_lut_bits(lut, 7); }

// Fast 2-row unrolled int16-safe u4/u5 VQ4 kernel (u4: 8 maddubs/madd, max 30,480<=32,767; u5: 4 maddubs/madd, max 31,496<=32,767!)
static inline __m256i vq4_load_w8(const uint8_t *p) {
    return _mm256_set_epi32(
        (int)g_vq4_u32[p[7]], (int)g_vq4_u32[p[6]], (int)g_vq4_u32[p[5]], (int)g_vq4_u32[p[4]],
        (int)g_vq4_u32[p[3]], (int)g_vq4_u32[p[2]], (int)g_vq4_u32[p[1]], (int)g_vq4_u32[p[0]]);
}

static void vq4_u45_2row_batch(const uint8_t *W, size_t out_rows, size_t cols, int K,
                               const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                               float *const *y_k, int bits) {
    const __m256i ones = _mm256_set1_epi16(1);
    const size_t n_blk = cols / 256, rb = n_blk * QMXY_VQ4_BYTES;
    const float lsc = g_vq4_u32_sc;
    const int sh = bits - 1; // 4->3 (bias 8), 5->4 (bias 16)
    const int n_grp = (bits == 4) ? 1 : 2;
    const int g_len = (bits == 4) ? 8 : 4;
    size_t r = 0;
    if (K == 1) {
        const int8_t *x0 = xq_k[0];
        float xs[128]; int32_t xm[128];
        for (size_t b = 0; b < n_blk; b++) { xs[b] = xsc_t8[b * 8]; xm[b] = xsum_t8[b * 8] << sh; }
        for (; r + 1 < out_rows; r += 2) {
            const uint8_t *r0 = W + r * rb, *r1 = r0 + rb;
            float ac0 = 0.0f, ac1 = 0.0f;
            for (size_t b = 0; b < n_blk; b++) {
                const uint8_t *c0 = r0 + b * QMXY_VQ4_BYTES, *c1 = r1 + b * QMXY_VQ4_BYTES;
                __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                for (int gr = 0; gr < n_grp; gr++) {
                    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
                    for (int j = 0; j < g_len; j++) {
                        int k = gr * g_len + j;
                        __m256i xi = _mm256_loadu_si256((const __m256i *)(x0 + b * 256 + k * 32));
                        s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(vq4_load_w8(c0 + k * 8), xi));
                        s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(vq4_load_w8(c1 + k * 8), xi));
                    }
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(s0, ones));
                    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(s1, ones));
                }
                ac0 = fmaf((_cvtsh_ss(*(const uint16_t *)(c0 + 64)) * lsc) * xs[b], (float)(hsum_epi32_256(a0) - xm[b]), ac0);
                ac1 = fmaf((_cvtsh_ss(*(const uint16_t *)(c1 + 64)) * lsc) * xs[b], (float)(hsum_epi32_256(a1) - xm[b]), ac1);
            }
            y_k[0][r] = ac0; y_k[0][r + 1] = ac1;
        }
        for (; r < out_rows; r++) {
            const uint8_t *r0 = W + r * rb; float ac0 = 0.0f;
            for (size_t b = 0; b < n_blk; b++) {
                const uint8_t *c0 = r0 + b * QMXY_VQ4_BYTES;
                __m256i a0 = _mm256_setzero_si256();
                for (int gr = 0; gr < n_grp; gr++) {
                    __m256i s0 = _mm256_setzero_si256();
                    for (int j = 0; j < g_len; j++) { int k = gr * g_len + j; s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(vq4_load_w8(c0 + k * 8), _mm256_loadu_si256((const __m256i *)(x0 + b * 256 + k * 32)))); }
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(s0, ones));
                }
                ac0 = fmaf((_cvtsh_ss(*(const uint16_t *)(c0 + 64)) * lsc) * xs[b], (float)(hsum_epi32_256(a0) - xm[b]), ac0);
            }
            y_k[0][r] = ac0;
        }
        return;
    }
    if (K <= 4) {
        for (; r + 1 < out_rows; r += 2) {
            const uint8_t *r0 = W + r * rb, *r1 = r0 + rb;
            __m128 ac0 = _mm_setzero_ps(), ac1 = _mm_setzero_ps();
            for (size_t b = 0; b < n_blk; b++) {
                const uint8_t *c0 = r0 + b * QMXY_VQ4_BYTES, *c1 = r1 + b * QMXY_VQ4_BYTES;
                __m256i a00=_mm256_setzero_si256(), a01=_mm256_setzero_si256(), a02=_mm256_setzero_si256(), a03=_mm256_setzero_si256();
                __m256i a10=_mm256_setzero_si256(), a11=_mm256_setzero_si256(), a12=_mm256_setzero_si256(), a13=_mm256_setzero_si256();
                for (int gr = 0; gr < n_grp; gr++) {
                    __m256i s00=_mm256_setzero_si256(), s01=_mm256_setzero_si256(), s02=_mm256_setzero_si256(), s03=_mm256_setzero_si256();
                    __m256i s10=_mm256_setzero_si256(), s11=_mm256_setzero_si256(), s12=_mm256_setzero_si256(), s13=_mm256_setzero_si256();
                    for (int j = 0; j < g_len; j++) {
                        int k = gr * g_len + j; size_t xo = b * 256 + k * 32;
                        __m256i w0 = vq4_load_w8(c0 + k * 8), w1 = vq4_load_w8(c1 + k * 8);
                        __m256i x0 = _mm256_loadu_si256((const __m256i *)(xq_k[0] + xo));
                        __m256i x1 = _mm256_loadu_si256((const __m256i *)(xq_k[1] + xo));
                        s00 = _mm256_add_epi16(s00, _mm256_maddubs_epi16(w0, x0)); s10 = _mm256_add_epi16(s10, _mm256_maddubs_epi16(w1, x0));
                        s01 = _mm256_add_epi16(s01, _mm256_maddubs_epi16(w0, x1)); s11 = _mm256_add_epi16(s11, _mm256_maddubs_epi16(w1, x1));
                        if (K >= 3) { __m256i x2 = _mm256_loadu_si256((const __m256i *)(xq_k[2] + xo)); s02 = _mm256_add_epi16(s02, _mm256_maddubs_epi16(w0, x2)); s12 = _mm256_add_epi16(s12, _mm256_maddubs_epi16(w1, x2)); }
                        if (K == 4) { __m256i x3 = _mm256_loadu_si256((const __m256i *)(xq_k[3] + xo)); s03 = _mm256_add_epi16(s03, _mm256_maddubs_epi16(w0, x3)); s13 = _mm256_add_epi16(s13, _mm256_maddubs_epi16(w1, x3)); }
                    }
                    a00 = _mm256_add_epi32(a00, _mm256_madd_epi16(s00, ones)); a10 = _mm256_add_epi32(a10, _mm256_madd_epi16(s10, ones));
                    a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(s01, ones)); a11 = _mm256_add_epi32(a11, _mm256_madd_epi16(s11, ones));
                    if (K >= 3) { a02 = _mm256_add_epi32(a02, _mm256_madd_epi16(s02, ones)); a12 = _mm256_add_epi32(a12, _mm256_madd_epi16(s12, ones)); }
                    if (K == 4) { a03 = _mm256_add_epi32(a03, _mm256_madd_epi16(s03, ones)); a13 = _mm256_add_epi32(a13, _mm256_madd_epi16(s13, ones)); }
                }
                __m128 xs = _mm_loadu_ps(xsc_t8 + b * 8);
                __m128i bi = _mm_slli_epi32(_mm_loadu_si128((const __m128i *)(xsum_t8 + b * 8)), sh);
                __m128 ws0 = _mm_set1_ps(_cvtsh_ss(*(const uint16_t *)(c0 + 64)) * lsc);
                __m128 ws1 = _mm_set1_ps(_cvtsh_ss(*(const uint16_t *)(c1 + 64)) * lsc);
                ac0 = _mm_fmadd_ps(_mm_mul_ps(ws0, xs), _mm_cvtepi32_ps(_mm_sub_epi32(tsum4_i32_256(a00, a01, a02, a03), bi)), ac0);
                ac1 = _mm_fmadd_ps(_mm_mul_ps(ws1, xs), _mm_cvtepi32_ps(_mm_sub_epi32(tsum4_i32_256(a10, a11, a12, a13), bi)), ac1);
            }
            float t0[4], t1[4]; _mm_storeu_ps(t0, ac0); _mm_storeu_ps(t1, ac1);
            for (int t = 0; t < K; t++) { y_k[t][r] = t0[t]; y_k[t][r + 1] = t1[t]; }
        }
        for (; r < out_rows; r++) {
            const uint8_t *c0r = W + r * rb; __m128 ac0 = _mm_setzero_ps();
            for (size_t b = 0; b < n_blk; b++) {
                const uint8_t *c0 = c0r + b * QMXY_VQ4_BYTES;
                __m256i a00=_mm256_setzero_si256(), a01=_mm256_setzero_si256(), a02=_mm256_setzero_si256(), a03=_mm256_setzero_si256();
                for (int gr = 0; gr < n_grp; gr++) {
                    __m256i s00=_mm256_setzero_si256(), s01=_mm256_setzero_si256(), s02=_mm256_setzero_si256(), s03=_mm256_setzero_si256();
                    for (int j = 0; j < g_len; j++) {
                        int k = gr * g_len + j; size_t xo = b * 256 + k * 32; __m256i w0 = vq4_load_w8(c0 + k * 8);
                        s00 = _mm256_add_epi16(s00, _mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(xq_k[0] + xo))));
                        s01 = _mm256_add_epi16(s01, _mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(xq_k[1] + xo))));
                        if (K >= 3) s02 = _mm256_add_epi16(s02, _mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(xq_k[2] + xo))));
                        if (K == 4) s03 = _mm256_add_epi16(s03, _mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(xq_k[3] + xo))));
                    }
                    a00 = _mm256_add_epi32(a00, _mm256_madd_epi16(s00, ones)); a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(s01, ones));
                    if (K >= 3) a02 = _mm256_add_epi32(a02, _mm256_madd_epi16(s02, ones));
                    if (K == 4) a03 = _mm256_add_epi32(a03, _mm256_madd_epi16(s03, ones));
                }
                __m128i bi = _mm_slli_epi32(_mm_loadu_si128((const __m128i *)(xsum_t8 + b * 8)), sh);
                __m128 ws0 = _mm_set1_ps(_cvtsh_ss(*(const uint16_t *)(c0 + 64)) * lsc);
                ac0 = _mm_fmadd_ps(_mm_mul_ps(ws0, _mm_loadu_ps(xsc_t8 + b * 8)), _mm_cvtepi32_ps(_mm_sub_epi32(tsum4_i32_256(a00, a01, a02, a03), bi)), ac0);
            }
            float t0[4]; _mm_storeu_ps(t0, ac0); for (int t = 0; t < K; t++) y_k[t][r] = t0[t];
        }
        return;
    }
    // K = 5..8: 1-row (16 registers already saturated)
    for (; r < out_rows; r++) {
        const uint8_t *row = W + r * rb;
        __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
        for (size_t b = 0; b < n_blk; b++) {
            const uint8_t *cd = row + b * QMXY_VQ4_BYTES;
            __m256i a0=_mm256_setzero_si256(), a1=_mm256_setzero_si256(), a2=_mm256_setzero_si256(), a3=_mm256_setzero_si256();
            __m256i a4=_mm256_setzero_si256(), a5=_mm256_setzero_si256(), a6=_mm256_setzero_si256(), a7=_mm256_setzero_si256();
            for (int gr = 0; gr < n_grp; gr++) {
                __m256i s0=_mm256_setzero_si256(), s1=_mm256_setzero_si256(), s2=_mm256_setzero_si256(), s3=_mm256_setzero_si256();
                __m256i s4=_mm256_setzero_si256(), s5=_mm256_setzero_si256(), s6=_mm256_setzero_si256(), s7=_mm256_setzero_si256();
                for (int j = 0; j < g_len; j++) {
                    int k = gr * g_len + j; size_t xo = b * 256 + k * 32; __m256i wu = vq4_load_w8(cd + k * 8);
                    s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[0] + xo))));
                    s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[1] + xo))));
                    s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[2] + xo))));
                    s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[3] + xo))));
                    s4 = _mm256_add_epi16(s4, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[4] + xo))));
                    if (K >= 6) s5 = _mm256_add_epi16(s5, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[5] + xo))));
                    if (K >= 7) s6 = _mm256_add_epi16(s6, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[6] + xo))));
                    if (K == 8) s7 = _mm256_add_epi16(s7, _mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[7] + xo))));
                }
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(s0, ones)); a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(s1, ones));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(s2, ones)); a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(s3, ones));
                a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(s4, ones));
                if (K >= 6) a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(s5, ones));
                if (K >= 7) a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(s6, ones));
                if (K == 8) a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(s7, ones));
            }
            __m128 wsc = _mm_set1_ps(_cvtsh_ss(*(const uint16_t *)(cd + 64)) * lsc);
            __m128i d0 = tsum4_i32_256(a0, a1, a2, a3), d1 = tsum4_i32_256(a4, a5, a6, a7);
            __m128i b0 = _mm_slli_epi32(_mm_loadu_si128((const __m128i *)(xsum_t8 + b * 8)), sh);
            __m128i b1 = _mm_slli_epi32(_mm_loadu_si128((const __m128i *)(xsum_t8 + b * 8 + 4)), sh);
            acc0 = _mm_fmadd_ps(_mm_mul_ps(wsc, _mm_loadu_ps(xsc_t8 + b * 8)), _mm_cvtepi32_ps(_mm_sub_epi32(d0, b0)), acc0);
            acc1 = _mm_fmadd_ps(_mm_mul_ps(wsc, _mm_loadu_ps(xsc_t8 + b * 8 + 4)), _mm_cvtepi32_ps(_mm_sub_epi32(d1, b1)), acc1);
        }
        float t0[4], t1[4]; _mm_storeu_ps(t0, acc0); _mm_storeu_ps(t1, acc1);
        for (int t = 0; t < 4; t++) y_k[t][r] = t0[t];
        for (int t = 4; t < K; t++) y_k[t][r] = t1[t - 4];
    }
}

void qmxy_vq4_u32_batch_1t(const uint8_t *W, size_t out_rows, size_t cols, int K,
                           const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                           float *const *y_k) {
    if (K < 1) return;
    if (K > 8) K = 8;
    if (g_vq4_u32_bits == 4 || g_vq4_u32_bits == 5) {
        vq4_u45_2row_batch(W, out_rows, cols, K, xq_k, xsc_t8, xsum_t8, y_k, g_vq4_u32_bits);
        return;
    }
    const __m256i ones = _mm256_set1_epi16(1);
    const size_t n_blk = cols / 256, rb = n_blk * QMXY_VQ4_BYTES;
    const float lsc = g_vq4_u32_sc;
    if (K == 1) {
        const int8_t *xq0 = xq_k[0];
        float xs[128]; int32_t xm[128];
        for (size_t b = 0; b < n_blk; b++) { xs[b] = xsc_t8[b * 8]; xm[b] = xsum_t8[b * 8] * 64; }
        for (size_t r = 0; r < out_rows; r++) {
            const uint8_t *row = W + r * rb;
            float acc = 0.0f;
            for (size_t b = 0; b < n_blk; b++) {
                const uint8_t *cd = row + b * QMXY_VQ4_BYTES;
                __m256i s0 = _mm256_setzero_si256();
                for (int k = 0; k < 8; k++) {
                    const uint8_t *p = cd + k * 8;
                    __m256i wu = _mm256_set_epi32(
                        (int)g_vq4_u32[p[7]], (int)g_vq4_u32[p[6]], (int)g_vq4_u32[p[5]], (int)g_vq4_u32[p[4]],
                        (int)g_vq4_u32[p[3]], (int)g_vq4_u32[p[2]], (int)g_vq4_u32[p[1]], (int)g_vq4_u32[p[0]]);
                    s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq0 + b * 256 + k * 32))), ones));
                }
                acc = fmaf((_cvtsh_ss(*(const uint16_t *)(cd + 64)) * lsc) * xs[b], (float)(hsum_epi32_256(s0) - xm[b]), acc);
            }
            y_k[0][r] = acc;
        }
        return;
    }
    if (K <= 4) {
        for (size_t r = 0; r < out_rows; r++) {
            const uint8_t *row = W + r * rb;
            __m128 acc0 = _mm_setzero_ps();
            for (size_t b = 0; b < n_blk; b++) {
                const uint8_t *cd = row + b * QMXY_VQ4_BYTES;
                __m256i s0=_mm256_setzero_si256(), s1=_mm256_setzero_si256(), s2=_mm256_setzero_si256(), s3=_mm256_setzero_si256();
                for (int k = 0; k < 8; k++) {
                    const uint8_t *p = cd + k * 8;
                    __m256i wu = _mm256_set_epi32(
                        (int)g_vq4_u32[p[7]], (int)g_vq4_u32[p[6]], (int)g_vq4_u32[p[5]], (int)g_vq4_u32[p[4]],
                        (int)g_vq4_u32[p[3]], (int)g_vq4_u32[p[2]], (int)g_vq4_u32[p[1]], (int)g_vq4_u32[p[0]]);
                    size_t xo = b * 256 + k * 32;
                    s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[0] + xo))), ones));
                    s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[1] + xo))), ones));
                    if (K >= 3) s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[2] + xo))), ones));
                    if (K == 4) s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[3] + xo))), ones));
                }
                __m128 wsc = _mm_set1_ps(_cvtsh_ss(*(const uint16_t *)(cd + 64)) * lsc);
                __m128i d0 = tsum4_i32_256(s0, s1, s2, s3);
                __m128i b0 = _mm_slli_epi32(_mm_loadu_si128((const __m128i *)(xsum_t8 + b * 8)), 6);
                acc0 = _mm_fmadd_ps(_mm_mul_ps(wsc, _mm_loadu_ps(xsc_t8 + b * 8)), _mm_cvtepi32_ps(_mm_sub_epi32(d0, b0)), acc0);
            }
            float tmp[4]; _mm_storeu_ps(tmp, acc0);
            for (int t = 0; t < K; t++) y_k[t][r] = tmp[t];
        }
        return;
    }
    // K = 5..8
    for (size_t r = 0; r < out_rows; r++) {
        const uint8_t *row = W + r * rb;
        __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
        for (size_t b = 0; b < n_blk; b++) {
            const uint8_t *cd = row + b * QMXY_VQ4_BYTES;
            __m256i s0=_mm256_setzero_si256(), s1=_mm256_setzero_si256(), s2=_mm256_setzero_si256(), s3=_mm256_setzero_si256();
            __m256i s4=_mm256_setzero_si256(), s5=_mm256_setzero_si256(), s6=_mm256_setzero_si256(), s7=_mm256_setzero_si256();
            for (int k = 0; k < 8; k++) {
                const uint8_t *p = cd + k * 8;
                __m256i wu = _mm256_set_epi32(
                    (int)g_vq4_u32[p[7]], (int)g_vq4_u32[p[6]], (int)g_vq4_u32[p[5]], (int)g_vq4_u32[p[4]],
                    (int)g_vq4_u32[p[3]], (int)g_vq4_u32[p[2]], (int)g_vq4_u32[p[1]], (int)g_vq4_u32[p[0]]);
                size_t xo = b * 256 + k * 32;
                s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[0] + xo))), ones));
                s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[1] + xo))), ones));
                s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[2] + xo))), ones));
                s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[3] + xo))), ones));
                s4 = _mm256_add_epi32(s4, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[4] + xo))), ones));
                if (K >= 6) s5 = _mm256_add_epi32(s5, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[5] + xo))), ones));
                if (K >= 7) s6 = _mm256_add_epi32(s6, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[6] + xo))), ones));
                if (K == 8) s7 = _mm256_add_epi32(s7, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, _mm256_loadu_si256((const __m256i *)(xq_k[7] + xo))), ones));
            }
            __m128 wsc = _mm_set1_ps(_cvtsh_ss(*(const uint16_t *)(cd + 64)) * lsc);
            __m128i d0 = tsum4_i32_256(s0, s1, s2, s3);
            __m128i d1 = tsum4_i32_256(s4, s5, s6, s7);
            __m128i b0 = _mm_slli_epi32(_mm_loadu_si128((const __m128i *)(xsum_t8 + b * 8)),     6);
            __m128i b1 = _mm_slli_epi32(_mm_loadu_si128((const __m128i *)(xsum_t8 + b * 8 + 4)), 6);
            acc0 = _mm_fmadd_ps(_mm_mul_ps(wsc, _mm_loadu_ps(xsc_t8 + b * 8)),     _mm_cvtepi32_ps(_mm_sub_epi32(d0, b0)), acc0);
            acc1 = _mm_fmadd_ps(_mm_mul_ps(wsc, _mm_loadu_ps(xsc_t8 + b * 8 + 4)), _mm_cvtepi32_ps(_mm_sub_epi32(d1, b1)), acc1);
        }
        float t0[4], t1[4]; _mm_storeu_ps(t0, acc0); _mm_storeu_ps(t1, acc1);
        for (int t = 0; t < 4; t++) y_k[t][r] = t0[t];
        for (int t = 4; t < K; t++) y_k[t][r] = t1[t - 4];
    }
}
// ---- In-register vpshufb multi-codebook FEQ-NVQ2F-68 (68 B/256w, 2.125 bpw, 10.70 dB OOS!) ----
// Layout per 256w block: [s0:fp16][cbm:u16 (4x4b cb IDs)][codes:4x16B]; u6 bias=32 (2*2*63*127=32,004 <= 32,767).
static QMXY_ALIGN(32) __m256i g_nvq2f68_w0[16];
static QMXY_ALIGN(32) __m256i g_nvq2f68_w1[16];
static float g_nvq2f68_sc = 1.0f;

void qmxy_nvq2f68_init(const float (*cb)[16][2]) {
    float amax = 0.0f;
    for (int c = 0; c < 16; c++)
        for (int k = 0; k < 16; k++)
            for (int j = 0; j < 2; j++) {
                float a = fabsf(cb[c][k][j]);
                if (a > amax) amax = a;
            }
    g_nvq2f68_sc = (amax > 1e-12f) ? (amax / 31.0f) : 1.0f;
    float inv = 1.0f / g_nvq2f68_sc;
    for (int c = 0; c < 16; c++) {
        uint8_t t0[16], t1[16];
        for (int k = 0; k < 16; k++) {
            int q0 = (int)lrintf(cb[c][k][0] * inv) + 32;
            int q1 = (int)lrintf(cb[c][k][1] * inv) + 32;
            if (q0 < 0) q0 = 0; else if (q0 > 63) q0 = 63;
            if (q1 < 0) q1 = 0; else if (q1 > 63) q1 = 63;
            t0[k] = (uint8_t)q0;
            t1[k] = (uint8_t)q1;
        }
        g_nvq2f68_w0[c] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)t0));
        g_nvq2f68_w1[c] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)t1));
    }
}

void qmxy_nvq2f68_batch_1t(const uint8_t *W, size_t out_rows, size_t cols, int K,
                           const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                           float *const *y_k) {
    if (K < 1) return;
    if (K > 8) K = 8;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    const size_t n_blk = cols / 256, rb = n_blk * QMXY_NVQ2F68_BYTES;
    const float lsc = g_nvq2f68_sc;
    size_t r = 0;
    if (K == 1) {
        const int8_t *xq0 = xq_k[0];
        float xs[128]; int32_t xm[128];
        for (size_t b = 0; b < n_blk; b++) { xs[b] = xsc_t8[b * 8]; xm[b] = xsum_t8[b * 8] << 5; }
        for (; r + 1 < out_rows; r += 2) {
            const uint8_t *ra = W + r * rb, *rb_p = ra + rb;
            float acca = 0.0f, accb = 0.0f;
            for (size_t b = 0; b < n_blk; b++) {
                const uint8_t *pa = ra + b * QMXY_NVQ2F68_BYTES, *pb = rb_p + b * QMXY_NVQ2F68_BYTES;
                if (b + 2 < n_blk) {
                    _mm_prefetch((const char *)(pa + 2 * QMXY_NVQ2F68_BYTES), _MM_HINT_T0);
                    _mm_prefetch((const char *)(pb + 2 * QMXY_NVQ2F68_BYTES), _MM_HINT_T0);
                }
                float sa = (_cvtsh_ss(*(const uint16_t *)pa) * lsc) * xs[b];
                float sb = (_cvtsh_ss(*(const uint16_t *)pb) * lsc) * xs[b];
                uint16_t ma = *(const uint16_t *)(pa + 2), mb = *(const uint16_t *)(pb + 2);
                const uint8_t *ca = pa + 4, *cb = pb + 4;
                const __m256i *xp = (const __m256i *)(xq0 + b * 256);
                __m256i aa = _mm256_setzero_si256(), ab = _mm256_setzero_si256();
                for (int g = 0; g < 4; g++) {
                    int ia = (ma >> (g * 4)) & 0x0F, ib = (mb >> (g * 4)) & 0x0F;
                    __m256i xe = _mm256_loadu_si256(xp + g * 2);
                    __m256i xo = _mm256_loadu_si256(xp + g * 2 + 1);
                    __m128i c16a = _mm_loadu_si128((const __m128i *)(ca + g * 16));
                    __m128i c16b = _mm_loadu_si128((const __m128i *)(cb + g * 16));
                    __m256i idxa = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c16a, 4), c16a), m0f);
                    __m256i idxb = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c16b, 4), c16b), m0f);
                    __m256i pa0 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(g_nvq2f68_w0[ia], idxa), xe);
                    __m256i pa1 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(g_nvq2f68_w1[ia], idxa), xo);
                    __m256i pb0 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(g_nvq2f68_w0[ib], idxb), xe);
                    __m256i pb1 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(g_nvq2f68_w1[ib], idxb), xo);
                    aa = _mm256_add_epi32(aa, _mm256_madd_epi16(_mm256_add_epi16(pa0, pa1), ones));
                    ab = _mm256_add_epi32(ab, _mm256_madd_epi16(_mm256_add_epi16(pb0, pb1), ones));
                }
                acca = fmaf(sa, (float)(hsum_epi32_256(aa) - xm[b]), acca);
                accb = fmaf(sb, (float)(hsum_epi32_256(ab) - xm[b]), accb);
            }
            y_k[0][r] = acca; y_k[0][r + 1] = accb;
        }
        for (; r < out_rows; r++) {
            const uint8_t *ra = W + r * rb; float acca = 0.0f;
            for (size_t b = 0; b < n_blk; b++) {
                const uint8_t *pa = ra + b * QMXY_NVQ2F68_BYTES;
                uint16_t ma = *(const uint16_t *)(pa + 2);
                const uint8_t *ca = pa + 4;
                const __m256i *xp = (const __m256i *)(xq0 + b * 256);
                __m256i aa = _mm256_setzero_si256();
                for (int g = 0; g < 4; g++) {
                    int ia = (ma >> (g * 4)) & 0x0F;
                    __m128i c16a = _mm_loadu_si128((const __m128i *)(ca + g * 16));
                    __m256i idxa = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c16a, 4), c16a), m0f);
                    __m256i pa0 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(g_nvq2f68_w0[ia], idxa), _mm256_loadu_si256(xp + g * 2));
                    __m256i pa1 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(g_nvq2f68_w1[ia], idxa), _mm256_loadu_si256(xp + g * 2 + 1));
                    aa = _mm256_add_epi32(aa, _mm256_madd_epi16(_mm256_add_epi16(pa0, pa1), ones));
                }
                acca = fmaf((_cvtsh_ss(*(const uint16_t *)pa) * lsc) * xs[b], (float)(hsum_epi32_256(aa) - xm[b]), acca);
            }
            y_k[0][r] = acca;
        }
        return;
    }
    if (K <= 4) {
        for (; r < out_rows; r++) {
            const uint8_t *row = W + r * rb;
            if (r + 1 < out_rows) _mm_prefetch((const char *)(row + rb), _MM_HINT_T0);
            __m128 acc0 = _mm_setzero_ps();
            for (size_t b = 0; b < n_blk; b++) {
                const uint8_t *pa = row + b * QMXY_NVQ2F68_BYTES;
                if (b + 2 < n_blk) _mm_prefetch((const char *)(pa + 2 * QMXY_NVQ2F68_BYTES), _MM_HINT_T0);
                uint16_t ma = *(const uint16_t *)(pa + 2);
                const uint8_t *ca = pa + 4;
                __m256i a0=_mm256_setzero_si256(), a1=_mm256_setzero_si256(), a2=_mm256_setzero_si256(), a3=_mm256_setzero_si256();
                for (int g = 0; g < 4; g++) {
                    int ia = (ma >> (g * 4)) & 0x0F;
                    __m128i c16 = _mm_loadu_si128((const __m128i *)(ca + g * 16));
                    __m256i idx = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c16, 4), c16), m0f);
                    __m256i w0 = _mm256_shuffle_epi8(g_nvq2f68_w0[ia], idx);
                    __m256i w1 = _mm256_shuffle_epi8(g_nvq2f68_w1[ia], idx);
                    size_t xo = b * 256 + (size_t)g * 64;
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_add_epi16(
                        _mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(xq_k[0] + xo))),
                        _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(xq_k[0] + xo + 32)))), ones));
                    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_add_epi16(
                        _mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(xq_k[1] + xo))),
                        _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(xq_k[1] + xo + 32)))), ones));
                    if (K >= 3) a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_add_epi16(
                        _mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(xq_k[2] + xo))),
                        _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(xq_k[2] + xo + 32)))), ones));
                    if (K == 4) a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_add_epi16(
                        _mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(xq_k[3] + xo))),
                        _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(xq_k[3] + xo + 32)))), ones));
                }
                __m128 wsc = _mm_set1_ps(_cvtsh_ss(*(const uint16_t *)pa) * lsc);
                __m128i d0 = tsum4_i32_256(a0, a1, a2, a3);
                __m128i b0 = _mm_slli_epi32(_mm_loadu_si128((const __m128i *)(xsum_t8 + b * 8)), 5);
                acc0 = _mm_fmadd_ps(_mm_mul_ps(wsc, _mm_loadu_ps(xsc_t8 + b * 8)), _mm_cvtepi32_ps(_mm_sub_epi32(d0, b0)), acc0);
            }
            float tmp[4]; _mm_storeu_ps(tmp, acc0);
            for (int t = 0; t < K; t++) y_k[t][r] = tmp[t];
        }
        return;
    }
    // K == 8 fastpath (dominant in LMSP CSR MoE!): zero runtime K-branches inside g=0..3!
    if (K == 8) {
        const int8_t *x0 = xq_k[0], *x1 = xq_k[1], *x2 = xq_k[2], *x3 = xq_k[3];
        const int8_t *x4 = xq_k[4], *x5 = xq_k[5], *x6 = xq_k[6], *x7 = xq_k[7];
        for (; r < out_rows; r++) {
            const uint8_t *row = W + r * rb;
            if (r + 1 < out_rows) _mm_prefetch((const char *)(row + rb), _MM_HINT_T0);
            __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
            for (size_t b = 0; b < n_blk; b++) {
                const uint8_t *pa = row + b * QMXY_NVQ2F68_BYTES;
                if (b + 2 < n_blk) _mm_prefetch((const char *)(pa + 2 * QMXY_NVQ2F68_BYTES), _MM_HINT_T0);
                uint16_t ma = *(const uint16_t *)(pa + 2);
                const uint8_t *ca = pa + 4;
                __m256i a0=_mm256_setzero_si256(), a1=_mm256_setzero_si256(), a2=_mm256_setzero_si256(), a3=_mm256_setzero_si256();
                __m256i a4=_mm256_setzero_si256(), a5=_mm256_setzero_si256(), a6=_mm256_setzero_si256(), a7=_mm256_setzero_si256();
                for (int g = 0; g < 4; g++) {
                    int ia = (ma >> (g * 4)) & 0x0F;
                    __m128i c16 = _mm_loadu_si128((const __m128i *)(ca + g * 16));
                    __m256i idx = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c16, 4), c16), m0f);
                    __m256i w0 = _mm256_shuffle_epi8(g_nvq2f68_w0[ia], idx);
                    __m256i w1 = _mm256_shuffle_epi8(g_nvq2f68_w1[ia], idx);
                    size_t xo = b * 256 + (size_t)g * 64;
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(x0+xo))), _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(x0+xo+32)))), ones));
                    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(x1+xo))), _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(x1+xo+32)))), ones));
                    a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(x2+xo))), _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(x2+xo+32)))), ones));
                    a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(x3+xo))), _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(x3+xo+32)))), ones));
                    a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(x4+xo))), _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(x4+xo+32)))), ones));
                    a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(x5+xo))), _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(x5+xo+32)))), ones));
                    a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(x6+xo))), _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(x6+xo+32)))), ones));
                    a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(x7+xo))), _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(x7+xo+32)))), ones));
                }
                __m128 wsc = _mm_set1_ps(_cvtsh_ss(*(const uint16_t *)pa) * lsc);
                __m128i d0 = tsum4_i32_256(a0, a1, a2, a3), d1 = tsum4_i32_256(a4, a5, a6, a7);
                __m128i b0 = _mm_slli_epi32(_mm_loadu_si128((const __m128i *)(xsum_t8 + b * 8)), 5);
                __m128i b1 = _mm_slli_epi32(_mm_loadu_si128((const __m128i *)(xsum_t8 + b * 8 + 4)), 5);
                acc0 = _mm_fmadd_ps(_mm_mul_ps(wsc, _mm_loadu_ps(xsc_t8 + b * 8)), _mm_cvtepi32_ps(_mm_sub_epi32(d0, b0)), acc0);
                acc1 = _mm_fmadd_ps(_mm_mul_ps(wsc, _mm_loadu_ps(xsc_t8 + b * 8 + 4)), _mm_cvtepi32_ps(_mm_sub_epi32(d1, b1)), acc1);
            }
            float t0[4], t1[4]; _mm_storeu_ps(t0, acc0); _mm_storeu_ps(t1, acc1);
            y_k[0][r]=t0[0]; y_k[1][r]=t0[1]; y_k[2][r]=t0[2]; y_k[3][r]=t0[3];
            y_k[4][r]=t1[0]; y_k[5][r]=t1[1]; y_k[6][r]=t1[2]; y_k[7][r]=t1[3];
        }
        return;
    }
    // K = 5..7 (prefill / wide MTP verify): register-shared vpshufb decode across all K tokens!
    for (; r < out_rows; r++) {
        const uint8_t *row = W + r * rb;
        if (r + 1 < out_rows) _mm_prefetch((const char *)(row + rb), _MM_HINT_T0);
        __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
        for (size_t b = 0; b < n_blk; b++) {
            const uint8_t *pa = row + b * QMXY_NVQ2F68_BYTES;
            if (b + 2 < n_blk) _mm_prefetch((const char *)(pa + 2 * QMXY_NVQ2F68_BYTES), _MM_HINT_T0);
            uint16_t ma = *(const uint16_t *)(pa + 2);
            const uint8_t *ca = pa + 4;
            __m256i a0=_mm256_setzero_si256(), a1=_mm256_setzero_si256(), a2=_mm256_setzero_si256(), a3=_mm256_setzero_si256();
            __m256i a4=_mm256_setzero_si256(), a5=_mm256_setzero_si256(), a6=_mm256_setzero_si256(), a7=_mm256_setzero_si256();
            for (int g = 0; g < 4; g++) {
                int ia = (ma >> (g * 4)) & 0x0F;
                __m128i c16 = _mm_loadu_si128((const __m128i *)(ca + g * 16));
                __m256i idx = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c16, 4), c16), m0f);
                __m256i w0 = _mm256_shuffle_epi8(g_nvq2f68_w0[ia], idx);
                __m256i w1 = _mm256_shuffle_epi8(g_nvq2f68_w1[ia], idx);
                size_t xo = b * 256 + (size_t)g * 64;
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(xq_k[0]+xo))), _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(xq_k[0]+xo+32)))), ones));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(xq_k[1]+xo))), _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(xq_k[1]+xo+32)))), ones));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(xq_k[2]+xo))), _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(xq_k[2]+xo+32)))), ones));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(xq_k[3]+xo))), _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(xq_k[3]+xo+32)))), ones));
                a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(xq_k[4]+xo))), _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(xq_k[4]+xo+32)))), ones));
                if (K >= 6) a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(xq_k[5]+xo))), _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(xq_k[5]+xo+32)))), ones));
                if (K >= 7) a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(xq_k[6]+xo))), _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(xq_k[6]+xo+32)))), ones));
                if (K == 8) a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(xq_k[7]+xo))), _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(xq_k[7]+xo+32)))), ones));
            }
            __m128 wsc = _mm_set1_ps(_cvtsh_ss(*(const uint16_t *)pa) * lsc);
            __m128i d0 = tsum4_i32_256(a0, a1, a2, a3), d1 = tsum4_i32_256(a4, a5, a6, a7);
            __m128i b0 = _mm_slli_epi32(_mm_loadu_si128((const __m128i *)(xsum_t8 + b * 8)), 5);
            __m128i b1 = _mm_slli_epi32(_mm_loadu_si128((const __m128i *)(xsum_t8 + b * 8 + 4)), 5);
            acc0 = _mm_fmadd_ps(_mm_mul_ps(wsc, _mm_loadu_ps(xsc_t8 + b * 8)), _mm_cvtepi32_ps(_mm_sub_epi32(d0, b0)), acc0);
            acc1 = _mm_fmadd_ps(_mm_mul_ps(wsc, _mm_loadu_ps(xsc_t8 + b * 8 + 4)), _mm_cvtepi32_ps(_mm_sub_epi32(d1, b1)), acc1);
        }
        float t0[4], t1[4]; _mm_storeu_ps(t0, acc0); _mm_storeu_ps(t1, acc1);
        for (int t = 0; t < 4; t++) y_k[t][r] = t0[t];
        for (int t = 4; t < K; t++) y_k[t][r] = t1[t - 4];
    }
}

void qmxy_q4_256_matvec_preq_mt(const uint8_t *W, size_t out_rows, size_t cols,
                                const int8_t *x_q, const float *x_sc256, const int32_t *x_sum256, float *y_out, int num_threads) {
    q4_256_ctx_t ctx = { W, out_rows, cols, x_q, x_sc256, x_sum256, y_out };
    qmxy_parallel_run((out_rows < 64) ? 1 : num_threads, q4_256_slice_fn, &ctx);
}
void qmxy_q4_256_matvec_mt(const uint8_t *W, size_t out_rows, size_t cols,
                           const float *x_rot, float *y_out, int num_threads) {
    QMXY_ALIGN(32) int8_t xq[32768]; QMXY_ALIGN(32) float xsc[128]; QMXY_ALIGN(32) int32_t xsum[128];
    qmxy_quantize_x_q4_256(x_rot, cols, xq, xsc, xsum);
    qmxy_q4_256_matvec_preq_mt(W, out_rows, cols, xq, xsc, xsum, y_out, num_threads);
}
typedef struct { const qmxy_q4_proj_t *projs; int n_projs; size_t total_rows, cols; const int8_t *xq; const float *xsc; const int32_t *xsum; } q4_256_grp_ctx_t;
static void q4_256_grp_slice_fn(int tid, int nt, void *v) {
    const q4_256_grp_ctx_t *c = (const q4_256_grp_ctx_t *)v;
    size_t ch = ((c->total_rows + (size_t)nt - 1) / (size_t)nt + 3) & ~(size_t)3;
    size_t g0 = (size_t)tid * ch, g1 = g0 + ch; if (g1 > c->total_rows) g1 = c->total_rows;
    size_t base = 0;
    for (int p = 0; p < c->n_projs; p++) {
        size_t pe = base + c->projs[p].out_rows;
        size_t lo = (g0 > base) ? g0 : base, hi = (g1 < pe) ? g1 : pe;
        if (lo < hi) q4_256_matvec_4row(c->projs[p].W, lo - base, hi - base, c->cols, c->xq, c->xsc, c->xsum, c->projs[p].y_out);
        base = pe;
    }
}
void qmxy_q4_256_matvec_group_mt(const qmxy_q4_proj_t *projs, int n_projs, size_t cols,
                                 const int8_t *x_q, const float *x_sc256, const int32_t *x_sum256, int num_threads) {
    size_t tot = 0; for (int p = 0; p < n_projs; p++) tot += projs[p].out_rows;
    q4_256_grp_ctx_t ctx = { projs, n_projs, tot, cols, x_q, x_sc256, x_sum256 };
    qmxy_parallel_run((tot < 64) ? 1 : num_threads, q4_256_grp_slice_fn, &ctx);
}
typedef struct { const uint8_t *W; size_t rows, cols; int K; const int8_t *const *xq_k; const float *xsc_t8; const int32_t *xsum_t8; float *const *y_k; } q4_256_b_ctx_t;
static void q4_256_b_slice_fn(int tid, int nt, void *v) {
    const q4_256_b_ctx_t *c = (const q4_256_b_ctx_t *)v;
    size_t ch = ((c->rows + (size_t)nt - 1) / (size_t)nt + 3) & ~(size_t)3;
    size_t r0 = (size_t)tid * ch; if (r0 >= c->rows) return;
    size_t r1 = r0 + ch; if (r1 > c->rows) r1 = c->rows;
    q4_256_batch_rows(c->W, r0, r1, c->cols, c->K, c->xq_k, c->xsc_t8, c->xsum_t8, c->y_k);
}
void qmxy_q4_256_matvec_batch_mt(const uint8_t *W, size_t out_rows, size_t cols, int K,
                                 const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                                 float *const *y_k, int num_threads) {
    if (K <= 1) {
        float xs[128]; int32_t xm[128];
        for (size_t b = 0; b < cols / 256; b++) { xs[b] = xsc_t8[b * 8]; xm[b] = xsum_t8[b * 8]; }
        qmxy_q4_256_matvec_preq_mt(W, out_rows, cols, xq_k[0], xs, xm, y_k[0], num_threads);
        return;
    }
    if (K > 8) K = 8;
    q4_256_b_ctx_t ctx = { W, out_rows, cols, K, xq_k, xsc_t8, xsum_t8, y_k };
    qmxy_parallel_run((out_rows < 64) ? 1 : num_threads, q4_256_b_slice_fn, &ctx);
}
typedef struct { const qmxy_q4_proj_t *projs; int n_projs; size_t total_rows, cols; int K; const int8_t *const *xq_k; const float *xsc_t8; const int32_t *xsum_t8; float *const *y_all_k; } q4_256_gb_ctx_t;
static void q4_256_gb_slice_fn(int tid, int nt, void *v) {
    const q4_256_gb_ctx_t *c = (const q4_256_gb_ctx_t *)v;
    size_t ch = ((c->total_rows + (size_t)nt - 1) / (size_t)nt + 3) & ~(size_t)3;
    size_t g0 = (size_t)tid * ch, g1 = g0 + ch; if (g1 > c->total_rows) g1 = c->total_rows;
    size_t base = 0;
    for (int p = 0; p < c->n_projs; p++) {
        size_t pe = base + c->projs[p].out_rows;
        size_t lo = (g0 > base) ? g0 : base, hi = (g1 < pe) ? g1 : pe;
        if (lo < hi) {
            q4_256_batch_rows(c->projs[p].W, lo - base, hi - base, c->cols, c->K, c->xq_k, c->xsc_t8, c->xsum_t8, c->y_all_k + p * 8);
        }
        base = pe;
    }
}
void qmxy_q4_256_matvec_group_batch_mt(const qmxy_q4_proj_t *projs, int n_projs, size_t cols, int K,
                                       const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                                       float *const *y_all_k, int num_threads) {
    size_t tot = 0; for (int p = 0; p < n_projs; p++) tot += projs[p].out_rows;
    q4_256_gb_ctx_t ctx = { projs, n_projs, tot, cols, K, xq_k, xsc_t8, xsum_t8, y_all_k };
    qmxy_parallel_run((tot < 64) ? 1 : num_threads, q4_256_gb_slice_fn, &ctx);
}

/* Loop-flipped Q4_256 GEMM for LMSP prefill: unpacks each weight row ONCE into L1d,
 * then sweeps all T tokens in 8-token groups -> exact bit-for-bit parity with K=8 batch! */
static void q4_256_gemm_rows(const uint8_t *W, size_t r0, size_t r1, size_t cols, int T,
                             const int8_t *xq_flat, const float *xsc_flat, const int32_t *xsum_flat,
                             float *y_flat, size_t y_stride, int t_begin, int t_end) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    const size_t n_blk = cols / 256, row_b = n_blk * QMXY_Q4_256_BYTES;
    QMXY_ALIGN(32) uint8_t wu0_row[8192];
    QMXY_ALIGN(32) uint8_t wu1_row[8192];
    QMXY_ALIGN(32) uint8_t wu2_row[8192];
    float wsc0_row[32], wsc1_row[32], wsc2_row[32];
    (void)T;
    size_t r = r0;
    /* 3-row x 4-token register-blocked microkernel (12 YMM accumulators, zero spills, 33% fewer xq loads!) */
    for (; r + 2 < r1; r += 3) {
        const uint8_t *row0 = W + r * row_b, *row1 = row0 + row_b, *row2 = row1 + row_b;
        for (size_t b = 0; b < n_blk; b++) {
            const uint8_t *bp0 = row0 + b * QMXY_Q4_256_BYTES;
            const uint8_t *bp1 = row1 + b * QMXY_Q4_256_BYTES;
            const uint8_t *bp2 = row2 + b * QMXY_Q4_256_BYTES;
            for (int k = 0; k < 8; k++) {
                __m128i pk0 = _mm_loadu_si128((const __m128i *)(bp0 + k * 16));
                __m128i pk1 = _mm_loadu_si128((const __m128i *)(bp1 + k * 16));
                __m128i pk2 = _mm_loadu_si128((const __m128i *)(bp2 + k * 16));
                _mm256_store_si256((__m256i *)(wu0_row + b * 256 + k * 32),
                                   _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk0, 4), m0f), _mm_and_si128(pk0, m0f)));
                _mm256_store_si256((__m256i *)(wu1_row + b * 256 + k * 32),
                                   _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk1, 4), m0f), _mm_and_si128(pk1, m0f)));
                _mm256_store_si256((__m256i *)(wu2_row + b * 256 + k * 32),
                                   _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk2, 4), m0f), _mm_and_si128(pk2, m0f)));
            }
            wsc0_row[b] = _cvtsh_ss(*(const uint16_t *)(bp0 + 128));
            wsc1_row[b] = _cvtsh_ss(*(const uint16_t *)(bp1 + 128));
            wsc2_row[b] = _cvtsh_ss(*(const uint16_t *)(bp2 + 128));
        }
        for (int t0 = t_begin; t0 < t_end; t0 += 4) {
            int tk = (t_end - t0 >= 4) ? 4 : (t_end - t0);
            if (tk == 4) {
                const int8_t *xp0 = xq_flat + (size_t)(t0 + 0) * cols;
                const int8_t *xp1 = xq_flat + (size_t)(t0 + 1) * cols;
                const int8_t *xp2 = xq_flat + (size_t)(t0 + 2) * cols;
                const int8_t *xp3 = xq_flat + (size_t)(t0 + 3) * cols;
                __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps(), acc2 = _mm_setzero_ps();
                for (size_t b = 0; b < n_blk; b++) {
                    const uint8_t *ub0 = wu0_row + b * 256, *ub1 = wu1_row + b * 256, *ub2 = wu2_row + b * 256;
                    size_t bo = b * 256;
                    __m256i a00=_mm256_setzero_si256(), a01=_mm256_setzero_si256(), a02=_mm256_setzero_si256(), a03=_mm256_setzero_si256();
                    __m256i a10=_mm256_setzero_si256(), a11=_mm256_setzero_si256(), a12=_mm256_setzero_si256(), a13=_mm256_setzero_si256();
                    __m256i a20=_mm256_setzero_si256(), a21=_mm256_setzero_si256(), a22=_mm256_setzero_si256(), a23=_mm256_setzero_si256();
                    for (int k = 0; k < 8; k++) {
                        size_t xo = bo + (size_t)k * 32;
                        __m256i w0 = _mm256_load_si256((const __m256i *)(ub0 + k * 32));
                        __m256i w1 = _mm256_load_si256((const __m256i *)(ub1 + k * 32));
                        __m256i w2 = _mm256_load_si256((const __m256i *)(ub2 + k * 32));
                        __m256i x = _mm256_loadu_si256((const __m256i *)(xp0 + xo));
                        a00 = _mm256_add_epi16(a00, _mm256_maddubs_epi16(w0, x));
                        a10 = _mm256_add_epi16(a10, _mm256_maddubs_epi16(w1, x));
                        a20 = _mm256_add_epi16(a20, _mm256_maddubs_epi16(w2, x));
                        x = _mm256_loadu_si256((const __m256i *)(xp1 + xo));
                        a01 = _mm256_add_epi16(a01, _mm256_maddubs_epi16(w0, x));
                        a11 = _mm256_add_epi16(a11, _mm256_maddubs_epi16(w1, x));
                        a21 = _mm256_add_epi16(a21, _mm256_maddubs_epi16(w2, x));
                        x = _mm256_loadu_si256((const __m256i *)(xp2 + xo));
                        a02 = _mm256_add_epi16(a02, _mm256_maddubs_epi16(w0, x));
                        a12 = _mm256_add_epi16(a12, _mm256_maddubs_epi16(w1, x));
                        a22 = _mm256_add_epi16(a22, _mm256_maddubs_epi16(w2, x));
                        x = _mm256_loadu_si256((const __m256i *)(xp3 + xo));
                        a03 = _mm256_add_epi16(a03, _mm256_maddubs_epi16(w0, x));
                        a13 = _mm256_add_epi16(a13, _mm256_maddubs_epi16(w1, x));
                        a23 = _mm256_add_epi16(a23, _mm256_maddubs_epi16(w2, x));
                    }
                    __m128i d0 = tsum4_i32_256(_mm256_madd_epi16(a00, ones), _mm256_madd_epi16(a01, ones), _mm256_madd_epi16(a02, ones), _mm256_madd_epi16(a03, ones));
                    __m128i d1 = tsum4_i32_256(_mm256_madd_epi16(a10, ones), _mm256_madd_epi16(a11, ones), _mm256_madd_epi16(a12, ones), _mm256_madd_epi16(a13, ones));
                    __m128i d2 = tsum4_i32_256(_mm256_madd_epi16(a20, ones), _mm256_madd_epi16(a21, ones), _mm256_madd_epi16(a22, ones), _mm256_madd_epi16(a23, ones));
                    __m128 xs = _mm_setr_ps(xsc_flat[(size_t)(t0+0)*n_blk+b], xsc_flat[(size_t)(t0+1)*n_blk+b], xsc_flat[(size_t)(t0+2)*n_blk+b], xsc_flat[(size_t)(t0+3)*n_blk+b]);
                    __m128i xm8 = _mm_slli_epi32(_mm_setr_epi32(xsum_flat[(size_t)(t0+0)*n_blk+b], xsum_flat[(size_t)(t0+1)*n_blk+b], xsum_flat[(size_t)(t0+2)*n_blk+b], xsum_flat[(size_t)(t0+3)*n_blk+b]), 3);
                    acc0 = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(wsc0_row[b]), xs), _mm_cvtepi32_ps(_mm_sub_epi32(d0, xm8)), acc0);
                    acc1 = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(wsc1_row[b]), xs), _mm_cvtepi32_ps(_mm_sub_epi32(d1, xm8)), acc1);
                    acc2 = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(wsc2_row[b]), xs), _mm_cvtepi32_ps(_mm_sub_epi32(d2, xm8)), acc2);
                }
                float o0[4], o1[4], o2[4]; _mm_storeu_ps(o0, acc0); _mm_storeu_ps(o1, acc1); _mm_storeu_ps(o2, acc2);
                for (int m = 0; m < 4; m++) {
                    y_flat[(size_t)(t0 + m) * y_stride + r]     = o0[m];
                    y_flat[(size_t)(t0 + m) * y_stride + r + 1] = o1[m];
                    y_flat[(size_t)(t0 + m) * y_stride + r + 2] = o2[m];
                }
            } else {
                for (int m = 0; m < tk; m++) {
                    const int8_t *xpm = xq_flat + (size_t)(t0 + m) * cols;
                    float ac0 = 0.0f, ac1 = 0.0f, ac2 = 0.0f;
                    for (size_t b = 0; b < n_blk; b++) {
                        const uint8_t *ub0 = wu0_row + b * 256, *ub1 = wu1_row + b * 256, *ub2 = wu2_row + b * 256;
                        size_t bo = b * 256;
                        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256(), s2 = _mm256_setzero_si256();
                        for (int k = 0; k < 8; k++) {
                            __m256i x = _mm256_loadu_si256((const __m256i *)(xpm + bo + (size_t)k * 32));
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(ub0 + k * 32)), x));
                            s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(ub1 + k * 32)), x));
                            s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(ub2 + k * 32)), x));
                        }
                        int32_t xb = xsum_flat[(size_t)(t0 + m) * n_blk + b] << 3;
                        float xsc = xsc_flat[(size_t)(t0 + m) * n_blk + b];
                        ac0 = fmaf(wsc0_row[b] * xsc, (float)(hsum_epi32_256(_mm256_madd_epi16(s0, ones)) - xb), ac0);
                        ac1 = fmaf(wsc1_row[b] * xsc, (float)(hsum_epi32_256(_mm256_madd_epi16(s1, ones)) - xb), ac1);
                        ac2 = fmaf(wsc2_row[b] * xsc, (float)(hsum_epi32_256(_mm256_madd_epi16(s2, ones)) - xb), ac2);
                    }
                    y_flat[(size_t)(t0 + m) * y_stride + r]     = ac0;
                    y_flat[(size_t)(t0 + m) * y_stride + r + 1] = ac1;
                    y_flat[(size_t)(t0 + m) * y_stride + r + 2] = ac2;
                }
            }
        }
    }
    /* Remainder 2-row x 4-token */
    for (; r + 1 < r1; r += 2) {
        const uint8_t *row0 = W + r * row_b, *row1 = row0 + row_b;
        for (size_t b = 0; b < n_blk; b++) {
            const uint8_t *bp0 = row0 + b * QMXY_Q4_256_BYTES;
            const uint8_t *bp1 = row1 + b * QMXY_Q4_256_BYTES;
            for (int k = 0; k < 8; k++) {
                __m128i pk0 = _mm_loadu_si128((const __m128i *)(bp0 + k * 16));
                __m128i pk1 = _mm_loadu_si128((const __m128i *)(bp1 + k * 16));
                _mm256_store_si256((__m256i *)(wu0_row + b * 256 + k * 32),
                                   _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk0, 4), m0f), _mm_and_si128(pk0, m0f)));
                _mm256_store_si256((__m256i *)(wu1_row + b * 256 + k * 32),
                                   _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk1, 4), m0f), _mm_and_si128(pk1, m0f)));
            }
            wsc0_row[b] = _cvtsh_ss(*(const uint16_t *)(bp0 + 128));
            wsc1_row[b] = _cvtsh_ss(*(const uint16_t *)(bp1 + 128));
        }
        for (int t0 = t_begin; t0 < t_end; t0 += 4) {
            int tk = (t_end - t0 >= 4) ? 4 : (t_end - t0);
            if (tk == 4) {
                const int8_t *xp0 = xq_flat + (size_t)(t0 + 0) * cols;
                const int8_t *xp1 = xq_flat + (size_t)(t0 + 1) * cols;
                const int8_t *xp2 = xq_flat + (size_t)(t0 + 2) * cols;
                const int8_t *xp3 = xq_flat + (size_t)(t0 + 3) * cols;
                __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
                for (size_t b = 0; b < n_blk; b++) {
                    const uint8_t *ub0 = wu0_row + b * 256, *ub1 = wu1_row + b * 256;
                    size_t bo = b * 256;
                    __m256i a00=_mm256_setzero_si256(), a01=_mm256_setzero_si256(), a02=_mm256_setzero_si256(), a03=_mm256_setzero_si256();
                    __m256i a10=_mm256_setzero_si256(), a11=_mm256_setzero_si256(), a12=_mm256_setzero_si256(), a13=_mm256_setzero_si256();
                    for (int k = 0; k < 8; k++) {
                        size_t xo = bo + (size_t)k * 32;
                        __m256i w0 = _mm256_load_si256((const __m256i *)(ub0 + k * 32));
                        __m256i w1 = _mm256_load_si256((const __m256i *)(ub1 + k * 32));
                        __m256i x0 = _mm256_loadu_si256((const __m256i *)(xp0 + xo));
                        __m256i x1 = _mm256_loadu_si256((const __m256i *)(xp1 + xo));
                        __m256i x2 = _mm256_loadu_si256((const __m256i *)(xp2 + xo));
                        __m256i x3 = _mm256_loadu_si256((const __m256i *)(xp3 + xo));
                        a00 = _mm256_add_epi16(a00, _mm256_maddubs_epi16(w0, x0));
                        a10 = _mm256_add_epi16(a10, _mm256_maddubs_epi16(w1, x0));
                        a01 = _mm256_add_epi16(a01, _mm256_maddubs_epi16(w0, x1));
                        a11 = _mm256_add_epi16(a11, _mm256_maddubs_epi16(w1, x1));
                        a02 = _mm256_add_epi16(a02, _mm256_maddubs_epi16(w0, x2));
                        a12 = _mm256_add_epi16(a12, _mm256_maddubs_epi16(w1, x2));
                        a03 = _mm256_add_epi16(a03, _mm256_maddubs_epi16(w0, x3));
                        a13 = _mm256_add_epi16(a13, _mm256_maddubs_epi16(w1, x3));
                    }
                    __m128i d0 = tsum4_i32_256(_mm256_madd_epi16(a00, ones), _mm256_madd_epi16(a01, ones), _mm256_madd_epi16(a02, ones), _mm256_madd_epi16(a03, ones));
                    __m128i d1 = tsum4_i32_256(_mm256_madd_epi16(a10, ones), _mm256_madd_epi16(a11, ones), _mm256_madd_epi16(a12, ones), _mm256_madd_epi16(a13, ones));
                    __m128 xs = _mm_setr_ps(xsc_flat[(size_t)(t0+0)*n_blk+b], xsc_flat[(size_t)(t0+1)*n_blk+b], xsc_flat[(size_t)(t0+2)*n_blk+b], xsc_flat[(size_t)(t0+3)*n_blk+b]);
                    __m128i xm8 = _mm_slli_epi32(_mm_setr_epi32(xsum_flat[(size_t)(t0+0)*n_blk+b], xsum_flat[(size_t)(t0+1)*n_blk+b], xsum_flat[(size_t)(t0+2)*n_blk+b], xsum_flat[(size_t)(t0+3)*n_blk+b]), 3);
                    acc0 = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(wsc0_row[b]), xs), _mm_cvtepi32_ps(_mm_sub_epi32(d0, xm8)), acc0);
                    acc1 = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(wsc1_row[b]), xs), _mm_cvtepi32_ps(_mm_sub_epi32(d1, xm8)), acc1);
                }
                float o0[4], o1[4]; _mm_storeu_ps(o0, acc0); _mm_storeu_ps(o1, acc1);
                for (int m = 0; m < 4; m++) {
                    y_flat[(size_t)(t0 + m) * y_stride + r]     = o0[m];
                    y_flat[(size_t)(t0 + m) * y_stride + r + 1] = o1[m];
                }
            } else {
                for (int m = 0; m < tk; m++) {
                    const int8_t *xpm = xq_flat + (size_t)(t0 + m) * cols;
                    float ac0 = 0.0f, ac1 = 0.0f;
                    for (size_t b = 0; b < n_blk; b++) {
                        const uint8_t *ub0 = wu0_row + b * 256, *ub1 = wu1_row + b * 256;
                        size_t bo = b * 256;
                        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
                        for (int k = 0; k < 8; k++) {
                            __m256i x = _mm256_loadu_si256((const __m256i *)(xpm + bo + (size_t)k * 32));
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(ub0 + k * 32)), x));
                            s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(ub1 + k * 32)), x));
                        }
                        int32_t xb = xsum_flat[(size_t)(t0 + m) * n_blk + b] << 3;
                        float xsc = xsc_flat[(size_t)(t0 + m) * n_blk + b];
                        ac0 = fmaf(wsc0_row[b] * xsc, (float)(hsum_epi32_256(_mm256_madd_epi16(s0, ones)) - xb), ac0);
                        ac1 = fmaf(wsc1_row[b] * xsc, (float)(hsum_epi32_256(_mm256_madd_epi16(s1, ones)) - xb), ac1);
                    }
                    y_flat[(size_t)(t0 + m) * y_stride + r]     = ac0;
                    y_flat[(size_t)(t0 + m) * y_stride + r + 1] = ac1;
                }
            }
        }
    }
    for (; r < r1; r++) {
        const uint8_t *row = W + r * row_b;
        for (size_t b = 0; b < n_blk; b++) {
            const uint8_t *bp = row + b * QMXY_Q4_256_BYTES;
            for (int k = 0; k < 8; k++) {
                __m128i pk = _mm_loadu_si128((const __m128i *)(bp + k * 16));
                _mm256_store_si256((__m256i *)(wu0_row + b * 256 + k * 32),
                                   _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk, 4), m0f), _mm_and_si128(pk, m0f)));
            }
            wsc0_row[b] = _cvtsh_ss(*(const uint16_t *)(bp + 128));
        }
        for (int t0 = t_begin; t0 < t_end; t0++) {
            const int8_t *xpm = xq_flat + (size_t)t0 * cols;
            float acc = 0.0f;
            for (size_t b = 0; b < n_blk; b++) {
                const uint8_t *ub0 = wu0_row + b * 256;
                size_t bo = b * 256;
                __m256i sm = _mm256_setzero_si256();
                for (int k = 0; k < 8; k++) {
                    sm = _mm256_add_epi16(sm, _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(ub0 + k * 32)),
                                                                   _mm256_loadu_si256((const __m256i *)(xpm + bo + (size_t)k * 32))));
                }
                int32_t d = hsum_epi32_256(_mm256_madd_epi16(sm, ones)) - (xsum_flat[(size_t)t0 * n_blk + b] << 3);
                acc = fmaf(wsc0_row[b] * xsc_flat[(size_t)t0 * n_blk + b], (float)d, acc);
            }
            y_flat[(size_t)t0 * y_stride + r] = acc;
        }
    }
}

typedef struct {
    const qmxy_q4_gemm_proj_t *projs;
    int n_projs, T, t_tile;
    size_t total_rows, cols;
    const int8_t *xq_flat;
    const float *xsc_flat;
    const int32_t *xsum_flat;
} q4_256_gg_ctx_t;

static void q4_256_gg_slice_fn(int tid, int nt, void *v) {
    const q4_256_gg_ctx_t *c = (const q4_256_gg_ctx_t *)v;
    size_t ch = ((c->total_rows + (size_t)nt - 1) / (size_t)nt + 3) & ~(size_t)3;
    size_t g0 = (size_t)tid * ch, g1 = g0 + ch;
    if (g0 >= c->total_rows) return;
    if (g1 > c->total_rows) g1 = c->total_rows;
    for (int tb = 0; tb < c->T; tb += c->t_tile) {
        int te = tb + c->t_tile;
        if (te > c->T) te = c->T;
        size_t base = 0;
        for (int p = 0; p < c->n_projs; p++) {
            size_t pe = base + c->projs[p].out_rows;
            size_t lo = (g0 > base) ? g0 : base, hi = (g1 < pe) ? g1 : pe;
            if (lo < hi) {
                q4_256_gemm_rows(c->projs[p].W, lo - base, hi - base, c->cols, c->T,
                                 c->xq_flat, c->xsc_flat, c->xsum_flat,
                                 c->projs[p].y_flat, c->projs[p].y_stride, tb, te);
            }
            base = pe;
        }
    }
}

void qmxy_q4_256_gemm_group_mt(const qmxy_q4_gemm_proj_t *projs, int n_projs, size_t cols, int T,
                               const int8_t *xq_flat, const float *xsc_flat, const int32_t *xsum_flat,
                               int num_threads) {
    if (T < 1 || n_projs < 1 || cols == 0 || cols > 8192) return;
    size_t tot = 0; for (int p = 0; p < n_projs; p++) tot += projs[p].out_rows;
    int t_tile = (T > 64) ? 64 : T;
    const char *env_tt = getenv("FEQ_GEMM_TILE");
    if (env_tt && env_tt[0]) {
        int tt = atoi(env_tt);
        if (tt >= 8 && tt < T) t_tile = (tt + 7) & ~7;
        else if (tt >= T || tt == 0) t_tile = T;
    }
    q4_256_gg_ctx_t ctx = { projs, n_projs, T, t_tile, tot, cols, xq_flat, xsc_flat, xsum_flat };
    qmxy_parallel_run((tot < 64) ? 1 : num_threads, q4_256_gg_slice_fn, &ctx);
}

void qmxy_q4_256_gemm_mt(const uint8_t *W, size_t out_rows, size_t cols, int T,
                         const int8_t *xq_flat, const float *xsc_flat, const int32_t *xsum_flat,
                         float *y_flat, size_t y_stride, int num_threads) {
    qmxy_q4_gemm_proj_t p = { W, out_rows, y_flat, y_stride };
    qmxy_q4_256_gemm_group_mt(&p, 1, cols, T, xq_flat, xsc_flat, xsum_flat, num_threads);
}

// ---- VQ4_256 L1d block-major ACT-LUT (32 KiB/block, zero multiplications per weight!) ----

void qmxy_vq4_build_actlut(const float *x_rot, size_t cols, const float (*lut)[4], float *act_lut) {
    size_t n_grp = cols / 4;
    for (size_t g = 0; g < n_grp; g++) {
        __m128 xg = _mm_loadu_ps(x_rot + g * 4);
        float *dst = act_lut + g * 128;
        for (int k = 0; k < 128; k += 4) {
            __m128 d0 = _mm_dp_ps(xg, _mm_loadu_ps(lut[k + 0]), 0xF1);
            __m128 d1 = _mm_dp_ps(xg, _mm_loadu_ps(lut[k + 1]), 0xF2);
            __m128 d2 = _mm_dp_ps(xg, _mm_loadu_ps(lut[k + 2]), 0xF4);
            __m128 d3 = _mm_dp_ps(xg, _mm_loadu_ps(lut[k + 3]), 0xF8);
            _mm_storeu_ps(dst + k, _mm_or_ps(_mm_or_ps(d0, d1), _mm_or_ps(d2, d3)));
        }
    }
}

static inline float vq4_lut_signed(const float *lb, uint8_t code) {
    uint32_t u;
    memcpy(&u, lb + (code & 0x7F), 4);
    u ^= ((uint32_t)(code & 0x80)) << 24;
    float f; memcpy(&f, &u, 4);
    return f;
}

typedef struct {
    const uint8_t *W;
    size_t rows, cols;
    const float *act_lut;
    float *y;
} vq4_ctx_t;

static void vq4_actlut_slice_fn(int tid, int nt, void *v) {
    const vq4_ctx_t *c = (const vq4_ctx_t *)v;
    size_t ch = (c->rows + (size_t)nt - 1) / (size_t)nt;
    size_t r0 = (size_t)tid * ch; if (r0 >= c->rows) return;
    size_t r1 = r0 + ch; if (r1 > c->rows) r1 = c->rows;
    size_t n_blk = c->cols / 256;
    size_t rb = n_blk * QMXY_VQ4_BYTES;
    for (size_t r = r0; r < r1; r++) c->y[r] = 0.0f;
    for (size_t b = 0; b < n_blk; b++) {
        const float *lb = c->act_lut + b * 64 * 128;
        size_t boff = b * QMXY_VQ4_BYTES;
        for (size_t r = r0; r < r1; r++) {
            const uint8_t *cd = c->W + r * rb + boff;
            float sc = _cvtsh_ss(*(const uint16_t *)(cd + 64));
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int g = 0; g < 64; g += 4) {
                s0 += vq4_lut_signed(lb + (g + 0) * 128, cd[g + 0]);
                s1 += vq4_lut_signed(lb + (g + 1) * 128, cd[g + 1]);
                s2 += vq4_lut_signed(lb + (g + 2) * 128, cd[g + 2]);
                s3 += vq4_lut_signed(lb + (g + 3) * 128, cd[g + 3]);
            }
            c->y[r] += sc * ((s0 + s1) + (s2 + s3));
        }
    }
}

void qmxy_vq4_matvec_actlut_1t(const uint8_t *W, size_t out_rows, size_t cols,
                               const float *act_lut, float *y_out) {
    vq4_ctx_t ctx = { W, out_rows, cols, act_lut, y_out };
    vq4_actlut_slice_fn(0, 1, &ctx);
}

void qmxy_vq4_matvec_actlut_mt(const uint8_t *W, size_t out_rows, size_t cols,
                               const float *act_lut, float *y_out, int num_threads) {
    vq4_ctx_t ctx = { W, out_rows, cols, act_lut, y_out };
    qmxy_parallel_run((out_rows < 64) ? 1 : num_threads, vq4_actlut_slice_fn, &ctx);
}

typedef struct {
    const uint8_t *W;
    size_t rows, cols;
    int K;
    const float *const *act_luts;
    float *const *y_k;
} vq4_batch_ctx_t;

static void vq4_actlut_batch_slice_fn(int tid, int nt, void *v) {
    const vq4_batch_ctx_t *c = (const vq4_batch_ctx_t *)v;
    size_t ch = (c->rows + (size_t)nt - 1) / (size_t)nt;
    size_t r0 = (size_t)tid * ch; if (r0 >= c->rows) return;
    size_t r1 = r0 + ch; if (r1 > c->rows) r1 = c->rows;
    size_t n_blk = c->cols / 256;
    size_t rb = n_blk * QMXY_VQ4_BYTES;
    int K = c->K;
    for (int t = 0; t < K; t++) memset(c->y_k[t] + r0, 0, (r1 - r0) * sizeof(float));
    for (size_t b = 0; b < n_blk; b++) {
        size_t loff = b * 64 * 128;
        size_t boff = b * QMXY_VQ4_BYTES;
        if (K == 4) {
            const float *l0 = c->act_luts[0] + loff, *l1 = c->act_luts[1] + loff;
            const float *l2 = c->act_luts[2] + loff, *l3 = c->act_luts[3] + loff;
            for (size_t r = r0; r < r1; r++) {
                const uint8_t *cd = c->W + r * rb + boff;
                float sc = _cvtsh_ss(*(const uint16_t *)(cd + 64));
                float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                for (int g = 0; g < 64; g++) {
                    uint8_t code = cd[g];
                    size_t go = (size_t)g * 128;
                    a0 += vq4_lut_signed(l0 + go, code);
                    a1 += vq4_lut_signed(l1 + go, code);
                    a2 += vq4_lut_signed(l2 + go, code);
                    a3 += vq4_lut_signed(l3 + go, code);
                }
                c->y_k[0][r] += sc * a0; c->y_k[1][r] += sc * a1;
                c->y_k[2][r] += sc * a2; c->y_k[3][r] += sc * a3;
            }
        } else {
            for (size_t r = r0; r < r1; r++) {
                const uint8_t *cd = c->W + r * rb + boff;
                float sc = _cvtsh_ss(*(const uint16_t *)(cd + 64));
                float a[4] = {0, 0, 0, 0};
                for (int g = 0; g < 64; g++) {
                    uint8_t code = cd[g];
                    size_t go = (size_t)g * 128;
                    for (int t = 0; t < K; t++) a[t] += vq4_lut_signed(c->act_luts[t] + loff + go, code);
                }
                for (int t = 0; t < K; t++) c->y_k[t][r] += sc * a[t];
            }
        }
    }
}

void qmxy_vq4_matvec_actlut_batch_mt(const uint8_t *W, size_t out_rows, size_t cols, int K,
                                     const float *const *act_luts, float *const *y_k, int num_threads) {
    if (K <= 1) { qmxy_vq4_matvec_actlut_mt(W, out_rows, cols, act_luts[0], y_k[0], num_threads); return; }
    if (K > 4) K = 4;
    vq4_batch_ctx_t ctx = { W, out_rows, cols, K, act_luts, y_k };
    qmxy_parallel_run((out_rows < 64) ? 1 : num_threads, vq4_actlut_batch_slice_fn, &ctx);
}

typedef struct { const uint16_t *W; size_t rows, cols; const float *x; float *y; } f16_ctx_t;
static void f16_slice_fn(int tid, int nt, void *v) {
    const f16_ctx_t *c = (const f16_ctx_t *)v;
    size_t ch = (c->rows + (size_t)nt - 1) / (size_t)nt;
    size_t r0 = (size_t)tid * ch; if (r0 >= c->rows) return;
    size_t r1 = r0 + ch; if (r1 > c->rows) r1 = c->rows;
    for (size_t r = r0; r < r1; r++) {
        const uint16_t *wr = c->W + r * c->cols;
        __m256 a0 = _mm256_setzero_ps();
        size_t j = 0;
        for (; j + 8 <= c->cols; j += 8) {
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wr + j))),
                                 _mm256_loadu_ps(c->x + j), a0);
        }
        float s = hsum_ps_256(a0);
        for (; j < c->cols; j++) s += _cvtsh_ss(wr[j]) * c->x[j];
        c->y[r] = s;
    }
}
void qmxy_f16_matvec_mt(const uint16_t *W, size_t out_rows, size_t cols,
                        const float *x, float *y_out, int num_threads) {
    f16_ctx_t ctx = { W, out_rows, cols, x, y_out };
    qmxy_parallel_run((out_rows < 32) ? 1 : num_threads, f16_slice_fn, &ctx);
}

typedef struct { const uint16_t *W; size_t rows, cols; int K; const float *const *x_k; float *const *y_k; } f16_b_ctx_t;
static void f16_batch_slice_fn(int tid, int nt, void *v) {
    const f16_b_ctx_t *c = (const f16_b_ctx_t *)v;
    size_t ch = (c->rows + (size_t)nt - 1) / (size_t)nt;
    size_t r0 = (size_t)tid * ch; if (r0 >= c->rows) return;
    size_t r1 = r0 + ch; if (r1 > c->rows) r1 = c->rows;
    int K = c->K;
    for (size_t r = r0; r < r1; r++) {
        const uint16_t *wr = c->W + r * c->cols;
        __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps(), a2=_mm256_setzero_ps(), a3=_mm256_setzero_ps();
        __m256 a4=_mm256_setzero_ps(), a5=_mm256_setzero_ps(), a6=_mm256_setzero_ps(), a7=_mm256_setzero_ps();
        size_t j = 0;
        for (; j + 8 <= c->cols; j += 8) {
            __m256 wv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wr + j)));
            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(c->x_k[0] + j), a0);
            if (K >= 2) a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(c->x_k[1] + j), a1);
            if (K >= 3) a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(c->x_k[2] + j), a2);
            if (K >= 4) a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(c->x_k[3] + j), a3);
            if (K >= 5) a4 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(c->x_k[4] + j), a4);
            if (K >= 6) a5 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(c->x_k[5] + j), a5);
            if (K >= 7) a6 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(c->x_k[6] + j), a6);
            if (K == 8) a7 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(c->x_k[7] + j), a7);
        }
        c->y_k[0][r] = hsum_ps_256(a0);
        if (K >= 2) c->y_k[1][r] = hsum_ps_256(a1);
        if (K >= 3) c->y_k[2][r] = hsum_ps_256(a2);
        if (K >= 4) c->y_k[3][r] = hsum_ps_256(a3);
        if (K >= 5) c->y_k[4][r] = hsum_ps_256(a4);
        if (K >= 6) c->y_k[5][r] = hsum_ps_256(a5);
        if (K >= 7) c->y_k[6][r] = hsum_ps_256(a6);
        if (K == 8) c->y_k[7][r] = hsum_ps_256(a7);
        for (; j < c->cols; j++) {
            float wf = _cvtsh_ss(wr[j]);
            for (int t = 0; t < K; t++) c->y_k[t][r] += wf * c->x_k[t][j];
        }
    }
}
void qmxy_f16_matvec_batch_mt(const uint16_t *W, size_t out_rows, size_t cols, int K,
                              const float *const *x_k, float *const *y_k, int num_threads) {
    if (K <= 1) { qmxy_f16_matvec_mt(W, out_rows, cols, x_k[0], y_k[0], num_threads); return; }
    if (K > 8) K = 8;
    f16_b_ctx_t ctx = { W, out_rows, cols, K, x_k, y_k };
    qmxy_parallel_run((out_rows < 32) ? 1 : num_threads, f16_batch_slice_fn, &ctx);
}

typedef struct {
    const uint16_t *W;
    size_t rows, cols, x_stride, y_stride;
    int T;
    const float *x_flat;
    float *y_flat;
} f16_gemm_ctx_t;

static void f16_gemm_slice_fn(int tid, int nt, void *v) {
    const f16_gemm_ctx_t *c = (const f16_gemm_ctx_t *)v;
    size_t ch = (c->rows + (size_t)nt - 1) / (size_t)nt;
    size_t r0 = (size_t)tid * ch; if (r0 >= c->rows) return;
    size_t r1 = r0 + ch; if (r1 > c->rows) r1 = c->rows;
    QMXY_ALIGN(32) float wf[8192];
    for (size_t r = r0; r < r1; r++) {
        const uint16_t *wr = c->W + r * c->cols;
        size_t j = 0;
        for (; j + 8 <= c->cols; j += 8) {
            _mm256_store_ps(wf + j, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wr + j))));
        }
        for (; j < c->cols; j++) wf[j] = _cvtsh_ss(wr[j]);
        for (int t0 = 0; t0 < c->T; t0 += 8) {
            int tk = (c->T - t0 >= 8) ? 8 : (c->T - t0);
            if (tk == 8) {
                const float *x0 = c->x_flat + (size_t)(t0 + 0) * c->x_stride;
                const float *x1 = c->x_flat + (size_t)(t0 + 1) * c->x_stride;
                const float *x2 = c->x_flat + (size_t)(t0 + 2) * c->x_stride;
                const float *x3 = c->x_flat + (size_t)(t0 + 3) * c->x_stride;
                const float *x4 = c->x_flat + (size_t)(t0 + 4) * c->x_stride;
                const float *x5 = c->x_flat + (size_t)(t0 + 5) * c->x_stride;
                const float *x6 = c->x_flat + (size_t)(t0 + 6) * c->x_stride;
                const float *x7 = c->x_flat + (size_t)(t0 + 7) * c->x_stride;
                __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps(), a2=_mm256_setzero_ps(), a3=_mm256_setzero_ps();
                __m256 a4=_mm256_setzero_ps(), a5=_mm256_setzero_ps(), a6=_mm256_setzero_ps(), a7=_mm256_setzero_ps();
                j = 0;
                for (; j + 8 <= c->cols; j += 8) {
                    __m256 wv = _mm256_load_ps(wf + j);
                    a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + j), a0);
                    a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + j), a1);
                    a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + j), a2);
                    a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + j), a3);
                    a4 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x4 + j), a4);
                    a5 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x5 + j), a5);
                    a6 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x6 + j), a6);
                    a7 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x7 + j), a7);
                }
                float yv[8] = { hsum_ps_256(a0), hsum_ps_256(a1), hsum_ps_256(a2), hsum_ps_256(a3),
                                hsum_ps_256(a4), hsum_ps_256(a5), hsum_ps_256(a6), hsum_ps_256(a7) };
                for (; j < c->cols; j++) {
                    float w = wf[j];
                    for (int m = 0; m < 8; m++) yv[m] += w * c->x_flat[(size_t)(t0 + m) * c->x_stride + j];
                }
                for (int m = 0; m < 8; m++) c->y_flat[(size_t)(t0 + m) * c->y_stride + r] = yv[m];
            } else {
                for (int m = 0; m < tk; m++) {
                    const float *xm = c->x_flat + (size_t)(t0 + m) * c->x_stride;
                    __m256 a0 = _mm256_setzero_ps();
                    j = 0;
                    for (; j + 8 <= c->cols; j += 8) a0 = _mm256_fmadd_ps(_mm256_load_ps(wf + j), _mm256_loadu_ps(xm + j), a0);
                    float s = hsum_ps_256(a0);
                    for (; j < c->cols; j++) s += wf[j] * xm[j];
                    c->y_flat[(size_t)(t0 + m) * c->y_stride + r] = s;
                }
            }
        }
    }
}

void qmxy_f16_gemm_mt(const uint16_t *W, size_t out_rows, size_t cols, int T,
                      const float *x_flat, size_t x_stride, float *y_flat, size_t y_stride, int num_threads) {
    if (T < 1 || cols == 0 || cols > 8192) return;
    f16_gemm_ctx_t ctx = { W, out_rows, cols, x_stride, y_stride, T, x_flat, y_flat };
    qmxy_parallel_run((out_rows < 32) ? 1 : num_threads, f16_gemm_slice_fn, &ctx);
}

static inline void unpack8_11bit(const uint8_t in[11], uint32_t idx[8]) {
    uint64_t lo; memcpy(&lo, in, 8);
    uint32_t hi = (uint32_t)in[8] | ((uint32_t)in[9] << 8) | ((uint32_t)in[10] << 16);
    idx[0] = (uint32_t)(lo & 0x7FFULL);
    idx[1] = (uint32_t)((lo >> 11) & 0x7FFULL);
    idx[2] = (uint32_t)((lo >> 22) & 0x7FFULL);
    idx[3] = (uint32_t)((lo >> 33) & 0x7FFULL);
    idx[4] = (uint32_t)((lo >> 44) & 0x7FFULL);
    idx[5] = (uint32_t)(((lo >> 55) | ((uint64_t)hi << 9)) & 0x7FFULL);
    idx[6] = (hi >> 2) & 0x7FFU;
    idx[7] = (hi >> 13) & 0x7FFU;
}

float qmxy_rvq92_dot_row(const uint8_t *row, size_t cols, const float (*cb)[8], const float *x_rot) {
    size_t n_blk = cols / 256;
    float acc = 0.0f;
    for (size_t b = 0; b < n_blk; b++) {
        const uint8_t *g = row + b * QMXY_RVQ92_BYTES;
        float s1 = _cvtsh_ss(*(const uint16_t *)g);
        float s2 = _cvtsh_ss(*(const uint16_t *)(g + 2));
        __m256 a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps();
        const uint8_t *p1 = g + 4, *p2 = g + 48;
        for (int c = 0; c < 4; c++) {
            uint32_t i1[8], i2[8];
            unpack8_11bit(p1 + c * 11, i1);
            unpack8_11bit(p2 + c * 11, i2);
            const float *xc = x_rot + b * 256 + c * 64;
            for (int k = 0; k < 8; k++) {
                __m256 xv = _mm256_loadu_ps(xc + k * 8);
                a1 = _mm256_fmadd_ps(_mm256_load_ps(cb[i1[k]]), xv, a1);
                a2 = _mm256_fmadd_ps(_mm256_load_ps(cb[i2[k]]), xv, a2);
            }
        }
        acc += hsum_ps_256(_mm256_fmadd_ps(_mm256_set1_ps(s1), a1, _mm256_mul_ps(_mm256_set1_ps(s2), a2)));
    }
    return acc;
}

static void rvq_slice_fn(int tid, int nt, void *v) {
    const q4_ctx_t *c = (const q4_ctx_t *)v;
    size_t ch = (c->rows + (size_t)nt - 1) / (size_t)nt;
    size_t r0 = (size_t)tid * ch; if (r0 >= c->rows) return;
    size_t r1 = r0 + ch; if (r1 > c->rows) r1 = c->rows;
    size_t row_b = (c->cols / 256) * QMXY_RVQ92_BYTES;
    for (size_t r = r0; r < r1; r++) c->y[r] = qmxy_rvq92_dot_row(c->W + r * row_b, c->cols, c->cb, c->xrot);
}

void qmxy_rvq92_matvec_mt(const uint8_t *W, size_t out_rows, size_t cols,
                          const float (*cb)[8], const float *x_rot, float *y_out, int num_threads) {
    q4_ctx_t ctx = { W, out_rows, cols, NULL, NULL, NULL, x_rot, cb, y_out };
    qmxy_parallel_run((out_rows < 64) ? 1 : num_threads, rvq_slice_fn, &ctx);
}

// ---- Antipodal Dual-Codebook RVQ92_sym10 (32 KiB x 2 L1d-resident, 13.721 dB OOS!) ----
static QMXY_ALIGN(32) float g_rvq_cb1_sym10[1024][8];
static QMXY_ALIGN(32) float g_rvq_cb2_sym10[1024][8];

void qmxy_rvq92_init_sym10(const float (*cb1)[8], const float (*cb2)[8]) {
    memcpy(g_rvq_cb1_sym10, cb1, sizeof(g_rvq_cb1_sym10));
    memcpy(g_rvq_cb2_sym10, cb2, sizeof(g_rvq_cb2_sym10));
}

static inline __m256 rvq_load_sym10(const float (*cb)[8], uint32_t code) {
    __m256 v = _mm256_load_ps(cb[code & 0x3FFu]);
    __m256 sgn = _mm256_castsi256_ps(_mm256_set1_epi32((int)((code & 0x400u) << 21)));
    return _mm256_xor_ps(v, sgn);
}

void qmxy_rvq92_sym10_batch_1t(const uint8_t *W, size_t out_rows, size_t cols, int K,
                               const float *const *x_rot_k, float *const *y_k) {
    size_t n_blk = cols / 256, row_b = n_blk * QMXY_RVQ92_BYTES;
    if (K < 1) return;
    if (K > 8) K = 8;
    if (K == 1) {
        const float *x0 = x_rot_k[0];
        float *y0 = y_k[0];
        for (size_t r = 0; r < out_rows; r++) {
            const uint8_t *row = W + r * row_b;
            float acc = 0.0f;
            for (size_t b = 0; b < n_blk; b++) {
                const uint8_t *g = row + b * QMXY_RVQ92_BYTES;
                float s1 = _cvtsh_ss(*(const uint16_t *)g);
                float s2 = _cvtsh_ss(*(const uint16_t *)(g + 2));
                __m256 a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps();
                const uint8_t *p1 = g + 4, *p2 = g + 48;
                for (int c = 0; c < 4; c++) {
                    uint32_t i1[8], i2[8];
                    unpack8_11bit(p1 + c * 11, i1);
                    unpack8_11bit(p2 + c * 11, i2);
                    const float *xc = x0 + b * 256 + c * 64;
                    for (int k = 0; k < 8; k++) {
                        __m256 xv = _mm256_loadu_ps(xc + k * 8);
                        a1 = _mm256_fmadd_ps(rvq_load_sym10(g_rvq_cb1_sym10, i1[k]), xv, a1);
                        a2 = _mm256_fmadd_ps(rvq_load_sym10(g_rvq_cb2_sym10, i2[k]), xv, a2);
                    }
                }
                acc += hsum_ps_256(_mm256_fmadd_ps(_mm256_set1_ps(s1), a1, _mm256_mul_ps(_mm256_set1_ps(s2), a2)));
            }
            y0[r] = acc;
        }
        return;
    }
    for (size_t r = 0; r < out_rows; r++) {
        const uint8_t *row = W + r * row_b;
        float acc[8] = {0};
        for (size_t b = 0; b < n_blk; b++) {
            const uint8_t *g = row + b * QMXY_RVQ92_BYTES;
            float s1 = _cvtsh_ss(*(const uint16_t *)g);
            float s2 = _cvtsh_ss(*(const uint16_t *)(g + 2));
            __m256 vs1 = _mm256_set1_ps(s1), vs2 = _mm256_set1_ps(s2);
            uint32_t i1[32], i2[32];
            const uint8_t *p1 = g + 4, *p2 = g + 48;
            for (int c = 0; c < 4; c++) {
                unpack8_11bit(p1 + c * 11, i1 + c * 8);
                unpack8_11bit(p2 + c * 11, i2 + c * 8);
            }
            for (int t0 = 0; t0 < K; t0 += 4) {
                int kn = (K - t0 < 4) ? (K - t0) : 4;
                __m256 a1_0 = _mm256_setzero_ps(), a2_0 = _mm256_setzero_ps();
                __m256 a1_1 = _mm256_setzero_ps(), a2_1 = _mm256_setzero_ps();
                __m256 a1_2 = _mm256_setzero_ps(), a2_2 = _mm256_setzero_ps();
                __m256 a1_3 = _mm256_setzero_ps(), a2_3 = _mm256_setzero_ps();
                const float *xp0 = x_rot_k[t0] + b * 256;
                const float *xp1 = (kn > 1) ? x_rot_k[t0 + 1] + b * 256 : xp0;
                const float *xp2 = (kn > 2) ? x_rot_k[t0 + 2] + b * 256 : xp0;
                const float *xp3 = (kn > 3) ? x_rot_k[t0 + 3] + b * 256 : xp0;
                for (int k = 0; k < 32; k++) {
                    __m256 c1 = rvq_load_sym10(g_rvq_cb1_sym10, i1[k]);
                    __m256 c2 = rvq_load_sym10(g_rvq_cb2_sym10, i2[k]);
                    int o = k * 8;
                    __m256 v0 = _mm256_loadu_ps(xp0 + o);
                    a1_0 = _mm256_fmadd_ps(c1, v0, a1_0); a2_0 = _mm256_fmadd_ps(c2, v0, a2_0);
                    if (kn > 1) { __m256 v1 = _mm256_loadu_ps(xp1 + o); a1_1 = _mm256_fmadd_ps(c1, v1, a1_1); a2_1 = _mm256_fmadd_ps(c2, v1, a2_1); }
                    if (kn > 2) { __m256 v2 = _mm256_loadu_ps(xp2 + o); a1_2 = _mm256_fmadd_ps(c1, v2, a1_2); a2_2 = _mm256_fmadd_ps(c2, v2, a2_2); }
                    if (kn > 3) { __m256 v3 = _mm256_loadu_ps(xp3 + o); a1_3 = _mm256_fmadd_ps(c1, v3, a1_3); a2_3 = _mm256_fmadd_ps(c2, v3, a2_3); }
                }
                acc[t0] += hsum_ps_256(_mm256_fmadd_ps(vs1, a1_0, _mm256_mul_ps(vs2, a2_0)));
                if (kn > 1) acc[t0 + 1] += hsum_ps_256(_mm256_fmadd_ps(vs1, a1_1, _mm256_mul_ps(vs2, a2_1)));
                if (kn > 2) acc[t0 + 2] += hsum_ps_256(_mm256_fmadd_ps(vs1, a1_2, _mm256_mul_ps(vs2, a2_2)));
                if (kn > 3) acc[t0 + 3] += hsum_ps_256(_mm256_fmadd_ps(vs1, a1_3, _mm256_mul_ps(vs2, a2_3)));
            }
        }
        for (int t = 0; t < K; t++) y_k[t][r] = acc[t];
    }
}
#else
#include "qmxy_kernels_portable.c"
#endif // QMXY_HAVE_AVX2

// ---- Real 4 KiB-aligned NVMe pread MoE Expert LRU Cache (w/ F_NOCACHE + QD=8 parallel fetch!) ----

typedef struct {
    int layer;
    int expert_id;
    uint8_t use_count; // SLRU: 0 = speculative/prefetch probation, 1 = real miss probation, >=2 = protected
    uint64_t last_use;
    uint8_t *buf;
} lru_slot_t;

struct qmxy_expert_lru {
    int n_layers;
    int n_experts;
    size_t gu_bytes;
    size_t dn_bytes;
    size_t pair_bytes;
    int single_file;
    int use_slru;
    int n_slots;
    qmxy_fd_t *fd_gu;
    qmxy_fd_t *fd_dn;
    int *map;
    uint32_t *exp_freq;
    lru_slot_t *slots;
    uint64_t clock;
    uint64_t hits;
    uint64_t misses;
    uint64_t bytes_read;
};

static int pread_full(qmxy_fd_t fd, uint8_t *dst, size_t n, qmxy_off_t off) {
    size_t got = 0;
    while (got < n) {
        int64_t r = qmxy_pread_once(fd, dst + got, n - got, off + (qmxy_off_t)got);
        if (r <= 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

qmxy_expert_lru_t *qmxy_lru_create(const char *experts_dir, int n_layers, int n_experts,
                                   size_t gu_bytes, size_t dn_bytes, size_t max_ram_bytes) {
    size_t pair_bytes = gu_bytes + dn_bytes;
    if (pair_bytes == 0 || max_ram_bytes < pair_bytes) return NULL;
    int n_slots = (int)(max_ram_bytes / pair_bytes);
    qmxy_expert_lru_t *lru = calloc(1, sizeof(*lru));
    if (!lru) return NULL;
    lru->n_layers = n_layers;
    lru->n_experts = n_experts;
    lru->gu_bytes = gu_bytes;
    lru->dn_bytes = dn_bytes;
    lru->pair_bytes = pair_bytes;
    lru->use_slru = 0;
    lru->n_slots = n_slots;
    lru->fd_gu = malloc((size_t)n_layers * sizeof(qmxy_fd_t));
    lru->fd_dn = malloc((size_t)n_layers * sizeof(qmxy_fd_t));
    if (!lru->fd_gu || !lru->fd_dn) { qmxy_lru_destroy(lru); return NULL; }
    int use_nc = getenv("QMXY_CACHE") ? 0 : 1;
    for (int l = 0; l < n_layers; l++) {
        char p[1024];
        snprintf(p, sizeof(p), "%s/layer_%02d_gate_up.bin", experts_dir, l);
        lru->fd_gu[l] = qmxy_open_ro(p, use_nc);
        snprintf(p, sizeof(p), "%s/layer_%02d_down.bin", experts_dir, l);
        lru->fd_dn[l] = qmxy_open_ro(p, use_nc);
    }
    size_t map_n = (size_t)n_layers * (size_t)n_experts;
    lru->map = malloc(map_n * sizeof(int));
    lru->exp_freq = calloc(map_n, sizeof(uint32_t));
    if (!lru->map || !lru->exp_freq) { qmxy_lru_destroy(lru); return NULL; }
    for (size_t i = 0; i < map_n; i++) lru->map[i] = -1;
    lru->slots = calloc((size_t)n_slots, sizeof(lru_slot_t));
    if (!lru->slots) { qmxy_lru_destroy(lru); return NULL; }
    for (int s = 0; s < n_slots; s++) {
        lru->slots[s].layer = -1;
        lru->slots[s].expert_id = -1;
        lru->slots[s].buf = (uint8_t *)qmxy_aligned_alloc(4096, pair_bytes);
        if (!lru->slots[s].buf) { qmxy_lru_destroy(lru); return NULL; }
    }
    return lru;
}

int qmxy_lru_slot_count(const qmxy_expert_lru_t *lru) {
    return lru ? lru->n_slots : 0;
}

int qmxy_lru_is_cached(const qmxy_expert_lru_t *lru, int layer, int expert_id) {
    if (!lru || layer < 0 || layer >= lru->n_layers || expert_id < 0 || expert_id >= lru->n_experts) return 0;
    return lru->map[layer * lru->n_experts + expert_id] >= 0;
}

void qmxy_lru_set_policy(qmxy_expert_lru_t *lru, int use_slru) {
    if (lru) lru->use_slru = use_slru ? 1 : 0;
}

qmxy_expert_lru_t *qmxy_lru_create_single(const char *dir, const char *fmt, int n_layers, int n_experts,
                                          size_t gu_bytes, size_t dn_bytes, size_t max_ram_bytes) {
    size_t pair_bytes = gu_bytes + dn_bytes;
    if (pair_bytes == 0 || max_ram_bytes < pair_bytes) return NULL;
    int n_slots = (int)(max_ram_bytes / pair_bytes);
    qmxy_expert_lru_t *lru = calloc(1, sizeof(*lru));
    if (!lru) return NULL;
    lru->n_layers = n_layers;
    lru->n_experts = n_experts;
    lru->gu_bytes = gu_bytes;
    lru->dn_bytes = dn_bytes;
    lru->pair_bytes = pair_bytes;
    lru->single_file = 1;
    lru->use_slru = 0;
    lru->n_slots = n_slots;
    lru->fd_gu = malloc((size_t)n_layers * sizeof(qmxy_fd_t));
    lru->fd_dn = malloc((size_t)n_layers * sizeof(qmxy_fd_t));
    if (!lru->fd_gu || !lru->fd_dn) { qmxy_lru_destroy(lru); return NULL; }
    int use_nc = getenv("QMXY_CACHE") ? 0 : 1;
    int aligned4k = ((gu_bytes & 4095u) == 0 && (dn_bytes & 4095u) == 0);
    for (int l = 0; l < n_layers; l++) {
        char p[1024];
        snprintf(p, sizeof(p), fmt, dir, l);
        lru->fd_gu[l] = aligned4k ? qmxy_open_ro_direct(p, use_nc) : qmxy_open_ro(p, use_nc);
        lru->fd_dn[l] = lru->fd_gu[l];
    }
    size_t map_n = (size_t)n_layers * (size_t)n_experts;
    lru->map = malloc(map_n * sizeof(int));
    lru->exp_freq = calloc(map_n, sizeof(uint32_t));
    if (!lru->map || !lru->exp_freq) { qmxy_lru_destroy(lru); return NULL; }
    for (size_t i = 0; i < map_n; i++) lru->map[i] = -1;
    lru->slots = calloc((size_t)n_slots, sizeof(lru_slot_t));
    if (!lru->slots) { qmxy_lru_destroy(lru); return NULL; }
    for (int s = 0; s < n_slots; s++) {
        lru->slots[s].layer = -1;
        lru->slots[s].expert_id = -1;
        lru->slots[s].buf = (uint8_t *)qmxy_aligned_alloc(4096, pair_bytes);
        if (!lru->slots[s].buf) { qmxy_lru_destroy(lru); return NULL; }
    }
    return lru;
}

void qmxy_lru_destroy(qmxy_expert_lru_t *lru) {
    if (!lru) return;
    if (lru->fd_gu) {
        for (int l = 0; l < lru->n_layers; l++) if (qmxy_fd_valid(lru->fd_gu[l])) qmxy_close_fd(lru->fd_gu[l]);
        free(lru->fd_gu);
    }
    if (lru->fd_dn) {
        if (!lru->single_file) {
            for (int l = 0; l < lru->n_layers; l++) if (qmxy_fd_valid(lru->fd_dn[l])) qmxy_close_fd(lru->fd_dn[l]);
        }
        free(lru->fd_dn);
    }
    if (lru->slots) {
        for (int s = 0; s < lru->n_slots; s++) qmxy_aligned_free(lru->slots[s].buf);
        free(lru->slots);
    }
    free(lru->map);
    free(lru->exp_freq);
    free(lru);
}

int qmxy_lru_get_pair(qmxy_expert_lru_t *lru, int layer, int expert_id,
                      const uint8_t **gu_out, const uint8_t **dn_out) {
    return qmxy_lru_get_batch(lru, layer, &expert_id, 1, gu_out, dn_out, 1);
}

// ---- Dedicated blocking I/O pool (0% spin overhead, QD=8..16 split GU/DN pread!) ----

#define IO_MAX_WORKERS 32
#define IO_MAX_REQS    128

typedef struct {
    qmxy_fd_t fd;
    qmxy_off_t off;
    size_t len;
    uint8_t *dst;
    int item_idx;
    int ready_inc;
} io_req_t;

typedef struct {
    qmxy_mutex_t    mu;
    qmxy_cond_t     cv_go;
    qmxy_cond_t     cv_done;
    qmxy_thread_t   th[IO_MAX_WORKERS];
    int             tids[IO_MAX_WORKERS];
    int             inited;
    int             active_nt;
    uint64_t        gen;
    io_req_t        reqs[IO_MAX_REQS];
    int             n_reqs;
    _Atomic int     next_req;
    _Atomic int     done_reqs;
    _Atomic int     workers_done;
    _Atomic int     item_ready[64];
    _Atomic int     err;
    int             in_flight;
} io_pool_t;

static io_pool_t g_iop;

static void *io_pool_worker(void *arg) {
    int tid = *(int *)arg;
    uint64_t my_gen = 0;
    for (;;) {
        qmxy_mutex_lock(&g_iop.mu);
        while (g_iop.gen == my_gen) qmxy_cond_wait(&g_iop.cv_go, &g_iop.mu);
        my_gen = g_iop.gen;
        int nt = g_iop.active_nt;
        int n_reqs = g_iop.n_reqs;
        qmxy_mutex_unlock(&g_iop.mu);

        if (tid < nt) {
            for (;;) {
                int r = atomic_fetch_add_explicit(&g_iop.next_req, 1, memory_order_relaxed);
                if (r >= n_reqs) break;
                io_req_t rq = g_iop.reqs[r];
                if (pread_full(rq.fd, rq.dst, rq.len, rq.off) != 0) {
                    atomic_store_explicit(&g_iop.err, 1, memory_order_release);
                }
                int ready_cnt = atomic_fetch_add_explicit(&g_iop.item_ready[rq.item_idx], rq.ready_inc, memory_order_release) + rq.ready_inc;
                atomic_fetch_add_explicit(&g_iop.done_reqs, 1, memory_order_release);
                if (ready_cnt == 2) {
                    qmxy_mutex_lock(&g_iop.mu);
                    qmxy_cond_broadcast(&g_iop.cv_done);
                    qmxy_mutex_unlock(&g_iop.mu);
                }
            }
            int wd = atomic_fetch_add_explicit(&g_iop.workers_done, 1, memory_order_release) + 1;
            if (wd == nt) {
                qmxy_mutex_lock(&g_iop.mu);
                qmxy_cond_broadcast(&g_iop.cv_done);
                qmxy_mutex_unlock(&g_iop.mu);
            }
        }
    }
    return NULL;
}

static void io_pool_ensure_init(void) {
    if (!g_iop.inited) {
        g_iop.inited = 1;
        qmxy_mutex_init_safe(&g_iop.mu);
        qmxy_cond_init_safe(&g_iop.cv_go);
        qmxy_cond_init_safe(&g_iop.cv_done);
        for (int i = 0; i < IO_MAX_WORKERS; i++) {
            g_iop.tids[i] = i;
            qmxy_thread_create(&g_iop.th[i], io_pool_worker, &g_iop.tids[i]);
            qmxy_thread_detach(&g_iop.th[i]);
        }
    }
}

int qmxy_lru_begin_batch_ex(qmxy_expert_lru_t *lru, int layer, const int *expert_ids,
                            const uint8_t *probation, int k,
                            const uint8_t **gu_out, const uint8_t **dn_out,
                            int *is_hit_out, int io_threads) {
    if (layer < 0 || layer >= lru->n_layers || k > 64) return -1;
    if (!qmxy_fd_valid(lru->fd_gu[layer]) || !qmxy_fd_valid(lru->fd_dn[layer])) return -2;
    if (g_iop.in_flight) return -5;

    int pinned_slots[64];
    int n_pin = 0;
    int need_miss[64];
    int n_miss = 0;

    // 1. Resolve hits first and pin their slots so sibling misses NEVER evict them!
    for (int i = 0; i < k; i++) {
        int eid = expert_ids[i];
        int slot = lru->map[layer * lru->n_experts + eid];
        if (lru->exp_freq && (!probation || !probation[i])) {
            lru->exp_freq[layer * lru->n_experts + eid]++;
        }
        lru->clock++;
        if (slot >= 0) {
            lru->hits++;
            lru->slots[slot].last_use = lru->clock;
            if (!probation || !probation[i]) {
                lru->slots[slot].use_count = 1; // Real hit promotes spec slot to normal LRU (never freezes!)
            }
            pinned_slots[n_pin++] = slot;
            gu_out[i] = lru->slots[slot].buf;
            dn_out[i] = lru->slots[slot].buf + lru->gu_bytes;
            if (is_hit_out) is_hit_out[i] = 1;
            atomic_store_explicit(&g_iop.item_ready[i], 2, memory_order_relaxed);
        } else {
            if (is_hit_out) is_hit_out[i] = 0;
            atomic_store_explicit(&g_iop.item_ready[i], 0, memory_order_relaxed);
            need_miss[n_miss++] = i;
        }
    }
    if (n_miss == 0) {
        g_iop.n_reqs = 0;
        g_iop.in_flight = 0;
        return 0;
    }

    // 2. Assign victims (Spec-Shield LRU: pure LRU for real tokens; caps unconfirmed spec-only slots at 12.5%)
    int nr = 0;
    int miss_eids[64];
    uint8_t *miss_bufs[64];
    const int spec_cap = (lru->n_slots >= 8) ? (lru->n_slots / 8) : 1;
    for (int m = 0; m < n_miss; m++) {
        int i = need_miss[m];
        int eid = expert_ids[i];
        int victim = -1;
        if (!lru->use_slru) {
            uint64_t oldest = UINT64_MAX;
            for (int s = 0; s < lru->n_slots; s++) {
                int skip = 0;
                for (int p = 0; p < n_pin; p++) if (pinned_slots[p] == s) { skip = 1; break; }
                if (skip) continue;
                if (lru->slots[s].layer < 0) { victim = s; break; }
                if (lru->slots[s].last_use < oldest) { oldest = lru->slots[s].last_use; victim = s; }
            }
        } else {
            int v_spec = -1, v_all = -1, n_spec = 0;
            uint64_t o_spec = UINT64_MAX, o_all = UINT64_MAX;
            for (int s = 0; s < lru->n_slots; s++) {
                if (lru->slots[s].layer >= 0 && lru->slots[s].use_count == 0) n_spec++;
                int skip = 0;
                for (int p = 0; p < n_pin; p++) if (pinned_slots[p] == s) { skip = 1; break; }
                if (skip) continue;
                if (lru->slots[s].layer < 0) { victim = s; break; }
                uint64_t lu = lru->slots[s].last_use;
                if (lu < o_all) { o_all = lu; v_all = s; }
                if (lru->slots[s].use_count == 0 && lu < o_spec) { o_spec = lu; v_spec = s; }
            }
            if (victim < 0) {
                victim = (n_spec > spec_cap && v_spec >= 0) ? v_spec : v_all;
            }
        }
        if (victim < 0) return -3;
        if (lru->slots[victim].layer >= 0) {
            lru->map[lru->slots[victim].layer * lru->n_experts + lru->slots[victim].expert_id] = -1;
        }
        lru->slots[victim].layer = layer;
        lru->slots[victim].expert_id = eid;
        lru->slots[victim].use_count = (probation && probation[i]) ? 0 : 1;
        lru->slots[victim].last_use = ++lru->clock;
        lru->map[layer * lru->n_experts + eid] = victim;
        pinned_slots[n_pin++] = victim;

        miss_eids[m] = eid;
        miss_bufs[m] = lru->slots[victim].buf;
        gu_out[i] = lru->slots[victim].buf;
        dn_out[i] = lru->slots[victim].buf + lru->gu_bytes;
        lru->misses++;
        lru->bytes_read += lru->pair_bytes;
    }

    // Ascending-LBA miss ordering: reduces NVMe FTL scatter (100% bit-exact via fixed-rank MoE reduction!)
    int miss_ord[64];
    for (int m = 0; m < n_miss; m++) miss_ord[m] = m;
    for (int a = 1; a < n_miss; a++) {
        int key = miss_ord[a], key_eid = miss_eids[key], b = a - 1;
        while (b >= 0 && miss_eids[miss_ord[b]] > key_eid) { miss_ord[b + 1] = miss_ord[b]; b--; }
        miss_ord[b + 1] = key;
    }

    // Single-file contiguous GU+DN: ONE single pread() per expert miss!
    for (int k_m = 0; k_m < n_miss; k_m++) {
        int m = miss_ord[k_m];
        int i = need_miss[m];
        int eid = miss_eids[m];
        if (lru->single_file) {
            g_iop.reqs[nr++] = (io_req_t){
                lru->fd_gu[layer], (qmxy_off_t)eid * (qmxy_off_t)lru->pair_bytes, lru->pair_bytes, miss_bufs[m], i, 2
            };
        } else {
            g_iop.reqs[nr++] = (io_req_t){
                lru->fd_gu[layer], (qmxy_off_t)eid * (qmxy_off_t)lru->gu_bytes, lru->gu_bytes, miss_bufs[m], i, 1
            };
            g_iop.reqs[nr++] = (io_req_t){
                lru->fd_dn[layer], (qmxy_off_t)eid * (qmxy_off_t)lru->dn_bytes, lru->dn_bytes, miss_bufs[m] + lru->gu_bytes, i, 1
            };
        }
    }

    if (io_threads < 1) io_threads = 1;
    if (io_threads > IO_MAX_WORKERS) io_threads = IO_MAX_WORKERS;
    if (io_threads > nr) io_threads = nr;

    io_pool_ensure_init();
    qmxy_mutex_lock(&g_iop.mu);
    g_iop.n_reqs = nr;
    g_iop.active_nt = io_threads;
    atomic_store_explicit(&g_iop.next_req, 0, memory_order_relaxed);
    atomic_store_explicit(&g_iop.done_reqs, 0, memory_order_relaxed);
    atomic_store_explicit(&g_iop.workers_done, 0, memory_order_relaxed);
    atomic_store_explicit(&g_iop.err, 0, memory_order_relaxed);
    g_iop.in_flight = 1;
    g_iop.gen++;
    qmxy_cond_broadcast(&g_iop.cv_go);
    qmxy_mutex_unlock(&g_iop.mu);
    return 0;
}

int qmxy_lru_begin_batch(qmxy_expert_lru_t *lru, int layer, const int *expert_ids, int k,
                         const uint8_t **gu_out, const uint8_t **dn_out,
                         int is_hit_out[32], int io_threads) {
    return qmxy_lru_begin_batch_ex(lru, layer, expert_ids, NULL, k, gu_out, dn_out, is_hit_out, io_threads);
}

int qmxy_lru_is_ready(int i) {
    return atomic_load_explicit(&g_iop.item_ready[i], memory_order_acquire) >= 2;
}

int qmxy_lru_wait_item(qmxy_expert_lru_t *lru, int i) {
    (void)lru;
    if (atomic_load_explicit(&g_iop.item_ready[i], memory_order_acquire) >= 2) {
        return atomic_load_explicit(&g_iop.err, memory_order_acquire) ? -4 : 0;
    }
    qmxy_mutex_lock(&g_iop.mu);
    while (atomic_load_explicit(&g_iop.item_ready[i], memory_order_acquire) < 2) {
        qmxy_cond_wait(&g_iop.cv_done, &g_iop.mu);
    }
    qmxy_mutex_unlock(&g_iop.mu);
    return atomic_load_explicit(&g_iop.err, memory_order_acquire) ? -4 : 0;
}

int qmxy_lru_finish_batch(qmxy_expert_lru_t *lru) {
    (void)lru;
    if (!g_iop.in_flight) return 0;
    qmxy_mutex_lock(&g_iop.mu);
    while (atomic_load_explicit(&g_iop.workers_done, memory_order_acquire) < g_iop.active_nt) {
        qmxy_cond_wait(&g_iop.cv_done, &g_iop.mu);
    }
    g_iop.in_flight = 0;
    qmxy_mutex_unlock(&g_iop.mu);
    return atomic_load_explicit(&g_iop.err, memory_order_acquire) ? -4 : 0;
}

int qmxy_lru_get_batch(qmxy_expert_lru_t *lru, int layer, const int *expert_ids, int k,
                       const uint8_t **gu_out, const uint8_t **dn_out, int num_threads) {
    int rc = qmxy_lru_begin_batch(lru, layer, expert_ids, k, gu_out, dn_out, NULL, num_threads);
    if (rc != 0) return rc;
    return qmxy_lru_finish_batch(lru);
}

void qmxy_lru_stats(const qmxy_expert_lru_t *lru, uint64_t *hits, uint64_t *misses,
                    uint64_t *bytes_read, size_t *resident_bytes) {
    if (hits) *hits = lru->hits;
    if (misses) *misses = lru->misses;
    if (bytes_read) *bytes_read = lru->bytes_read;
    if (resident_bytes) *resident_bytes = (size_t)lru->n_slots * lru->pair_bytes;
}

int qmxy_lru_get_layer_io(const qmxy_expert_lru_t *lru, int layer,
                          qmxy_fd_t *fd_gu, qmxy_fd_t *fd_dn,
                          size_t *gu_b, size_t *dn_b, size_t *pair_b, int *single_file) {
    if (!lru || layer < 0 || layer >= lru->n_layers) return -1;
    if (fd_gu) *fd_gu = lru->fd_gu[layer];
    if (fd_dn) *fd_dn = lru->fd_dn[layer];
    if (gu_b) *gu_b = lru->gu_bytes;
    if (dn_b) *dn_b = lru->dn_bytes;
    if (pair_b) *pair_b = lru->pair_bytes;
    if (single_file) *single_file = lru->single_file;
    return 0;
}

int qmxy_lru_peek_hit(qmxy_expert_lru_t *lru, int layer, int expert_id,
                      const uint8_t **gu_out, const uint8_t **dn_out) {
    if (!lru || layer < 0 || layer >= lru->n_layers || expert_id < 0 || expert_id >= lru->n_experts) return 0;
    int slot = lru->map[layer * lru->n_experts + expert_id];
    if (slot < 0) return 0;
    lru->hits++;
    lru->slots[slot].last_use = ++lru->clock;
    lru->slots[slot].use_count++;
    if (gu_out) *gu_out = lru->slots[slot].buf;
    if (dn_out) *dn_out = lru->slots[slot].buf + lru->gu_bytes;
    return 1;
}

int qmxy_lru_inject(qmxy_expert_lru_t *lru, int layer, int expert_id, const uint8_t *src_pair) {
    if (!lru || !src_pair || layer < 0 || layer >= lru->n_layers || expert_id < 0 || expert_id >= lru->n_experts) return -1;
    int cur = lru->map[layer * lru->n_experts + expert_id];
    if (cur >= 0) {
        lru->slots[cur].last_use = ++lru->clock;
        return 0;
    }
    int victim = -1;
    uint64_t oldest = UINT64_MAX;
    for (int s = 0; s < lru->n_slots; s++) {
        if (lru->slots[s].layer < 0) { victim = s; break; }
        if (lru->slots[s].last_use < oldest) { oldest = lru->slots[s].last_use; victim = s; }
    }
    if (victim < 0) return -2;
    if (lru->slots[victim].layer >= 0) {
        lru->map[lru->slots[victim].layer * lru->n_experts + lru->slots[victim].expert_id] = -1;
    }
    memcpy(lru->slots[victim].buf, src_pair, lru->pair_bytes);
    lru->slots[victim].layer = layer;
    lru->slots[victim].expert_id = expert_id;
    lru->slots[victim].use_count = 1;
    lru->slots[victim].last_use = ++lru->clock;
    lru->map[layer * lru->n_experts + expert_id] = victim;
    return 0;
}

typedef struct {
    uint8_t *dst[256];
    const uint8_t *src[256];
    size_t pair_bytes;
    int n;
} lru_inj_ctx_t;

static void lru_inj_worker(int tid, int nt, void *v) {
    lru_inj_ctx_t *c = (lru_inj_ctx_t *)v;
    for (int i = tid; i < c->n; i += nt) memcpy(c->dst[i], c->src[i], c->pair_bytes);
}

int qmxy_lru_inject_batch(qmxy_expert_lru_t *lru, int layer, const int *expert_ids,
                          const uint8_t *const *src_pairs, int n, int num_threads) {
    if (!lru || !expert_ids || !src_pairs || n <= 0 || layer < 0 || layer >= lru->n_layers) return 0;
    if (n > 256) n = 256;
    lru_inj_ctx_t ctx;
    ctx.pair_bytes = lru->pair_bytes;
    ctx.n = 0;
    for (int i = 0; i < n; i++) {
        int eid = expert_ids[i];
        const uint8_t *sp = src_pairs[i];
        if (!sp || eid < 0 || eid >= lru->n_experts) continue;
        if (lru->exp_freq) lru->exp_freq[layer * lru->n_experts + eid]++;
        int cur = lru->map[layer * lru->n_experts + eid];
        if (cur >= 0) { lru->slots[cur].last_use = ++lru->clock; continue; }
        int victim = -1;
        uint64_t oldest = UINT64_MAX;
        for (int s = 0; s < lru->n_slots; s++) {
            if (lru->slots[s].layer < 0) { victim = s; break; }
            if (lru->slots[s].last_use < oldest) { oldest = lru->slots[s].last_use; victim = s; }
        }
        if (victim < 0) break;
        if (lru->slots[victim].layer >= 0) {
            lru->map[lru->slots[victim].layer * lru->n_experts + lru->slots[victim].expert_id] = -1;
        }
        lru->slots[victim].layer = layer;
        lru->slots[victim].expert_id = eid;
        lru->slots[victim].use_count = 1;
        lru->slots[victim].last_use = ++lru->clock;
        lru->map[layer * lru->n_experts + eid] = victim;
        ctx.dst[ctx.n] = lru->slots[victim].buf;
        ctx.src[ctx.n] = sp;
        ctx.n++;
    }
    if (ctx.n > 0) {
        int nt = (num_threads < 1) ? 1 : (num_threads > 4 ? 4 : num_threads);
        if (nt > ctx.n) nt = ctx.n;
        qmxy_parallel_run(nt, lru_inj_worker, &ctx);
    }
    return ctx.n;
}

void qmxy_lru_record_io(qmxy_expert_lru_t *lru, uint64_t n_misses, uint64_t n_bytes) {
    if (!lru) return;
    lru->misses += n_misses;
    lru->bytes_read += n_bytes;
}

int qmxy_pread_stripes_begin(qmxy_fd_t fd, uint8_t *dst_base, const uint64_t *offs, const size_t *lens, int n, int io_threads) {
    if (n <= 0) return 0;
    if (n > IO_MAX_REQS) return qmxy_pread_stripes(fd, dst_base, offs, lens, n, io_threads);
    if (g_iop.in_flight) qmxy_lru_finish_batch(NULL);
    for (int i = 0; i < n; i++) {
        g_iop.reqs[i] = (io_req_t){ fd, (qmxy_off_t)offs[i], lens[i], dst_base + offs[i], 0, 0 };
    }
    int nt = io_threads < 1 ? 1 : (io_threads > IO_MAX_WORKERS ? IO_MAX_WORKERS : io_threads);
    if (nt > n) nt = n;
    if (nt == 1 || n == 1) {
        for (int i = 0; i < n; i++) {
            if (pread_full(g_iop.reqs[i].fd, g_iop.reqs[i].dst, g_iop.reqs[i].len, g_iop.reqs[i].off) != 0) return -1;
        }
        return 0;
    }
    io_pool_ensure_init();
    qmxy_mutex_lock(&g_iop.mu);
    g_iop.n_reqs = n;
    g_iop.active_nt = nt;
    atomic_store_explicit(&g_iop.next_req, 0, memory_order_relaxed);
    atomic_store_explicit(&g_iop.done_reqs, 0, memory_order_relaxed);
    atomic_store_explicit(&g_iop.workers_done, 0, memory_order_relaxed);
    atomic_store_explicit(&g_iop.item_ready[0], 0, memory_order_relaxed);
    atomic_store_explicit(&g_iop.err, 0, memory_order_relaxed);
    g_iop.in_flight = 1;
    g_iop.gen++;
    qmxy_cond_broadcast(&g_iop.cv_go);
    qmxy_mutex_unlock(&g_iop.mu);
    return 0;
}

int qmxy_pread_stripes_wait(void) {
    return qmxy_lru_finish_batch(NULL);
}

int qmxy_pread_stripes(qmxy_fd_t fd, uint8_t *dst_base, const uint64_t *offs, const size_t *lens, int n, int io_threads) {
    if (n <= 0) return 0;
    if (g_iop.in_flight) qmxy_lru_finish_batch(NULL);
    for (int off = 0; off < n; off += IO_MAX_REQS) {
        int ch = (n - off > IO_MAX_REQS) ? IO_MAX_REQS : (n - off);
        for (int i = 0; i < ch; i++) {
            g_iop.reqs[i] = (io_req_t){ fd, (qmxy_off_t)offs[off + i], lens[off + i], dst_base + offs[off + i], 0, 0 };
        }
        int nt = io_threads < 1 ? 1 : (io_threads > IO_MAX_WORKERS ? IO_MAX_WORKERS : io_threads);
        if (nt > ch) nt = ch;
        if (nt == 1 || ch == 1) {
            for (int i = 0; i < ch; i++) {
                if (pread_full(g_iop.reqs[i].fd, g_iop.reqs[i].dst, g_iop.reqs[i].len, g_iop.reqs[i].off) != 0) return -1;
            }
            continue;
        }
        io_pool_ensure_init();
        qmxy_mutex_lock(&g_iop.mu);
        g_iop.n_reqs = ch;
        g_iop.active_nt = nt;
        atomic_store_explicit(&g_iop.next_req, 0, memory_order_relaxed);
        atomic_store_explicit(&g_iop.done_reqs, 0, memory_order_relaxed);
        atomic_store_explicit(&g_iop.workers_done, 0, memory_order_relaxed);
        atomic_store_explicit(&g_iop.item_ready[0], 0, memory_order_relaxed);
        atomic_store_explicit(&g_iop.err, 0, memory_order_relaxed);
        g_iop.in_flight = 1;
        g_iop.gen++;
        qmxy_cond_broadcast(&g_iop.cv_go);
        qmxy_mutex_unlock(&g_iop.mu);
        if (qmxy_lru_finish_batch(NULL) != 0) return -1;
    }
    return 0;
}

int qmxy_q8_pread_row(qmxy_fd_t fd_rows, qmxy_fd_t fd_scales, uint64_t row_off_bytes, uint64_t scale_off_bytes,
                      size_t row_idx, size_t cols, float *dst) {
    int8_t qtmp[2048];
    if (cols > 2048) return -1;
    uint16_t sc_u16 = 0;
    if (pread_full(fd_rows, (uint8_t *)qtmp, cols, (qmxy_off_t)(row_off_bytes + row_idx * cols)) != 0) return -2;
    if (pread_full(fd_scales, (uint8_t *)&sc_u16, 2, (qmxy_off_t)(scale_off_bytes + row_idx * 2)) != 0) return -3;
    float sc = qmxy_f16_to_f32(sc_u16);
    for (size_t j = 0; j < cols; j++) dst[j] = (float)qtmp[j] * sc;
    return 0;
}

// Persistent worker pool for Q8_0 PLE row reads (zero pthread_create/join per token!)
#define Q8P_MAX_WORKERS 16
#define Q8P_MAX_REQS    128

typedef struct {
    qmxy_mutex_t  mu;
    qmxy_cond_t   cv_go;
    qmxy_cond_t   cv_done;
    qmxy_thread_t th[Q8P_MAX_WORKERS];
    int           inited;
    int           shutdown;
    int           active_nt;
    uint64_t      gen;
    int           raw_mode; // 0 = qmxy_q8_req_t, 1 = qmxy_q8_raw_req_t
    qmxy_q8_req_t     f_reqs[Q8P_MAX_REQS];
    qmxy_q8_raw_req_t r_reqs[Q8P_MAX_REQS];
    int           n_reqs;
    _Atomic int   next_req;
    _Atomic int   workers_done;
    _Atomic int   err;
    int           in_flight;
} q8p_pool_t;

static q8p_pool_t g_q8p;

static inline int q8_pread_row_raw128(const qmxy_q8_raw_req_t *r) {
    if (pread_full(r->fd_rows, (uint8_t *)r->dst_q, 128, (qmxy_off_t)(r->row_off + r->row_idx * 128)) != 0) return -2;
    if (pread_full(r->fd_scales, (uint8_t *)r->dst_sc, 2, (qmxy_off_t)(r->scale_off + r->row_idx * 2)) != 0) return -3;
    return 0;
}

static void *q8p_worker(void *arg) {
    (void)arg;
    uint64_t my_gen = 0;
    for (;;) {
        qmxy_mutex_lock(&g_q8p.mu);
        while (!g_q8p.shutdown && g_q8p.gen == my_gen) qmxy_cond_wait(&g_q8p.cv_go, &g_q8p.mu);
        if (g_q8p.shutdown) { qmxy_mutex_unlock(&g_q8p.mu); break; }
        my_gen = g_q8p.gen;
        int n = g_q8p.n_reqs;
        int raw = g_q8p.raw_mode;
        qmxy_mutex_unlock(&g_q8p.mu);

        for (;;) {
            int i = atomic_fetch_add_explicit(&g_q8p.next_req, 1, memory_order_relaxed);
            if (i >= n) break;
            int rc = raw
                ? q8_pread_row_raw128(&g_q8p.r_reqs[i])
                : qmxy_q8_pread_row(g_q8p.f_reqs[i].fd_rows, g_q8p.f_reqs[i].fd_scales,
                                    g_q8p.f_reqs[i].row_off, g_q8p.f_reqs[i].scale_off,
                                    g_q8p.f_reqs[i].row_idx, 128, g_q8p.f_reqs[i].dst);
            if (rc != 0) atomic_store_explicit(&g_q8p.err, 1, memory_order_release);
        }
        int done = atomic_fetch_add_explicit(&g_q8p.workers_done, 1, memory_order_acq_rel) + 1;
        if (done == g_q8p.active_nt) {
            qmxy_mutex_lock(&g_q8p.mu);
            qmxy_cond_broadcast(&g_q8p.cv_done);
            qmxy_mutex_unlock(&g_q8p.mu);
        }
    }
    return NULL;
}

static void q8p_ensure_init(int nt) {
    if (!g_q8p.inited) {
        qmxy_mutex_init_safe(&g_q8p.mu);
        qmxy_cond_init_safe(&g_q8p.cv_go);
        qmxy_cond_init_safe(&g_q8p.cv_done);
        g_q8p.shutdown = 0;
        g_q8p.active_nt = 0;
        g_q8p.gen = 0;
        g_q8p.in_flight = 0;
        g_q8p.inited = 1;
    }
    if (nt > Q8P_MAX_WORKERS) nt = Q8P_MAX_WORKERS;
    while (g_q8p.active_nt < nt) {
        int tid = g_q8p.active_nt;
        qmxy_thread_create(&g_q8p.th[tid], q8p_worker, NULL);
        g_q8p.active_nt++;
    }
}

void qmxy_q8_pool_shutdown(void) {
    if (!g_q8p.inited) return;
    if (g_q8p.in_flight) qmxy_q8_pread_batch128_raw_wait();
    qmxy_mutex_lock(&g_q8p.mu);
    g_q8p.shutdown = 1;
    qmxy_cond_broadcast(&g_q8p.cv_go);
    qmxy_mutex_unlock(&g_q8p.mu);
    for (int t = 0; t < g_q8p.active_nt; t++) qmxy_thread_join(&g_q8p.th[t]);
    g_q8p.active_nt = 0;
    qmxy_cond_destroy_safe(&g_q8p.cv_go);
    qmxy_cond_destroy_safe(&g_q8p.cv_done);
    qmxy_mutex_destroy_safe(&g_q8p.mu);
    g_q8p.inited = 0;
}

int qmxy_q8_pread_batch128_raw_wait(void) {
    if (!g_q8p.in_flight) return 0;
    qmxy_mutex_lock(&g_q8p.mu);
    while (atomic_load_explicit(&g_q8p.workers_done, memory_order_acquire) < g_q8p.active_nt) {
        qmxy_cond_wait(&g_q8p.cv_done, &g_q8p.mu);
    }
    g_q8p.in_flight = 0;
    qmxy_mutex_unlock(&g_q8p.mu);
    return atomic_load_explicit(&g_q8p.err, memory_order_acquire) ? -1 : 0;
}

int qmxy_q8_pread_batch128_raw_begin(const qmxy_q8_raw_req_t *reqs, int n, int io_threads) {
    if (n <= 0) return 0;
    if (n > Q8P_MAX_REQS) return -1;
    if (g_q8p.in_flight) qmxy_q8_pread_batch128_raw_wait();
    if (io_threads < 1) io_threads = 1;
    if (io_threads > Q8P_MAX_WORKERS) io_threads = Q8P_MAX_WORKERS;
    if (n == 1 || io_threads == 1) {
        for (int i = 0; i < n; i++) {
            if (q8_pread_row_raw128(&reqs[i]) != 0) return -1;
        }
        return 0;
    }
    int nt = (io_threads < n) ? io_threads : n;
    q8p_ensure_init(nt);
    qmxy_mutex_lock(&g_q8p.mu);
    memcpy(g_q8p.r_reqs, reqs, (size_t)n * sizeof(qmxy_q8_raw_req_t));
    g_q8p.n_reqs = n;
    g_q8p.raw_mode = 1;
    atomic_store_explicit(&g_q8p.next_req, 0, memory_order_relaxed);
    atomic_store_explicit(&g_q8p.workers_done, 0, memory_order_relaxed);
    atomic_store_explicit(&g_q8p.err, 0, memory_order_relaxed);
    g_q8p.in_flight = 1;
    g_q8p.gen++;
    qmxy_cond_broadcast(&g_q8p.cv_go);
    qmxy_mutex_unlock(&g_q8p.mu);
    return 0;
}

int qmxy_q8_pread_batch128(const qmxy_q8_req_t *reqs, int n, int io_threads) {
    if (n <= 0) return 0;
    if (n > Q8P_MAX_REQS) {
        for (int off = 0; off < n; off += Q8P_MAX_REQS) {
            int ch = (n - off > Q8P_MAX_REQS) ? Q8P_MAX_REQS : (n - off);
            if (qmxy_q8_pread_batch128(reqs + off, ch, io_threads) != 0) return -1;
        }
        return 0;
    }
    if (g_q8p.in_flight) qmxy_q8_pread_batch128_raw_wait();
    if (n == 1 || io_threads <= 1) {
        for (int i = 0; i < n; i++) {
            if (qmxy_q8_pread_row(reqs[i].fd_rows, reqs[i].fd_scales, reqs[i].row_off, reqs[i].scale_off, reqs[i].row_idx, 128, reqs[i].dst) != 0) return -1;
        }
        return 0;
    }
    int nt = (io_threads > Q8P_MAX_WORKERS) ? Q8P_MAX_WORKERS : io_threads;
    if (nt > n) nt = n;
    q8p_ensure_init(nt);
    qmxy_mutex_lock(&g_q8p.mu);
    memcpy(g_q8p.f_reqs, reqs, (size_t)n * sizeof(qmxy_q8_req_t));
    g_q8p.n_reqs = n;
    g_q8p.raw_mode = 0;
    atomic_store_explicit(&g_q8p.next_req, 0, memory_order_relaxed);
    atomic_store_explicit(&g_q8p.workers_done, 0, memory_order_relaxed);
    atomic_store_explicit(&g_q8p.err, 0, memory_order_relaxed);
    g_q8p.in_flight = 1;
    g_q8p.gen++;
    qmxy_cond_broadcast(&g_q8p.cv_go);
    qmxy_mutex_unlock(&g_q8p.mu);
    return qmxy_q8_pread_batch128_raw_wait();
}

/* Persistent hot-expert frequency tracker & startup bulk-prewarm (0% quality change, 100% bit-exact!) */
typedef struct {
    int layer;
    int eid;
    uint32_t freq;
} hot_exp_item_t;

static int cmp_hot_exp_desc(const void *a, const void *b) {
    const hot_exp_item_t *x = (const hot_exp_item_t *)a, *y = (const hot_exp_item_t *)b;
    if (y->freq != x->freq) return (y->freq > x->freq) ? 1 : -1;
    if (x->layer != y->layer) return x->layer - y->layer;
    return x->eid - y->eid;
}
static int cmp_hot_exp_lba(const void *a, const void *b) {
    const hot_exp_item_t *x = (const hot_exp_item_t *)a, *y = (const hot_exp_item_t *)b;
    if (x->layer != y->layer) return x->layer - y->layer;
    return x->eid - y->eid;
}

int qmxy_lru_save_hot_freq(const qmxy_expert_lru_t *lru, const char *path) {
    if (!lru || !lru->exp_freq || !path || !path[0]) return -1;
    char tmp[1100];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    uint32_t hdr[3] = { 0x31485146u, (uint32_t)lru->n_layers, (uint32_t)lru->n_experts };
    size_t map_n = (size_t)lru->n_layers * (size_t)lru->n_experts;
    int ok = (fwrite(hdr, sizeof(uint32_t), 3, f) == 3 &&
              fwrite(lru->exp_freq, sizeof(uint32_t), map_n, f) == map_n);
    fclose(f);
    if (!ok) { remove(tmp); return -1; }
    if (rename(tmp, path) != 0) { remove(tmp); return -1; }
    return 0;
}

typedef struct {
    qmxy_expert_lru_t *lru;
    const hot_exp_item_t *items;
    const int *slots;
    int n;
    atomic_int next_i;
    atomic_int err;
} hot_pw_ctx_t;

static void hot_pw_worker(int tid, int nt, void *v) {
    (void)tid; (void)nt;
    hot_pw_ctx_t *c = (hot_pw_ctx_t *)v;
    qmxy_expert_lru_t *lru = c->lru;
    for (;;) {
        int i = atomic_fetch_add_explicit(&c->next_i, 1, memory_order_relaxed);
        if (i >= c->n) break;
        int l = c->items[i].layer, eid = c->items[i].eid, sl = c->slots[i];
        uint8_t *dst = lru->slots[sl].buf;
        int rc = 0;
        if (lru->single_file) {
            rc = pread_full(lru->fd_gu[l], dst, lru->pair_bytes, (qmxy_off_t)eid * (qmxy_off_t)lru->pair_bytes);
        } else {
            rc = pread_full(lru->fd_gu[l], dst, lru->gu_bytes, (qmxy_off_t)eid * (qmxy_off_t)lru->gu_bytes);
            if (rc == 0) rc = pread_full(lru->fd_dn[l], dst + lru->gu_bytes, lru->dn_bytes, (qmxy_off_t)eid * (qmxy_off_t)lru->dn_bytes);
        }
        if (rc != 0) atomic_store_explicit(&c->err, 1, memory_order_relaxed);
    }
}

int qmxy_lru_prewarm_hot(qmxy_expert_lru_t *lru, const char *path, int io_threads) {
    if (!lru || !lru->exp_freq || !path || !path[0] || lru->n_slots <= 0) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    uint32_t hdr[3] = {0, 0, 0};
    size_t map_n = (size_t)lru->n_layers * (size_t)lru->n_experts;
    if (fread(hdr, sizeof(uint32_t), 3, f) != 3 ||
        hdr[0] != 0x31485146u || (int)hdr[1] != lru->n_layers || (int)hdr[2] != lru->n_experts) {
        fclose(f);
        return 0;
    }
    uint32_t *disk_freq = malloc(map_n * sizeof(uint32_t));
    if (!disk_freq) { fclose(f); return 0; }
    if (fread(disk_freq, sizeof(uint32_t), map_n, f) != map_n) {
        free(disk_freq); fclose(f); return 0;
    }
    fclose(f);
    uint32_t max_f = 0;
    for (size_t i = 0; i < map_n; i++) if (disk_freq[i] > max_f) max_f = disk_freq[i];
    int shift = (max_f > 1000000u) ? 1 : 0;
    hot_exp_item_t *items = malloc(map_n * sizeof(hot_exp_item_t));
    if (!items) { free(disk_freq); return 0; }
    int n_nz = 0;
    for (int l = 0; l < lru->n_layers; l++) {
        for (int e = 0; e < lru->n_experts; e++) {
            uint32_t fr = disk_freq[(size_t)l * (size_t)lru->n_experts + (size_t)e] >> shift;
            lru->exp_freq[(size_t)l * (size_t)lru->n_experts + (size_t)e] = fr;
            if (fr > 0) items[n_nz++] = (hot_exp_item_t){ l, e, fr };
        }
    }
    free(disk_freq);
    if (n_nz == 0) { free(items); return 0; }
    qsort(items, (size_t)n_nz, sizeof(hot_exp_item_t), cmp_hot_exp_desc);
    /* Cap startup prewarm at 40% of LRU slots (override via FEQ_HOT_PREWARM_PCT) so mmap'd dense weights stay 100% resident on 8 GiB laptops! */
    int pct = (lru->n_slots >= 10240) ? 100 : ((lru->n_slots >= 4096) ? 85 : 40);
    const char *env_pct = getenv("FEQ_HOT_PREWARM_PCT");
    if (env_pct && atoi(env_pct) > 0 && atoi(env_pct) <= 100) pct = atoi(env_pct);
    int slot_cap = (lru->n_slots * pct) / 100;
    if (slot_cap < 1) slot_cap = 1;
    int n_load = (n_nz < slot_cap) ? n_nz : slot_cap;
    /* Sort selected hot experts by ascending (layer, eid) for sequential NVMe streaming! */
    qsort(items, (size_t)n_load, sizeof(hot_exp_item_t), cmp_hot_exp_lba);
    int *slots = malloc((size_t)n_load * sizeof(int));
    if (!slots) { free(items); return 0; }
    int n_ok = 0;
    for (int i = 0; i < n_load; i++) {
        int l = items[i].layer, eid = items[i].eid;
        if (lru->map[l * lru->n_experts + eid] >= 0) continue;
        int sl = -1;
        for (int s = 0; s < lru->n_slots; s++) {
            if (lru->slots[s].layer < 0) { sl = s; break; }
        }
        if (sl < 0) break;
        lru->slots[sl].layer = l;
        lru->slots[sl].expert_id = eid;
        lru->slots[sl].use_count = 1;
        lru->slots[sl].last_use = ++lru->clock;
        lru->map[l * lru->n_experts + eid] = sl;
        items[n_ok] = items[i];
        slots[n_ok] = sl;
        n_ok++;
    }
    if (n_ok > 0) {
        hot_pw_ctx_t ctx;
        ctx.lru = lru; ctx.items = items; ctx.slots = slots; ctx.n = n_ok;
        atomic_init(&ctx.next_i, 0);
        atomic_init(&ctx.err, 0);
        int nt = io_threads < 1 ? 1 : (io_threads > 12 ? 12 : io_threads);
        if (nt > n_ok) nt = n_ok;
        qmxy_parallel_run(nt, hot_pw_worker, &ctx);
        if (atomic_load(&ctx.err) != 0) {
            for (int i = 0; i < n_ok; i++) {
                int sl = slots[i];
                lru->map[lru->slots[sl].layer * lru->n_experts + lru->slots[sl].expert_id] = -1;
                lru->slots[sl].layer = -1;
                lru->slots[sl].expert_id = -1;
            }
            n_ok = 0;
        }
    }
    free(slots);
    free(items);
    return n_ok;
}
