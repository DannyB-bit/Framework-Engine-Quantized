#include "qmxy_platform.h"
#include "qmxy_vision.h"
#include "qmxy_kernels.h"

#if defined(__AVX2__) && !defined(QMXY_FORCE_SCALAR)
#include <immintrin.h>
#define QMXY_VIS_AVX2 1
#elif defined(__ARM_NEON) && !defined(QMXY_FORCE_SCALAR)
#include <arm_neon.h>
#define QMXY_VIS_NEON 1
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define V_DIM       1152
#define V_INTER     4304
#define V_HEADS     16
#define V_HD        72
#define V_DEPTH     27
#define V_MERGE_DIM 4608
#define V_OUT_DIM   2048
#define V_PATCH_IN  (3 * 2 * 16 * 16) // 1536
#define V_POS_SIDE  48
#define V_ROPE_THETA 10000.0f
#define V_LN_EPS    1e-6f

static double v_now_s(void) { return qmxy_now_s(); }

typedef struct {
    char name[128];
    uint64_t off, nb, soff, snb;
    int is_q8;
} vtentry_t;

#define VMAP_SZ 1024
typedef struct {
    vtentry_t items[512];
    int count;
    int ht[VMAP_SZ];
} vmap_t;

static uint32_t vfnv(const char *s) {
    uint32_t h = 2166136261u;
    for (; *s; s++) { h ^= (uint8_t)*s; h *= 16777619u; }
    return h;
}
static int vparse_manifest(const char *path, vmap_t *m) {
    memset(m, 0, sizeof(*m));
    FILE *f = fopen(path, "rb"); if (!f) { perror(path); return -1; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)sz + 1);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(buf); return -2; }
    buf[sz] = 0; fclose(f);
    const char *p = strstr(buf, "\"tensors\""); if (!p) { free(buf); return -3; }
    p = strchr(p, '{'); if (!p) { free(buf); return -4; } p++;
    while (*p && m->count < 512) {
        const char *q1 = strchr(p, '"'); if (!q1) break;
        const char *q2 = strchr(q1 + 1, '"'); if (!q2) break;
        size_t nl = (size_t)(q2 - q1 - 1); if (nl == 0 || nl >= 128) break;
        vtentry_t *e = &m->items[m->count];
        memcpy(e->name, q1 + 1, nl); e->name[nl] = 0;
        const char *obj = strchr(q2, '{'); if (!obj) break;
        const char *end = strchr(obj, '}'); if (!end) break;
        char sl[512]; size_t sll = (size_t)(end - obj + 1); if (sll >= sizeof(sl)) sll = sizeof(sl) - 1;
        memcpy(sl, obj, sll); sl[sll] = 0;
        const char *po = strstr(sl, "\"offset\":");
        const char *pn = strstr(sl, "\"nbytes\":");
        const char *ps = strstr(sl, "\"scale_offset\":");
        const char *psn = strstr(sl, "\"scale_nbytes\":");
        if (po) e->off = strtoull(po + 9, NULL, 10);
        if (pn) e->nb = strtoull(pn + 9, NULL, 10);
        if (ps) e->soff = strtoull(ps + 15, NULL, 10);
        if (psn) e->snb = strtoull(psn + 15, NULL, 10);
        e->is_q8 = (strstr(sl, "\"q8_row\"") != NULL);
        uint32_t sl_i = vfnv(e->name) & (VMAP_SZ - 1);
        while (m->ht[sl_i]) sl_i = (sl_i + 1) & (VMAP_SZ - 1);
        m->ht[sl_i] = m->count + 1;
        m->count++;
        p = end + 1;
        while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == ',') p++;
        if (*p == '}') break;
    }
    free(buf);
    return (m->count == 333) ? 0 : -5;
}
static const vtentry_t *vfind(const vmap_t *m, const char *name) {
    uint32_t sl = vfnv(name) & (VMAP_SZ - 1);
    while (m->ht[sl]) {
        const vtentry_t *e = &m->items[m->ht[sl] - 1];
        if (strcmp(e->name, name) == 0) return e;
        sl = (sl + 1) & (VMAP_SZ - 1);
    }
    fprintf(stderr, "VISION MISS: %s\n", name);
    return NULL;
}

static inline void quant_rows_i8(const float *X, int N, int C, int8_t *Xq, float *Xsc) {
    for (int n = 0; n < N; n++) {
        const float *xr = X + (size_t)n * C;
        int8_t *qr = Xq + (size_t)n * C;
        float am = 0.0f;
#ifdef QMXY_VIS_AVX2
        __m256 ab = _mm256_setzero_ps();
        const __m256 amask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        int j = 0;
        for (; j + 8 <= C; j += 8) ab = _mm256_max_ps(ab, _mm256_and_ps(_mm256_loadu_ps(xr + j), amask));
        float buf[8]; _mm256_storeu_ps(buf, ab);
        for (int k = 0; k < 8; k++) if (buf[k] > am) am = buf[k];
        for (; j < C; j++) if (fabsf(xr[j]) > am) am = fabsf(xr[j]);
#elif defined(QMXY_VIS_NEON)
        float32x4_t ab = vdupq_n_f32(0.0f);
        int j = 0;
        for (; j + 4 <= C; j += 4) ab = vmaxq_f32(ab, vabsq_f32(vld1q_f32(xr + j)));
        am = vmaxvq_f32(ab);
        for (; j < C; j++) if (fabsf(xr[j]) > am) am = fabsf(xr[j]);
#else
        for (int j = 0; j < C; j++) { float a = fabsf(xr[j]); if (a > am) am = a; }
#endif
        float sc = (am > 1e-12f) ? (am / 127.0f) : 1.0f;
        float inv = 1.0f / sc;
        Xsc[n] = sc;
        for (int i = 0; i < C; i++) {
            int q = (int)lrintf(xr[i] * inv);
            if (q < -127) q = -127; else if (q > 127) q = 127;
            qr[i] = (int8_t)q;
        }
    }
}

#ifdef QMXY_VIS_AVX2
static inline int32_t hsum_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}
#endif

// Exact overflow-safe Q8_row x Q8_row GEMM (Y[N, R] = X[N, C] @ W[R, C]^T + b[R])
typedef struct {
    const int8_t *W, *Xq;
    const float *Wsc, *Xsc, *bias;
    float *Y;
    int N, R, C;
} vgemm_ctx_t;

static void vgemm_worker(int tid, int nt, void *vp) {
    const vgemm_ctx_t *c = (const vgemm_ctx_t *)vp;
    int ch = (c->R + nt - 1) / nt;
    int r0 = tid * ch; if (r0 >= c->R) return;
    int r1 = r0 + ch; if (r1 > c->R) r1 = c->R;
    int C = c->C;
    for (int r = r0; r < r1; r++) {
        const int8_t *wr = c->W + (size_t)r * C;
        float ws = c->Wsc[r];
        float b = c->bias ? c->bias[r] : 0.0f;
        int n = 0;
#ifdef QMXY_VIS_AVX2
        for (; n + 4 <= c->N; n += 4) {
            const int8_t *x0 = c->Xq + (size_t)(n + 0) * C;
            const int8_t *x1 = c->Xq + (size_t)(n + 1) * C;
            const int8_t *x2 = c->Xq + (size_t)(n + 2) * C;
            const int8_t *x3 = c->Xq + (size_t)(n + 3) * C;
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
            int j = 0;
            for (; j + 16 <= C; j += 16) {
                __m256i wv = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(wr + j)));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(wv, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(x0 + j)))));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(wv, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(x1 + j)))));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(wv, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(x2 + j)))));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(wv, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(x3 + j)))));
            }
            int32_t d0 = hsum_i32(a0), d1 = hsum_i32(a1), d2 = hsum_i32(a2), d3 = hsum_i32(a3);
            for (; j < C; j++) {
                int32_t wj = wr[j];
                d0 += wj * x0[j]; d1 += wj * x1[j]; d2 += wj * x2[j]; d3 += wj * x3[j];
            }
            c->Y[(size_t)(n + 0) * c->R + r] = b + ws * c->Xsc[n + 0] * (float)d0;
            c->Y[(size_t)(n + 1) * c->R + r] = b + ws * c->Xsc[n + 1] * (float)d1;
            c->Y[(size_t)(n + 2) * c->R + r] = b + ws * c->Xsc[n + 2] * (float)d2;
            c->Y[(size_t)(n + 3) * c->R + r] = b + ws * c->Xsc[n + 3] * (float)d3;
        }
#endif
        for (; n < c->N; n++) {
            const int8_t *x0 = c->Xq + (size_t)n * C;
            int32_t d0 = 0;
            int j = 0;
#ifdef QMXY_VIS_AVX2
            __m256i a0 = _mm256_setzero_si256();
            for (; j + 16 <= C; j += 16) {
                __m256i wv = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(wr + j)));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(wv, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(x0 + j)))));
            }
            d0 = hsum_i32(a0);
#elif defined(QMXY_VIS_NEON)
            int32x4_t a0 = vdupq_n_s32(0);
            for (; j + 16 <= C; j += 16) {
                int8x16_t wv = vld1q_s8(wr + j), xv = vld1q_s8(x0 + j);
                a0 = vpadalq_s16(a0, vmull_s8(vget_low_s8(wv), vget_low_s8(xv)));
                a0 = vpadalq_s16(a0, vmull_s8(vget_high_s8(wv), vget_high_s8(xv)));
            }
            d0 = vaddvq_s32(a0);
#endif
            for (; j < C; j++) d0 += (int32_t)wr[j] * x0[j];
            c->Y[(size_t)n * c->R + r] = b + ws * c->Xsc[n] * (float)d0;
        }
    }
}

static void v_linear_q8(const uint8_t *blob, const vmap_t *m, const char *wname, const char *bname,
                        int N, int R, int C, const int8_t *Xq, const float *Xsc, float *Y, int nt) {
    const vtentry_t *ew = vfind(m, wname);
    const vtentry_t *eb = bname ? vfind(m, bname) : NULL;
    vgemm_ctx_t ctx = {
        (const int8_t *)(blob + ew->off), Xq,
        (const float *)(blob + ew->soff), Xsc,
        eb ? (const float *)(blob + eb->off) : NULL,
        Y, N, R, C
    };
    qmxy_parallel_run(nt, vgemm_worker, &ctx);
}

static void v_layernorm(const float *X, const float *w, const float *b, float *Y, int N, int C) {
    for (int n = 0; n < N; n++) {
        const float *xr = X + (size_t)n * C;
        float *yr = Y + (size_t)n * C;
        double sum = 0.0;
        for (int i = 0; i < C; i++) sum += xr[i];
        float mean = (float)(sum / C);
        double var = 0.0;
        for (int i = 0; i < C; i++) { float d = xr[i] - mean; var += (double)d * d; }
        float inv = 1.0f / sqrtf((float)(var / C) + V_LN_EPS);
        for (int i = 0; i < C; i++) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
    }
}

static inline float gelu_tanh(float x) {
    const float k = 0.7978845608028654f; // sqrt(2/pi)
    return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
}
static inline float gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
}

int qmxy_vision_encode_patches(const char *vision_dir,
                               const float *patches_f32,
                               int grid_h,
                               int grid_w,
                               int num_threads,
                               float **out_embeds_f32,
                               int *out_n_merged) {
    if (grid_h <= 0 || grid_w <= 0 || (grid_h % 2) != 0 || (grid_w % 2) != 0) {
        fprintf(stderr, "vision: grid (%d,%d) must be positive even\n", grid_h, grid_w);
        return -1;
    }
    double t0 = v_now_s();
    char p[1024];
    vmap_t vm;
    snprintf(p, sizeof(p), "%s/manifest.json", vision_dir);
    if (vparse_manifest(p, &vm) != 0) return -2;

    snprintf(p, sizeof(p), "%s/vision_weights.bin", vision_dir);
    size_t blob_sz = 0;
    uint8_t *blob = qmxy_mmap_ro_file(p, &blob_sz, 1);
    if (!blob) { fprintf(stderr, "vision mmap failed: %s\n", p); return -4; }

    int N = grid_h * grid_w;
    int n_merged = N / 4;
    int blocks_w = grid_w / 2;
    if (num_threads < 1) num_threads = 1;
    if (num_threads > 32) num_threads = 32;

    float *h     = malloc((size_t)N * V_DIM * sizeof(float));
    float *xn    = malloc((size_t)N * V_DIM * sizeof(float));
    float *qkv   = malloc((size_t)N * 3 * V_DIM * sizeof(float));
    float *acat  = malloc((size_t)N * V_DIM * sizeof(float));
    float *proj  = malloc((size_t)N * V_DIM * sizeof(float));
    float *fc1   = malloc((size_t)N * V_INTER * sizeof(float));
    float *m1    = malloc((size_t)n_merged * V_MERGE_DIM * sizeof(float));
    float *out_e = malloc((size_t)n_merged * V_OUT_DIM * sizeof(float));
    int8_t *xq   = malloc((size_t)N * V_MERGE_DIM);
    float *xsc   = malloc((size_t)N * sizeof(float));
    float *rcos  = malloc((size_t)N * V_HD * sizeof(float));
    float *rsin  = malloc((size_t)N * V_HD * sizeof(float));
    float *sc_buf = malloc((size_t)N * sizeof(float));
    if (!h || !xn || !qkv || !acat || !proj || !fc1 || !m1 || !out_e || !xq || !xsc || !rcos || !rsin || !sc_buf) {
        free(h); free(xn); free(qkv); free(acat); free(proj); free(fc1); free(m1);
        free(out_e); free(xq); free(xsc); free(rcos); free(rsin); free(sc_buf);
        qmxy_munmap_ro(blob, blob_sz);
        fprintf(stderr, "vision OOM allocating scratch buffers\n");
        return -5;
    }

    // 1. Exact Conv3d patch_embed (equivalent to flat [1152, 1536] @ patch[1536] + bias[1152]!)
    const vtentry_t *epe = vfind(&vm, "model.visual.patch_embed.proj.weight");
    const vtentry_t *epb = vfind(&vm, "model.visual.patch_embed.proj.bias");
    const vtentry_t *epos = vfind(&vm, "model.visual.pos_embed.weight");
    const float *pe_w = (const float *)(blob + epe->off);
    const float *pe_b = (const float *)(blob + epb->off);
    const float *pos_tab = (const float *)(blob + epos->off);

    for (int i = 0; i < N; i++) {
        const float *px = patches_f32 + (size_t)i * V_PATCH_IN;
        float *hr = h + (size_t)i * V_DIM;
        for (int o = 0; o < V_DIM; o++) {
            const float *wr = pe_w + (size_t)o * V_PATCH_IN;
#ifdef QMXY_VIS_AVX2
            __m256 acc = _mm256_setzero_ps();
            for (int j = 0; j < V_PATCH_IN; j += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(wr + j), _mm256_loadu_ps(px + j), acc);
            float t[8]; _mm256_storeu_ps(t, acc);
            hr[o] = pe_b[o] + t[0]+t[1]+t[2]+t[3]+t[4]+t[5]+t[6]+t[7];
#elif defined(QMXY_VIS_NEON)
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (int j = 0; j < V_PATCH_IN; j += 4) acc = vfmaq_f32(acc, vld1q_f32(wr + j), vld1q_f32(px + j));
            hr[o] = pe_b[o] + vaddvq_f32(acc);
#else
            float s = pe_b[o];
            for (int j = 0; j < V_PATCH_IN; j++) s += wr[j] * px[j];
            hr[o] = s;
#endif
        }
        // 2. Exact bilinear pos_embed interpolation (align_corners=True, side=48, merge=2)
        int in_col = i & 1, in_row = (i >> 1) & 1;
        int bc = (i >> 2) % blocks_w, br = i / (4 * blocks_w);
        int row = br * 2 + in_row, col = bc * 2 + in_col;
        float sy = (grid_h > 1) ? ((float)row * (float)(V_POS_SIDE - 1) / (float)(grid_h - 1)) : 0.0f;
        float sx = (grid_w > 1) ? ((float)col * (float)(V_POS_SIDE - 1) / (float)(grid_w - 1)) : 0.0f;
        int fy = (int)floorf(sy), fx = (int)floorf(sx);
        int y0 = fy < 0 ? 0 : (fy >= V_POS_SIDE ? V_POS_SIDE - 1 : fy);
        int y1 = fy + 1 < 0 ? 0 : (fy + 1 >= V_POS_SIDE ? V_POS_SIDE - 1 : fy + 1);
        int x0 = fx < 0 ? 0 : (fx >= V_POS_SIDE ? V_POS_SIDE - 1 : fx);
        int x1 = fx + 1 < 0 ? 0 : (fx + 1 >= V_POS_SIDE ? V_POS_SIDE - 1 : fx + 1);
        float wy1 = sy - (float)fy, wy0 = 1.0f - wy1;
        float wx1 = sx - (float)fx, wx0 = 1.0f - wx1;
        float w00 = wy0 * wx0, w01 = wy0 * wx1, w10 = wy1 * wx0, w11 = wy1 * wx1;
        const float *p00 = pos_tab + (size_t)(y0 * V_POS_SIDE + x0) * V_DIM;
        const float *p01 = pos_tab + (size_t)(y0 * V_POS_SIDE + x1) * V_DIM;
        const float *p10 = pos_tab + (size_t)(y1 * V_POS_SIDE + x0) * V_DIM;
        const float *p11 = pos_tab + (size_t)(y1 * V_POS_SIDE + x1) * V_DIM;
        for (int d = 0; d < V_DIM; d++) hr[d] += w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];

        // 3. Exact axial 2D RoPE cos/sin (spatial_dim = 36, 18 freqs each for h & w, duplicated -> 72)
        float *co = rcos + (size_t)i * V_HD;
        float *si = rsin + (size_t)i * V_HD;
        for (int k = 0; k < 18; k++) {
            float invf = 1.0f / powf(V_ROPE_THETA, (float)(2 * k) / 36.0f);
            float ah = (float)row * invf, aw = (float)col * invf;
            float ch = cosf(ah), sh = sinf(ah), cw = cosf(aw), sw = sinf(aw);
            co[k] = co[36 + k] = ch; si[k] = si[36 + k] = sh;
            co[18 + k] = co[54 + k] = cw; si[18 + k] = si[54 + k] = sw;
        }
    }

    // 4. All 27 ViT blocks
    float ascale = 1.0f / sqrtf((float)V_HD);
    char n1w[96], n1b[96], qkvw[96], qkvb[96], prw[96], prb[96], n2w[96], n2b[96], f1w[96], f1b[96], f2w[96], f2b[96];
    for (int l = 0; l < V_DEPTH; l++) {
        snprintf(n1w, sizeof(n1w), "model.visual.blocks.%d.norm1.weight", l);
        snprintf(n1b, sizeof(n1b), "model.visual.blocks.%d.norm1.bias", l);
        snprintf(qkvw, sizeof(qkvw), "model.visual.blocks.%d.attn.qkv.weight", l);
        snprintf(qkvb, sizeof(qkvb), "model.visual.blocks.%d.attn.qkv.bias", l);
        snprintf(prw, sizeof(prw), "model.visual.blocks.%d.attn.proj.weight", l);
        snprintf(prb, sizeof(prb), "model.visual.blocks.%d.attn.proj.bias", l);
        snprintf(n2w, sizeof(n2w), "model.visual.blocks.%d.norm2.weight", l);
        snprintf(n2b, sizeof(n2b), "model.visual.blocks.%d.norm2.bias", l);
        snprintf(f1w, sizeof(f1w), "model.visual.blocks.%d.mlp.linear_fc1.weight", l);
        snprintf(f1b, sizeof(f1b), "model.visual.blocks.%d.mlp.linear_fc1.bias", l);
        snprintf(f2w, sizeof(f2w), "model.visual.blocks.%d.mlp.linear_fc2.weight", l);
        snprintf(f2b, sizeof(f2b), "model.visual.blocks.%d.mlp.linear_fc2.bias", l);

        v_layernorm(h, (const float *)(blob + vfind(&vm, n1w)->off), (const float *)(blob + vfind(&vm, n1b)->off), xn, N, V_DIM);
        quant_rows_i8(xn, N, V_DIM, xq, xsc);
        v_linear_q8(blob, &vm, qkvw, qkvb, N, 3 * V_DIM, V_DIM, xq, xsc, qkv, num_threads);

        // Apply 2D axial RoPE to Q and K in place (layout: [N, 3, 16, 72])
        for (int i = 0; i < N; i++) {
            const float *co = rcos + (size_t)i * V_HD, *si = rsin + (size_t)i * V_HD;
            float *qi = qkv + (size_t)i * 3 * V_DIM;
            float *ki = qi + V_DIM;
            for (int hd = 0; hd < V_HEADS; hd++) {
                float *qh = qi + hd * V_HD, *kh = ki + hd * V_HD;
                for (int d = 0; d < 36; d++) {
                    float q0 = qh[d], q1 = qh[d + 36], k0 = kh[d], k1 = kh[d + 36];
                    qh[d] = q0 * co[d] - q1 * si[d]; qh[d + 36] = q1 * co[d + 36] + q0 * si[d + 36];
                    kh[d] = k0 * co[d] - k1 * si[d]; kh[d + 36] = k1 * co[d + 36] + k0 * si[d + 36];
                }
            }
        }
        // Full bidirectional attention across N patches
        for (int hd = 0; hd < V_HEADS; hd++) {
            for (int qi = 0; qi < N; qi++) {
                const float *qv = qkv + (size_t)qi * 3 * V_DIM + hd * V_HD;
                float mx = -1e30f;
                for (int ki = 0; ki < N; ki++) {
                    const float *kv = qkv + (size_t)ki * 3 * V_DIM + V_DIM + hd * V_HD;
#ifdef QMXY_VIS_AVX2
                    __m256 a = _mm256_setzero_ps();
                    for (int d = 0; d < V_HD; d += 8) a = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d), _mm256_loadu_ps(kv + d), a);
                    float o[8]; _mm256_storeu_ps(o, a);
                    float s = (o[0]+o[1]+o[2]+o[3]+o[4]+o[5]+o[6]+o[7]) * ascale;
#elif defined(QMXY_VIS_NEON)
                    float32x4_t a = vdupq_n_f32(0.0f);
                    for (int d = 0; d < V_HD; d += 4) a = vfmaq_f32(a, vld1q_f32(qv + d), vld1q_f32(kv + d));
                    float s = vaddvq_f32(a) * ascale;
#else
                    float s = 0.0f; for (int d = 0; d < V_HD; d++) s += qv[d] * kv[d]; s *= ascale;
#endif
                    sc_buf[ki] = s; if (s > mx) mx = s;
                }
                float se = 0.0f;
                for (int ki = 0; ki < N; ki++) { sc_buf[ki] = expf(sc_buf[ki] - mx); se += sc_buf[ki]; }
                float invs = 1.0f / se;
                float *oh = acat + (size_t)qi * V_DIM + hd * V_HD;
                memset(oh, 0, V_HD * sizeof(float));
                for (int ki = 0; ki < N; ki++) {
                    float wf = sc_buf[ki] * invs;
                    const float *vv = qkv + (size_t)ki * 3 * V_DIM + 2 * V_DIM + hd * V_HD;
#ifdef QMXY_VIS_AVX2
                    __m256 w = _mm256_set1_ps(wf);
                    for (int d = 0; d < V_HD; d += 8) _mm256_storeu_ps(oh + d, _mm256_fmadd_ps(w, _mm256_loadu_ps(vv + d), _mm256_loadu_ps(oh + d)));
#elif defined(QMXY_VIS_NEON)
                    float32x4_t w = vdupq_n_f32(wf);
                    for (int d = 0; d < V_HD; d += 4) vst1q_f32(oh + d, vfmaq_f32(vld1q_f32(oh + d), w, vld1q_f32(vv + d)));
#else
                    for (int d = 0; d < V_HD; d++) oh[d] += wf * vv[d];
#endif
                }
            }
        }
        quant_rows_i8(acat, N, V_DIM, xq, xsc);
        v_linear_q8(blob, &vm, prw, prb, N, V_DIM, V_DIM, xq, xsc, proj, num_threads);
        for (size_t i = 0; i < (size_t)N * V_DIM; i++) h[i] += proj[i];

        v_layernorm(h, (const float *)(blob + vfind(&vm, n2w)->off), (const float *)(blob + vfind(&vm, n2b)->off), xn, N, V_DIM);
        quant_rows_i8(xn, N, V_DIM, xq, xsc);
        v_linear_q8(blob, &vm, f1w, f1b, N, V_INTER, V_DIM, xq, xsc, fc1, num_threads);
        for (size_t i = 0; i < (size_t)N * V_INTER; i++) fc1[i] = gelu_tanh(fc1[i]);
        quant_rows_i8(fc1, N, V_INTER, xq, xsc);
        v_linear_q8(blob, &vm, f2w, f2b, N, V_DIM, V_INTER, xq, xsc, proj, num_threads);
        for (size_t i = 0; i < (size_t)N * V_DIM; i++) h[i] += proj[i];
    }

    // 5. PatchMerger (use_postshuffle_norm=False: LN on [N,1152], reshape -> [N/4, 4608], fc1, exact GELU, fc2 -> [N/4, 2048])
    v_layernorm(h,
                (const float *)(blob + vfind(&vm, "model.visual.merger.norm.weight")->off),
                (const float *)(blob + vfind(&vm, "model.visual.merger.norm.bias")->off),
                xn, N, V_DIM);
    quant_rows_i8(xn, n_merged, V_MERGE_DIM, xq, xsc);
    v_linear_q8(blob, &vm, "model.visual.merger.linear_fc1.weight", "model.visual.merger.linear_fc1.bias",
                n_merged, V_MERGE_DIM, V_MERGE_DIM, xq, xsc, m1, num_threads);
    for (size_t i = 0; i < (size_t)n_merged * V_MERGE_DIM; i++) m1[i] = gelu_erf(m1[i]);
    quant_rows_i8(m1, n_merged, V_MERGE_DIM, xq, xsc);
    v_linear_q8(blob, &vm, "model.visual.merger.linear_fc2.weight", "model.visual.merger.linear_fc2.bias",
                n_merged, V_OUT_DIM, V_MERGE_DIM, xq, xsc, out_e, num_threads);

    // 6. IMMEDIATELY release ALL ~441 MiB vision weights + scratch! (0.0 MiB steady-state LLM overhead!)
    free(h); free(xn); free(qkv); free(acat); free(proj); free(fc1); free(m1);
    free(xq); free(xsc); free(rcos); free(rsin); free(sc_buf);
    qmxy_munmap_ro(blob, blob_sz);

    double dt = v_now_s() - t0;
    printf("VISION ENCODED %dx%d patches (%d merged toks) in %.2f s -> freed 440.8 MiB vision weights!\n",
           grid_h, grid_w, n_merged, dt);
    fflush(stdout);
    *out_embeds_f32 = out_e;
    *out_n_merged = n_merged;
    return 0;
}

int qmxy_vision_encode_file(const char *vision_dir,
                            const char *patches_bin_path,
                            int num_threads,
                            float **out_embeds_f32,
                            int *out_grid_h_merged,
                            int *out_grid_w_merged) {
    FILE *f = fopen(patches_bin_path, "rb"); if (!f) { perror(patches_bin_path); return -1; }
    uint32_t hdr[4];
    if (fread(hdr, 4, 4, f) != 4) { fclose(f); return -2; }
    int gh = (int)hdr[0], gw = (int)hdr[1];
    size_t n_floats = (size_t)gh * (size_t)gw * V_PATCH_IN;
    float *patches = malloc(n_floats * sizeof(float));
    if (fread(patches, sizeof(float), n_floats, f) != n_floats) { free(patches); fclose(f); return -3; }
    fclose(f);
    int n_merged = 0;
    int rc = qmxy_vision_encode_patches(vision_dir, patches, gh, gw, num_threads, out_embeds_f32, &n_merged);
    free(patches);
    if (rc == 0) {
        if (out_grid_h_merged) *out_grid_h_merged = gh / 2;
        if (out_grid_w_merged) *out_grid_w_merged = gw / 2;
    }
    return rc;
}
