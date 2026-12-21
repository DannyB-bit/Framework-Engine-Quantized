// export_nvq2f68.c: Train universal 16x16x2 FEQ-NVQ2F-68 codebook & encode Qwen4-35B-A3B experts.
//
// Format (68 B / 256 FWHT-256 weights = 2.125 bpw, EXACT 4 KiB page-aligned):
//   [0..1]  fp16 s0       (LS-fitted block scale)
//   [2..3]  uint16 cbm    (4 x 4-bit codebook IDs, nibble g = group g in 0..3)
//   [4..67] uint8[4][16]  (per 64-weight group: 16B; lo nibble = (j, 32+j), hi nibble = (16+j, 48+j))
//
// Usage:
//   Train codebook + OOS receipt:
//     export_nvq2f68 train <q4_256_experts_dir> <out_cb_bin> <out_receipt_json>
//   Encode all 40 layers (2-thread default or -j N):
//     export_nvq2f68 encode <q4_256_experts_dir> <cb_bin> <out_dir> [n_threads] [layer_start] [layer_end]

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#define Q4_GU_BLKS 8192ULL
#define Q4_DN_BLKS 4096ULL
#define Q4_PAIR_BLKS (Q4_GU_BLKS + Q4_DN_BLKS) // 12288
#define Q4_PAIR_BYTES (Q4_PAIR_BLKS * 130ULL)   // 1,597,440 B
#define NVQ_BYTES 68ULL
#define NVQ_GU_BYTES (Q4_GU_BLKS * NVQ_BYTES)   // 557,056 B = 136 * 4096 B
#define NVQ_DN_BYTES (Q4_DN_BLKS * NVQ_BYTES)   // 278,528 B =  68 * 4096 B
#define NVQ_PAIR_BYTES (NVQ_GU_BYTES + NVQ_DN_BYTES) // 835,584 B = 204 * 4096 B
#define K_CB 16
#define K_ENT 16

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline float f16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    if (e == 0) {
        if (!m) { float f; memcpy(&f, &s, 4); return f; }
        e = 1; while (!(m & 0x400u)) { m <<= 1; e--; }
        m &= 0x3FFu;
        uint32_t u = s | ((e + 112u) << 23) | (m << 13);
        float f; memcpy(&f, &u, 4); return f;
    }
    if (e == 31) { uint32_t u = s | 0x7F800000u | (m << 13); float f; memcpy(&f, &u, 4); return f; }
    uint32_t u = s | ((e + 112u) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
#endif
}

static inline uint16_t f32_to_f16(float f) {
#if defined(__F16C__)
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    uint32_t x; memcpy(&x, &f, 4);
    uint16_t s = (uint16_t)((x >> 16) & 0x8000u);
    int32_t e = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) return s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
#endif
}

static inline void dequant_q4_256_block(const uint8_t *bp, float *out) {
    float sc = f16_to_f32(*(const uint16_t *)(bp + 128));
    for (int g = 0; g < 8; g++) {
        for (int j = 0; j < 16; j++) {
            uint8_t b = bp[g * 16 + j];
            out[g * 32 + j]      = (float)((int)(b & 0x0F) - 8) * sc;
            out[g * 32 + 16 + j] = (float)((int)(b >> 4) - 8) * sc;
        }
    }
}

// Precompute 16 codebooks in SoA layout for fast encoding
typedef struct {
    float c0[K_CB][K_ENT];
    float c1[K_CB][K_ENT];
    float cn2[K_CB][K_ENT]; // 0.5 * (c0^2 + c1^2)
} cb_soa_t;

static void build_soa(const float cb[K_CB][K_ENT][2], cb_soa_t *soa) {
    for (int c = 0; c < K_CB; c++)
        for (int k = 0; k < K_ENT; k++) {
            float a = cb[c][k][0], b = cb[c][k][1];
            soa->c0[c][k] = a;
            soa->c1[c][k] = b;
            soa->cn2[c][k] = 0.5f * (a * a + b * b);
        }
}

// Encode one 256-weight block using exact nearest-codebook + exact nearest-entry (AVX2!) + LS fp16 scale
static inline void encode_block(const float w[256], const cb_soa_t *soa, const float cb[K_CB][K_ENT][2],
                                uint8_t out[68], float *rec_opt) {
    // Pair layout per group g in 0..3 (64 weights):
    //   pair j (0..31) = (w[g*64 + j], w[g*64 + 32 + j])
    // Normalize per 256-block to unit RMS for codebook distance search (scale-invariant!)
    float n2_tot = 0.0f;
#if defined(__AVX2__)
    __m256 vs = _mm256_setzero_ps();
    for (int i = 0; i < 256; i += 8) { __m256 v = _mm256_loadu_ps(w + i); vs = _mm256_fmadd_ps(v, v, vs); }
    float ts[8]; _mm256_storeu_ps(ts, vs);
    n2_tot = ts[0]+ts[1]+ts[2]+ts[3]+ts[4]+ts[5]+ts[6]+ts[7];
#else
    for (int i = 0; i < 256; i++) n2_tot += w[i] * w[i];
#endif
    float rms = (n2_tot > 1e-18f) ? sqrtf(n2_tot * (1.0f / 256.0f)) : 1.0f;
    float inv = 1.0f / rms;
    float wn[256];
#if defined(__AVX2__)
    __m256 vi = _mm256_set1_ps(inv);
    for (int i = 0; i < 256; i += 8) _mm256_storeu_ps(wn + i, _mm256_mul_ps(_mm256_loadu_ps(w + i), vi));
#else
    for (int i = 0; i < 256; i++) wn[i] = w[i] * inv;
#endif

    uint16_t cbm = 0;
    uint8_t idx_all[4][32];
    float xy = 0.0f, yy = 0.0f;
    for (int g = 0; g < 4; g++) {
        const float *xa = wn + g * 64;
        const float *xb = wn + g * 64 + 32;
        const float *oa = w + g * 64;
        const float *ob = w + g * 64 + 32;
        int best_c = 0;
        float best_sc = -1e30f;
        uint8_t best_idx[32];

        for (int c = 0; c < K_CB; c++) {
            float sc_sum = 0.0f;
            uint8_t tidx[32];
#if defined(__AVX2__)
            __m256 c0_lo = _mm256_loadu_ps(soa->c0[c]);
            __m256 c0_hi = _mm256_loadu_ps(soa->c0[c] + 8);
            __m256 c1_lo = _mm256_loadu_ps(soa->c1[c]);
            __m256 c1_hi = _mm256_loadu_ps(soa->c1[c] + 8);
            __m256 n2_lo = _mm256_loadu_ps(soa->cn2[c]);
            __m256 n2_hi = _mm256_loadu_ps(soa->cn2[c] + 8);
            const __m256i idx_lo = _mm256_setr_epi32(0,1,2,3,4,5,6,7);
            const __m256i idx_hi = _mm256_setr_epi32(8,9,10,11,12,13,14,15);
            for (int j = 0; j < 32; j++) {
                // Branchless 16-way AVX2 argmax: max(a*c0 + b*c1 - 0.5*(c0^2 + c1^2))
                __m256 va = _mm256_set1_ps(xa[j]), vb = _mm256_set1_ps(xb[j]);
                __m256 s_lo = _mm256_sub_ps(_mm256_fmadd_ps(va, c0_lo, _mm256_mul_ps(vb, c1_lo)), n2_lo);
                __m256 s_hi = _mm256_sub_ps(_mm256_fmadd_ps(va, c0_hi, _mm256_mul_ps(vb, c1_hi)), n2_hi);
                __m256 m_gt = _mm256_cmp_ps(s_hi, s_lo, _CMP_GT_OQ);
                __m256 mv = _mm256_blendv_ps(s_lo, s_hi, m_gt);
                __m256i mi = _mm256_blendv_epi8(idx_lo, idx_hi, _mm256_castps_si256(m_gt));
                // Horizontal max + index across 8 lanes
                __m128 v4 = _mm256_castps256_ps128(mv), v4h = _mm256_extractf128_ps(mv, 1);
                __m128i i4 = _mm256_castsi256_si128(mi), i4h = _mm256_extracti128_si256(mi, 1);
                __m128 g4 = _mm_cmpgt_ps(v4h, v4);
                v4 = _mm_blendv_ps(v4, v4h, g4); i4 = _mm_blendv_epi8(i4, i4h, _mm_castps_si128(g4));
                __m128 v2 = _mm_movehl_ps(v4, v4);
                __m128i i2 = _mm_unpackhi_epi64(i4, i4);
                __m128 g2 = _mm_cmpgt_ps(v2, v4);
                v4 = _mm_blendv_ps(v4, v2, g2); i4 = _mm_blendv_epi8(i4, i2, _mm_castps_si128(g2));
                __m128 v1 = _mm_shuffle_ps(v4, v4, 1);
                __m128i i1 = _mm_shuffle_epi32(i4, 1);
                __m128 g1 = _mm_cmpgt_ss(v1, v4);
                float bv = _mm_cvtss_f32(_mm_blendv_ps(v4, v1, g1));
                int bi = _mm_cvtsi128_si32(_mm_blendv_epi8(i4, i1, _mm_castps_si128(g1)));
                tidx[j] = (uint8_t)bi;
                sc_sum += bv;
            }
#else
            for (int j = 0; j < 32; j++) {
                float a = xa[j], b = xb[j]; int bi = 0; float bv = -1e30f;
                for (int k = 0; k < K_ENT; k++) {
                    float s = a * soa->c0[c][k] + b * soa->c1[c][k] - soa->cn2[c][k];
                    if (s > bv) { bv = s; bi = k; }
                }
                tidx[j] = (uint8_t)bi;
                sc_sum += bv;
            }
#endif
            if (sc_sum > best_sc) {
                best_sc = sc_sum;
                best_c = c;
                memcpy(best_idx, tidx, 32);
            }
        }
        cbm |= (uint16_t)(best_c << (g * 4));
        memcpy(idx_all[g], best_idx, 32);
        for (int j = 0; j < 32; j++) {
            float c0 = cb[best_c][best_idx[j]][0];
            float c1 = cb[best_c][best_idx[j]][1];
            xy += oa[j] * c0 + ob[j] * c1;
            yy += c0 * c0 + c1 * c1;
        }
    }

    float s_opt = (yy > 1e-18f) ? (xy / yy) : 0.0f;
    uint16_t s_h = f32_to_f16(s_opt);
    float s_q = f16_to_f32(s_h);
    memcpy(out, &s_h, 2);
    memcpy(out + 2, &cbm, 2);
    for (int g = 0; g < 4; g++) {
        uint8_t *dst = out + 4 + g * 16;
        for (int j = 0; j < 16; j++) dst[j] = (uint8_t)(idx_all[g][j] | (idx_all[g][16 + j] << 4));
    }
    if (rec_opt) {
        for (int g = 0; g < 4; g++) {
            int c = (cbm >> (g * 4)) & 15;
            for (int j = 0; j < 32; j++) {
                rec_opt[g * 64 + j]      = s_q * cb[c][idx_all[g][j]][0];
                rec_opt[g * 64 + 32 + j] = s_q * cb[c][idx_all[g][j]][1];
            }
        }
    }
}

static void load_expert_f32(const char *exp_dir, int layer, int eid, float *dst) {
    char p[1024];
    snprintf(p, sizeof(p), "%s/layer_%02d.q4_256", exp_dir, layer);
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(1); }
    fseeko(f, (off_t)eid * (off_t)Q4_PAIR_BYTES, SEEK_SET);
    uint8_t *raw = (uint8_t *)malloc(Q4_PAIR_BYTES);
    if (!raw || fread(raw, 1, Q4_PAIR_BYTES, f) != Q4_PAIR_BYTES) { perror("read"); exit(2); }
    fclose(f);
    for (size_t b = 0; b < Q4_PAIR_BLKS; b++) dequant_q4_256_block(raw + b * 130, dst + b * 256);
    free(raw);
}

static int cmd_train(const char *exp_dir, const char *out_cb, const char *out_json) {
    int layers[5] = {1, 10, 20, 30, 39};
    const int N_TR_EXP = 16; // 0..15
    const int N_BLK = 1600;  // 20 blocks/exp * 16 * 5 = 1600 blocks = 6400 groups of 64w = 204,800 2D vecs
    const int PER_EXP = N_BLK / (5 * N_TR_EXP);
    float *tr = (float *)malloc((size_t)N_BLK * 256 * sizeof(float));
    float *buf = (float *)malloc((size_t)Q4_PAIR_BLKS * 256 * sizeof(float));
    int oi = 0;
    for (int li = 0; li < 5; li++) {
        for (int e = 0; e < N_TR_EXP; e++) {
            load_expert_f32(exp_dir, layers[li], e, buf);
            for (int k = 0; k < PER_EXP; k++) {
                int sb = (k * (int)(Q4_PAIR_BLKS / PER_EXP) + e * 17 + li * 31) % (int)Q4_PAIR_BLKS;
                float *dst = tr + (size_t)oi * 256;
                memcpy(dst, buf + (size_t)sb * 256, 256 * sizeof(float));
                double s = 0; for (int i = 0; i < 256; i++) s += (double)dst[i] * dst[i];
                float inv = (s > 1e-18) ? (float)sqrt(256.0 / s) : 1.0f;
                for (int i = 0; i < 256; i++) dst[i] *= inv;
                oi++;
            }
        }
    }
    int n_grp = N_BLK * 4;
    float cb[K_CB][K_ENT][2];
    uint64_t rs = 0x243f6a8885a308d3ULL;
    // Init from random training pairs with distinct per-codebook scaling so codebooks specialize in kurtosis/spread
    for (int c = 0; c < K_CB; c++) {
        float sc = 0.72f + 0.04f * (float)c;
        for (int k = 0; k < K_ENT; k++) {
            rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
            int gi = (int)(rs % (uint64_t)n_grp);
            int j = (k * 2) % 32;
            cb[c][k][0] = tr[gi * 64 + j] * sc;
            cb[c][k][1] = tr[gi * 64 + 32 + j] * sc;
        }
    }
    int *g_cb = (int *)calloc((size_t)n_grp, sizeof(int));
    double t0 = now_s();
    for (int it = 0; it < 16; it++) {
        cb_soa_t soa; build_soa(cb, &soa);
        double tot_err = 0;
        for (int g = 0; g < n_grp; g++) {
            const float *xa = tr + g * 64, *xb = xa + 32;
            int bc = 0; float bsc = -1e30f;
            for (int c = 0; c < K_CB; c++) {
                float ssum = 0;
                for (int j = 0; j < 32; j++) {
                    float a = xa[j], b = xb[j], bv = -1e30f;
                    for (int k = 0; k < K_ENT; k++) {
                        float sc = a * soa.c0[c][k] + b * soa.c1[c][k] - soa.cn2[c][k];
                        if (sc > bv) bv = sc;
                    }
                    ssum += bv;
                }
                if (ssum > bsc) { bsc = ssum; bc = c; }
            }
            g_cb[g] = bc;
            tot_err += (double)bsc;
        }
        int used[K_CB] = {0};
        for (int g = 0; g < n_grp; g++) used[g_cb[g]]++;
        for (int c = 0; c < K_CB; c++) {
            if (used[c] < 8) {
                rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
                int gi = (int)(rs % (uint64_t)n_grp);
                for (int k = 0; k < K_ENT; k++) {
                    cb[c][k][0] = tr[gi * 64 + k];
                    cb[c][k][1] = tr[gi * 64 + 32 + k];
                }
                continue;
            }
            float n0[K_ENT] = {0}, n1[K_ENT] = {0};
            int cnt[K_ENT] = {0};
            for (int g = 0; g < n_grp; g++) {
                if (g_cb[g] != c) continue;
                const float *xa = tr + g * 64, *xb = xa + 32;
                for (int j = 0; j < 32; j++) {
                    float a = xa[j], b = xb[j], bv = -1e30f; int bi = 0;
                    for (int k = 0; k < K_ENT; k++) {
                        float sc = a * soa.c0[c][k] + b * soa.c1[c][k] - soa.cn2[c][k];
                        if (sc > bv) { bv = sc; bi = k; }
                    }
                    cnt[bi]++; n0[bi] += a; n1[bi] += b;
                }
            }
            for (int k = 0; k < K_ENT; k++) {
                if (cnt[k] > 0) { cb[c][k][0] = n0[k] / cnt[k]; cb[c][k][1] = n1[k] / cnt[k]; }
            }
        }
        printf("iter %2d: mean_score=%.5f\n", it, tot_err / (n_grp * 32.0));
    }
    double train_s = now_s() - t0;

    FILE *fc = fopen(out_cb, "wb");
    if (!fc || fwrite(cb, 1, sizeof(cb), fc) != sizeof(cb)) { perror(out_cb); return 1; }
    fclose(fc);

    // Evaluate OOS on experts 16..23 across L01/L10/L20/L30/L39 (FP32 codebook vs u6 vs u7!)
    cb_soa_t soa; build_soa(cb, &soa);
    float amax = 0.0f;
    for (int c = 0; c < K_CB; c++) for (int k = 0; k < K_ENT; k++) {
        if (fabsf(cb[c][k][0]) > amax) amax = fabsf(cb[c][k][0]);
        if (fabsf(cb[c][k][1]) > amax) amax = fabsf(cb[c][k][1]);
    }
    float cb_u6[K_CB][K_ENT][2], cb_u7[K_CB][K_ENT][2];
    float sc6 = amax / 31.0f, sc7 = amax / 63.0f;
    for (int c = 0; c < K_CB; c++) for (int k = 0; k < K_ENT; k++) for (int j = 0; j < 2; j++) {
        int q6 = (int)lrintf(cb[c][k][j] / sc6); if (q6 < -31) q6 = -31; if (q6 > 31) q6 = 31;
        int q7 = (int)lrintf(cb[c][k][j] / sc7); if (q7 < -63) q7 = -63; if (q7 > 63) q7 = 63;
        cb_u6[c][k][j] = (float)q6 * sc6;
        cb_u7[c][k][j] = (float)q7 * sc7;
    }

    double tot_p = 0, tot_ef = 0, tot_e6 = 0, tot_e7 = 0, tot_dot = 0, tot_pr = 0;
    double l_snr[5];
    for (int li = 0; li < 5; li++) {
        double lp = 0, le6 = 0;
        for (int e = 16; e < 24; e++) {
            load_expert_f32(exp_dir, layers[li], e, buf);
            for (int bi = 0; bi < 512; bi++) {
                int sb = (bi * 23 + e * 5) % (int)Q4_PAIR_BLKS;
                const float *w = buf + (size_t)sb * 256;
                uint8_t enc[68]; float recf[256];
                encode_block(w, &soa, cb, enc, recf);
                uint16_t sh; memcpy(&sh, enc, 2); float sq = f16_to_f32(sh);
                uint16_t cbm; memcpy(&cbm, enc + 2, 2);
                for (int g = 0; g < 4; g++) {
                    int c = (cbm >> (g * 4)) & 15;
                    const uint8_t *cd = enc + 4 + g * 16;
                    for (int j = 0; j < 16; j++) {
                        int lo = cd[j] & 15, hi = cd[j] >> 4;
                        int idx[2] = {lo, hi};
                        int off[2] = {0, 16};
                        for (int h = 0; h < 2; h++) {
                            float a = w[g*64 + off[h] + j], b = w[g*64 + off[h] + 32 + j];
                            float af = recf[g*64 + off[h] + j], bf = recf[g*64 + off[h] + 32 + j];
                            float a6 = sq * cb_u6[c][idx[h]][0], b6 = sq * cb_u6[c][idx[h]][1];
                            float a7 = sq * cb_u7[c][idx[h]][0], b7 = sq * cb_u7[c][idx[h]][1];
                            double p = (double)a*a + (double)b*b;
                            tot_p += p; lp += p;
                            tot_ef += (a-af)*(a-af) + (b-bf)*(b-bf);
                            double d6 = (a-a6)*(a-a6) + (b-b6)*(b-b6);
                            tot_e6 += d6; le6 += d6;
                            tot_e7 += (a-a7)*(a-a7) + (b-b7)*(b-b7);
                            tot_dot += (double)a*a6 + (double)b*b6;
                            tot_pr += (double)a6*a6 + (double)b6*b6;
                        }
                    }
                }
            }
        }
        l_snr[li] = 10.0 * log10(lp / le6);
    }
    double snr_f = 10.0 * log10(tot_p / tot_ef);
    double snr_6 = 10.0 * log10(tot_p / tot_e6);
    double snr_7 = 10.0 * log10(tot_p / tot_e7);
    double cos_6 = tot_dot / sqrt(tot_p * tot_pr);
    printf("OOS SNR (5L x exp 16..23): fp32=%.3f dB | u7=%.3f dB | u6=%.3f dB (cos=%.5f) | train=%.1fs\n",
           snr_f, snr_7, snr_6, cos_6, train_s);
    if (out_json) {
        FILE *fj = fopen(out_json, "w");
        if (fj) {
            fprintf(fj,
                "{\n  \"format\": \"FEQ-NVQ2F-68\",\n  \"bytes_per_256w\": 68,\n  \"bpw\": 2.125,\n"
                "  \"codebooks\": 16,\n  \"entries_per_cb\": 16,\n  \"dim\": 2,\n  \"group_weights\": 64,\n"
                "  \"source\": \"Q4_256_FWHT\",\n  \"layers\": [1, 10, 20, 30, 39],\n"
                "  \"train_exps\": [0, 16],\n  \"oos_exps\": [16, 24],\n  \"train_s\": %.2f,\n"
                "  \"oos_snr_fp32_cb_db\": %.4f,\n  \"oos_snr_u7_cb_db\": %.4f,\n"
                "  \"oos_snr_u6_cb_db\": %.4f,\n  \"oos_cos_u6\": %.5f,\n"
                "  \"per_layer_u6_db\": {\"L01\": %.3f, \"L10\": %.3f, \"L20\": %.3f, \"L30\": %.3f, \"L39\": %.3f}\n}\n",
                train_s, snr_f, snr_7, snr_6, cos_6, l_snr[0], l_snr[1], l_snr[2], l_snr[3], l_snr[4]);
            fclose(fj);
        }
    }
    free(tr); free(buf); free(g_cb);
    return 0;
}

typedef struct {
    const uint8_t *in_layer;
    uint8_t *out_layer;
    const cb_soa_t *soa;
    const float (*cb)[K_CB][K_ENT][2];
    _Atomic int next_e;
} enc_ctx_t;

static void *enc_worker(void *vp) {
    enc_ctx_t *c = (enc_ctx_t *)vp;
    float w[256];
    for (;;) {
        int e = atomic_fetch_add(&c->next_e, 1);
        if (e >= 256) break;
        const uint8_t *src = c->in_layer + (size_t)e * Q4_PAIR_BYTES;
        uint8_t *dst = c->out_layer + (size_t)e * NVQ_PAIR_BYTES;
        for (size_t b = 0; b < Q4_PAIR_BLKS; b++) {
            dequant_q4_256_block(src + b * 130, w);
            encode_block(w, c->soa, c->cb[0], dst + b * NVQ_BYTES, NULL);
        }
    }
    return NULL;
}

static int cmd_encode(const char *exp_dir, const char *cb_path, const char *out_dir, int nt, int l0, int l1) {
    float cb[K_CB][K_ENT][2];
    FILE *fc = fopen(cb_path, "rb");
    if (!fc || fread(cb, 1, sizeof(cb), fc) != sizeof(cb)) { perror(cb_path); return 1; }
    fclose(fc);
    cb_soa_t soa; build_soa(cb, &soa);
    mkdir(out_dir, 0755);

    char cb_out[1024];
    snprintf(cb_out, sizeof(cb_out), "%s/nvq2f68_cb_16x16x2_f32.bin", out_dir);
    FILE *fco = fopen(cb_out, "wb");
    if (fco) { fwrite(cb, 1, sizeof(cb), fco); fclose(fco); }

    const size_t in_sz = 256ULL * Q4_PAIR_BYTES;
    const size_t out_sz = 256ULL * NVQ_PAIR_BYTES;
    uint8_t *in_buf = (uint8_t *)malloc(in_sz);
    uint8_t *out_buf = (uint8_t *)malloc(out_sz);
    if (!in_buf || !out_buf) { fprintf(stderr, "OOM\n"); return 2; }
    if (nt < 1) nt = 1; if (nt > 16) nt = 16;

    double t_all = now_s();
    for (int l = l0; l < l1; l++) {
        double tl = now_s();
        char ip[1024], op[1024];
        snprintf(ip, sizeof(ip), "%s/layer_%02d.q4_256", exp_dir, l);
        snprintf(op, sizeof(op), "%s/layer_%02d.nvq2f68", out_dir, l);
        FILE *fi = fopen(ip, "rb");
        if (!fi || fread(in_buf, 1, in_sz, fi) != in_sz) { perror(ip); return 3; }
        fclose(fi);
        enc_ctx_t ctx = { in_buf, out_buf, &soa, &cb, 0 };
        pthread_t th[16];
        for (int t = 0; t < nt; t++) pthread_create(&th[t], NULL, enc_worker, &ctx);
        for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
        FILE *fo = fopen(op, "wb");
        if (!fo || fwrite(out_buf, 1, out_sz, fo) != out_sz) { perror(op); return 4; }
        fclose(fo);
        printf("layer_%02d.nvq2f68: %.2f s (%zu B)\n", l, now_s() - tl, out_sz);
        fflush(stdout);
    }
    printf("DONE layers [%d, %d) in %.1f s\n", l0, l1, now_s() - t_all);
    free(in_buf); free(out_buf);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: train|encode ...\n"); return 1; }
    if (!strcmp(argv[1], "train") && argc >= 4) {
        return cmd_train(argv[2], argv[3], argc >= 5 ? argv[4] : NULL);
    }
    if (!strcmp(argv[1], "encode") && argc >= 5) {
        int nt = argc >= 6 ? atoi(argv[5]) : 2;
        int l0 = argc >= 7 ? atoi(argv[6]) : 0;
        int l1 = argc >= 8 ? atoi(argv[7]) : 40;
        return cmd_encode(argv[2], argv[3], argv[4], nt, l0, l1);
    }
    fprintf(stderr, "bad args\n");
    return 1;
}
