// Standalone parity & overflow unit test for FEQ-NVQ2F-68 (AVX2 & SCALAR builds).
// Build & run:
//   cc -O3 -march=native -Ifeq tests/test_nvq2f68.c feq/qmxy_kernels.c feq/qmxy_ops.c -lm -lpthread -o /tmp/test_nvq2f68
//   /tmp/test_nvq2f68 feq/codebooks/nvq2f68_cb_16x16x2_f32.bin [layer_00.nvq2f68] [layer_00.q4_256]
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "qmxy_f16_compat.h"
#include "qmxy_kernels.h"

static void ref_nvq2f68(const float cb[16][16][2], const uint8_t *W, size_t R, size_t C, int K,
                        const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8, float *const *y_k) {
    float amax = 0.0f;
    for (int c = 0; c < 16; c++)
        for (int k = 0; k < 16; k++)
            for (int j = 0; j < 2; j++) {
                float a = fabsf(cb[c][k][j]);
                if (a > amax) amax = a;
            }
    float lsc = amax / 31.0f;
    int qcb[16][16][2];
    for (int c = 0; c < 16; c++)
        for (int k = 0; k < 16; k++)
            for (int j = 0; j < 2; j++) {
                int q = (int)lrintf(cb[c][k][j] / lsc) + 32;
                if (q < 0) q = 0;
                if (q > 63) q = 63;
                qcb[c][k][j] = q;
            }
    size_t nb = C / 256, rb = nb * QMXY_NVQ2F68_BYTES;
    for (size_t r = 0; r < R; r++) {
        for (int t = 0; t < K; t++) {
            float acc = 0.0f;
            for (size_t b = 0; b < nb; b++) {
                const uint8_t *pa = W + r * rb + b * QMXY_NVQ2F68_BYTES;
                uint16_t sh, cbm;
                memcpy(&sh, pa, 2);
                memcpy(&cbm, pa + 2, 2);
                int32_t dot = 0;
                for (int g = 0; g < 4; g++) {
                    int c = (cbm >> (g * 4)) & 15;
                    const uint8_t *cd = pa + 4 + g * 16;
                    const int8_t *xp = xq_k[t] + b * 256 + g * 64;
                    for (int j = 0; j < 16; j++) {
                        int lo = cd[j] & 15, hi = cd[j] >> 4;
                        dot += qcb[c][lo][0] * xp[j] + qcb[c][lo][1] * xp[32 + j];
                        dot += qcb[c][hi][0] * xp[16 + j] + qcb[c][hi][1] * xp[48 + j];
                    }
                }
                int32_t ex = dot - (xsum_t8[b * 8 + t] << 5);
                acc += qmxy_f16_to_f32(sh) * lsc * xsc_t8[b * 8 + t] * (float)ex;
            }
            y_k[t][r] = acc;
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <cb.bin> [layer_00.nvq2f68] [layer_00.q4_256]\n", argv[0]); return 1; }
    float cb[16][16][2];
    FILE *fc = fopen(argv[1], "rb");
    if (!fc || fread(cb, 1, sizeof(cb), fc) != sizeof(cb)) { perror(argv[1]); return 1; }
    fclose(fc);
    qmxy_nvq2f68_init(cb);

    size_t R = 1025, C = 2048; // odd row count checks tail loop too
    size_t gu_sz = 1024 * 8 * QMXY_NVQ2F68_BYTES;
    uint8_t *W = (uint8_t *)calloc(R, 8 * QMXY_NVQ2F68_BYTES);
    if (!W) return 2;
    if (argc >= 3) {
        FILE *fn = fopen(argv[2], "rb");
        if (!fn || fread(W, 1, gu_sz, fn) != gu_sz) { perror(argv[2]); return 2; }
        fclose(fn);
        memcpy(W + 1024 * 8 * QMXY_NVQ2F68_BYTES, W, 8 * QMXY_NVQ2F68_BYTES);
    } else {
        for (size_t i = 0; i < R * 8 * QMXY_NVQ2F68_BYTES; i++) W[i] = (uint8_t)((i * 73 + 19) & 0xFF);
        for (size_t r = 0; r < R; r++)
            for (size_t b = 0; b < 8; b++) {
                uint16_t h = qmxy_f32_to_f16(0.05f);
                memcpy(W + r * 8 * 68 + b * 68, &h, 2);
            }
    }

    static float x[8][2048], y_got[8][1025], y_ref[8][1025];
    static int8_t xq[8][2048];
    float xsc_t8[64] = {0}; int32_t xsum_t8[64] = {0};
    const int8_t *xqk[8]; float *yp_got[8], *yp_ref[8];
    for (int t = 0; t < 8; t++) {
        for (size_t i = 0; i < C; i++) x[t][i] = sinf((float)(i * (t + 1)) * 0.037f);
        qmxy_fwht_rows_inplace(x[t], C);
        float xs[8]; int32_t xm[8];
        qmxy_quantize_x_q4_256(x[t], C, xq[t], xs, xm);
        for (int b = 0; b < 8; b++) { xsc_t8[b * 8 + t] = xs[b]; xsum_t8[b * 8 + t] = xm[b]; }
        xqk[t] = xq[t]; yp_got[t] = y_got[t]; yp_ref[t] = y_ref[t];
    }
    for (int K = 1; K <= 8; K++) {
        memset(y_got, 0, sizeof(y_got)); memset(y_ref, 0, sizeof(y_ref));
        qmxy_nvq2f68_batch_1t(W, R, C, K, xqk, xsc_t8, xsum_t8, yp_got);
        ref_nvq2f68(cb, W, R, C, K, xqk, xsc_t8, xsum_t8, yp_ref);
        double max_err = 0.0;
        for (int t = 0; t < K; t++)
            for (size_t r = 0; r < R; r++) {
                double d = fabs((double)y_got[t][r] - (double)y_ref[t][r]);
                if (d > max_err) max_err = d;
            }
        printf("PARITY K=%d (R=%zu): max_abs_err=%.3e %s\n", K, R, max_err, max_err < 1e-4 ? "PASS" : "FAIL");
        if (max_err >= 1e-4) return 3;
    }

    int8_t xhi[2048]; memset(xhi, 127, sizeof(xhi));
    const int8_t *xhp[1] = { xhi };
    float xsc_o[64] = {0}; int32_t xsum_o[64] = {0};
    for (int b = 0; b < 8; b++) { xsc_o[b * 8] = 1.0f; xsum_o[b * 8] = 127 * 256; }
    qmxy_nvq2f68_batch_1t(W, 64, C, 1, xhp, xsc_o, xsum_o, yp_got);
    ref_nvq2f68(cb, W, 64, C, 1, xhp, xsc_o, xsum_o, yp_ref);
    double ov_err = 0.0;
    for (int r = 0; r < 64; r++) { double d = fabs(y_got[0][r] - y_ref[0][r]); if (d > ov_err) ov_err = d; }
    printf("OVERFLOW (+127): max_abs_err=%.3e %s\n", ov_err, ov_err < 1e-4 ? "PASS" : "FAIL");
    if (ov_err >= 1e-4) return 4;

    if (argc >= 4) {
        uint8_t *Wq4 = (uint8_t *)malloc(1024 * 8 * 130);
        FILE *fq = fopen(argv[3], "rb");
        if (!fq || fread(Wq4, 1, 1024 * 8 * 130, fq) != 1024 * 8 * 130) { perror(argv[3]); return 5; }
        fclose(fq);
        qmxy_q4_256_matvec_batch_1t(Wq4, 1024, C, 1, xqk, xsc_t8, xsum_t8, yp_ref);
        qmxy_nvq2f68_batch_1t(W, 1024, C, 1, xqk, xsc_t8, xsum_t8, yp_got);
        double p = 0, e = 0, dot = 0, pr = 0;
        for (int r = 0; r < 1024; r++) {
            double a = y_ref[0][r], b = y_got[0][r], d = a - b;
            p += a * a; e += d * d; dot += a * b; pr += b * b;
        }
        printf("REAL L00 E0 MATVEC: NVQ2F-68 vs Q4_256 SNR=%.3f dB | cos=%.5f\n",
               10.0 * log10(p / e), dot / sqrt(p * pr));
        free(Wq4);
    }
    free(W);
    return 0;
}
