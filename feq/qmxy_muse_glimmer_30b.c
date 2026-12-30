/*
 * qmxy_muse_glimmer_30b.c — Pure-C11 FEQ v4.6 Streaming Inference Engine
 * for meta-models/Muse-Glimmer-1.5-30B (52L dense, 32Q/2KV GQA, 3:1 Sliding+NoPE)
 *
 * Reuses official FEQ kernels:
 *   - Attention + lm_head : Q4_256_FWHT (130 B / 256w, 4.0625 bpw)
 *   - MLP (fast default)  : NVQ2F-68    ( 68 B / 256w, 2.125 bpw)
 *   - MLP (quality tier)  : RVQ92_sym10 ( 92 B / 256w, 2.875 bpw)
 *   - Embeddings          : Q8_row streamed via positional pread (0 MiB resident)
 *   - Norms               : Exact FP32 (pre-centered 1+w per-layer, standard w final)
 *
 * Supports --serve-stdio protocol matching feq/model.py (FEQ_DAEMON_READY, GEN, WARM,
 * TOK <id>, PREFILL_STATS, LIVE_STATS, FEQ_TURN_END) plus --dump-logits for BF16 parity.
 *
 * Copyright (c) 2026 TheAiCollective.art (Autonomous Recycled Tech). Apache-2.0.
 */

#include "qmxy_platform.h"
#include "qmxy_f16_compat.h"
#include "qmxy_kernels.h"

#include <errno.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
  #include <fcntl.h>
  #include <io.h>
#else
  #include <sys/statvfs.h>
#endif

#ifdef QMXY_EMBEDDED_LIB
  #include "feq_embedded.h"
#endif

/* =========================================================================
 * Exact Muse-Glimmer-1.5-30B architecture constants
 * ========================================================================= */
#define MG_HIDDEN        6656
#define MG_INTER         19968
#define MG_N_LAYERS      52
#define MG_N_HEADS       32
#define MG_N_KV_HEADS    2
#define MG_HEAD_DIM      128
#define MG_Q_DIM         (MG_N_HEADS * MG_HEAD_DIM)       /* 4096 */
#define MG_KV_DIM        (MG_N_KV_HEADS * MG_HEAD_DIM)    /* 256  */
#define MG_GQA_REP       (MG_N_HEADS / MG_N_KV_HEADS)     /* 16   */
#define MG_VOCAB         202048
#define MG_SLIDING_WIN   2048
#define MG_ROPE_THETA    500000.0f
#define MG_RMS_EPS       1e-5f
#define MG_POST_EPS      1e-8f
#define MG_QK_SCALE      3.87f
#define MG_OUT_MULT      0.19611613513818404f
#define MG_SOFTCAP       20.0f

#define MG_H_BLKS        (MG_HIDDEN / 256)                /* 26 */
#define MG_I_BLKS        (MG_INTER / 256)                 /* 78 */
#define MG_Q_BLKS        (MG_Q_DIM / 256)                 /* 16 */

/* Exact byte offsets within attn_q4_256/layer_XX.q4_256 */
#define MG_OFF_Q         0ULL
#define MG_OFF_K         (MG_OFF_Q    + (size_t)MG_Q_DIM   * MG_H_BLKS * QMXY_Q4_256_BYTES)
#define MG_OFF_V         (MG_OFF_K    + (size_t)MG_KV_DIM  * MG_H_BLKS * QMXY_Q4_256_BYTES)
#define MG_OFF_GATE      (MG_OFF_V    + (size_t)MG_KV_DIM  * MG_H_BLKS * QMXY_Q4_256_BYTES)
#define MG_OFF_O         (MG_OFF_GATE + (size_t)MG_Q_DIM   * MG_H_BLKS * QMXY_Q4_256_BYTES)
#define MG_ATTN_BYTES    (MG_OFF_O    + (size_t)MG_HIDDEN  * MG_Q_BLKS * QMXY_Q4_256_BYTES) /* 43,264,000 */

#define MG_MLP_BLKS_GU   ((size_t)MG_INTER * MG_H_BLKS)   /* 519,168 */
#define MG_MLP_BLKS_DN   ((size_t)MG_HIDDEN * MG_I_BLKS)  /* 519,168 */
#define MG_MLP_NVQ_BYTES ((MG_MLP_BLKS_GU * 2 + MG_MLP_BLKS_DN) * QMXY_NVQ2F68_BYTES) /* 105,910,272 */
#define MG_MLP_RVQ_BYTES ((MG_MLP_BLKS_GU * 2 + MG_MLP_BLKS_DN) * QMXY_RVQ92_BYTES)   /* 143,290,368 */

#define MG_LM_HEAD_BYTES ((size_t)MG_VOCAB * MG_H_BLKS * QMXY_Q4_256_BYTES)           /* 682,922,240 */
#define MG_LM_CHUNK_ROWS 16384

#define MG_EOS_0         200001
#define MG_EOS_1         200008
#define MG_EOM           200007
#define MG_PLD_MAX_D     5

/* =========================================================================
 * Helper I/O
 * ========================================================================= */
static int pread_full(qmxy_fd_t fd, uint8_t *dst, size_t n, qmxy_off_t off) {
    size_t done = 0;
    while (done < n) {
        size_t chunk = n - done;
        if (chunk > (1u << 28)) chunk = (1u << 28);
        int64_t r = qmxy_pread_once(fd, dst + done, chunk, off + (qmxy_off_t)done);
        if (r <= 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static inline float siluf(float x) {
    return x / (1.0f + expf(-x));
}

static inline float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static void rms_norm_vec(const float *x, const float *w, int n, float eps, float *out) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += x[i] * x[i];
    float inv = 1.0f / sqrtf(s / (float)n + eps);
    if (w) {
        for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
    } else {
        for (int i = 0; i < n; i++) out[i] = x[i] * inv;
    }
}

/* =========================================================================
 * Double-buffered layer loader + async prefetch worker
 * ========================================================================= */
typedef struct {
    uint8_t *attn;
    uint8_t *mlp;
    int      layer_loaded;
} layer_slot_t;

typedef struct {
    qmxy_fd_t fd_attn[MG_N_LAYERS];
    qmxy_fd_t fd_mlp[MG_N_LAYERS];
    qmxy_fd_t fd_emb;
    qmxy_fd_t fd_lm;

    int       use_rvq92;
    size_t    mlp_bytes;
    size_t    mlp_off_up;
    size_t    mlp_off_dn;

    /* Pinned layers [0 .. n_pinned-1] */
    int       n_pinned;
    uint8_t  *pin_attn[MG_N_LAYERS];
    uint8_t  *pin_mlp[MG_N_LAYERS];

    /* Double-buffered streaming slots for [n_pinned .. MG_N_LAYERS-1] */
    layer_slot_t slots[2];
    int       use_prefetch;
    qmxy_thread_t pf_thread;
    qmxy_mutex_t  pf_mu;
    qmxy_cond_t   pf_cv_req;
    qmxy_cond_t   pf_cv_done;
    int       pf_req_layer;
    int       pf_req_slot;
    int       pf_done_gen;
    int       pf_req_gen;
    int       pf_err;
    int       pf_stop;

    /* Exact norms: 52*4 pre-centered + 1 final standard */
    float    *norms;
    float    *emb_scales;

    /* LM head: either pinned or chunk-streamed */
    uint8_t  *lm_head_pin;
    uint8_t  *lm_chunk_buf;

    /* Codebooks */
    QMXY_ALIGN(32) float nvq_cb[16][16][2];
    QMXY_ALIGN(32) float rvq_cb1[1024][8];
    QMXY_ALIGN(32) float rvq_cb2[1024][8];

    /* Hybrid KV Cache (FP16) */
    int       max_ctx;
    int       kv_win;
    /* Hybrid KV cache: INT8 per-head symmetric quant (39 sliding 2048, 13 full max_ctx) */
    int8_t   *kv_k[MG_N_LAYERS];
    int8_t   *kv_v[MG_N_LAYERS];
    float    *kv_ks[MG_N_LAYERS];
    float    *kv_vs[MG_N_LAYERS];

    /* PLD (Prompt-Lookup Speculative Decoding) reusable buffers */
    float    *verify_logits; /* lazy-alloc [(MG_PLD_MAX_D + 1) * MG_VOCAB] */
    int8_t   *sw_bak_k;      /* [39 * MG_PLD_MAX_D * MG_KV_DIM] */
    int8_t   *sw_bak_v;
    float    *sw_bak_ks;     /* [39 * MG_PLD_MAX_D * MG_N_KV_HEADS] */
    float    *sw_bak_vs;

    /* RoPE cos/sin table for half-split RoPE (theta=500000, head_dim=128) */
    float    *rope_cos;   /* [max_ctx * 64] */
    float    *rope_sin;   /* [max_ctx * 64] */

    /* Stats */
    uint64_t  bytes_read;
    uint64_t  layer_hits;
    uint64_t  layer_misses;

    /* Prefix KV reuse tracking */
    int      *kv_tok_ids;
    int       kv_len;

    /* Scratch buffers (single-token & batched K=1..8) */
    int       num_threads;
    float    *x;          /* [MG_HIDDEN] */
    float    *xn;         /* [MG_HIDDEN] */
    float    *xrot;       /* [MG_HIDDEN] */
    float    *q;          /* [MG_Q_DIM] */
    float    *k;          /* [MG_KV_DIM] */
    float    *v;          /* [MG_KV_DIM] */
    float    *g;          /* [MG_Q_DIM] */
    float    *attn_out;   /* [MG_Q_DIM] */
    float    *o_out;      /* [MG_HIDDEN] */
    float    *mg;         /* [MG_INTER] */
    float    *mu;         /* [MG_INTER] */
    float    *mid;        /* [MG_INTER] */
    float    *md;         /* [MG_HIDDEN] */
    float    *logits;     /* [MG_VOCAB] */
    int8_t   *xq_h;       /* [MG_HIDDEN] */
    float    *xsc_h;      /* [MG_H_BLKS] */
    int32_t  *xsum_h;     /* [MG_H_BLKS] */
    int8_t   *xq_i;       /* [MG_INTER] */
    float    *xsc_i;      /* [MG_I_BLKS] */
    int32_t  *xsum_i;     /* [MG_I_BLKS] */
    int8_t   *xq_q;       /* [MG_Q_DIM] */
    float    *xsc_q;      /* [MG_Q_BLKS] */
    int32_t  *xsum_q;     /* [MG_Q_BLKS] */
    /* Batched stride-8 arrays for nvq2f68_batch_1t */
    float    *xsc_h8;     /* [MG_H_BLKS * 8] */
    int32_t  *xsum_h8;    /* [MG_H_BLKS * 8] */
    float    *xsc_i8;     /* [MG_I_BLKS * 8] */
    int32_t  *xsum_i8;    /* [MG_I_BLKS * 8] */
    float    *attn_scores;/* [MG_SLIDING_WIN or max_ctx] */
#ifdef QMXY_EMBEDDED_LIB
    feq_stats_cb pf_cb;
    void        *pf_ctx;
    double       pf_t0;
    uint64_t     pf_br0;
    uint64_t     pf_h0;
    uint64_t     pf_m0;
#endif
} mg_engine_t;

static void *pf_worker(void *arg) {
    mg_engine_t *e = (mg_engine_t *)arg;
    qmxy_mutex_lock(&e->pf_mu);
    for (;;) {
        while (!e->pf_stop && e->pf_req_gen == e->pf_done_gen) {
            qmxy_cond_wait(&e->pf_cv_req, &e->pf_mu);
        }
        if (e->pf_stop) break;
        int l = e->pf_req_layer;
        int s = e->pf_req_slot;
        int gen = e->pf_req_gen;
        qmxy_mutex_unlock(&e->pf_mu);

        int err = 0;
        if (e->slots[s].layer_loaded != l) {
            err |= pread_full(e->fd_attn[l], e->slots[s].attn, MG_ATTN_BYTES, 0);
            err |= pread_full(e->fd_mlp[l], e->slots[s].mlp, e->mlp_bytes, 0);
            if (!err) {
                e->slots[s].layer_loaded = l;
            }
        }

        qmxy_mutex_lock(&e->pf_mu);
        if (err) e->pf_err = err;
        e->pf_done_gen = gen;
        qmxy_cond_broadcast(&e->pf_cv_done);
    }
    qmxy_mutex_unlock(&e->pf_mu);
    return NULL;
}

static void pf_submit(mg_engine_t *e, int l, int slot) {
    if (!e->use_prefetch || l < e->n_pinned || l >= MG_N_LAYERS) return;
    qmxy_mutex_lock(&e->pf_mu);
    e->pf_req_layer = l;
    e->pf_req_slot = slot;
    e->pf_req_gen++;
    qmxy_cond_broadcast(&e->pf_cv_req);
    qmxy_mutex_unlock(&e->pf_mu);
}

static int pf_wait(mg_engine_t *e) {
    if (!e->use_prefetch) return 0;
    qmxy_mutex_lock(&e->pf_mu);
    while (e->pf_done_gen != e->pf_req_gen) {
        qmxy_cond_wait(&e->pf_cv_done, &e->pf_mu);
    }
    int err = e->pf_err;
    e->pf_err = 0;
    qmxy_mutex_unlock(&e->pf_mu);
    return err;
}

static int get_layer_ptrs(mg_engine_t *e, int l, int next_l, const uint8_t **attn_out, const uint8_t **mlp_out) {
    if (l < e->n_pinned) {
        *attn_out = e->pin_attn[l];
        *mlp_out = e->pin_mlp[l];
        e->layer_hits++;
        if (next_l >= e->n_pinned && next_l < MG_N_LAYERS) {
            pf_submit(e, next_l, next_l & 1);
        }
        return 0;
    }
    int s = l & 1;
    if (e->use_prefetch) {
        if (pf_wait(e) != 0) return -1;
    }
    if (e->slots[s].layer_loaded != l) {
        e->layer_misses++;
        if (pread_full(e->fd_attn[l], e->slots[s].attn, MG_ATTN_BYTES, 0) != 0) return -1;
        if (pread_full(e->fd_mlp[l], e->slots[s].mlp, e->mlp_bytes, 0) != 0) return -1;
        e->slots[s].layer_loaded = l;
        e->bytes_read += MG_ATTN_BYTES + e->mlp_bytes;
    } else {
        /* Prefetched cleanly into slot */
        e->layer_misses++;
        e->bytes_read += MG_ATTN_BYTES + e->mlp_bytes;
    }
    *attn_out = e->slots[s].attn;
    *mlp_out = e->slots[s].mlp;
    if (e->use_prefetch && next_l >= e->n_pinned && next_l < MG_N_LAYERS) {
        pf_submit(e, next_l, next_l & 1);
    }
    return 0;
}

/* =========================================================================
 * Parallelized NVQ2F-68 / RVQ92_sym10 matvec wrappers
 * ========================================================================= */
typedef struct {
    const uint8_t *W;
    size_t out_rows;
    size_t cols;
    size_t row_bytes;
    int use_rvq92;
    int K;
    const float *const *x_rot_k;
    const int8_t *const *xq_k;
    const float *xsc8;
    const int32_t *xsum8;
    float *const *y_k;
} mlp_mt_ctx_t;

static void mlp_mt_worker(int tid, int nt, void *arg) {
    mlp_mt_ctx_t *c = (mlp_mt_ctx_t *)arg;
    size_t chunk = (c->out_rows + (size_t)nt - 1) / (size_t)nt;
    size_t r0 = (size_t)tid * chunk;
    size_t r1 = r0 + chunk;
    if (r0 >= c->out_rows) return;
    if (r1 > c->out_rows) r1 = c->out_rows;
    size_t rows = r1 - r0;
    const uint8_t *Wp = c->W + r0 * c->row_bytes;
    float *yk[8];
    for (int k = 0; k < c->K; k++) yk[k] = c->y_k[k] + r0;
    if (c->use_rvq92) {
        qmxy_rvq92_sym10_batch_1t(Wp, rows, c->cols, c->K, c->x_rot_k, yk);
    } else {
        qmxy_nvq2f68_batch_1t(Wp, rows, c->cols, c->K, c->xq_k, c->xsc8, c->xsum8, yk);
    }
}

static void mlp_batch_mt(mg_engine_t *e, const uint8_t *W, size_t out_rows, size_t cols, int K,
                         const float *const *x_rot_k, const int8_t *const *xq_k,
                         const float *xsc8, const int32_t *xsum8, float *const *y_k) {
    size_t n_blk = cols / 256;
    mlp_mt_ctx_t ctx;
    ctx.W = W;
    ctx.out_rows = out_rows;
    ctx.cols = cols;
    ctx.row_bytes = n_blk * (e->use_rvq92 ? QMXY_RVQ92_BYTES : QMXY_NVQ2F68_BYTES);
    ctx.use_rvq92 = e->use_rvq92;
    ctx.K = K;
    ctx.x_rot_k = x_rot_k;
    ctx.xq_k = xq_k;
    ctx.xsc8 = xsc8;
    ctx.xsum8 = xsum8;
    ctx.y_k = y_k;
    qmxy_parallel_run(e->num_threads, mlp_mt_worker, &ctx);
}

static void mlp_matvec_mt(mg_engine_t *e, const uint8_t *W, size_t out_rows, size_t cols,
                          const float *x_rot, const int8_t *xq, const float *xsc8, const int32_t *xsum8,
                          float *y) {
    const float *xrk[1] = { x_rot };
    const int8_t *xqk[1] = { xq };
    float *yk[1] = { y };
    mlp_batch_mt(e, W, out_rows, cols, 1, xrk, xqk, xsc8, xsum8, yk);
}

static inline void mg_kv_store_i8(mg_engine_t *e, int l, int slot, const float *kt, const float *vt) {
    int8_t *k_dst = e->kv_k[l] + (size_t)slot * MG_KV_DIM;
    int8_t *v_dst = e->kv_v[l] + (size_t)slot * MG_KV_DIM;
    float *ks_dst = e->kv_ks[l] + (size_t)slot * MG_N_KV_HEADS;
    float *vs_dst = e->kv_vs[l] + (size_t)slot * MG_N_KV_HEADS;
    for (int h = 0; h < MG_N_KV_HEADS; h++) {
        const float *kh = kt + h * MG_HEAD_DIM;
        const float *vh = vt + h * MG_HEAD_DIM;
        int8_t *kqh = k_dst + h * MG_HEAD_DIM;
        int8_t *vqh = v_dst + h * MG_HEAD_DIM;
        float kamax = 0.0f, vamax = 0.0f;
        for (int d = 0; d < MG_HEAD_DIM; d++) {
            float ak = fabsf(kh[d]); if (ak > kamax) kamax = ak;
            float av = fabsf(vh[d]); if (av > vamax) vamax = av;
        }
        float ksc = (kamax > 1e-12f) ? (kamax / 127.0f) : 1e-12f;
        float vsc = (vamax > 1e-12f) ? (vamax / 127.0f) : 1e-12f;
        float kinv = 1.0f / ksc;
        float vinv = 1.0f / vsc;
        ks_dst[h] = ksc;
        vs_dst[h] = vsc;
        for (int d = 0; d < MG_HEAD_DIM; d++) {
            float qk = kh[d] * kinv;
            int ik = (int)(qk >= 0.0f ? (qk + 0.5f) : (qk - 0.5f));
            if (ik > 127) ik = 127; else if (ik < -127) ik = -127;
            kqh[d] = (int8_t)ik;

            float qv = vh[d] * vinv;
            int iv = (int)(qv >= 0.0f ? (qv + 0.5f) : (qv - 0.5f));
            if (iv > 127) iv = 127; else if (iv < -127) iv = -127;
            vqh[d] = (int8_t)iv;
        }
    }
}

static int mg_ngram_find_draft(const int *hist, int n_hist, int max_d, int *out_draft) {
    if (n_hist < 4 || max_d <= 0) return 0;
    for (int ng = 8; ng >= 3; ng--) {
        if (n_hist <= ng) continue;
        for (int pos = n_hist - ng - 1; pos >= 0; pos--) {
            int ok = 1;
            for (int k = 0; k < ng; k++) {
                if (hist[pos + k] != hist[n_hist - ng + k]) { ok = 0; break; }
            }
            if (ok) {
                int avail = n_hist - (pos + ng);
                int nd = avail < max_d ? avail : max_d;
                if (nd > 0) {
                    for (int d = 0; d < nd; d++) out_draft[d] = hist[pos + ng + d];
                    return nd;
                }
            }
        }
    }
    return 0;
}

static void mg_sw_backup(mg_engine_t *e, int base_pos, int n_slots) {
    if (!e->sw_bak_k || !e->sw_bak_v || !e->sw_bak_ks || !e->sw_bak_vs) return;
    int sidx = 0;
    for (int l = 0; l < MG_N_LAYERS; l++) {
        if ((l & 3) == 3) continue;
        for (int j = 0; j < n_slots; j++) {
            int slot = (base_pos + j) % e->kv_win;
            size_t bi = (size_t)sidx * MG_PLD_MAX_D + (size_t)j;
            memcpy(e->sw_bak_k + bi * MG_KV_DIM, e->kv_k[l] + (size_t)slot * MG_KV_DIM, MG_KV_DIM);
            memcpy(e->sw_bak_v + bi * MG_KV_DIM, e->kv_v[l] + (size_t)slot * MG_KV_DIM, MG_KV_DIM);
            memcpy(e->sw_bak_ks + bi * MG_N_KV_HEADS, e->kv_ks[l] + (size_t)slot * MG_N_KV_HEADS, MG_N_KV_HEADS * sizeof(float));
            memcpy(e->sw_bak_vs + bi * MG_N_KV_HEADS, e->kv_vs[l] + (size_t)slot * MG_N_KV_HEADS, MG_N_KV_HEADS * sizeof(float));
        }
        sidx++;
    }
}

static void mg_sw_restore(mg_engine_t *e, int base_pos, int from_j, int n_slots) {
    if (!e->sw_bak_k || !e->sw_bak_v || !e->sw_bak_ks || !e->sw_bak_vs) return;
    int sidx = 0;
    for (int l = 0; l < MG_N_LAYERS; l++) {
        if ((l & 3) == 3) continue;
        for (int j = from_j; j < n_slots; j++) {
            int slot = (base_pos + j) % e->kv_win;
            size_t bi = (size_t)sidx * MG_PLD_MAX_D + (size_t)j;
            memcpy(e->kv_k[l] + (size_t)slot * MG_KV_DIM, e->sw_bak_k + bi * MG_KV_DIM, MG_KV_DIM);
            memcpy(e->kv_v[l] + (size_t)slot * MG_KV_DIM, e->sw_bak_v + bi * MG_KV_DIM, MG_KV_DIM);
            memcpy(e->kv_ks[l] + (size_t)slot * MG_N_KV_HEADS, e->sw_bak_ks + bi * MG_N_KV_HEADS, MG_N_KV_HEADS * sizeof(float));
            memcpy(e->kv_vs[l] + (size_t)slot * MG_N_KV_HEADS, e->sw_bak_vs + bi * MG_N_KV_HEADS, MG_N_KV_HEADS * sizeof(float));
        }
        sidx++;
    }
}

/* =========================================================================
 * RoPE (half-split) + Attention + Softcap Forward Pass
 * ========================================================================= */
static void apply_rope_half_1t(float *vec, int n_heads, const float *cos_p, const float *sin_p) {
    const int half = MG_HEAD_DIM / 2; /* 64 */
    for (int h = 0; h < n_heads; h++) {
        float *p = vec + h * MG_HEAD_DIM;
        for (int i = 0; i < half; i++) {
            float x1 = p[i];
            float x2 = p[i + half];
            float c = cos_p[i];
            float s = sin_p[i];
            p[i]        = x1 * c - x2 * s;
            p[i + half] = x2 * c + x1 * s;
        }
    }
}

static int embed_token(mg_engine_t *e, int tok_id, float *out) {
    if (tok_id < 0 || tok_id >= MG_VOCAB) tok_id = 0;
    int8_t row[MG_HIDDEN];
    if (pread_full(e->fd_emb, (uint8_t *)row, MG_HIDDEN, (qmxy_off_t)tok_id * MG_HIDDEN) != 0) return -1;
    e->bytes_read += MG_HIDDEN;
    float sc = e->emb_scales[tok_id];
    float s = 0.0f;
    for (int i = 0; i < MG_HIDDEN; i++) {
        float val = (float)row[i] * sc;
        out[i] = val;
        s += val * val;
    }
    float inv = 1.0f / sqrtf(s / (float)MG_HIDDEN + MG_RMS_EPS);
    for (int i = 0; i < MG_HIDDEN; i++) out[i] *= inv;
    return 0;
}

static int forward_token(mg_engine_t *e, int tok_id, int pos, int need_logits) {
    if (pos >= e->max_ctx) return -1;
    if (embed_token(e, tok_id, e->x) != 0) return -1;

    /* Pre-schedule first unpinned layer if any */
    if (e->use_prefetch && e->n_pinned < MG_N_LAYERS) {
        pf_submit(e, e->n_pinned, e->n_pinned & 1);
    }

    const float attn_scale = 1.0f / sqrtf((float)MG_HEAD_DIM);

    for (int l = 0; l < MG_N_LAYERS; l++) {
        const uint8_t *attn_w = NULL, *mlp_w = NULL;
        int next_l = (l + 1 < MG_N_LAYERS) ? (l + 1) : -1;
        if (get_layer_ptrs(e, l, next_l, &attn_w, &mlp_w) != 0) return -1;

        const float *ln_in        = e->norms + (size_t)(l * 4 + 0) * MG_HIDDEN;
        const float *ln_post_attn = e->norms + (size_t)(l * 4 + 1) * MG_HIDDEN;
        const float *ln_pre_ffn   = e->norms + (size_t)(l * 4 + 2) * MG_HIDDEN;
        const float *ln_post_ffn  = e->norms + (size_t)(l * 4 + 3) * MG_HIDDEN;

        /* 1. Pre-attention CenteredRMSNorm (pre-centered 1+w) */
        rms_norm_vec(e->x, ln_in, MG_HIDDEN, MG_RMS_EPS, e->xn);
        memcpy(e->xrot, e->xn, MG_HIDDEN * sizeof(float));
        qmxy_fwht_rows_inplace(e->xrot, MG_HIDDEN);
        qmxy_quantize_x_q4_256(e->xrot, MG_HIDDEN, e->xq_h, e->xsc_h, e->xsum_h);

        /* 2. Fused Q/K/V/Gate projections */
        qmxy_q4_proj_t projs[4] = {
            { attn_w + MG_OFF_Q,    MG_Q_DIM,  e->q },
            { attn_w + MG_OFF_K,    MG_KV_DIM, e->k },
            { attn_w + MG_OFF_V,    MG_KV_DIM, e->v },
            { attn_w + MG_OFF_GATE, MG_Q_DIM,  e->g },
        };
        qmxy_q4_256_matvec_group_mt(projs, 4, MG_HIDDEN, e->xq_h, e->xsc_h, e->xsum_h, e->num_threads);

        /* 3. Weightless QK-norm (q *= 3.87) */
        for (int h = 0; h < MG_N_HEADS; h++) {
            float *qh = e->q + h * MG_HEAD_DIM;
            float s = 0.0f;
            for (int d = 0; d < MG_HEAD_DIM; d++) s += qh[d] * qh[d];
            float inv = MG_QK_SCALE / sqrtf(s / (float)MG_HEAD_DIM + MG_RMS_EPS);
            for (int d = 0; d < MG_HEAD_DIM; d++) qh[d] *= inv;
        }
        for (int h = 0; h < MG_N_KV_HEADS; h++) {
            float *kh = e->k + h * MG_HEAD_DIM;
            float s = 0.0f;
            for (int d = 0; d < MG_HEAD_DIM; d++) s += kh[d] * kh[d];
            float inv = 1.0f / sqrtf(s / (float)MG_HEAD_DIM + MG_RMS_EPS);
            for (int d = 0; d < MG_HEAD_DIM; d++) kh[d] *= inv;
        }

        /* 4. RoPE on sliding layers ONLY (l % 4 != 3); NoPE on full layers */
        int is_sliding = ((l & 3) != 3);
        if (is_sliding) {
            const float *cp = e->rope_cos + (size_t)pos * 64;
            const float *sp = e->rope_sin + (size_t)pos * 64;
            apply_rope_half_1t(e->q, MG_N_HEADS, cp, sp);
            apply_rope_half_1t(e->k, MG_N_KV_HEADS, cp, sp);
        }

        /* 5. Store K/V in INT8 per-head hybrid cache */
        int cap = is_sliding ? e->kv_win : e->max_ctx;
        int slot = is_sliding ? (pos % cap) : pos;
        mg_kv_store_i8(e, l, slot, e->k, e->v);

        /* 6. Causal GQA 16:1 attention */
        int t_start = 0;
        if (is_sliding && pos >= MG_SLIDING_WIN) t_start = pos - MG_SLIDING_WIN + 1;
        int t_len = pos - t_start + 1;
        memset(e->attn_out, 0, MG_Q_DIM * sizeof(float));
        for (int h = 0; h < MG_N_HEADS; h++) {
            int kvh = h / MG_GQA_REP;
            const float *qh = e->q + h * MG_HEAD_DIM;
            float max_s = -1e30f;
            for (int ti = 0; ti < t_len; ti++) {
                int t = t_start + ti;
                int ts = is_sliding ? (t % cap) : t;
                const int8_t *kt = e->kv_k[l] + (size_t)ts * MG_KV_DIM + kvh * MG_HEAD_DIM;
                float ksc = e->kv_ks[l][(size_t)ts * MG_N_KV_HEADS + kvh];
                float dot = 0.0f;
                for (int d = 0; d < MG_HEAD_DIM; d++) dot += qh[d] * (float)kt[d];
                float sc = dot * ksc * attn_scale;
                e->attn_scores[ti] = sc;
                if (sc > max_s) max_s = sc;
            }
            float sum_p = 0.0f;
            for (int ti = 0; ti < t_len; ti++) {
                float p = expf(e->attn_scores[ti] - max_s);
                e->attn_scores[ti] = p;
                sum_p += p;
            }
            float inv_p = 1.0f / (sum_p + 1e-12f);
            float *oh = e->attn_out + h * MG_HEAD_DIM;
            for (int ti = 0; ti < t_len; ti++) {
                int t = t_start + ti;
                int ts = is_sliding ? (t % cap) : t;
                float p_sc = (e->attn_scores[ti] * inv_p) * e->kv_vs[l][(size_t)ts * MG_N_KV_HEADS + kvh];
                const int8_t *vt = e->kv_v[l] + (size_t)ts * MG_KV_DIM + kvh * MG_HEAD_DIM;
                for (int d = 0; d < MG_HEAD_DIM; d++) oh[d] += p_sc * (float)vt[d];
            }
        }

        /* 7. Sigmoid output gate + o_proj */
        for (int i = 0; i < MG_Q_DIM; i++) e->attn_out[i] *= sigmoidf_fast(e->g[i]);
        qmxy_fwht_rows_inplace(e->attn_out, MG_Q_DIM);
        qmxy_quantize_x_q4_256(e->attn_out, MG_Q_DIM, e->xq_q, e->xsc_q, e->xsum_q);
        qmxy_q4_256_matvec_preq_mt(attn_w + MG_OFF_O, MG_HIDDEN, MG_Q_DIM, e->xq_q, e->xsc_q, e->xsum_q, e->o_out, e->num_threads);

        /* 8. Post-attention CenteredRMSNorm (eps=1e-8) + residual add */
        rms_norm_vec(e->o_out, ln_post_attn, MG_HIDDEN, MG_POST_EPS, e->o_out);
        for (int i = 0; i < MG_HIDDEN; i++) e->x[i] += e->o_out[i];

        /* 9. Pre-FFN CenteredRMSNorm (eps=1e-5) + MLP */
        rms_norm_vec(e->x, ln_pre_ffn, MG_HIDDEN, MG_RMS_EPS, e->xn);
        memcpy(e->xrot, e->xn, MG_HIDDEN * sizeof(float));
        qmxy_fwht_rows_inplace(e->xrot, MG_HIDDEN);
        if (!e->use_rvq92) {
            qmxy_quantize_x_q4_256(e->xrot, MG_HIDDEN, e->xq_h, e->xsc_h, e->xsum_h);
            for (int b = 0; b < MG_H_BLKS; b++) {
                e->xsc_h8[b * 8] = e->xsc_h[b];
                e->xsum_h8[b * 8] = e->xsum_h[b];
            }
        }
        mlp_matvec_mt(e, mlp_w, MG_INTER, MG_HIDDEN, e->xrot, e->xq_h, e->xsc_h8, e->xsum_h8, e->mg);
        mlp_matvec_mt(e, mlp_w + e->mlp_off_up, MG_INTER, MG_HIDDEN, e->xrot, e->xq_h, e->xsc_h8, e->xsum_h8, e->mu);
        for (int i = 0; i < MG_INTER; i++) e->mid[i] = siluf(e->mg[i]) * e->mu[i];
        qmxy_fwht_rows_inplace(e->mid, MG_INTER);
        if (!e->use_rvq92) {
            qmxy_quantize_x_q4_256(e->mid, MG_INTER, e->xq_i, e->xsc_i, e->xsum_i);
            for (int b = 0; b < MG_I_BLKS; b++) {
                e->xsc_i8[b * 8] = e->xsc_i[b];
                e->xsum_i8[b * 8] = e->xsum_i[b];
            }
        }
        mlp_matvec_mt(e, mlp_w + e->mlp_off_dn, MG_HIDDEN, MG_INTER, e->mid, e->xq_i, e->xsc_i8, e->xsum_i8, e->md);

        /* 10. Post-FFN CenteredRMSNorm (eps=1e-8) + residual add */
        rms_norm_vec(e->md, ln_post_ffn, MG_HIDDEN, MG_POST_EPS, e->md);
        for (int i = 0; i < MG_HIDDEN; i++) e->x[i] += e->md[i];
    }

    if (!need_logits) return 0;

    /* Final standard RMSNorm (w directly, NOT 1+w!) */
    const float *ln_final = e->norms + (size_t)(MG_N_LAYERS * 4) * MG_HIDDEN;
    rms_norm_vec(e->x, ln_final, MG_HIDDEN, MG_RMS_EPS, e->xn);
    memcpy(e->xrot, e->xn, MG_HIDDEN * sizeof(float));
    qmxy_fwht_rows_inplace(e->xrot, MG_HIDDEN);
    qmxy_quantize_x_q4_256(e->xrot, MG_HIDDEN, e->xq_h, e->xsc_h, e->xsum_h);

    if (e->lm_head_pin) {
        qmxy_q4_256_matvec_preq_mt(e->lm_head_pin, MG_VOCAB, MG_HIDDEN, e->xq_h, e->xsc_h, e->xsum_h, e->logits, e->num_threads);
    } else {
        const size_t row_bytes = (size_t)MG_H_BLKS * QMXY_Q4_256_BYTES;
        for (size_t r0 = 0; r0 < MG_VOCAB; r0 += MG_LM_CHUNK_ROWS) {
            size_t rows = MG_LM_CHUNK_ROWS;
            if (r0 + rows > MG_VOCAB) rows = MG_VOCAB - r0;
            size_t nbytes = rows * row_bytes;
            if (pread_full(e->fd_lm, e->lm_chunk_buf, nbytes, (qmxy_off_t)(r0 * row_bytes)) != 0) return -1;
            e->bytes_read += nbytes;
            qmxy_q4_256_matvec_preq_mt(e->lm_chunk_buf, rows, MG_HIDDEN, e->xq_h, e->xsc_h, e->xsum_h, e->logits + r0, e->num_threads);
        }
    }

    /* output_multiplier + final_logit_softcapping = 20 * tanh(logit * 0.19611613513818404 / 20) */
    const float sc_in = MG_OUT_MULT / MG_SOFTCAP;
    for (int i = 0; i < MG_VOCAB; i++) {
        e->logits[i] = MG_SOFTCAP * tanhf(e->logits[i] * sc_in);
    }
    return 0;
}

/* =========================================================================
 * Layer-Major Batched Span/Prefill (reads each layer ONCE per <=64-token chunk!)
 * When multi_logits_out != NULL and T <= 8, scores ALL T positions in one lm_head pass.
 * ========================================================================= */
static int forward_span_layer_major(mg_engine_t *e, const int *toks, int total, int start_pos,
                                    int need_logits, float *multi_logits_out) {
    if (total <= 0) return 0;
    if (total == 1) {
        int rc = forward_token(e, toks[0], start_pos, need_logits);
        if (rc == 0 && need_logits && multi_logits_out) {
            memcpy(multi_logits_out, e->logits, (size_t)MG_VOCAB * sizeof(float));
        }
        return rc;
    }

    const int n_end = start_pos + total;
    const float attn_scale = 1.0f / sqrtf((float)MG_HEAD_DIM);
    const int CHUNK = 64;
    const int cap_sz = total < CHUNK ? total : CHUNK;

    float *X   = (float *)malloc((size_t)cap_sz * MG_HIDDEN * sizeof(float));
    float *XR  = (float *)malloc((size_t)cap_sz * MG_HIDDEN * sizeof(float));
    float *Q   = (float *)malloc((size_t)cap_sz * MG_Q_DIM * sizeof(float));
    float *K_b = (float *)malloc((size_t)cap_sz * MG_KV_DIM * sizeof(float));
    float *V_b = (float *)malloc((size_t)cap_sz * MG_KV_DIM * sizeof(float));
    float *G   = (float *)malloc((size_t)cap_sz * MG_Q_DIM * sizeof(float));
    float *AO  = (float *)malloc((size_t)cap_sz * MG_Q_DIM * sizeof(float));
    float *OO  = (float *)malloc((size_t)cap_sz * MG_HIDDEN * sizeof(float));
    float *MG  = (float *)malloc((size_t)cap_sz * MG_INTER * sizeof(float));
    float *MU  = (float *)malloc((size_t)cap_sz * MG_INTER * sizeof(float));
    float *MD  = (float *)malloc((size_t)cap_sz * MG_HIDDEN * sizeof(float));
    int8_t *XQ8_H = (int8_t *)malloc(8 * MG_HIDDEN);
    int8_t *XQ8_Q = (int8_t *)malloc(8 * MG_Q_DIM);
    int8_t *XQ8_I = (int8_t *)malloc(8 * MG_INTER);
    float  *XSC_Q8 = (float *)calloc((size_t)MG_Q_BLKS * 8, sizeof(float));
    int32_t *XSM_Q8 = (int32_t *)calloc((size_t)MG_Q_BLKS * 8, sizeof(int32_t));
    if (!X || !XR || !Q || !K_b || !V_b || !G || !AO || !OO || !MG || !MU || !MD ||
        !XQ8_H || !XQ8_Q || !XQ8_I || !XSC_Q8 || !XSM_Q8) {
        free(X); free(XR); free(Q); free(K_b); free(V_b); free(G); free(AO); free(OO);
        free(MG); free(MU); free(MD); free(XQ8_H); free(XQ8_Q); free(XQ8_I); free(XSC_Q8); free(XSM_Q8);
        return -1;
    }

    int rc = 0;
    for (int c0 = start_pos; c0 < n_end && rc == 0; c0 += CHUNK) {
        int T = n_end - c0;
        if (T > CHUNK) T = CHUNK;

        for (int t = 0; t < T; t++) {
            if (embed_token(e, toks[(c0 - start_pos) + t], X + (size_t)t * MG_HIDDEN) != 0) { rc = -1; break; }
        }
        if (rc != 0) break;

        if (e->use_prefetch && e->n_pinned < MG_N_LAYERS) {
            pf_submit(e, e->n_pinned, e->n_pinned & 1);
        }

        for (int l = 0; l < MG_N_LAYERS; l++) {
            const uint8_t *attn_w = NULL, *mlp_w = NULL;
            int next_l = (l + 1 < MG_N_LAYERS) ? (l + 1) : -1;
            if (get_layer_ptrs(e, l, next_l, &attn_w, &mlp_w) != 0) { rc = -1; break; }

            const float *ln_in        = e->norms + (size_t)(l * 4 + 0) * MG_HIDDEN;
            const float *ln_post_attn = e->norms + (size_t)(l * 4 + 1) * MG_HIDDEN;
            const float *ln_pre_ffn   = e->norms + (size_t)(l * 4 + 2) * MG_HIDDEN;
            const float *ln_post_ffn  = e->norms + (size_t)(l * 4 + 3) * MG_HIDDEN;
            int is_sliding = ((l & 3) != 3);
            int cap = is_sliding ? e->kv_win : e->max_ctx;

            /* 1. Norm + FWHT + batched Q/K/V/Gate (groups of K=1..8) */
            for (int t0 = 0; t0 < T; t0 += 8) {
                int kn = (T - t0 < 8) ? (T - t0) : 8;
                const int8_t *xqk[8];
                float *y_all[32] = {0};
                memset(e->xsc_h8, 0, (size_t)MG_H_BLKS * 8 * sizeof(float));
                memset(e->xsum_h8, 0, (size_t)MG_H_BLKS * 8 * sizeof(int32_t));
                for (int k = 0; k < 8; k++) {
                    int tk = (k < kn) ? (t0 + k) : t0;
                    int8_t *dst_q = XQ8_H + (size_t)k * MG_HIDDEN;
                    if (k < kn) {
                        float *xr = XR + (size_t)tk * MG_HIDDEN;
                        rms_norm_vec(X + (size_t)tk * MG_HIDDEN, ln_in, MG_HIDDEN, MG_RMS_EPS, xr);
                        qmxy_fwht_rows_inplace(xr, MG_HIDDEN);
                        qmxy_quantize_x_q4_256(xr, MG_HIDDEN, dst_q, e->xsc_h, e->xsum_h);
                        for (int b = 0; b < MG_H_BLKS; b++) {
                            e->xsc_h8[b * 8 + k] = e->xsc_h[b];
                            e->xsum_h8[b * 8 + k] = e->xsum_h[b];
                        }
                    }
                    xqk[k] = (k < kn) ? dst_q : XQ8_H;
                    y_all[0 * 8 + k] = Q   + (size_t)tk * MG_Q_DIM;
                    y_all[1 * 8 + k] = K_b + (size_t)tk * MG_KV_DIM;
                    y_all[2 * 8 + k] = V_b + (size_t)tk * MG_KV_DIM;
                    y_all[3 * 8 + k] = G   + (size_t)tk * MG_Q_DIM;
                }
                qmxy_q4_proj_t projs[4] = {
                    { attn_w + MG_OFF_Q,    MG_Q_DIM,  NULL },
                    { attn_w + MG_OFF_K,    MG_KV_DIM, NULL },
                    { attn_w + MG_OFF_V,    MG_KV_DIM, NULL },
                    { attn_w + MG_OFF_GATE, MG_Q_DIM,  NULL },
                };
                qmxy_q4_256_matvec_group_batch_mt(projs, 4, MG_HIDDEN, kn, xqk, e->xsc_h8, e->xsum_h8, y_all, e->num_threads);
            }

            /* 2. QK-norm + RoPE/NoPE + store KV + causal GQA 16:1 + sigmoid gate */
            for (int t = 0; t < T; t++) {
                int pos = c0 + t;
                float *qt = Q   + (size_t)t * MG_Q_DIM;
                float *kt = K_b + (size_t)t * MG_KV_DIM;
                float *vt = V_b + (size_t)t * MG_KV_DIM;
                float *gt = G   + (size_t)t * MG_Q_DIM;
                float *ot = AO  + (size_t)t * MG_Q_DIM;
                for (int h = 0; h < MG_N_HEADS; h++) {
                    float *qh = qt + h * MG_HEAD_DIM;
                    float s = 0.0f;
                    for (int d = 0; d < MG_HEAD_DIM; d++) s += qh[d] * qh[d];
                    float inv = MG_QK_SCALE / sqrtf(s / (float)MG_HEAD_DIM + MG_RMS_EPS);
                    for (int d = 0; d < MG_HEAD_DIM; d++) qh[d] *= inv;
                }
                for (int h = 0; h < MG_N_KV_HEADS; h++) {
                    float *kh = kt + h * MG_HEAD_DIM;
                    float s = 0.0f;
                    for (int d = 0; d < MG_HEAD_DIM; d++) s += kh[d] * kh[d];
                    float inv = 1.0f / sqrtf(s / (float)MG_HEAD_DIM + MG_RMS_EPS);
                    for (int d = 0; d < MG_HEAD_DIM; d++) kh[d] *= inv;
                }
                if (is_sliding) {
                    const float *cp = e->rope_cos + (size_t)pos * 64;
                    const float *sp = e->rope_sin + (size_t)pos * 64;
                    apply_rope_half_1t(qt, MG_N_HEADS, cp, sp);
                    apply_rope_half_1t(kt, MG_N_KV_HEADS, cp, sp);
                }
                int slot = is_sliding ? (pos % cap) : pos;
                mg_kv_store_i8(e, l, slot, kt, vt);
                int t_start = 0;
                if (is_sliding && pos >= MG_SLIDING_WIN) t_start = pos - MG_SLIDING_WIN + 1;
                int t_len = pos - t_start + 1;
                memset(ot, 0, MG_Q_DIM * sizeof(float));
                for (int h = 0; h < MG_N_HEADS; h++) {
                    int kvh = h / MG_GQA_REP;
                    const float *qh = qt + h * MG_HEAD_DIM;
                    float max_s = -1e30f;
                    for (int ti = 0; ti < t_len; ti++) {
                        int ts = is_sliding ? ((t_start + ti) % cap) : (t_start + ti);
                        const int8_t *ksrc = e->kv_k[l] + (size_t)ts * MG_KV_DIM + kvh * MG_HEAD_DIM;
                        float ksc = e->kv_ks[l][(size_t)ts * MG_N_KV_HEADS + kvh];
                        float dot = 0.0f;
                        for (int d = 0; d < MG_HEAD_DIM; d++) dot += qh[d] * (float)ksrc[d];
                        float sc = dot * ksc * attn_scale;
                        e->attn_scores[ti] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    float sum_p = 0.0f;
                    for (int ti = 0; ti < t_len; ti++) {
                        float p = expf(e->attn_scores[ti] - max_s);
                        e->attn_scores[ti] = p;
                        sum_p += p;
                    }
                    float inv_p = 1.0f / (sum_p + 1e-12f);
                    float *oh = ot + h * MG_HEAD_DIM;
                    for (int ti = 0; ti < t_len; ti++) {
                        int ts = is_sliding ? ((t_start + ti) % cap) : (t_start + ti);
                        float p_sc = (e->attn_scores[ti] * inv_p) * e->kv_vs[l][(size_t)ts * MG_N_KV_HEADS + kvh];
                        const int8_t *vsrc = e->kv_v[l] + (size_t)ts * MG_KV_DIM + kvh * MG_HEAD_DIM;
                        for (int d = 0; d < MG_HEAD_DIM; d++) oh[d] += p_sc * (float)vsrc[d];
                    }
                }
                for (int i = 0; i < MG_Q_DIM; i++) ot[i] *= sigmoidf_fast(gt[i]);
                qmxy_fwht_rows_inplace(ot, MG_Q_DIM);
            }

            /* 3. Batched o_proj + post_attn norm + residual */
            for (int t0 = 0; t0 < T; t0 += 8) {
                int kn = (T - t0 < 8) ? (T - t0) : 8;
                const int8_t *xqk[8];
                float *yk[8];
                memset(XSC_Q8, 0, (size_t)MG_Q_BLKS * 8 * sizeof(float));
                memset(XSM_Q8, 0, (size_t)MG_Q_BLKS * 8 * sizeof(int32_t));
                for (int k = 0; k < 8; k++) {
                    int tk = (k < kn) ? (t0 + k) : t0;
                    int8_t *dst_q = XQ8_Q + (size_t)k * MG_Q_DIM;
                    if (k < kn) {
                        qmxy_quantize_x_q4_256(AO + (size_t)tk * MG_Q_DIM, MG_Q_DIM, dst_q, e->xsc_q, e->xsum_q);
                        for (int b = 0; b < MG_Q_BLKS; b++) {
                            XSC_Q8[b * 8 + k] = e->xsc_q[b];
                            XSM_Q8[b * 8 + k] = e->xsum_q[b];
                        }
                    }
                    xqk[k] = (k < kn) ? dst_q : XQ8_Q;
                    yk[k] = OO + (size_t)tk * MG_HIDDEN;
                }
                qmxy_q4_256_matvec_batch_mt(attn_w + MG_OFF_O, MG_HIDDEN, MG_Q_DIM, kn, xqk, XSC_Q8, XSM_Q8, yk, e->num_threads);
            }
            for (int t = 0; t < T; t++) {
                float *oo = OO + (size_t)t * MG_HIDDEN;
                float *xt = X  + (size_t)t * MG_HIDDEN;
                rms_norm_vec(oo, ln_post_attn, MG_HIDDEN, MG_POST_EPS, oo);
                for (int i = 0; i < MG_HIDDEN; i++) xt[i] += oo[i];
            }

            /* 4. Pre-FFN norm + batched MLP gate/up (K=1..8) */
            for (int t0 = 0; t0 < T; t0 += 8) {
                int kn = (T - t0 < 8) ? (T - t0) : 8;
                const float *xrk[8];
                const int8_t *xqk[8];
                float *ygk[8], *yuk[8];
                memset(e->xsc_h8, 0, (size_t)MG_H_BLKS * 8 * sizeof(float));
                memset(e->xsum_h8, 0, (size_t)MG_H_BLKS * 8 * sizeof(int32_t));
                for (int k = 0; k < 8; k++) {
                    int tk = (k < kn) ? (t0 + k) : t0;
                    float *xr = XR + (size_t)tk * MG_HIDDEN;
                    int8_t *dst_q = XQ8_H + (size_t)k * MG_HIDDEN;
                    if (k < kn) {
                        rms_norm_vec(X + (size_t)tk * MG_HIDDEN, ln_pre_ffn, MG_HIDDEN, MG_RMS_EPS, xr);
                        qmxy_fwht_rows_inplace(xr, MG_HIDDEN);
                        if (!e->use_rvq92) {
                            qmxy_quantize_x_q4_256(xr, MG_HIDDEN, dst_q, e->xsc_h, e->xsum_h);
                            for (int b = 0; b < MG_H_BLKS; b++) {
                                e->xsc_h8[b * 8 + k] = e->xsc_h[b];
                                e->xsum_h8[b * 8 + k] = e->xsum_h[b];
                            }
                        }
                    }
                    xrk[k] = xr;
                    xqk[k] = (k < kn) ? dst_q : XQ8_H;
                    ygk[k] = MG + (size_t)tk * MG_INTER;
                    yuk[k] = MU + (size_t)tk * MG_INTER;
                }
                mlp_batch_mt(e, mlp_w, MG_INTER, MG_HIDDEN, kn, xrk, xqk, e->xsc_h8, e->xsum_h8, ygk);
                mlp_batch_mt(e, mlp_w + e->mlp_off_up, MG_INTER, MG_HIDDEN, kn, xrk, xqk, e->xsc_h8, e->xsum_h8, yuk);
            }

            /* 5. SiLU*up + FWHT + batched MLP down (K=1..8) + post_ffn norm + residual */
            for (int t = 0; t < T; t++) {
                float *mg = MG + (size_t)t * MG_INTER;
                float *mu = MU + (size_t)t * MG_INTER;
                for (int i = 0; i < MG_INTER; i++) mg[i] = siluf(mg[i]) * mu[i];
                qmxy_fwht_rows_inplace(mg, MG_INTER);
            }
            for (int t0 = 0; t0 < T; t0 += 8) {
                int kn = (T - t0 < 8) ? (T - t0) : 8;
                const float *xrk[8];
                const int8_t *xqk[8];
                float *ydk[8];
                memset(e->xsc_i8, 0, (size_t)MG_I_BLKS * 8 * sizeof(float));
                memset(e->xsum_i8, 0, (size_t)MG_I_BLKS * 8 * sizeof(int32_t));
                for (int k = 0; k < 8; k++) {
                    int tk = (k < kn) ? (t0 + k) : t0;
                    float *mr = MG + (size_t)tk * MG_INTER;
                    int8_t *dst_q = XQ8_I + (size_t)k * MG_INTER;
                    if (k < kn && !e->use_rvq92) {
                        qmxy_quantize_x_q4_256(mr, MG_INTER, dst_q, e->xsc_i, e->xsum_i);
                        for (int b = 0; b < MG_I_BLKS; b++) {
                            e->xsc_i8[b * 8 + k] = e->xsc_i[b];
                            e->xsum_i8[b * 8 + k] = e->xsum_i[b];
                        }
                    }
                    xrk[k] = mr;
                    xqk[k] = (k < kn) ? dst_q : XQ8_I;
                    ydk[k] = MD + (size_t)tk * MG_HIDDEN;
                }
                mlp_batch_mt(e, mlp_w + e->mlp_off_dn, MG_HIDDEN, MG_INTER, kn, xrk, xqk, e->xsc_i8, e->xsum_i8, ydk);
            }
            for (int t = 0; t < T; t++) {
                float *md = MD + (size_t)t * MG_HIDDEN;
                float *xt = X  + (size_t)t * MG_HIDDEN;
                rms_norm_vec(md, ln_post_ffn, MG_HIDDEN, MG_POST_EPS, md);
                for (int i = 0; i < MG_HIDDEN; i++) xt[i] += md[i];
            }
#ifdef QMXY_EMBEDDED_LIB
            if (e->pf_cb) {
                double dt = qmxy_now_s() - e->pf_t0;
                uint64_t tot = (e->layer_hits - e->pf_h0) + (e->layer_misses - e->pf_m0);
                double hit_pct = tot ? 100.0 * (double)(e->layer_hits - e->pf_h0) / (double)tot : 0.0;
                double gib = (double)(e->bytes_read - e->pf_br0) / 1073741824.0;
                double tps = (double)(c0 + T - start_pos) / (dt > 1e-6 ? dt : 1e-6);
                e->pf_cb("prefill", l + 1, MG_N_LAYERS, tps, hit_pct, gib, e->pf_ctx);
            }
#endif
        }

        if (rc == 0 && need_logits && c0 + T == n_end) {
            const float *ln_final = e->norms + (size_t)(MG_N_LAYERS * 4) * MG_HIDDEN;
            const float sc_in = MG_OUT_MULT / MG_SOFTCAP;
            if (multi_logits_out && T <= 8) {
                const int8_t *xqk[8];
                float *yk[8];
                memset(e->xsc_h8, 0, (size_t)MG_H_BLKS * 8 * sizeof(float));
                memset(e->xsum_h8, 0, (size_t)MG_H_BLKS * 8 * sizeof(int32_t));
                for (int k = 0; k < 8; k++) {
                    int8_t *dst_q = XQ8_H + (size_t)k * MG_HIDDEN;
                    if (k < T) {
                        rms_norm_vec(X + (size_t)k * MG_HIDDEN, ln_final, MG_HIDDEN, MG_RMS_EPS, e->xn);
                        memcpy(e->xrot, e->xn, MG_HIDDEN * sizeof(float));
                        qmxy_fwht_rows_inplace(e->xrot, MG_HIDDEN);
                        qmxy_quantize_x_q4_256(e->xrot, MG_HIDDEN, dst_q, e->xsc_h, e->xsum_h);
                        for (int b = 0; b < MG_H_BLKS; b++) {
                            e->xsc_h8[b * 8 + k] = e->xsc_h[b];
                            e->xsum_h8[b * 8 + k] = e->xsum_h[b];
                        }
                    }
                    xqk[k] = (k < T) ? dst_q : XQ8_H;
                    yk[k] = multi_logits_out + (size_t)(k < T ? k : 0) * MG_VOCAB;
                }
                if (e->lm_head_pin) {
                    qmxy_q4_256_matvec_batch_mt(e->lm_head_pin, MG_VOCAB, MG_HIDDEN, T, xqk, e->xsc_h8, e->xsum_h8, yk, e->num_threads);
                } else {
                    const size_t row_bytes = (size_t)MG_H_BLKS * QMXY_Q4_256_BYTES;
                    for (size_t r0 = 0; r0 < MG_VOCAB; r0 += MG_LM_CHUNK_ROWS) {
                        size_t rows = MG_LM_CHUNK_ROWS;
                        if (r0 + rows > MG_VOCAB) rows = MG_VOCAB - r0;
                        size_t nbytes = rows * row_bytes;
                        if (pread_full(e->fd_lm, e->lm_chunk_buf, nbytes, (qmxy_off_t)(r0 * row_bytes)) != 0) { rc = -1; break; }
                        e->bytes_read += nbytes;
                        float *yc[8];
                        for (int k = 0; k < 8; k++) yc[k] = multi_logits_out + (size_t)(k < T ? k : 0) * MG_VOCAB + r0;
                        qmxy_q4_256_matvec_batch_mt(e->lm_chunk_buf, rows, MG_HIDDEN, T, xqk, e->xsc_h8, e->xsum_h8, yc, e->num_threads);
                    }
                }
                if (rc == 0) {
                    size_t tot_v = (size_t)T * MG_VOCAB;
                    for (size_t i = 0; i < tot_v; i++) {
                        multi_logits_out[i] = MG_SOFTCAP * tanhf(multi_logits_out[i] * sc_in);
                    }
                    memcpy(e->logits, multi_logits_out + (size_t)(T - 1) * MG_VOCAB, (size_t)MG_VOCAB * sizeof(float));
                }
            } else {
                rms_norm_vec(X + (size_t)(T - 1) * MG_HIDDEN, ln_final, MG_HIDDEN, MG_RMS_EPS, e->xn);
                memcpy(e->xrot, e->xn, MG_HIDDEN * sizeof(float));
                qmxy_fwht_rows_inplace(e->xrot, MG_HIDDEN);
                qmxy_quantize_x_q4_256(e->xrot, MG_HIDDEN, e->xq_h, e->xsc_h, e->xsum_h);
                if (e->lm_head_pin) {
                    qmxy_q4_256_matvec_preq_mt(e->lm_head_pin, MG_VOCAB, MG_HIDDEN, e->xq_h, e->xsc_h, e->xsum_h, e->logits, e->num_threads);
                } else {
                    const size_t row_bytes = (size_t)MG_H_BLKS * QMXY_Q4_256_BYTES;
                    for (size_t r0 = 0; r0 < MG_VOCAB; r0 += MG_LM_CHUNK_ROWS) {
                        size_t rows = MG_LM_CHUNK_ROWS;
                        if (r0 + rows > MG_VOCAB) rows = MG_VOCAB - r0;
                        size_t nbytes = rows * row_bytes;
                        if (pread_full(e->fd_lm, e->lm_chunk_buf, nbytes, (qmxy_off_t)(r0 * row_bytes)) != 0) { rc = -1; break; }
                        e->bytes_read += nbytes;
                        qmxy_q4_256_matvec_preq_mt(e->lm_chunk_buf, rows, MG_HIDDEN, e->xq_h, e->xsc_h, e->xsum_h, e->logits + r0, e->num_threads);
                    }
                }
                for (int i = 0; i < MG_VOCAB; i++) e->logits[i] = MG_SOFTCAP * tanhf(e->logits[i] * sc_in);
            }
        }
    }

    free(X); free(XR); free(Q); free(K_b); free(V_b); free(G); free(AO); free(OO);
    free(MG); free(MU); free(MD); free(XQ8_H); free(XQ8_Q); free(XQ8_I); free(XSC_Q8); free(XSM_Q8);
    return rc;
}

static int forward_prompt_layer_major(mg_engine_t *e, const int *prompt, int start_pos, int n_prompt, int need_logits) {
    return forward_span_layer_major(e, prompt + start_pos, n_prompt - start_pos, start_pos, need_logits, NULL);
}

/* =========================================================================
 * Sampling (greedy / top-k / top-p / repeat penalty)
 * ========================================================================= */
static uint64_t rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

static int sample_token(const float *logits, int vocab, float temp, float top_p, int top_k,
                        const int *gen_hist, int gen_len, float rep_pen, uint64_t *rng) {
    /* Deduplicated repeat penalty over generated tokens only (never rep_pen^N, never special/whitespace tokens) */
    float *buf = NULL;
    const float *l = logits;
    if (rep_pen > 1.0001f && gen_len > 0) {
        buf = (float *)malloc((size_t)vocab * sizeof(float));
        if (buf) {
            memcpy(buf, logits, (size_t)vocab * sizeof(float));
            int start = gen_len > 96 ? gen_len - 96 : 0;
            int seen[96];
            int n_seen = 0;
            for (int i = start; i < gen_len; i++) {
                int id = gen_hist[i];
                if (id < 0 || id >= vocab || id >= 200000 || id == 198 || id == 368 || id == 220) continue;
                int dup = 0;
                for (int j = 0; j < n_seen; j++) {
                    if (seen[j] == id) { dup = 1; break; }
                }
                if (dup) continue;
                if (n_seen < 96) seen[n_seen++] = id;
                buf[id] = buf[id] > 0.0f ? buf[id] / rep_pen : buf[id] * rep_pen;
            }
            l = buf;
        }
    }
    if (temp <= 1e-4f) {
        int best = 0;
        float bv = l[0];
        for (int i = 1; i < vocab; i++) {
            if (l[i] > bv) { bv = l[i]; best = i; }
        }
        free(buf);
        return best;
    }
    if (top_k < 1 || top_k > 128) top_k = 40;
    int ids[128];
    float vals[128];
    int k_cur = 0;
    for (int i = 0; i < vocab; i++) {
        float v = l[i];
        if (k_cur < top_k) {
            ids[k_cur] = i; vals[k_cur] = v; k_cur++;
        } else {
            int mn = 0;
            for (int j = 1; j < top_k; j++) if (vals[j] < vals[mn]) mn = j;
            if (v > vals[mn]) { vals[mn] = v; ids[mn] = i; }
        }
    }
    free(buf);
    /* Sort desc */
    for (int i = 0; i < k_cur; i++) {
        for (int j = i + 1; j < k_cur; j++) {
            if (vals[j] > vals[i]) {
                float tv = vals[i]; vals[i] = vals[j]; vals[j] = tv;
                int ti = ids[i]; ids[i] = ids[j]; ids[j] = ti;
            }
        }
    }
    float mx = vals[0], sum = 0.0f;
    float probs[128];
    for (int i = 0; i < k_cur; i++) {
        probs[i] = expf((vals[i] - mx) / temp);
        sum += probs[i];
    }
    float cum = 0.0f, eff_sum = 0.0f;
    int n_keep = 0;
    for (int i = 0; i < k_cur; i++) {
        float p = probs[i] / sum;
        cum += p;
        eff_sum += p;
        n_keep = i + 1;
        if (cum >= top_p) break;
    }
    float r = (float)((rng_next(rng) >> 11) * (1.0 / 9007199254740992.0)) * eff_sum;
    cum = 0.0f;
    for (int i = 0; i < n_keep; i++) {
        cum += probs[i] / sum;
        if (r <= cum) return ids[i];
    }
    return ids[0];
}

/* =========================================================================
 * CSV token parser
 * ========================================================================= */
static int parse_tokens_csv(const char *s, int *out, int max_n) {
    int n = 0;
    const char *p = s;
    while (*p && n < max_n) {
        while (*p == ' ' || *p == '\t' || *p == ',' || *p == '\r' || *p == '\n') p++;
        if (!*p) break;
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        out[n++] = (int)v;
        p = end;
    }
    return n;
}

static void emit_stats(const char *tag, const mg_engine_t *e, int done, int total,
                       double t0, uint64_t br0, uint64_t hits0, uint64_t miss0) {
    double dt = qmxy_now_s() - t0;
    if (dt < 1e-6) dt = 1e-6;
    double tps = (double)done / dt;
    uint64_t h = e->layer_hits - hits0;
    uint64_t m = e->layer_misses - miss0;
    double hit_pct = (h + m) ? (100.0 * (double)h / (double)(h + m)) : 0.0;
    double gib = (double)(e->bytes_read - br0) / (1024.0 * 1024.0 * 1024.0);
    if (!strcmp(tag, "PREFILL_STATS")) {
        fprintf(stderr, "PREFILL_STATS %.2f %.1f %.3f %d %d\n", tps, hit_pct, gib, done, total);
    } else {
        fprintf(stderr, "LIVE_STATS %.2f %.1f %.3f %d\n", tps, hit_pct, gib, done);
    }
    fflush(stderr);
}

/* =========================================================================
 * Init / Free
 * ========================================================================= */
static int mg_init(mg_engine_t *e, const char *weights_dir, int use_rvq92, int lru_mb, int threads, int max_ctx) {
    memset(e, 0, sizeof(*e));
    e->fd_emb = QMXY_INVALID_FD;
    e->fd_lm = QMXY_INVALID_FD;
    for (int l = 0; l < MG_N_LAYERS; l++) {
        e->fd_attn[l] = QMXY_INVALID_FD;
        e->fd_mlp[l] = QMXY_INVALID_FD;
    }
    e->use_rvq92 = use_rvq92;
    e->mlp_bytes = use_rvq92 ? MG_MLP_RVQ_BYTES : MG_MLP_NVQ_BYTES;
    size_t b_per_blk = use_rvq92 ? QMXY_RVQ92_BYTES : QMXY_NVQ2F68_BYTES;
    e->mlp_off_up = MG_MLP_BLKS_GU * b_per_blk;
    e->mlp_off_dn = MG_MLP_BLKS_GU * b_per_blk * 2;
    e->num_threads = threads > 0 ? threads : qmxy_nproc();
    if (e->num_threads < 1) e->num_threads = 1;
    if (e->num_threads > 32) e->num_threads = 32;
    e->max_ctx = max_ctx > 0 ? max_ctx : 4096;
    e->kv_win = e->max_ctx < MG_SLIDING_WIN ? e->max_ctx : MG_SLIDING_WIN;

    char p[1024];
    /* 1. Exact norms */
    snprintf(p, sizeof(p), "%s/exact_norms.bin", weights_dir);
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "Missing %s\n", p); return -1; }
    size_t norms_n = (size_t)(MG_N_LAYERS * 4 + 1) * MG_HIDDEN;
    e->norms = (float *)malloc(norms_n * sizeof(float));
    if (!e->norms || fread(e->norms, sizeof(float), norms_n, f) != norms_n) {
        fclose(f); fprintf(stderr, "Short read %s\n", p); return -1;
    }
    fclose(f);

    /* 2. Embedding scales + fd */
    snprintf(p, sizeof(p), "%s/embed_q8_scales.bin", weights_dir);
    f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "Missing %s\n", p); return -1; }
    e->emb_scales = (float *)malloc(MG_VOCAB * sizeof(float));
    if (!e->emb_scales || fread(e->emb_scales, sizeof(float), MG_VOCAB, f) != MG_VOCAB) {
        fclose(f); fprintf(stderr, "Short read %s\n", p); return -1;
    }
    fclose(f);
    snprintf(p, sizeof(p), "%s/embed_q8_rows.bin", weights_dir);
    e->fd_emb = qmxy_open_ro(p, 0);
    if (!qmxy_fd_valid(e->fd_emb)) { fprintf(stderr, "Cannot open %s\n", p); return -1; }

    /* 3. Codebooks */
    if (use_rvq92) {
        snprintf(p, sizeof(p), "%s/codebooks/rvq92_cb1_sym10_1024x8_f32.bin", weights_dir);
        f = fopen(p, "rb");
        if (!f || fread(e->rvq_cb1, 1, sizeof(e->rvq_cb1), f) != sizeof(e->rvq_cb1)) {
            if (f) fclose(f); fprintf(stderr, "Missing %s\n", p); return -1;
        }
        fclose(f);
        snprintf(p, sizeof(p), "%s/codebooks/rvq92_cb2_sym10_1024x8_f32.bin", weights_dir);
        f = fopen(p, "rb");
        if (!f || fread(e->rvq_cb2, 1, sizeof(e->rvq_cb2), f) != sizeof(e->rvq_cb2)) {
            if (f) fclose(f); fprintf(stderr, "Missing %s\n", p); return -1;
        }
        fclose(f);
        qmxy_rvq92_init_sym10(e->rvq_cb1, e->rvq_cb2);
    } else {
        snprintf(p, sizeof(p), "%s/codebooks/nvq2f68_cb_16x16x2_f32.bin", weights_dir);
        f = fopen(p, "rb");
        if (!f || fread(e->nvq_cb, 1, sizeof(e->nvq_cb), f) != sizeof(e->nvq_cb)) {
            if (f) fclose(f); fprintf(stderr, "Missing %s\n", p); return -1;
        }
        fclose(f);
        qmxy_nvq2f68_init(e->nvq_cb);
    }

    /* 4. Open lm_head + per-layer files */
    snprintf(p, sizeof(p), "%s/lm_head.q4_256", weights_dir);
    e->fd_lm = qmxy_open_ro(p, 0);
    if (!qmxy_fd_valid(e->fd_lm)) { fprintf(stderr, "Cannot open %s\n", p); return -1; }

    for (int l = 0; l < MG_N_LAYERS; l++) {
        snprintf(p, sizeof(p), "%s/attn_q4_256/layer_%02d.q4_256", weights_dir, l);
        e->fd_attn[l] = qmxy_open_ro(p, 0);
        if (!qmxy_fd_valid(e->fd_attn[l])) { fprintf(stderr, "Cannot open %s\n", p); return -1; }
        if (use_rvq92) {
            snprintf(p, sizeof(p), "%s/mlp_rvq92/layer_%02d.rvq92", weights_dir, l);
        } else {
            snprintf(p, sizeof(p), "%s/mlp_nvq2f68/layer_%02d.nvq2f68", weights_dir, l);
        }
        e->fd_mlp[l] = qmxy_open_ro(p, 0);
        if (!qmxy_fd_valid(e->fd_mlp[l])) { fprintf(stderr, "Cannot open %s\n", p); return -1; }
    }

    /* 5. Allocate INT8 per-head KV cache & RoPE tables */
    size_t kv_bytes_total = 0;
    for (int l = 0; l < MG_N_LAYERS; l++) {
        int cap = ((l & 3) != 3) ? e->kv_win : e->max_ctx;
        size_t sz_q = (size_t)cap * MG_KV_DIM;
        size_t sz_s = (size_t)cap * MG_N_KV_HEADS * sizeof(float);
        e->kv_k[l]  = (int8_t *)calloc(1, sz_q);
        e->kv_v[l]  = (int8_t *)calloc(1, sz_q);
        e->kv_ks[l] = (float *)calloc(1, sz_s);
        e->kv_vs[l] = (float *)calloc(1, sz_s);
        if (!e->kv_k[l] || !e->kv_v[l] || !e->kv_ks[l] || !e->kv_vs[l]) return -1;
        kv_bytes_total += 2 * (sz_q + sz_s);
    }
    /* Sliding-window backup buffers (39 sliding layers * MG_PLD_MAX_D slots, ~110 KiB total) */
    size_t bak_q = (size_t)39 * MG_PLD_MAX_D * MG_KV_DIM;
    size_t bak_s = (size_t)39 * MG_PLD_MAX_D * MG_N_KV_HEADS * sizeof(float);
    e->sw_bak_k  = (int8_t *)calloc(1, bak_q);
    e->sw_bak_v  = (int8_t *)calloc(1, bak_q);
    e->sw_bak_ks = (float *)calloc(1, bak_s);
    e->sw_bak_vs = (float *)calloc(1, bak_s);
    e->verify_logits = NULL; /* lazy-allocated on first PLD hit */
    e->kv_tok_ids = (int *)malloc((size_t)e->max_ctx * sizeof(int));
    e->rope_cos = (float *)malloc((size_t)e->max_ctx * 64 * sizeof(float));
    e->rope_sin = (float *)malloc((size_t)e->max_ctx * 64 * sizeof(float));
    float inv_freq[64];
    for (int i = 0; i < 64; i++) inv_freq[i] = 1.0f / powf(MG_ROPE_THETA, (float)(2 * i) / (float)MG_HEAD_DIM);
    for (int pos = 0; pos < e->max_ctx; pos++) {
        for (int i = 0; i < 64; i++) {
            float a = (float)pos * inv_freq[i];
            e->rope_cos[(size_t)pos * 64 + i] = cosf(a);
            e->rope_sin[(size_t)pos * 64 + i] = sinf(a);
        }
    }

    /* 6. Scratch buffers */
    e->x        = (float *)qmxy_aligned_alloc(32, MG_HIDDEN * sizeof(float));
    e->xn       = (float *)qmxy_aligned_alloc(32, MG_HIDDEN * sizeof(float));
    e->xrot     = (float *)qmxy_aligned_alloc(32, MG_HIDDEN * sizeof(float));
    e->q        = (float *)qmxy_aligned_alloc(32, MG_Q_DIM * sizeof(float));
    e->k        = (float *)qmxy_aligned_alloc(32, MG_KV_DIM * sizeof(float));
    e->v        = (float *)qmxy_aligned_alloc(32, MG_KV_DIM * sizeof(float));
    e->g        = (float *)qmxy_aligned_alloc(32, MG_Q_DIM * sizeof(float));
    e->attn_out = (float *)qmxy_aligned_alloc(32, MG_Q_DIM * sizeof(float));
    e->o_out    = (float *)qmxy_aligned_alloc(32, MG_HIDDEN * sizeof(float));
    e->mg       = (float *)qmxy_aligned_alloc(32, MG_INTER * sizeof(float));
    e->mu       = (float *)qmxy_aligned_alloc(32, MG_INTER * sizeof(float));
    e->mid      = (float *)qmxy_aligned_alloc(32, MG_INTER * sizeof(float));
    e->md       = (float *)qmxy_aligned_alloc(32, MG_HIDDEN * sizeof(float));
    e->logits   = (float *)qmxy_aligned_alloc(32, MG_VOCAB * sizeof(float));
    e->xq_h     = (int8_t *)qmxy_aligned_alloc(32, MG_HIDDEN);
    e->xsc_h    = (float *)qmxy_aligned_alloc(32, MG_H_BLKS * sizeof(float));
    e->xsum_h   = (int32_t *)qmxy_aligned_alloc(32, MG_H_BLKS * sizeof(int32_t));
    e->xq_i     = (int8_t *)qmxy_aligned_alloc(32, MG_INTER);
    e->xsc_i    = (float *)qmxy_aligned_alloc(32, MG_I_BLKS * sizeof(float));
    e->xsum_i   = (int32_t *)qmxy_aligned_alloc(32, MG_I_BLKS * sizeof(int32_t));
    e->xq_q     = (int8_t *)qmxy_aligned_alloc(32, MG_Q_DIM);
    e->xsc_q    = (float *)qmxy_aligned_alloc(32, MG_Q_BLKS * sizeof(float));
    e->xsum_q   = (int32_t *)qmxy_aligned_alloc(32, MG_Q_BLKS * sizeof(int32_t));
    e->xsc_h8   = (float *)calloc((size_t)MG_H_BLKS * 8, sizeof(float));
    e->xsum_h8  = (int32_t *)calloc((size_t)MG_H_BLKS * 8, sizeof(int32_t));
    e->xsc_i8   = (float *)calloc((size_t)MG_I_BLKS * 8, sizeof(float));
    e->xsum_i8  = (int32_t *)calloc((size_t)MG_I_BLKS * 8, sizeof(int32_t));
    e->attn_scores = (float *)malloc((size_t)e->max_ctx * sizeof(float));

    /* 7. Budget-aware pinning of lm_head + layers + double-buffered streaming */
    int64_t budget = (int64_t)lru_mb * 1048576LL;
    int64_t layer_sz = (int64_t)(MG_ATTN_BYTES + e->mlp_bytes);
    budget -= (int64_t)kv_bytes_total + 128LL * 1048576LL;
    if (budget >= (int64_t)MG_LM_HEAD_BYTES + 2 * layer_sz) {
        e->lm_head_pin = (uint8_t *)qmxy_aligned_alloc(4096, MG_LM_HEAD_BYTES);
        if (e->lm_head_pin && pread_full(e->fd_lm, e->lm_head_pin, MG_LM_HEAD_BYTES, 0) == 0) {
            budget -= (int64_t)MG_LM_HEAD_BYTES;
        } else {
            qmxy_aligned_free(e->lm_head_pin);
            e->lm_head_pin = NULL;
        }
    }
    if (!e->lm_head_pin) {
        size_t chunk_sz = (size_t)MG_LM_CHUNK_ROWS * MG_H_BLKS * QMXY_Q4_256_BYTES;
        e->lm_chunk_buf = (uint8_t *)qmxy_aligned_alloc(4096, chunk_sz);
        budget -= (int64_t)chunk_sz;
    }

    int can_stream = 1;
    int max_pin = (budget > 2 * layer_sz) ? (int)((budget - 2 * layer_sz) / layer_sz) : 0;
    if (max_pin > MG_N_LAYERS) max_pin = MG_N_LAYERS;
    if (max_pin < 0) max_pin = 0;
    e->n_pinned = 0;
    for (int l = 0; l < max_pin; l++) {
        uint8_t *pa = (uint8_t *)qmxy_aligned_alloc(4096, MG_ATTN_BYTES);
        uint8_t *pm = (uint8_t *)qmxy_aligned_alloc(4096, e->mlp_bytes);
        if (!pa || !pm || pread_full(e->fd_attn[l], pa, MG_ATTN_BYTES, 0) != 0 ||
            pread_full(e->fd_mlp[l], pm, e->mlp_bytes, 0) != 0) {
            qmxy_aligned_free(pa); qmxy_aligned_free(pm);
            break;
        }
        e->pin_attn[l] = pa;
        e->pin_mlp[l] = pm;
        e->n_pinned++;
    }
    if (e->n_pinned == MG_N_LAYERS) {
        can_stream = 0;
    }
    if (can_stream) {
        for (int s = 0; s < 2; s++) {
            e->slots[s].attn = (uint8_t *)qmxy_aligned_alloc(4096, MG_ATTN_BYTES);
            e->slots[s].mlp  = (uint8_t *)qmxy_aligned_alloc(4096, e->mlp_bytes);
            e->slots[s].layer_loaded = -1;
            if (!e->slots[s].attn || !e->slots[s].mlp) return -1;
        }
        qmxy_mutex_init_safe(&e->pf_mu);
        qmxy_cond_init_safe(&e->pf_cv_req);
        qmxy_cond_init_safe(&e->pf_cv_done);
        e->use_prefetch = 1;
        qmxy_thread_create(&e->pf_thread, pf_worker, e);
    }

    fprintf(stderr, "Muse-Glimmer-1.5-30B-Anywhere ready: tier=%s threads=%d pinned=%d/%d lm_pin=%d max_ctx=%d kv=%.1fMiB\n",
            use_rvq92 ? "RVQ92_sym10" : "NVQ2F-68", e->num_threads, e->n_pinned, MG_N_LAYERS,
            e->lm_head_pin ? 1 : 0, e->max_ctx, (double)kv_bytes_total / 1048576.0);
    fflush(stderr);
    return 0;
}

static void mg_free(mg_engine_t *e) {
    if (e->use_prefetch) {
        qmxy_mutex_lock(&e->pf_mu);
        e->pf_stop = 1;
        qmxy_cond_broadcast(&e->pf_cv_req);
        qmxy_mutex_unlock(&e->pf_mu);
        qmxy_thread_join(&e->pf_thread);
        qmxy_cond_destroy_safe(&e->pf_cv_req);
        qmxy_cond_destroy_safe(&e->pf_cv_done);
        qmxy_mutex_destroy_safe(&e->pf_mu);
    }
    for (int s = 0; s < 2; s++) {
        qmxy_aligned_free(e->slots[s].attn);
        qmxy_aligned_free(e->slots[s].mlp);
    }
    for (int l = 0; l < MG_N_LAYERS; l++) {
        qmxy_aligned_free(e->pin_attn[l]);
        qmxy_aligned_free(e->pin_mlp[l]);
        qmxy_close_fd(e->fd_attn[l]);
        qmxy_close_fd(e->fd_mlp[l]);
        free(e->kv_k[l]);
        free(e->kv_v[l]);
        free(e->kv_ks[l]);
        free(e->kv_vs[l]);
    }
    free(e->verify_logits);
    free(e->sw_bak_k);
    free(e->sw_bak_v);
    free(e->sw_bak_ks);
    free(e->sw_bak_vs);
    qmxy_close_fd(e->fd_emb);
    qmxy_close_fd(e->fd_lm);
    qmxy_aligned_free(e->lm_head_pin);
    qmxy_aligned_free(e->lm_chunk_buf);
    free(e->norms); free(e->emb_scales); free(e->kv_tok_ids);
    free(e->rope_cos); free(e->rope_sin); free(e->attn_scores);
    qmxy_aligned_free(e->x); qmxy_aligned_free(e->xn); qmxy_aligned_free(e->xrot);
    qmxy_aligned_free(e->q); qmxy_aligned_free(e->k); qmxy_aligned_free(e->v);
    qmxy_aligned_free(e->g); qmxy_aligned_free(e->attn_out); qmxy_aligned_free(e->o_out);
    qmxy_aligned_free(e->mg); qmxy_aligned_free(e->mu); qmxy_aligned_free(e->mid);
    qmxy_aligned_free(e->md); qmxy_aligned_free(e->logits);
    qmxy_aligned_free(e->xq_h); qmxy_aligned_free(e->xsc_h); qmxy_aligned_free(e->xsum_h);
    qmxy_aligned_free(e->xq_i); qmxy_aligned_free(e->xsc_i); qmxy_aligned_free(e->xsum_i);
    qmxy_aligned_free(e->xq_q); qmxy_aligned_free(e->xsc_q); qmxy_aligned_free(e->xsum_q);
    free(e->xsc_h8); free(e->xsum_h8); free(e->xsc_i8); free(e->xsum_i8);
}

static int feq_detect_tok_loop(const int *hist, int n) {
    if (!hist || n < 12) return 0;
    for (int p = 1; p <= 3; p++) {
        if (n < p * 12) break;
        if (hist[n - 1] != hist[n - 1 - p]) continue;
        int ok = 1;
        for (int k = 1; k < 12 && ok; k++) {
            for (int j = 0; j < p; j++) {
                if (hist[n - 1 - j] != hist[n - 1 - k * p - j]) { ok = 0; break; }
            }
        }
        if (ok) return p;
    }
    for (int p = 4; p <= 64; p++) {
        if (n < p * 4) break;
        if (hist[n - 1] != hist[n - 1 - p]) continue;
        int ok = 1;
        for (int k = 1; k < 4 && ok; k++) {
            for (int j = 0; j < p; j++) {
                if (hist[n - 1 - j] != hist[n - 1 - k * p - j]) { ok = 0; break; }
            }
        }
        if (ok) return p;
    }
    return 0;
}

static int feq_env_loop_guard(void) {
    const char *v = getenv("FEQ_LOOP_GUARD");
    return (v && (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y'));
}

static int feq_read_tokens_file(const char *path, int *out, int cap) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Failed to open --tokens-file %s\n", path); return -1; }
    int n = 0;
    char buf[128];
    int bi = 0, ch;
    while ((ch = fgetc(f)) != EOF) {
        if ((ch >= '0' && ch <= '9') || ch == '-') {
            if (bi < 120) buf[bi++] = (char)ch;
        } else if (bi > 0) {
            buf[bi] = '\0';
            if (n < cap) out[n++] = atoi(buf);
            bi = 0;
        }
    }
    if (bi > 0 && n < cap) { buf[bi] = '\0'; out[n++] = atoi(buf); }
    fclose(f);
    return n;
}

/* =========================================================================
 * Turn runner (prefill with prefix reuse + decode)
 * ========================================================================= */
static void run_turn(mg_engine_t *e, const int *prompt, int n_prompt, int gen_max,
                     float temp, float top_p, int top_k, float rep_pen, uint64_t seed,
                     int live_stats, int warm_only) {
    if (n_prompt <= 0 || n_prompt >= e->max_ctx) {
        fprintf(stderr, "Invalid prompt len %d (max_ctx=%d)\n", n_prompt, e->max_ctx);
        return;
    }
    int reuse = 0;
    while (reuse < e->kv_len && reuse < n_prompt - 1 && e->kv_tok_ids[reuse] == prompt[reuse]) {
        reuse++;
    }
    /* Note: if sliding window evicted old slots (kv_len >= kv_win), only reuse if kv_len < kv_win */
    if (e->kv_len >= e->kv_win) reuse = 0;

    printf("PREFIX_CACHE_HIT reused=%d/%d\n", reuse, n_prompt);
    fflush(stdout);

    uint64_t br0 = e->bytes_read, h0 = e->layer_hits, m0 = e->layer_misses;
    double tp0 = qmxy_now_s();
    if (forward_prompt_layer_major(e, prompt, reuse, n_prompt, !warm_only) != 0) {
        fprintf(stderr, "Layer-major prefill failed\n");
        return;
    }
    for (int i = reuse; i < n_prompt; i++) e->kv_tok_ids[i] = prompt[i];
    e->kv_len = n_prompt;
    if (live_stats) emit_stats("PREFILL_STATS", e, n_prompt - reuse, n_prompt - reuse, tp0, br0, h0, m0);
    double tp_dt = qmxy_now_s() - tp0;
    fprintf(stderr, "PREFILL %d tokens in %.2f s (%.2f tok/s) reused=%d\n",
            n_prompt - reuse, tp_dt, (double)(n_prompt - reuse) / (tp_dt > 1e-6 ? tp_dt : 1e-6), reuse);
    fflush(stderr);
    if (warm_only) {
        printf("FEQ_WARM_DONE reused=%d/%d ms=%.1f\nFEQ_TURN_END\n", reuse, n_prompt, tp_dt * 1e3);
        fflush(stdout);
        return;
    }

    uint64_t rng = seed ? seed : ((uint64_t)(qmxy_now_s() * 1e9) ^ 0x9E3779B97F4A7C15ULL);
    if (rng == 0) rng = 0x9E3779B97F4A7C15ULL;
    const int no_pld = (getenv("FEQ_NO_PLD") != NULL && getenv("FEQ_NO_PLD")[0] == '1');
    const int loop_guard = feq_env_loop_guard();
    uint64_t bd0 = e->bytes_read, hd0 = e->layer_hits, md0 = e->layer_misses;
    double td0 = qmxy_now_s();
    int emitted = 0, pld_steps = 0, pld_drafted = 0, pld_acc = 0;
    int pos_feed = n_prompt;
    printf("GEN_IDS: ");
    fflush(stdout);

    if (gen_max > 0 && pos_feed < e->max_ctx) {
        int next = sample_token(e->logits, MG_VOCAB, temp, top_p, top_k, e->kv_tok_ids + n_prompt, 0, rep_pen, &rng);
        printf("%d", next);
        fflush(stdout);
        emitted = 1;
        if (live_stats) emit_stats("LIVE_STATS", e, emitted, 0, td0, bd0, hd0, md0);

        while (emitted < gen_max && pos_feed < e->max_ctx) {
            if (next == MG_EOS_0 || next == MG_EOS_1) break;
            e->kv_tok_ids[pos_feed] = next;
            e->kv_len = pos_feed + 1;

            int max_d = MG_PLD_MAX_D;
            if (emitted + 1 + max_d > gen_max) max_d = gen_max - emitted - 1;
            if (e->max_ctx - pos_feed - 1 < max_d) max_d = e->max_ctx - pos_feed - 1;

            int draft[MG_PLD_MAX_D];
            int nd = (!no_pld && max_d > 0) ? mg_ngram_find_draft(e->kv_tok_ids, pos_feed + 1, max_d, draft) : 0;
            if (nd > 0 && !e->verify_logits) {
                e->verify_logits = (float *)malloc((size_t)(MG_PLD_MAX_D + 1) * MG_VOCAB * sizeof(float));
                if (!e->verify_logits) nd = 0;
            }

            if (nd == 0) {
                if (forward_token(e, next, pos_feed, 1) != 0) break;
                pos_feed++;
                e->kv_len = pos_feed;
                next = sample_token(e->logits, MG_VOCAB, temp, top_p, top_k, e->kv_tok_ids + n_prompt, pos_feed - n_prompt, rep_pen, &rng);
                printf(",%d", next);
                fflush(stdout);
                emitted++;
                if (live_stats) emit_stats("LIVE_STATS", e, emitted, 0, td0, bd0, hd0, md0);
                if (loop_guard && pos_feed < e->max_ctx) {
                    e->kv_tok_ids[pos_feed] = next;
                    int lp = feq_detect_tok_loop(e->kv_tok_ids + n_prompt, (pos_feed + 1) - n_prompt);
                    if (lp > 0) {
                        fprintf(stderr, "FEQ_LOOP_DETECTED period=%d emitted=%d\n", lp, emitted);
                        fflush(stderr);
                        break;
                    }
                }
            } else {
                int K = nd + 1;
                int vtoks[MG_PLD_MAX_D + 1];
                vtoks[0] = next;
                for (int d = 0; d < nd; d++) vtoks[d + 1] = draft[d];

                int did_bak = 0;
                if (pos_feed + K > e->kv_win) {
                    mg_sw_backup(e, pos_feed + 1, nd);
                    did_bak = 1;
                }
                if (forward_span_layer_major(e, vtoks, K, pos_feed, 1, e->verify_logits) != 0) break;

                pld_steps++;
                pld_drafted += nd;
                int stop_all = 0;
                int accepted = 0;
                for (int j = 0; j <= nd; j++) {
                    int ot = sample_token(e->verify_logits + (size_t)j * MG_VOCAB, MG_VOCAB, temp, top_p, top_k,
                                          e->kv_tok_ids + n_prompt, (pos_feed + 1 + j) - n_prompt, rep_pen, &rng);
                    printf(",%d", ot);
                    fflush(stdout);
                    emitted++;
                    if (live_stats) emit_stats("LIVE_STATS", e, emitted, 0, td0, bd0, hd0, md0);
                    if (ot == MG_EOS_0 || ot == MG_EOS_1 || emitted >= gen_max) {
                        if (did_bak && j < nd) mg_sw_restore(e, pos_feed + 1, j, nd);
                        e->kv_len = pos_feed + j + 1;
                        next = ot;
                        stop_all = 1;
                        break;
                    }
                    if (j < nd) {
                        if (ot == vtoks[j + 1]) {
                            e->kv_tok_ids[pos_feed + 1 + j] = ot;
                            accepted++;
                            pld_acc++;
                        } else {
                            if (did_bak) mg_sw_restore(e, pos_feed + 1, j, nd);
                            pos_feed = pos_feed + j + 1;
                            e->kv_len = pos_feed;
                            next = ot;
                            break;
                        }
                    } else {
                        pos_feed = pos_feed + K;
                        e->kv_len = pos_feed;
                        next = ot;
                    }
                }
                (void)accepted;
                if (stop_all) break;
            }
        }
    }
    printf("\n");
    double td_dt = qmxy_now_s() - td0;
    double hit_pct = ((e->layer_hits - hd0) + (e->layer_misses - md0))
        ? 100.0 * (double)(e->layer_hits - hd0) / (double)((e->layer_hits - hd0) + (e->layer_misses - md0))
        : 0.0;
    printf("PREFILL %d tokens in %.2f s (%.2f tok/s)\n",
           n_prompt - reuse, tp_dt, (double)(n_prompt - reuse) / (tp_dt > 1e-6 ? tp_dt : 1e-6));
    printf("DECODE %d tokens in %.2f s -> %.2f tok/s (hit_rate=%.1f%%) nvme_read=%.2f GiB\n",
           emitted, td_dt, (double)emitted / (td_dt > 1e-6 ? td_dt : 1e-6),
           hit_pct, (double)(e->bytes_read - bd0) / (1024.0 * 1024.0 * 1024.0));
    if (pld_steps > 0) {
        fprintf(stderr, "PLD STATS: steps=%d drafted=%d accepted=%d (%.1f%%)\n",
                pld_steps, pld_drafted, pld_acc, pld_drafted ? 100.0 * pld_acc / pld_drafted : 0.0);
    }
    fflush(stdout);
    fprintf(stderr, "DECODE %d tokens in %.2f s -> %.2f tok/s (hit_rate=%.1f%%) nvme_read=%.2f GiB\n",
            emitted, td_dt, (double)emitted / (td_dt > 1e-6 ? td_dt : 1e-6),
            hit_pct, (double)(e->bytes_read - bd0) / (1024.0 * 1024.0 * 1024.0));
    fflush(stderr);
}

#ifndef QMXY_EMBEDDED_LIB
int main(int argc, char **argv) {
    const char *weights_dir = NULL;
    const char *tokens_str = NULL;
    const char *tokens_file = NULL;
    const char *dump_logits_path = NULL;
    int use_rvq92 = 0, lru_mb = 2048, threads = 0, max_ctx = 4096, gen_max = 128;
    int live_stats = 0, serve_stdio = 0, top_k = 40, loop_guard = feq_env_loop_guard();
    float temp = 0.0f, top_p = 0.95f, rep_pen = 1.0f;
    uint64_t seed = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--weights-dir") && i + 1 < argc) weights_dir = argv[++i];
        else if (!strcmp(argv[i], "--rvq92")) use_rvq92 = 1;
        else if (!strcmp(argv[i], "--nvq2f68")) use_rvq92 = 0;
        else if (!strcmp(argv[i], "--lru-mb") && i + 1 < argc) lru_mb = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-ctx") && i + 1 < argc) max_ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) tokens_str = argv[++i];
        else if (!strcmp(argv[i], "--tokens-file") && i + 1 < argc) tokens_file = argv[++i];
        else if (!strcmp(argv[i], "--loop-guard")) loop_guard = 1;
        else if (!strcmp(argv[i], "--gen") && i + 1 < argc) gen_max = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--top-p") && i + 1 < argc) top_p = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--top-k") && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--repeat-penalty") && i + 1 < argc) rep_pen = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--live-stats")) live_stats = 1;
        else if (!strcmp(argv[i], "--serve-stdio")) serve_stdio = 1;
        else if (!strcmp(argv[i], "--dump-logits") && i + 1 < argc) dump_logits_path = argv[++i];
    }

    if (!weights_dir) {
        fprintf(stderr, "Usage: %s --weights-dir <DIR> [--nvq2f68|--rvq92] [--lru-mb N] [--threads N] [--max-ctx N] [--tokens CSV --gen N | --serve-stdio] [--dump-logits PATH]\n", argv[0]);
        return 1;
    }

    mg_engine_t eng;
    if (mg_init(&eng, weights_dir, use_rvq92, lru_mb, threads, max_ctx) != 0) {
        fprintf(stderr, "Engine init failed\n");
        return 2;
    }

    if (serve_stdio) {
        printf("FEQ_DAEMON_READY\n");
        fflush(stdout);
        char *line = (char *)malloc(1024 * 1024);
        int *prompt = (int *)malloc((size_t)eng.max_ctx * sizeof(int));
        while (fgets(line, 1024 * 1024, stdin)) {
            if (!strncmp(line, "QUIT", 4)) break;
            if (!strncmp(line, "WARM ", 5)) {
                /* WARM <moe_k> <tail_min> <csv> */
                char *p = line + 5;
                strtol(p, &p, 10);
                strtol(p, &p, 10);
                int np = parse_tokens_csv(p, prompt, eng.max_ctx);
                if (np > 0) run_turn(&eng, prompt, np, 0, temp, top_p, top_k, rep_pen, seed, live_stats, 1);
                else { printf("FEQ_WARM_DONE reused=0/0 ms=0.0\nFEQ_TURN_END\n"); fflush(stdout); }
                continue;
            }
            if (!strncmp(line, "RUN ", 4) || !strncmp(line, "GEN ", 4)) {
                /* RUN <max_tok> <moe_k> <tail_min> [temp=F top_p=F top_k=N rp=F seed=U] <csv> */
                char *p = line + 4;
                int gmax = (int)strtol(p, &p, 10);
                strtol(p, &p, 10); /* moe_k unused for dense model */
                strtol(p, &p, 10); /* tail_min unused */
                float gtemp = temp, gtop_p = top_p, grep = rep_pen;
                int gtop_k = top_k;
                uint64_t gseed = seed;
                while (*p == ' ' || *p == '\t') p++;
                if (!strncmp(line, "RUN ", 4)) {
                    while (*p) {
                        if (!strncmp(p, "temp=", 5)) { gtemp = (float)strtod(p + 5, &p); }
                        else if (!strncmp(p, "top_p=", 6)) { gtop_p = (float)strtod(p + 6, &p); }
                        else if (!strncmp(p, "top_k=", 6)) { gtop_k = (int)strtol(p + 6, &p, 10); }
                        else if (!strncmp(p, "rp=", 3)) { grep = (float)strtod(p + 3, &p); }
                        else if (!strncmp(p, "seed=", 5)) { gseed = strtoull(p + 5, &p, 10); }
                        else break;
                        while (*p == ' ' || *p == '\t') p++;
                    }
                } else {
                    gtemp = (float)strtod(p, &p);
                    gtop_p = (float)strtod(p, &p);
                    gtop_k = (int)strtol(p, &p, 10);
                    grep = (float)strtod(p, &p);
                    gseed = strtoull(p, &p, 10);
                }
                int np = parse_tokens_csv(p, prompt, eng.max_ctx);
                if (np > 0) {
                    run_turn(&eng, prompt, np, gmax, gtemp, gtop_p, gtop_k, grep, gseed, live_stats, 0);
                }
                printf("FEQ_TURN_END\n");
                fflush(stdout);
                continue;
            }
        }
        free(prompt);
        free(line);
        mg_free(&eng);
        return 0;
    }

    if (!tokens_str && !tokens_file) {
        fprintf(stderr, "Either --tokens, --tokens-file, or --serve-stdio is required\n");
        mg_free(&eng);
        return 1;
    }

    int *prompt = (int *)malloc((size_t)eng.max_ctx * sizeof(int));
    int np = tokens_file ? feq_read_tokens_file(tokens_file, prompt, eng.max_ctx)
                         : parse_tokens_csv(tokens_str, prompt, eng.max_ctx);
    if (np <= 0) {
        fprintf(stderr, "No tokens loaded\n");
        free(prompt); mg_free(&eng); return 1;
    }
    if (loop_guard) {
#ifdef _WIN32
        _putenv_s("FEQ_LOOP_GUARD", "1");
#else
        setenv("FEQ_LOOP_GUARD", "1", 1);
#endif
    }
    if (dump_logits_path) {
        double tp0 = qmxy_now_s();
        if (forward_prompt_layer_major(&eng, prompt, 0, np, 1) != 0) {
            fprintf(stderr, "Parity forward failed\n");
            free(prompt); mg_free(&eng); return 3;
        }
        fprintf(stderr, "PARITY_PREFILL %d tokens in %.2f s (%.2f tok/s) nvme_read=%.2f GiB\n",
                np, qmxy_now_s() - tp0, (double)np / (qmxy_now_s() - tp0 + 1e-6),
                (double)eng.bytes_read / (1024.0 * 1024.0 * 1024.0));
        FILE *df = fopen(dump_logits_path, "wb");
        if (!df || fwrite(eng.logits, sizeof(float), MG_VOCAB, df) != MG_VOCAB) {
            if (df) fclose(df);
            fprintf(stderr, "Failed writing logits to %s\n", dump_logits_path);
            free(prompt); mg_free(&eng); return 4;
        }
        fclose(df);
        /* Print top 5 */
        int top_i[5] = {0};
        float top_v[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
        for (int i = 0; i < MG_VOCAB; i++) {
            float v = eng.logits[i];
            if (v > top_v[4]) {
                int p = 4;
                while (p > 0 && v > top_v[p - 1]) { top_v[p] = top_v[p - 1]; top_i[p] = top_i[p - 1]; p--; }
                top_v[p] = v; top_i[p] = i;
            }
        }
        printf("TOP5 ids=%d,%d,%d,%d,%d logits=%.4f,%.4f,%.4f,%.4f,%.4f\n",
               top_i[0], top_i[1], top_i[2], top_i[3], top_i[4],
               top_v[0], top_v[1], top_v[2], top_v[3], top_v[4]);
    } else {
        run_turn(&eng, prompt, np, gen_max, temp, top_p, top_k, rep_pen, seed, live_stats, 0);
    }

    free(prompt);
    mg_free(&eng);
    return 0;
}
#else
#include "feq_embedded.h"

double feq_host_avail_ram_mib(void) {
    return qmxy_avail_ram_mib();
}

int feq_host_nproc(void) {
    return qmxy_nproc();
}

double feq_free_disk_gib(const char *path) {
    if (!path || !path[0]) return -1.0;
#ifdef _WIN32
    ULARGE_INTEGER avail;
    if (!GetDiskFreeSpaceExA(path, &avail, NULL, NULL)) return -1.0;
    return (double)avail.QuadPart / 1073741824.0;
#else
    struct statvfs st;
    if (statvfs(path, &st) != 0) return -1.0;
    return ((double)st.f_bavail * (double)st.f_frsize) / 1073741824.0;
#endif
}

void *feq_mg_init(const char *weights_dir, int use_rvq92, int lru_mb, int threads, int max_ctx) {
    if (!weights_dir || !weights_dir[0]) return NULL;
    mg_engine_t *e = (mg_engine_t *)calloc(1, sizeof(mg_engine_t));
    if (!e) return NULL;
    if (mg_init(e, weights_dir, use_rvq92, lru_mb, threads, max_ctx) != 0) {
        mg_free(e);
        free(e);
        return NULL;
    }
    return (void *)e;
}

int feq_mg_run_turn(void *handle, const int *prompt, int n_prompt, int gen_max,
                    float temp, float top_p, int top_k, float rep_pen, uint64_t seed,
                    feq_tok_cb tok_cb, feq_stats_cb stats_cb, void *cb_ctx) {
    if (!handle || !prompt || n_prompt <= 0) return -1;
    mg_engine_t *e = (mg_engine_t *)handle;
    if (n_prompt >= e->max_ctx) return -2;

    int reuse = 0;
    while (reuse < e->kv_len && reuse < n_prompt - 1 && e->kv_tok_ids[reuse] == prompt[reuse]) {
        reuse++;
    }
    if (e->kv_len >= e->kv_win) reuse = 0;

    uint64_t br0 = e->bytes_read, h0 = e->layer_hits, m0 = e->layer_misses;
    double tp0 = qmxy_now_s();
    e->pf_cb = stats_cb;
    e->pf_ctx = cb_ctx;
    e->pf_t0 = tp0;
    e->pf_br0 = br0;
    e->pf_h0 = h0;
    e->pf_m0 = m0;
    int pf_rc = forward_prompt_layer_major(e, prompt, reuse, n_prompt, 1);
    e->pf_cb = NULL;
    e->pf_ctx = NULL;
    if (pf_rc != 0) {
        return -3;
    }
    for (int i = reuse; i < n_prompt; i++) e->kv_tok_ids[i] = prompt[i];
    e->kv_len = n_prompt;
    if (stats_cb) {
        double dt = qmxy_now_s() - tp0;
        uint64_t tot = (e->layer_hits - h0) + (e->layer_misses - m0);
        double hit_pct = tot ? 100.0 * (double)(e->layer_hits - h0) / (double)tot : 0.0;
        double gib = (double)(e->bytes_read - br0) / 1073741824.0;
        stats_cb("prefill", n_prompt - reuse, n_prompt - reuse,
                 (double)(n_prompt - reuse) / (dt > 1e-6 ? dt : 1e-6), hit_pct, gib, cb_ctx);
    }

    uint64_t rng = seed ? seed : ((uint64_t)(qmxy_now_s() * 1e9) ^ 0x9E3779B97F4A7C15ULL);
    if (rng == 0) rng = 0x9E3779B97F4A7C15ULL;
    uint64_t bd0 = e->bytes_read, hd0 = e->layer_hits, md0 = e->layer_misses;
    const int loop_guard = feq_env_loop_guard();
    double td0 = qmxy_now_s();
    int emitted = 0;
    int pos_feed = n_prompt;
    if (gen_max > 0 && pos_feed < e->max_ctx) {
        int next = sample_token(e->logits, MG_VOCAB, temp, top_p, top_k, e->kv_tok_ids + n_prompt, 0, rep_pen, &rng);
        emitted = 1;
        if (tok_cb && tok_cb(next, cb_ctx) != 0) return emitted;
        if (stats_cb) {
            double dt = qmxy_now_s() - td0;
            uint64_t tot = (e->layer_hits - hd0) + (e->layer_misses - md0);
            double hit_pct = tot ? 100.0 * (double)(e->layer_hits - hd0) / (double)tot : 0.0;
            double gib = (double)(e->bytes_read - bd0) / 1073741824.0;
            stats_cb("decode", emitted, gen_max, (double)emitted / (dt > 1e-6 ? dt : 1e-6), hit_pct, gib, cb_ctx);
        }
        while (emitted < gen_max && pos_feed < e->max_ctx) {
            if (next == MG_EOS_0 || next == MG_EOS_1) break;
            e->kv_tok_ids[pos_feed] = next;
            e->kv_len = pos_feed + 1;

            int max_d = MG_PLD_MAX_D;
            if (emitted + 1 + max_d > gen_max) max_d = gen_max - emitted - 1;
            if (e->max_ctx - pos_feed - 1 < max_d) max_d = e->max_ctx - pos_feed - 1;

            int draft[MG_PLD_MAX_D];
            int nd = (max_d > 0) ? mg_ngram_find_draft(e->kv_tok_ids, pos_feed + 1, max_d, draft) : 0;
            if (nd > 0 && !e->verify_logits) {
                e->verify_logits = (float *)malloc((size_t)(MG_PLD_MAX_D + 1) * MG_VOCAB * sizeof(float));
                if (!e->verify_logits) nd = 0;
            }
            if (nd == 0) {
                if (forward_token(e, next, pos_feed, 1) != 0) break;
                pos_feed++;
                e->kv_len = pos_feed;
                next = sample_token(e->logits, MG_VOCAB, temp, top_p, top_k, e->kv_tok_ids + n_prompt, pos_feed - n_prompt, rep_pen, &rng);
                emitted++;
                if (tok_cb && tok_cb(next, cb_ctx) != 0) break;
                if (loop_guard && pos_feed < e->max_ctx) {
                    e->kv_tok_ids[pos_feed] = next;
                    int lp = feq_detect_tok_loop(e->kv_tok_ids + n_prompt, (pos_feed + 1) - n_prompt);
                    if (lp > 0) {
                        fprintf(stderr, "FEQ_LOOP_DETECTED period=%d emitted=%d\n", lp, emitted);
                        break;
                    }
                }
                if (stats_cb) {
                    double dt = qmxy_now_s() - td0;
                    uint64_t tot = (e->layer_hits - hd0) + (e->layer_misses - md0);
                    double hit_pct = tot ? 100.0 * (double)(e->layer_hits - hd0) / (double)tot : 0.0;
                    double gib = (double)(e->bytes_read - bd0) / 1073741824.0;
                    stats_cb("decode", emitted, gen_max, (double)emitted / (dt > 1e-6 ? dt : 1e-6), hit_pct, gib, cb_ctx);
                }
            } else {
                int K = nd + 1;
                int vtoks[MG_PLD_MAX_D + 1];
                vtoks[0] = next;
                for (int d = 0; d < nd; d++) vtoks[d + 1] = draft[d];
                int did_bak = 0;
                if (pos_feed + K > e->kv_win) {
                    mg_sw_backup(e, pos_feed + 1, nd);
                    did_bak = 1;
                }
                if (forward_span_layer_major(e, vtoks, K, pos_feed, 1, e->verify_logits) != 0) break;
                int stop_all = 0;
                for (int j = 0; j <= nd; j++) {
                    int ot = sample_token(e->verify_logits + (size_t)j * MG_VOCAB, MG_VOCAB, temp, top_p, top_k,
                                          e->kv_tok_ids + n_prompt, (pos_feed + 1 + j) - n_prompt, rep_pen, &rng);
                    emitted++;
                    int abort_cb = (tok_cb && tok_cb(ot, cb_ctx) != 0);
                    if (stats_cb) {
                        double dt = qmxy_now_s() - td0;
                        uint64_t tot = (e->layer_hits - hd0) + (e->layer_misses - md0);
                        double hit_pct = tot ? 100.0 * (double)(e->layer_hits - hd0) / (double)tot : 0.0;
                        double gib = (double)(e->bytes_read - bd0) / 1073741824.0;
                        stats_cb("decode", emitted, gen_max, (double)emitted / (dt > 1e-6 ? dt : 1e-6), hit_pct, gib, cb_ctx);
                    }
                    if (abort_cb || ot == MG_EOS_0 || ot == MG_EOS_1 || emitted >= gen_max) {
                        if (did_bak && j < nd) mg_sw_restore(e, pos_feed + 1, j, nd);
                        e->kv_len = pos_feed + j + 1;
                        next = ot;
                        stop_all = 1;
                        break;
                    }
                    if (j < nd) {
                        if (ot == vtoks[j + 1]) {
                            e->kv_tok_ids[pos_feed + 1 + j] = ot;
                        } else {
                            if (did_bak) mg_sw_restore(e, pos_feed + 1, j, nd);
                            pos_feed = pos_feed + j + 1;
                            e->kv_len = pos_feed;
                            next = ot;
                            break;
                        }
                    } else {
                        pos_feed = pos_feed + K;
                        e->kv_len = pos_feed;
                        next = ot;
                    }
                }
                if (stop_all) break;
            }
        }
    }
    return emitted;
}

int feq_mg_warm(void *handle, const int *prompt, int n_prompt) {
    if (!handle || !prompt || n_prompt <= 0) return -1;
    mg_engine_t *e = (mg_engine_t *)handle;
    if (n_prompt >= e->max_ctx) return -2;
    int reuse = 0;
    while (reuse < e->kv_len && reuse < n_prompt - 1 && e->kv_tok_ids[reuse] == prompt[reuse]) {
        reuse++;
    }
    if (e->kv_len >= e->kv_win) reuse = 0;
    if (reuse >= n_prompt) return 0;
    if (forward_prompt_layer_major(e, prompt, reuse, n_prompt, 0) != 0) return -3;
    for (int i = reuse; i < n_prompt; i++) e->kv_tok_ids[i] = prompt[i];
    e->kv_len = n_prompt;
    return n_prompt - reuse;
}

void feq_mg_free(void *handle) {
    if (!handle) return;
    mg_engine_t *e = (mg_engine_t *)handle;
    mg_free(e);
    free(e);
}
#endif /* QMXY_EMBEDDED_LIB */
