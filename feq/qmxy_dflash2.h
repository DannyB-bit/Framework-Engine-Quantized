// qmxy_dflash2.h — Pure-C11 DFlash2-Qwen4-35B-A3B Block-Diffusion Speculative Drafter (FEQDFL3)
// Architecture: 5 causal/block-bidirectional GQA layers (H=2048, I=6144, 16Q/2KV/128d, win=2048)
// with dynamic 2-tap grouped convolutions (attention_conv, mlp_conv) + low-rank CandidateSelector (R=256, K=16).
// Taps target attn_input (hc_mix) at layers [19, 23, 27, 31, 35]. 100% lossless via exact target verifier!
#ifndef QMXY_DFLASH2_TYPES_H
#define QMXY_DFLASH2_TYPES_H

#define DFLASH2_MAGIC    "FEQDFL3"
#define DFLASH2_MAX_T    128
#define DFLASH2_NL       5
#define DFLASH2_H        2048
#define DFLASH2_I        6144
#define DFLASH2_NQ       16
#define DFLASH2_NKV      2
#define DFLASH2_HD       128
#define DFLASH2_KVDIM    (DFLASH2_NKV * DFLASH2_HD) // 256
#define DFLASH2_BS       8
#define DFLASH2_WIN      2048
#define DFLASH2_MASK_TOK 248077
#define DFLASH2_SEL_R    256
#define DFLASH2_SEL_K    16

typedef struct {
    int enabled;
    int gamma;
    int bhdr_k;
    float p_stop;
    size_t map_sz;
    const uint8_t *base;
    dfly2_entry_t dir[DFLASH2_MAX_T];
    int n_entries;
    const uint8_t *fc_w;
    const float   *hidden_norm_w;
    const float   *final_norm_w;
    const float    *in_norm[DFLASH2_NL];
    const float    *post_norm[DFLASH2_NL];
    const float    *q_norm[DFLASH2_NL];
    const float    *k_norm[DFLASH2_NL];
    const uint8_t  *wq[DFLASH2_NL], *wk[DFLASH2_NL], *wv[DFLASH2_NL], *wo[DFLASH2_NL];
    const uint8_t  *wgate[DFLASH2_NL], *wup[DFLASH2_NL], *wdown[DFLASH2_NL];
    const float    *attn_conv_base[DFLASH2_NL];
    const uint16_t *attn_conv_proj[DFLASH2_NL];
    const float    *mlp_conv_base[DFLASH2_NL];
    const uint16_t *mlp_conv_proj[DFLASH2_NL];
    const uint16_t *sel_hproj;
    const uint8_t  *sel_pred_q8;
    const uint8_t  *sel_succ_q8;
    size_t max_ctx;
    size_t kv_len;
    uint16_t *kv_k[DFLASH2_NL];
    uint16_t *kv_v[DFLASH2_NL];
    float tap_buf[MAX_K][5 * DFLASH2_H];
    uint64_t draft_calls;
    uint64_t early_stops;
    double   p_dflash2_ms;
} dflash2_ctx_t;

static inline int dflash2_tap_idx(int layer) {
    if (layer == 19) return 0;
    if (layer == 23) return 1;
    if (layer == 27) return 2;
    if (layer == 31) return 3;
    if (layer == 35) return 4;
    return -1;
}
#endif /* QMXY_DFLASH2_TYPES_H */

#if defined(QMXY_DFLASH2_IMPL) && !defined(QMXY_DFLASH2_IMPL_DONE)
#define QMXY_DFLASH2_IMPL_DONE

static const dfly2_entry_t *dflash2_find(const dflash2_ctx_t *d, const char *name) {
    for (int i = 0; i < d->n_entries; i++) {
        if (!strcmp(d->dir[i].name, name)) return &d->dir[i];
    }
    fprintf(stderr, "ERROR: DFlash2 missing tensor '%s'\n", name);
    exit(24);
}
static const float *dflash2_f32(const dflash2_ctx_t *d, const char *n) {
    const dfly2_entry_t *te = dflash2_find(d, n);
    if (te->dtype != 0) { fprintf(stderr, "DFlash2 dtype mismatch F32 for %s\n", n); exit(24); }
    return (const float *)(d->base + te->offset);
}
static const uint16_t *dflash2_f16(const dflash2_ctx_t *d, const char *n) {
    const dfly2_entry_t *te = dflash2_find(d, n);
    if (te->dtype != 1) { fprintf(stderr, "DFlash2 dtype mismatch F16 for %s\n", n); exit(24); }
    return (const uint16_t *)(d->base + te->offset);
}
static const uint8_t *dflash2_q4(const dflash2_ctx_t *d, const char *n) {
    const dfly2_entry_t *te = dflash2_find(d, n);
    if (te->dtype != 2) { fprintf(stderr, "DFlash2 dtype mismatch Q4 for %s\n", n); exit(24); }
    return d->base + te->offset;
}
static const uint8_t *dflash2_q8(const dflash2_ctx_t *d, const char *n) {
    const dfly2_entry_t *te = dflash2_find(d, n);
    if (te->dtype != 3) { fprintf(stderr, "DFlash2 dtype mismatch Q8 for %s\n", n); exit(24); }
    return d->base + te->offset;
}

static int dflash2_init(dflash2_ctx_t *d, const char *path, size_t max_ctx) {
    memset(d, 0, sizeof(*d));
    d->base = (const uint8_t *)mmap_ro_file(path, &d->map_sz);
    if (!d->base) {
        fprintf(stderr, "ERROR: Failed to mmap DFlash2 pack %s\n", path);
        return -1;
    }
    const dfly2_hdr_t *hdr = (const dfly2_hdr_t *)d->base;
    if (memcmp(hdr->magic, DFLASH2_MAGIC, 7) != 0 || hdr->n_entries > DFLASH2_MAX_T) {
        fprintf(stderr, "ERROR: Invalid DFlash2 pack %s (bad magic)\n", path);
        qmxy_munmap_ro((void *)d->base, d->map_sz);
        d->base = NULL;
        return -1;
    }
    d->n_entries = (int)hdr->n_entries;
    memcpy(d->dir, d->base + sizeof(dfly2_hdr_t), (size_t)d->n_entries * sizeof(dfly2_entry_t));

    d->fc_w = dflash2_q4(d, "fc.weight");
    d->hidden_norm_w = dflash2_f32(d, "hidden_norm.weight");
    d->final_norm_w = dflash2_f32(d, "norm.weight");
    d->sel_hproj = dflash2_f16(d, "candidate_selector.hidden_projection.weight");
    d->sel_pred_q8 = dflash2_q8(d, "candidate_selector.predecessor_codebook");
    d->sel_succ_q8 = dflash2_q8(d, "candidate_selector.successor_codebook");

    char nm[128];
    for (int l = 0; l < DFLASH2_NL; l++) {
        snprintf(nm, sizeof(nm), "layers.%d.input_layernorm.weight", l); d->in_norm[l] = dflash2_f32(d, nm);
        snprintf(nm, sizeof(nm), "layers.%d.post_attention_layernorm.weight", l); d->post_norm[l] = dflash2_f32(d, nm);
        snprintf(nm, sizeof(nm), "layers.%d.self_attn.q_norm.weight", l); d->q_norm[l] = dflash2_f32(d, nm);
        snprintf(nm, sizeof(nm), "layers.%d.self_attn.k_norm.weight", l); d->k_norm[l] = dflash2_f32(d, nm);
        snprintf(nm, sizeof(nm), "layers.%d.self_attn.q_proj.weight", l); d->wq[l] = dflash2_q4(d, nm);
        snprintf(nm, sizeof(nm), "layers.%d.self_attn.k_proj.weight", l); d->wk[l] = dflash2_q4(d, nm);
        snprintf(nm, sizeof(nm), "layers.%d.self_attn.v_proj.weight", l); d->wv[l] = dflash2_q4(d, nm);
        snprintf(nm, sizeof(nm), "layers.%d.self_attn.o_proj.weight", l); d->wo[l] = dflash2_q4(d, nm);
        snprintf(nm, sizeof(nm), "layers.%d.mlp.gate_proj.weight", l); d->wgate[l] = dflash2_q4(d, nm);
        snprintf(nm, sizeof(nm), "layers.%d.mlp.up_proj.weight", l); d->wup[l] = dflash2_q4(d, nm);
        snprintf(nm, sizeof(nm), "layers.%d.mlp.down_proj.weight", l); d->wdown[l] = dflash2_q4(d, nm);
        snprintf(nm, sizeof(nm), "layers.%d.attention_conv.base_kernel", l); d->attn_conv_base[l] = dflash2_f32(d, nm);
        snprintf(nm, sizeof(nm), "layers.%d.attention_conv.kernel_projection.weight", l); d->attn_conv_proj[l] = dflash2_f16(d, nm);
        snprintf(nm, sizeof(nm), "layers.%d.mlp_conv.base_kernel", l); d->mlp_conv_base[l] = dflash2_f32(d, nm);
        snprintf(nm, sizeof(nm), "layers.%d.mlp_conv.kernel_projection.weight", l); d->mlp_conv_proj[l] = dflash2_f16(d, nm);
    }

    d->max_ctx = max_ctx > 256 ? max_ctx : 256;
    d->kv_len = 0;
    for (int l = 0; l < DFLASH2_NL; l++) {
        d->kv_k[l] = calloc(d->max_ctx * DFLASH2_KVDIM, sizeof(uint16_t));
        d->kv_v[l] = calloc(d->max_ctx * DFLASH2_KVDIM, sizeof(uint16_t));
        if (!d->kv_k[l] || !d->kv_v[l]) { fprintf(stderr, "OOM DFlash2 KV\n"); return -1; }
    }
    d->enabled = 1;
    d->gamma = 7;
    d->bhdr_k = 24;
    d->p_stop = 0.0f;
    return 0;
}

static void dflash2_grouped_conv(const float in[DFLASH2_BS][DFLASH2_H], const float delta[DFLASH2_BS][2][128],
                                 const float *base_side, float out[DFLASH2_BS][DFLASH2_H]) {
    const float *b0 = base_side;
    const float *b1 = base_side + DFLASH2_H;
    for (int t = 0; t < DFLASH2_BS; t++) {
        for (int g = 0; g < 128; g++) {
            float d0 = delta[t][0][g], d1 = delta[t][1][g];
            int off = g * 16;
            if (t == 0) {
                for (int c = 0; c < 16; c++) out[t][off + c] = (b0[off + c] + d0) * in[t][off + c];
            } else {
                for (int c = 0; c < 16; c++) {
                    out[t][off + c] = (b0[off + c] + d0) * in[t][off + c]
                                    + (b1[off + c] + d1) * in[t - 1][off + c];
                }
            }
        }
    }
}

static inline int dflash2_tap_idx_unused(void) { return 0; }

/* Append N context tokens (concatenated 5x2048 tap vectors) into DFlash2's 5-layer KV cache at positions [pos0 .. pos0+N-1]. */
static void dflash2_append_ctx(dflash2_ctx_t *d, const float *taps_flat, int N, size_t pos0, int num_threads) {
    if (!d->enabled || N <= 0) return;
    static QMXY_ALIGN(32) float rot_fc[MAX_K][10240];
    static QMXY_ALIGN(32) int8_t xq_fc[MAX_K][10240];
    static QMXY_ALIGN(32) float xsc_fc[40 * 8];
    static QMXY_ALIGN(32) int32_t xsum_fc[40 * 8];
    static float ctx_h[MAX_K][DFLASH2_H], ctx_n[MAX_K][DFLASH2_H];
    static QMXY_ALIGN(32) float rot_h[MAX_K][8192];
    static QMXY_ALIGN(32) int8_t xq_h[MAX_K][8192];
    static QMXY_ALIGN(32) float xsc_h[32 * 8];
    static QMXY_ALIGN(32) int32_t xsum_h[32 * 8];
    static float kb[MAX_K][DFLASH2_KVDIM], vb[MAX_K][DFLASH2_KVDIM];

    for (int off = 0; off < N; off += MAX_K) {
        int K = (N - off > MAX_K) ? MAX_K : (N - off);
        const int8_t *xqk[MAX_K];
        float *yh[MAX_K];
        for (int t = 0; t < K; t++) {
            memcpy(rot_fc[t], taps_flat + (size_t)(off + t) * (5 * DFLASH2_H), 5 * DFLASH2_H * sizeof(float));
            qmxy_fwht_rows_inplace(rot_fc[t], 5 * DFLASH2_H);
            yh[t] = ctx_h[t];
            QMXY_ALIGN(32) float sc_tmp[40];
            QMXY_ALIGN(32) int32_t sm_tmp[40];
            qmxy_quantize_x_q4_256(rot_fc[t], 5 * DFLASH2_H, xq_fc[t], sc_tmp, sm_tmp);
            xqk[t] = xq_fc[t];
            for (int b = 0; b < 40; b++) { xsc_fc[b * 8 + t] = sc_tmp[b]; xsum_fc[b * 8 + t] = sm_tmp[b]; }
        }
        q4_256_batch_dispatch(d->fc_w, DFLASH2_H, 5 * DFLASH2_H, K, xqk, xsc_fc, xsum_fc, yh, num_threads);
        for (int t = 0; t < K; t++) {
            qmxy_rmsnorm(ctx_h[t], d->hidden_norm_w, ctx_n[t], DFLASH2_H, Q4_RMS_EPS);
            memcpy(rot_h[t], ctx_n[t], DFLASH2_H * sizeof(float));
        }
        const int8_t *xqk_h[MAX_K];
        quant_k_q4_256(K, DFLASH2_H, rot_h, xq_h, xsc_h, xsum_h, xqk_h);

        float *y_kv[2 * MAX_K];
        for (int t = 0; t < K; t++) { y_kv[t] = kb[t]; y_kv[8 + t] = vb[t]; }

        for (int l = 0; l < DFLASH2_NL; l++) {
            qmxy_q4_proj_t kvp[2] = { { d->wk[l], DFLASH2_KVDIM, NULL }, { d->wv[l], DFLASH2_KVDIM, NULL } };
            q4_256_group_batch_dispatch(kvp, 2, DFLASH2_H, K, xqk_h, xsc_h, xsum_h, y_kv, num_threads);
            for (int t = 0; t < K; t++) {
                size_t p = pos0 + (size_t)off + (size_t)t;
                if (p >= d->max_ctx) continue;
                float kn[DFLASH2_KVDIM];
                for (int h = 0; h < DFLASH2_NKV; h++) {
                    qmxy_rmsnorm(kb[t] + h * DFLASH2_HD, d->k_norm[l], kn + h * DFLASH2_HD, DFLASH2_HD, Q4_RMS_EPS);
                }
                qmxy_rope_partial(kn, DFLASH2_NKV, DFLASH2_HD, DFLASH2_HD, p, 10000000.0f);
                uint16_t *dk = d->kv_k[l] + p * DFLASH2_KVDIM;
                uint16_t *dv = d->kv_v[l] + p * DFLASH2_KVDIM;
                for (int i = 0; i < DFLASH2_KVDIM; i++) {
                    dk[i] = qmxy_f32_to_f16(kn[i]);
                    dv[i] = qmxy_f32_to_f16(vb[t][i]);
                }
            }
        }
        size_t end_p = pos0 + (size_t)off + (size_t)K;
        if (end_p > d->kv_len) d->kv_len = (end_p < d->max_ctx) ? end_p : d->max_ctx;
    }
}

static int bhdr_lm_head_topk_q256(eng_t *e, const float *final_h, const float *final_rot_in,
                                  int bhdr_k, int topk, int *out_ids, float *out_vals) {
    const mtp_ctx_t *m = &e->mtp;
    if (bhdr_k <= 0 || !m->bhdr_c) {
        // Fallback: single argmax
        float v = 0.0f;
        int id = bhdr_lm_head_q256(e, final_h, final_rot_in, 0, 65536, &v, NULL, NULL);
        out_ids[0] = id; out_vals[0] = v;
        return 1;
    }
    static float cscores[256];
    qmxy_f16_matvec_mt(m->bhdr_c, 256, Q4_HIDDEN, final_h, cscores, e->num_threads);
    int top_c[256];
    for (int k = 0; k < bhdr_k; k++) {
        int bi = 0; float bv = -1e30f;
        for (int i = 0; i < 256; i++) if (cscores[i] > bv) { bv = cscores[i]; bi = i; }
        top_c[k] = bi; cscores[bi] = -1e30f;
    }
    QMXY_ALIGN(32) int8_t xq[Q4_HIDDEN]; QMXY_ALIGN(32) float xsc[8]; QMXY_ALIGN(32) int32_t xsum[8];
    qmxy_quantize_x_q4_256(final_rot_in, Q4_HIDDEN, xq, xsc, xsum);
    bhdr_q256_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.W = e->p_lm_head; ctx.order = m->bhdr_order; ctx.ranges = m->bhdr_ranges;
    ctx.clusters = top_c; ctx.n_cl = bhdr_k; ctx.xq = xq; ctx.xsc = xsc; ctx.xsum = xsum;
    ctx.want_topk = 1;
    for (int t = 0; t < 4; t++) { ctx.bv[t] = -1e30f; ctx.bv2[t] = -1e30f; }
    int nt_cap = (e->num_threads < 4) ? e->num_threads : 4;
    if (nt_cap < 1) nt_cap = 1;
    int nt = (bhdr_k < nt_cap) ? bhdr_k : nt_cap;
    qmxy_parallel_run(nt, bhdr_q256_scan, &ctx);

    int all_id[4 * BHDR_SAMPLE_K];
    float all_v[4 * BHDR_SAMPLE_K];
    int n_all = 0;
    for (int t = 0; t < nt; t++) {
        for (int q = 0; q < ctx.tk_n[t]; q++) {
            all_id[n_all] = ctx.tk_id[t][q];
            all_v[n_all] = ctx.tk_v[t][q];
            n_all++;
        }
    }
    for (int i = 1; i < n_all; i++) {
        int ki = all_id[i]; float kv = all_v[i]; int j = i - 1;
        while (j >= 0 && all_v[j] < kv) { all_id[j + 1] = all_id[j]; all_v[j + 1] = all_v[j]; j--; }
        all_id[j + 1] = ki; all_v[j + 1] = kv;
    }
    int K = (topk < n_all) ? topk : n_all;
    for (int i = 0; i < K; i++) { out_ids[i] = all_id[i]; out_vals[i] = all_v[i]; }
    return K;
}

static inline float dflash2_q8_dot_256(const float *ph, const uint8_t *q8_row) {
    const int8_t *q = (const int8_t *)q8_row;
    float sc; memcpy(&sc, q8_row + 256, 4);
    float s = 0.0f;
    for (int i = 0; i < 256; i++) s += ph[i] * (float)q[i];
    return s * sc;
}

/* Run one DFlash2 block-diffusion draft step (anchor_tok at anchor_pos -> up to max_draft tokens). */
static int dflash2_draft_block(eng_t *e, int anchor_tok, size_t anchor_pos, int max_draft, int *out_draft) {
    dflash2_ctx_t *d = &e->dflash2;
    if (!d->enabled || max_draft <= 0) return 0;
    double t0 = now_s();
    d->draft_calls++;
    if (max_draft > d->gamma) max_draft = d->gamma;
    if (max_draft > DFLASH2_BS - 1) max_draft = DFLASH2_BS - 1;

    static float res[DFLASH2_BS][DFLASH2_H];
    static float h_in[DFLASH2_BS][DFLASH2_H], h_cv[DFLASH2_BS][DFLASH2_H], h_out[DFLASH2_BS][DFLASH2_H];
    static float coeff_all[DFLASH2_BS][512];
    static float delta0[DFLASH2_BS][2][128], delta1[DFLASH2_BS][2][128];
    static QMXY_ALIGN(32) float rot_buf[DFLASH2_BS][8192];
    static QMXY_ALIGN(32) int8_t xq[DFLASH2_BS][8192];
    static QMXY_ALIGN(32) float xsc_t8[32 * 8];
    static QMXY_ALIGN(32) int32_t xsum_t8[32 * 8];
    static float qb[DFLASH2_BS][DFLASH2_H], kb[DFLASH2_BS][DFLASH2_KVDIM], vb[DFLASH2_BS][DFLASH2_KVDIM];
    static float qn[DFLASH2_BS][DFLASH2_H], kn[DFLASH2_BS][DFLASH2_KVDIM];
    static float gate_b[DFLASH2_BS][DFLASH2_I], up_b[DFLASH2_BS][DFLASH2_I];
    static float scores[DFLASH2_WIN + DFLASH2_BS + 16];

    // 1. Embed [anchor_tok, MASK, MASK, MASK, MASK, MASK, MASK, MASK]
    embed_lookup(e, anchor_tok, res[0]);
    static float mask_emb[DFLASH2_H];
    static int mask_emb_ok = 0;
    if (!mask_emb_ok) { embed_lookup(e, DFLASH2_MASK_TOK, mask_emb); mask_emb_ok = 1; }
    for (int t = 1; t < DFLASH2_BS; t++) memcpy(res[t], mask_emb, DFLASH2_H * sizeof(float));

    const float *in_p[DFLASH2_BS];
    float *c_p[DFLASH2_BS], *y_qkv[3 * DFLASH2_BS], *y_o[DFLASH2_BS], *y_gu[2 * DFLASH2_BS];
    const int8_t *xqk[DFLASH2_BS];
    for (int t = 0; t < DFLASH2_BS; t++) {
        in_p[t] = h_in[t]; c_p[t] = coeff_all[t];
        y_qkv[t] = qb[t]; y_qkv[8 + t] = kb[t]; y_qkv[16 + t] = vb[t];
        y_o[t] = h_out[t];
        y_gu[t] = gate_b[t]; y_gu[8 + t] = up_b[t];
    }

    size_t ctx_end = (anchor_pos < d->kv_len) ? anchor_pos : d->kv_len;
    size_t ctx_start = (ctx_end > DFLASH2_WIN) ? (ctx_end - DFLASH2_WIN) : 0;
    size_t n_ctx = ctx_end - ctx_start;
    const float scale = 1.0f / sqrtf((float)DFLASH2_HD);

    // 2. Run 5 DFlash2 decoder layers
    for (int l = 0; l < DFLASH2_NL; l++) {
        // 2a. input_layernorm + attention_conv.prepare
        for (int t = 0; t < DFLASH2_BS; t++) qmxy_rmsnorm(res[t], d->in_norm[l], h_in[t], DFLASH2_H, Q4_RMS_EPS);
        qmxy_f16_matvec_batch_mt(d->attn_conv_proj[l], 512, DFLASH2_H, DFLASH2_BS, in_p, c_p, e->num_threads);
        for (int t = 0; t < DFLASH2_BS; t++) {
            memcpy(delta0[t][0], coeff_all[t] + 0,   128 * sizeof(float));
            memcpy(delta0[t][1], coeff_all[t] + 128, 128 * sizeof(float));
            memcpy(delta1[t][0], coeff_all[t] + 256, 128 * sizeof(float));
            memcpy(delta1[t][1], coeff_all[t] + 384, 128 * sizeof(float));
        }
        dflash2_grouped_conv(h_in, delta0, d->attn_conv_base[l], h_cv);

        // 2b. self_attn (QKV + QK-norm + RoPE + cross-attn to context KV + bidirectional block attn + O-proj)
        for (int t = 0; t < DFLASH2_BS; t++) memcpy(rot_buf[t], h_cv[t], DFLASH2_H * sizeof(float));
        quant_k_q4_256(DFLASH2_BS, DFLASH2_H, rot_buf, xq, xsc_t8, xsum_t8, xqk);
        qmxy_q4_proj_t fp[3] = { { d->wq[l], DFLASH2_H, NULL }, { d->wk[l], DFLASH2_KVDIM, NULL }, { d->wv[l], DFLASH2_KVDIM, NULL } };
        q4_256_group_batch_dispatch(fp, 3, DFLASH2_H, DFLASH2_BS, xqk, xsc_t8, xsum_t8, y_qkv, e->num_threads);

        for (int t = 0; t < DFLASH2_BS; t++) {
            for (int h = 0; h < DFLASH2_NQ; h++) qmxy_rmsnorm(qb[t] + h * DFLASH2_HD, d->q_norm[l], qn[t] + h * DFLASH2_HD, DFLASH2_HD, Q4_RMS_EPS);
            for (int h = 0; h < DFLASH2_NKV; h++) qmxy_rmsnorm(kb[t] + h * DFLASH2_HD, d->k_norm[l], kn[t] + h * DFLASH2_HD, DFLASH2_HD, Q4_RMS_EPS);
            qmxy_rope_partial(qn[t], DFLASH2_NQ,  DFLASH2_HD, DFLASH2_HD, anchor_pos + (size_t)t, 10000000.0f);
            qmxy_rope_partial(kn[t], DFLASH2_NKV, DFLASH2_HD, DFLASH2_HD, anchor_pos + (size_t)t, 10000000.0f);
        }

        // GQA attention: each of 8 query tokens attends to n_ctx cached context tokens + all 8 block tokens
        size_t total_kv = n_ctx + DFLASH2_BS;
        for (int t = 0; t < DFLASH2_BS; t++) {
            for (int h = 0; h < DFLASH2_NQ; h++) {
                int kvh = h / (DFLASH2_NQ / DFLASH2_NKV);
                const float *qv = qn[t] + h * DFLASH2_HD;
                float mx_s = -1e30f;
                for (size_t ci = 0; ci < n_ctx; ci++) {
                    const uint16_t *ck = d->kv_k[l] + (ctx_start + ci) * DFLASH2_KVDIM + kvh * DFLASH2_HD;
                    float dot = 0.0f;
                    for (int j = 0; j < DFLASH2_HD; j++) dot += qv[j] * qmxy_f16_to_f32(ck[j]);
                    float sc = dot * scale;
                    scores[ci] = sc;
                    if (sc > mx_s) mx_s = sc;
                }
                for (int bi = 0; bi < DFLASH2_BS; bi++) {
                    const float *bk = kn[bi] + kvh * DFLASH2_HD;
                    float dot = 0.0f;
                    for (int j = 0; j < DFLASH2_HD; j++) dot += qv[j] * bk[j];
                    float sc = dot * scale;
                    scores[n_ctx + bi] = sc;
                    if (sc > mx_s) mx_s = sc;
                }
                float sum_e = 0.0f;
                for (size_t i = 0; i < total_kv; i++) { scores[i] = expf(scores[i] - mx_s); sum_e += scores[i]; }
                float inv_e = 1.0f / (sum_e + 1e-12f);
                float *ao = rot_buf[t] + h * DFLASH2_HD;
                memset(ao, 0, DFLASH2_HD * sizeof(float));
                for (size_t ci = 0; ci < n_ctx; ci++) {
                    float w = scores[ci] * inv_e;
                    const uint16_t *cv = d->kv_v[l] + (ctx_start + ci) * DFLASH2_KVDIM + kvh * DFLASH2_HD;
                    for (int j = 0; j < DFLASH2_HD; j++) ao[j] += w * qmxy_f16_to_f32(cv[j]);
                }
                for (int bi = 0; bi < DFLASH2_BS; bi++) {
                    float w = scores[n_ctx + bi] * inv_e;
                    const float *bv = vb[bi] + kvh * DFLASH2_HD;
                    for (int j = 0; j < DFLASH2_HD; j++) ao[j] += w * bv[j];
                }
            }
        }
        quant_k_q4_256(DFLASH2_BS, DFLASH2_H, rot_buf, xq, xsc_t8, xsum_t8, xqk);
        q4_256_batch_dispatch(d->wo[l], DFLASH2_H, DFLASH2_H, DFLASH2_BS, xqk, xsc_t8, xsum_t8, y_o, e->num_threads);

        // 2c. attention_conv.finish + residual
        dflash2_grouped_conv(h_out, delta1, d->attn_conv_base[l] + 2 * DFLASH2_H, h_cv);
        for (int t = 0; t < DFLASH2_BS; t++)
            for (int i = 0; i < DFLASH2_H; i++) res[t][i] += h_cv[t][i];

        // 2d. post_attention_layernorm + mlp_conv.prepare
        for (int t = 0; t < DFLASH2_BS; t++) qmxy_rmsnorm(res[t], d->post_norm[l], h_in[t], DFLASH2_H, Q4_RMS_EPS);
        qmxy_f16_matvec_batch_mt(d->mlp_conv_proj[l], 512, DFLASH2_H, DFLASH2_BS, in_p, c_p, e->num_threads);
        for (int t = 0; t < DFLASH2_BS; t++) {
            memcpy(delta0[t][0], coeff_all[t] + 0,   128 * sizeof(float));
            memcpy(delta0[t][1], coeff_all[t] + 128, 128 * sizeof(float));
            memcpy(delta1[t][0], coeff_all[t] + 256, 128 * sizeof(float));
            memcpy(delta1[t][1], coeff_all[t] + 384, 128 * sizeof(float));
        }
        dflash2_grouped_conv(h_in, delta0, d->mlp_conv_base[l], h_cv);

        // 2e. MLP SwiGLU (I=6144)
        for (int t = 0; t < DFLASH2_BS; t++) memcpy(rot_buf[t], h_cv[t], DFLASH2_H * sizeof(float));
        quant_k_q4_256(DFLASH2_BS, DFLASH2_H, rot_buf, xq, xsc_t8, xsum_t8, xqk);
        qmxy_q4_proj_t gp[2] = { { d->wgate[l], DFLASH2_I, NULL }, { d->wup[l], DFLASH2_I, NULL } };
        q4_256_group_batch_dispatch(gp, 2, DFLASH2_H, DFLASH2_BS, xqk, xsc_t8, xsum_t8, y_gu, e->num_threads);
        for (int t = 0; t < DFLASH2_BS; t++) qmxy_silu_mul_vec(rot_buf[t], gate_b[t], up_b[t], DFLASH2_I);
        quant_k_q4_256(DFLASH2_BS, DFLASH2_I, rot_buf, xq, xsc_t8, xsum_t8, xqk);
        q4_256_batch_dispatch(d->wdown[l], DFLASH2_H, DFLASH2_I, DFLASH2_BS, xqk, xsc_t8, xsum_t8, y_o, e->num_threads);

        // 2f. mlp_conv.finish + residual
        dflash2_grouped_conv(h_out, delta1, d->mlp_conv_base[l] + 2 * DFLASH2_H, h_cv);
        for (int t = 0; t < DFLASH2_BS; t++)
            for (int i = 0; i < DFLASH2_H; i++) res[t][i] += h_cv[t][i];
    }

    // 3. Final RMSNorm + CandidateSelector walk across positions 1..max_draft
    static float hp[DFLASH2_BS][DFLASH2_SEL_R];
    const float *hn_p[DFLASH2_BS];
    float *hp_p[DFLASH2_BS];
    for (int t = 0; t < max_draft; t++) {
        qmxy_rmsnorm(res[t + 1], d->final_norm_w, h_in[t], DFLASH2_H, Q4_RMS_EPS);
        hn_p[t] = h_in[t];
        hp_p[t] = hp[t];
    }
    qmxy_f16_matvec_batch_mt(d->sel_hproj, DFLASH2_SEL_R, DFLASH2_H, max_draft, hn_p, hp_p, e->num_threads);

    int n_out = 0;
    int prev_tok = anchor_tok;
    for (int t = 0; t < max_draft; t++) {
        QMXY_ALIGN(32) float frot[DFLASH2_H];
        memcpy(frot, h_in[t], DFLASH2_H * sizeof(float));
        qmxy_fwht_rows_inplace(frot, DFLASH2_H);

        int cids[DFLASH2_SEL_K];
        float uvals[DFLASH2_SEL_K];
        int nc = bhdr_lm_head_topk_q256(e, h_in[t], frot, d->bhdr_k, DFLASH2_SEL_K, cids, uvals);
        if (nc <= 0) break;

        // Predecessor codebook lookup + elementwise multiply with hp[t]
        int pt = (prev_tok >= 0 && prev_tok < Q4_VOCAB) ? prev_tok : 0;
        const uint8_t *prow = d->sel_pred_q8 + (size_t)pt * 260ULL;
        const int8_t *pq = (const int8_t *)prow;
        float psc; memcpy(&psc, prow + 256, 4);
        float ph[DFLASH2_SEL_R];
        for (int i = 0; i < DFLASH2_SEL_R; i++) ph[i] = ((float)pq[i] * psc) * hp[t][i];

        int best_c = 0;
        float best_s = -1e30f, second_s = -1e30f;
        for (int c = 0; c < nc; c++) {
            int cid = cids[c];
            float sc = uvals[c];
            if (cid >= 0 && cid < Q4_VOCAB) {
                sc += dflash2_q8_dot_256(ph, d->sel_succ_q8 + (size_t)cid * 260ULL);
            }
            if (sc > best_s) { second_s = best_s; best_s = sc; best_c = c; }
            else if (sc > second_s) { second_s = sc; }
        }
        int dt = cids[best_c];
        float conf = (nc >= 2) ? qmxy_sigmoid(best_s - second_s) : 1.0f;
        if (d->p_stop > 0.0f && t > 0 && conf < d->p_stop) {
            d->early_stops++;
            break;
        }
        out_draft[n_out++] = dt;
        prev_tok = dt;
        if (dt == e->eos_id || dt == 248046) break;
    }
    d->p_dflash2_ms += (now_s() - t0) * 1e3;
    return n_out;
}

#endif
