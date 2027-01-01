/* Pure-C11 portable FEQDOR2 inference engine for NVIDIA Nemotron Labs Dory2.0-4B.
 * Supports Elastic Latent Recurrence (K=1..max_loops), per_loop & last_loop KV caching,
 * Gated DeltaProduct (m_hh Householder steps), NoPE GQA, Q4_256_FWHT + Q8_ROW + F16/F32
 * mixed precision, and K=1 -> K self-speculative decoding with bit-exact rollback. */
#include "qmxy_platform.h"
#include "qmxy_kernels.h"
#include "qmxy_ops.h"
#include "qmxy_f16_compat.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DORY_MAGIC "FEQDOR2\0"
#define DORY_HDR_BYTES 256
#define DORY_DIR_BYTES 112
#define DORY_MAX_BATCH 8
#define DORY_MAX_PHYS 128

enum {
    DORY_F32 = 0,
    DORY_F16 = 1,
    DORY_Q4_256 = 2,
    DORY_Q8_ROW = 3
};

typedef struct {
    uint32_t version, n_tensors, vocab_size, hidden_size, inter_size;
    uint32_t n_layers, n_input, n_recurrent, n_output;
    uint32_t n_loops, max_loops, n_cond, adapter_rank, input_mixing;
    uint32_t n_heads, n_kv_heads, head_dim;
    uint32_t hv, sv, hk, sk, conv_k, m_hh;
    uint32_t bos_id, eos_id, default_kv_mode;
    float rms_eps;
    char pattern[64];
} dory_cfg_t;

typedef struct {
    char name[80];
    uint32_t dtype, rows, cols;
    uint64_t offset, nbytes;
    const uint8_t *ptr;
    float *f32_cache;
} dory_tensor_t;

typedef struct {
    const dory_tensor_t *norm;
    const dory_tensor_t *gamma_w, *gamma_b, *beta_w, *beta_b;
    const dory_tensor_t *gate_w, *gate_b, *agate_w, *agate_b;
    const dory_tensor_t *ad_down, *ad_up;
    const dory_tensor_t *ffn_up, *ffn_down;
    const dory_tensor_t *q_proj, *k_proj, *v_proj, *o_proj;
    const dory_tensor_t *z_proj, *a_proj, *b_proj, *out_proj;
    const dory_tensor_t *conv1d, *ssm_a, *dt_bias, *mixer_norm;
} dory_layer_t;

typedef struct {
    dory_cfg_t cfg;
    uint8_t *base;
    size_t file_sz;
    dory_tensor_t *tensors;
    const dory_tensor_t *embed, *lm_head, *norm_f;
    const dory_tensor_t *cond_up_w, *cond_up_b, *cond_down_w, *cond_down_b;
    const dory_tensor_t *entry_norm, *entry_gamma_w, *entry_gamma_b;
    const dory_tensor_t *entry_beta_w, *entry_beta_b, *exit_gate_w, *exit_gate_b;
    const dory_tensor_t *input_mix_w, *input_mix_b;
    const dory_tensor_t *su_proj_w, *su_proj_b, *su_base_alpha;
    float *state_alpha;
    dory_layer_t layers[DORY_MAX_PHYS];
} dory_model_t;

typedef struct {
    int n_loops, kv_mode, n_virtual, max_ctx;
    int n_attn_slots, n_gdp_slots, pos;
    int *physical, *attn_slot, *gdp_slot;
    float *entry_scale, *entry_beta, *input_mix, *exit_gate;
    float *l_scale, *l_beta, *l_gate, *l_agate;
    uint16_t *kv_k, *kv_v;
    float *gdp_state, *conv_state;
    size_t kv_bytes, gdp_bytes, conv_bytes;
} dory_state_t;

typedef struct {
    float *gdp_state;
    float *conv_state;
} dory_snap_t;

static uint32_t rd_u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t rd_u64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static float    rd_f32(const uint8_t *p) { float v;    memcpy(&v, p, 4); return v; }

static const dory_tensor_t *dory_find(const dory_model_t *m, const char *name) {
    for (uint32_t i = 0; i < m->cfg.n_tensors; i++) {
        if (strcmp(m->tensors[i].name, name) == 0) return &m->tensors[i];
    }
    return NULL;
}

static const dory_tensor_t *dory_req(const dory_model_t *m, const char *name) {
    const dory_tensor_t *t = dory_find(m, name);
    if (!t) { fprintf(stderr, "[FEQDOR2] missing tensor: %s\n", name); exit(1); }
    return t;
}

static const dory_tensor_t *dory_lreq(const dory_model_t *m, int p, const char *suf) {
    char buf[128];
    snprintf(buf, sizeof(buf), "model.layers.%d.%s", p, suf);
    return dory_req(m, buf);
}

static float *dory_as_f32(const dory_tensor_t *t) {
    size_t n = (size_t)t->rows * (size_t)t->cols;
    if (t->f32_cache) return t->f32_cache;
    float *out = (float *)malloc(n * sizeof(float));
    if (!out) { fprintf(stderr, "[FEQDOR2] OOM f32_cache\n"); exit(1); }
    if (t->dtype == DORY_F32) {
        memcpy(out, t->ptr, n * sizeof(float));
    } else if (t->dtype == DORY_F16) {
        const uint16_t *h = (const uint16_t *)t->ptr;
        for (size_t i = 0; i < n; i++) out[i] = qmxy_f16_to_f32(h[i]);
    } else {
        fprintf(stderr, "[FEQDOR2] cannot cache dtype=%u as f32 (%s)\n", t->dtype, t->name);
        exit(1);
    }
    return out;
}

typedef struct {
    const float *W;
    size_t rows, cols;
    int T;
    const float *const *x_k;
    float *const *y_k;
} dory_f32_mv_ctx_t;

static void dory_f32_mv_fn(int tid, int nt, void *v) {
    const dory_f32_mv_ctx_t *c = (const dory_f32_mv_ctx_t *)v;
    size_t ch = (c->rows + (size_t)nt - 1) / (size_t)nt;
    size_t r0 = (size_t)tid * ch;
    size_t r1 = r0 + ch;
    if (r1 > c->rows) r1 = c->rows;
    for (size_t r = r0; r < r1; r++) {
        const float *wr = c->W + r * c->cols;
        for (int t = 0; t < c->T; t++) {
            const float *xt = c->x_k[t];
            float acc = 0.0f;
            for (size_t j = 0; j < c->cols; j++) acc += wr[j] * xt[j];
            c->y_k[t][r] = acc;
        }
    }
}

static void dory_mv_batch(const dory_tensor_t *m, int T, const float *const *x_k,
                          float *const *y_k, int n_threads) {
    size_t rows = m->rows, cols = m->cols;
    if (m->dtype == DORY_F32) {
        dory_f32_mv_ctx_t ctx = { (const float *)m->ptr, rows, cols, T, x_k, y_k };
        qmxy_parallel_run((rows < 64) ? 1 : n_threads, dory_f32_mv_fn, &ctx);
    } else if (m->dtype == DORY_F16) {
        qmxy_f16_matvec_batch_mt((const uint16_t *)m->ptr, rows, cols, T, x_k, y_k, n_threads);
    } else if (m->dtype == DORY_Q4_256) {
        size_t nb = cols / 256;
        float *xr = (float *)qmxy_aligned_alloc(32, (size_t)T * cols * sizeof(float));
        int8_t *xq = (int8_t *)qmxy_aligned_alloc(32, (size_t)T * cols);
        float *xsc = (float *)malloc((size_t)T * nb * sizeof(float));
        int32_t *xsum = (int32_t *)malloc((size_t)T * nb * sizeof(int32_t));
        const int8_t *xq_p[DORY_MAX_BATCH];
        for (int t = 0; t < T; t++) {
            float *rt = xr + (size_t)t * cols;
            memcpy(rt, x_k[t], cols * sizeof(float));
            qmxy_fwht_rows_inplace(rt, cols);
            qmxy_quantize_x_q4_256(rt, cols, xq + (size_t)t * cols,
                                   xsc + (size_t)t * nb, xsum + (size_t)t * nb);
            xq_p[t] = xq + (size_t)t * cols;
        }
        if (T == 1) {
            qmxy_q4_256_matvec_preq_mt(m->ptr, rows, cols, xq_p[0], xsc, xsum, y_k[0], n_threads);
        } else {
            float *xsc_t8 = (float *)calloc(nb * 8, sizeof(float));
            int32_t *xsum_t8 = (int32_t *)calloc(nb * 8, sizeof(int32_t));
            for (int t = 0; t < T; t++) {
                for (size_t b = 0; b < nb; b++) {
                    xsc_t8[b * 8 + (size_t)t] = xsc[(size_t)t * nb + b];
                    xsum_t8[b * 8 + (size_t)t] = xsum[(size_t)t * nb + b];
                }
            }
            qmxy_q4_256_matvec_batch_mt(m->ptr, rows, cols, T, xq_p, xsc_t8, xsum_t8, y_k, n_threads);
            free(xsc_t8); free(xsum_t8);
        }
        qmxy_aligned_free(xr); qmxy_aligned_free(xq); free(xsc); free(xsum);
    } else {
        fprintf(stderr, "[FEQDOR2] unsupported matvec dtype=%u (%s)\n", m->dtype, m->name);
        exit(1);
    }
}

static void dory_mv1(const dory_tensor_t *m, const float *x, float *y, int n_threads) {
    const float *xp[1] = { x };
    float *yp[1] = { y };
    dory_mv_batch(m, 1, xp, yp, n_threads);
}

static void dory_embed_row(const dory_tensor_t *emb, uint32_t tok, float *dst) {
    if (tok >= emb->rows) { fprintf(stderr, "[FEQDOR2] tok_id %u >= vocab %u\n", tok, emb->rows); exit(1); }
    size_t cols = emb->cols;
    if (emb->dtype == DORY_F32) {
        memcpy(dst, (const float *)emb->ptr + (size_t)tok * cols, cols * sizeof(float));
    } else if (emb->dtype == DORY_F16) {
        const uint16_t *h = (const uint16_t *)emb->ptr + (size_t)tok * cols;
        for (size_t j = 0; j < cols; j++) dst[j] = qmxy_f16_to_f32(h[j]);
    } else if (emb->dtype == DORY_Q8_ROW) {
        const int8_t *q = (const int8_t *)emb->ptr + (size_t)tok * cols;
        const float *sc = (const float *)(emb->ptr + (size_t)emb->rows * cols);
        float s = sc[tok];
        for (size_t j = 0; j < cols; j++) dst[j] = (float)q[j] * s;
    } else {
        fprintf(stderr, "[FEQDOR2] unsupported embed dtype=%u\n", emb->dtype); exit(1);
    }
}

static void dory_linear_bias_f32(const dory_tensor_t *w, const dory_tensor_t *b,
                                 const float *x, float *y, int n_threads) {
    dory_mv1(w, x, y, n_threads);
    const float *bf = b->f32_cache ? b->f32_cache : (const float *)b->ptr;
    for (uint32_t i = 0; i < w->rows; i++) y[i] += bf[i];
}

static void dory_load_model(dory_model_t *m, const char *path) {
    memset(m, 0, sizeof(*m));
    m->base = qmxy_mmap_ro_file(path, &m->file_sz, 1);
    if (!m->base || m->file_sz < DORY_HDR_BYTES) {
        fprintf(stderr, "[FEQDOR2] failed to mmap %s\n", path); exit(1);
    }
    if (memcmp(m->base, DORY_MAGIC, 8) != 0) {
        fprintf(stderr, "[FEQDOR2] bad magic in %s\n", path); exit(1);
    }
    dory_cfg_t *c = &m->cfg;
    const uint8_t *h = m->base + 8;
    c->version = rd_u32(h + 0);   c->n_tensors = rd_u32(h + 4);
    c->vocab_size = rd_u32(h + 8); c->hidden_size = rd_u32(h + 12);
    c->inter_size = rd_u32(h + 16); c->n_layers = rd_u32(h + 20);
    c->n_input = rd_u32(h + 24);  c->n_recurrent = rd_u32(h + 28);
    c->n_output = rd_u32(h + 32); c->n_loops = rd_u32(h + 36);
    c->max_loops = rd_u32(h + 40); c->n_cond = rd_u32(h + 44);
    c->adapter_rank = rd_u32(h + 48); c->input_mixing = rd_u32(h + 52);
    c->n_heads = rd_u32(h + 56);  c->n_kv_heads = rd_u32(h + 60);
    c->head_dim = rd_u32(h + 64); c->hv = rd_u32(h + 68);
    c->sv = rd_u32(h + 72);       c->hk = rd_u32(h + 76);
    c->sk = rd_u32(h + 80);       c->conv_k = rd_u32(h + 84);
    c->m_hh = rd_u32(h + 88);     c->bos_id = rd_u32(h + 92);
    c->eos_id = rd_u32(h + 96);   c->default_kv_mode = rd_u32(h + 100);
    c->rms_eps = rd_f32(h + 104);
    memcpy(c->pattern, h + 108, 64);
    c->pattern[63] = '\0';
    if (c->n_layers > DORY_MAX_PHYS || c->n_input + c->n_recurrent + c->n_output != c->n_layers) {
        fprintf(stderr, "[FEQDOR2] invalid layer split\n"); exit(1);
    }
    m->tensors = (dory_tensor_t *)calloc(c->n_tensors, sizeof(dory_tensor_t));
    size_t dir_off = DORY_HDR_BYTES;
    if (dir_off + (size_t)c->n_tensors * DORY_DIR_BYTES > m->file_sz) {
        fprintf(stderr, "[FEQDOR2] truncated directory\n"); exit(1);
    }
    for (uint32_t i = 0; i < c->n_tensors; i++) {
        const uint8_t *d = m->base + dir_off + (size_t)i * DORY_DIR_BYTES;
        dory_tensor_t *t = &m->tensors[i];
        memcpy(t->name, d, 80); t->name[79] = '\0';
        t->dtype = rd_u32(d + 80); t->rows = rd_u32(d + 84); t->cols = rd_u32(d + 88);
        t->offset = rd_u64(d + 96); t->nbytes = rd_u64(d + 104);
        if (t->offset + t->nbytes > m->file_sz) {
            fprintf(stderr, "[FEQDOR2] truncated tensor %s\n", t->name); exit(1);
        }
        t->ptr = m->base + t->offset;
    }

    for (uint32_t i = 0; i < c->n_tensors; i++) {
        dory_tensor_t *t = &m->tensors[i];
        const char *nm = t->name;
        if (t->dtype == DORY_F32 || t->dtype == DORY_F16) {
            if (strstr(nm, ".bias") || strstr(nm, ".norm.weight") || strstr(nm, "norm_f.weight") ||
                strstr(nm, "entry_norm.weight") || strstr(nm, "A_log") || strstr(nm, "dt_bias") ||
                strstr(nm, "base_alpha_raw")) {
                t->f32_cache = dory_as_f32(t);
            }
        }
    }
    m->embed = dory_req(m, "model.embed_tokens.weight");
    m->lm_head = dory_req(m, "lm_head.weight");
    m->norm_f = dory_req(m, "model.norm_f.weight");
    m->cond_up_w = dory_req(m, "model.loop_conditioner.mlp.0.weight");
    m->cond_up_b = dory_req(m, "model.loop_conditioner.mlp.0.bias");
    m->cond_down_w = dory_req(m, "model.loop_conditioner.mlp.2.weight");
    m->cond_down_b = dory_req(m, "model.loop_conditioner.mlp.2.bias");
    m->entry_norm = dory_req(m, "model.loop_seam.entry_norm.weight");
    m->entry_gamma_w = dory_req(m, "model.loop_seam.entry_gamma.weight");
    m->entry_gamma_b = dory_req(m, "model.loop_seam.entry_gamma.bias");
    m->entry_beta_w = dory_req(m, "model.loop_seam.entry_beta.weight");
    m->entry_beta_b = dory_req(m, "model.loop_seam.entry_beta.bias");
    m->exit_gate_w = dory_req(m, "model.loop_seam.exit_gate.weight");
    m->exit_gate_b = dory_req(m, "model.loop_seam.exit_gate.bias");
    if (c->input_mixing) {
        m->input_mix_w = dory_req(m, "model.loop_seam.input_mix.weight");
        m->input_mix_b = dory_req(m, "model.loop_seam.input_mix.bias");
    }
    m->su_proj_w = dory_req(m, "model.state_update.proj.weight");
    m->su_proj_b = dory_req(m, "model.state_update.proj.bias");
    m->su_base_alpha = dory_req(m, "model.state_update.base_alpha_raw");
    m->state_alpha = (float *)malloc((size_t)c->hidden_size * sizeof(float));
    for (uint32_t i = 0; i < c->hidden_size; i++) {
        m->state_alpha[i] = qmxy_softplus(m->su_base_alpha->f32_cache[i]);
    }
    for (uint32_t p = 0; p < c->n_layers; p++) {
        dory_layer_t *l = &m->layers[p];
        l->norm = dory_lreq(m, (int)p, "norm.weight");
        if (p >= c->n_input) {
            l->gamma_w = dory_lreq(m, (int)p, "loop_conditioning.gamma_head.weight");
            l->gamma_b = dory_lreq(m, (int)p, "loop_conditioning.gamma_head.bias");
            l->beta_w  = dory_lreq(m, (int)p, "loop_conditioning.beta_head.weight");
            l->beta_b  = dory_lreq(m, (int)p, "loop_conditioning.beta_head.bias");
            l->gate_w  = dory_lreq(m, (int)p, "loop_conditioning.gate_head.weight");
            l->gate_b  = dory_lreq(m, (int)p, "loop_conditioning.gate_head.bias");
            l->agate_w = dory_lreq(m, (int)p, "loop_conditioning.adapter_gate.weight");
            l->agate_b = dory_lreq(m, (int)p, "loop_conditioning.adapter_gate.bias");
            l->ad_down = dory_lreq(m, (int)p, "loop_conditioning.down_proj.weight");
            l->ad_up   = dory_lreq(m, (int)p, "loop_conditioning.up_proj.weight");
        }
        char k = c->pattern[p];
        if (k == '-') {
            l->ffn_up   = dory_lreq(m, (int)p, "mixer.up_proj.weight");
            l->ffn_down = dory_lreq(m, (int)p, "mixer.down_proj.weight");
        } else if (k == '*') {
            l->q_proj = dory_lreq(m, (int)p, "mixer.q_proj.weight");
            l->k_proj = dory_lreq(m, (int)p, "mixer.k_proj.weight");
            l->v_proj = dory_lreq(m, (int)p, "mixer.v_proj.weight");
            l->o_proj = dory_lreq(m, (int)p, "mixer.o_proj.weight");
        } else if (k == 'M') {
            l->q_proj = dory_lreq(m, (int)p, "mixer.q_proj.weight");
            l->k_proj = dory_lreq(m, (int)p, "mixer.k_proj.weight");
            l->v_proj = dory_lreq(m, (int)p, "mixer.v_proj.weight");
            l->z_proj = dory_lreq(m, (int)p, "mixer.z_proj.weight");
            l->a_proj = dory_lreq(m, (int)p, "mixer.a_proj.weight");
            l->b_proj = dory_lreq(m, (int)p, "mixer.b_proj.weight");
            l->out_proj = dory_lreq(m, (int)p, "mixer.out_proj.weight");
            l->conv1d = dory_lreq(m, (int)p, "mixer.conv1d.weight");
            l->ssm_a = dory_lreq(m, (int)p, "mixer.A_log");
            l->dt_bias = dory_lreq(m, (int)p, "mixer.dt_bias");
            l->mixer_norm = dory_lreq(m, (int)p, "mixer.norm.weight");
        } else {
            fprintf(stderr, "[FEQDOR2] unknown pattern char '%c' at layer %u\n", k, p);
            exit(1);
        }
    }
}

static void dory_free_model(dory_model_t *m) {
    if (m->tensors) {
        for (uint32_t i = 0; i < m->cfg.n_tensors; i++) free(m->tensors[i].f32_cache);
        free(m->tensors);
    }
    free(m->state_alpha);
    if (m->base) qmxy_munmap_ro(m->base, m->file_sz);
    memset(m, 0, sizeof(*m));
}

static void dory_build_cond(const dory_model_t *m, float progress, float budget,
                            float *out_cond, int n_threads) {
    uint32_t nc = m->cfg.n_cond;
    uint32_t half = nc / 2;
    float *inp = (float *)malloc((size_t)(2 * nc) * sizeof(float));
    float *hid = (float *)malloc((size_t)nc * sizeof(float));
    for (uint32_t j = 0; j < half; j++) {
        float freq = expf(-logf(100.0f) * (float)j / (float)half);
        float ap = 100.0f * progress * freq;
        float ab = 100.0f * budget * freq;
        inp[j] = cosf(ap);
        inp[half + j] = sinf(ap);
        inp[nc + j] = cosf(ab);
        inp[nc + half + j] = sinf(ab);
    }
    dory_linear_bias_f32(m->cond_up_w, m->cond_up_b, inp, hid, n_threads);
    for (uint32_t j = 0; j < nc; j++) hid[j] = qmxy_silu(hid[j]);
    dory_linear_bias_f32(m->cond_down_w, m->cond_down_b, hid, out_cond, n_threads);
    free(inp);
    free(hid);
}

static void dory_state_alloc(const dory_model_t *m, dory_state_t *st,
                             int n_loops, int kv_mode, int max_ctx, int n_threads) {
    const dory_cfg_t *c = &m->cfg;
    memset(st, 0, sizeof(*st));
    st->n_loops = n_loops;
    st->kv_mode = kv_mode;
    st->max_ctx = max_ctx;
    st->n_virtual = (int)c->n_input + n_loops * (int)c->n_recurrent + (int)c->n_output;
    st->physical = (int *)calloc((size_t)st->n_virtual, sizeof(int));
    st->attn_slot = (int *)malloc((size_t)st->n_virtual * sizeof(int));
    st->gdp_slot = (int *)malloc((size_t)st->n_virtual * sizeof(int));
    int rec_slot[DORY_MAX_PHYS];
    for (int i = 0; i < DORY_MAX_PHYS; i++) rec_slot[i] = -1;
    int il = 0;
    for (uint32_t i = 0; i < c->n_input; i++) st->physical[il++] = (int)i;
    for (int k = 0; k < n_loops; k++)
        for (uint32_t i = 0; i < c->n_recurrent; i++) st->physical[il++] = (int)(c->n_input + i);
    for (uint32_t i = 0; i < c->n_output; i++) st->physical[il++] = (int)(c->n_input + c->n_recurrent + i);
    for (il = 0; il < st->n_virtual; il++) {
        int p = st->physical[il];
        char kind = c->pattern[p];
        st->attn_slot[il] = -1;
        st->gdp_slot[il] = -1;
        if (kind == '*') {
            int is_rec = (p >= (int)c->n_input && p < (int)(c->n_input + c->n_recurrent));
            if (is_rec && kv_mode == 1) {
                if (rec_slot[p] < 0) rec_slot[p] = st->n_attn_slots++;
                st->attn_slot[il] = rec_slot[p];
            } else {
                st->attn_slot[il] = st->n_attn_slots++;
            }
        } else if (kind == 'M') {
            st->gdp_slot[il] = st->n_gdp_slots++;
        }
    }
    size_t H = c->hidden_size, ar = c->adapter_rank, nc = c->n_cond;
    float *conds = (float *)malloc((size_t)n_loops * nc * sizeof(float));
    float budget = (float)(n_loops < (int)c->max_loops ? n_loops : (int)c->max_loops) / (float)c->max_loops;
    for (int k = 0; k < n_loops; k++)
        dory_build_cond(m, (float)(k + 1) / (float)n_loops, budget, conds + (size_t)k * nc, n_threads);
    st->entry_scale = (float *)calloc((size_t)n_loops * H, sizeof(float));
    st->entry_beta  = (float *)calloc((size_t)n_loops * H, sizeof(float));
    st->input_mix   = (float *)calloc((size_t)n_loops * H, sizeof(float));
    st->exit_gate   = (float *)calloc((size_t)n_loops * H, sizeof(float));

    for (int k = 0; k < n_loops; k++) {
        const float *ck = conds + (size_t)k * nc;
        float *es = st->entry_scale + (size_t)k * H;
        float *eb = st->entry_beta  + (size_t)k * H;
        float *im = st->input_mix   + (size_t)k * H;
        float *eg = st->exit_gate   + (size_t)k * H;
        dory_linear_bias_f32(m->entry_gamma_w, m->entry_gamma_b, ck, es, n_threads);
        dory_linear_bias_f32(m->entry_beta_w, m->entry_beta_b, ck, eb, n_threads);
        if (c->input_mixing) dory_linear_bias_f32(m->input_mix_w, m->input_mix_b, ck, im, n_threads);
        dory_linear_bias_f32(m->exit_gate_w, m->exit_gate_b, ck, eg, n_threads);
        for (size_t i = 0; i < H; i++) {
            es[i] += 1.0f;
            if (k == 0) eg[i] += 1.0f;
        }
    }
    st->l_scale = (float *)calloc((size_t)st->n_virtual * H, sizeof(float));
    st->l_beta  = (float *)calloc((size_t)st->n_virtual * H, sizeof(float));
    st->l_gate  = (float *)calloc((size_t)st->n_virtual * H, sizeof(float));
    st->l_agate = (float *)calloc((size_t)st->n_virtual * ar, sizeof(float));
    for (il = 0; il < st->n_virtual; il++) {
        int p = st->physical[il];
        if (p < (int)c->n_input) continue;
        int k_idx = (p < (int)(c->n_input + c->n_recurrent))
            ? (il - (int)c->n_input) / (int)c->n_recurrent
            : (n_loops - 1);
        const float *ck = conds + (size_t)k_idx * nc;
        const dory_layer_t *l = &m->layers[p];
        float *sc = st->l_scale + (size_t)il * H;
        float *bt = st->l_beta  + (size_t)il * H;
        float *gt = st->l_gate  + (size_t)il * H;
        float *ag = st->l_agate + (size_t)il * ar;
        dory_linear_bias_f32(l->gamma_w, l->gamma_b, ck, sc, n_threads);
        dory_linear_bias_f32(l->beta_w, l->beta_b, ck, bt, n_threads);
        dory_linear_bias_f32(l->gate_w, l->gate_b, ck, gt, n_threads);
        dory_linear_bias_f32(l->agate_w, l->agate_b, ck, ag, n_threads);
        for (size_t i = 0; i < H; i++) { sc[i] += 1.0f; gt[i] += 1.0f; }
    }
    free(conds);
    size_t kv_dim = (size_t)c->n_kv_heads * c->head_dim;
    st->kv_bytes = (size_t)st->n_attn_slots * (size_t)max_ctx * kv_dim * sizeof(uint16_t) * 2;
    size_t kd = (size_t)c->hk * c->sk, vd = (size_t)c->hv * c->sv;
    size_t cd = (size_t)c->m_hh * vd + (size_t)(c->m_hh + 1) * kd;
    st->gdp_bytes = (size_t)st->n_gdp_slots * (size_t)c->hv * c->sv * c->sk * sizeof(float);
    st->conv_bytes = (size_t)st->n_gdp_slots * (size_t)(c->conv_k - 1) * cd * sizeof(float);
    if (st->kv_bytes) {
        st->kv_k = (uint16_t *)calloc(st->kv_bytes / (2 * sizeof(uint16_t)), sizeof(uint16_t));
        st->kv_v = (uint16_t *)calloc(st->kv_bytes / (2 * sizeof(uint16_t)), sizeof(uint16_t));
    }
    if (st->gdp_bytes) st->gdp_state = (float *)calloc(st->gdp_bytes / sizeof(float), sizeof(float));
    if (st->conv_bytes) st->conv_state = (float *)calloc(st->conv_bytes / sizeof(float), sizeof(float));
}

static void dory_state_free(dory_state_t *st) {
    free(st->physical); free(st->attn_slot); free(st->gdp_slot);
    free(st->entry_scale); free(st->entry_beta); free(st->input_mix); free(st->exit_gate);
    free(st->l_scale); free(st->l_beta); free(st->l_gate); free(st->l_agate);
    free(st->kv_k); free(st->kv_v); free(st->gdp_state); free(st->conv_state);
    memset(st, 0, sizeof(*st));
}

static void dory_snap_alloc(const dory_state_t *st, dory_snap_t *sn) {
    sn->gdp_state = st->gdp_bytes ? (float *)malloc(st->gdp_bytes) : NULL;
    sn->conv_state = st->conv_bytes ? (float *)malloc(st->conv_bytes) : NULL;
}
static void dory_snap_free(dory_snap_t *sn) { free(sn->gdp_state); free(sn->conv_state); sn->gdp_state = sn->conv_state = NULL; }
static void dory_snap_restore(dory_state_t *st, const dory_snap_t *sn) {
    if (st->gdp_bytes && sn->gdp_state) memcpy(st->gdp_state, sn->gdp_state, st->gdp_bytes);
    if (st->conv_bytes && sn->conv_state) memcpy(st->conv_state, sn->conv_state, st->conv_bytes);
}

typedef struct {
    const float *q;
    const uint16_t *k_cache, *v_cache;
    float *out;
    uint32_t nh, nkv, hd;
    int seq_len;
    float scale;
} dory_attn_ctx_t;

static void dory_attn_fn(int tid, int nt, void *v) {
    const dory_attn_ctx_t *a = (const dory_attn_ctx_t *)v;
    uint32_t rep = a->nh / a->nkv;
    size_t kv_dim = (size_t)a->nkv * a->hd;
    float *scores = (float *)malloc((size_t)a->seq_len * sizeof(float));
    for (int h = tid; h < (int)a->nh; h += nt) {
        uint32_t kh = (uint32_t)h / rep;
        const float *qh = a->q + (size_t)h * a->hd;
        float *oh = a->out + (size_t)h * a->hd;
        for (int p = 0; p < a->seq_len; p++) {
            const uint16_t *kp = a->k_cache + (size_t)p * kv_dim + (size_t)kh * a->hd;
            float dot = 0.0f;
            for (uint32_t d = 0; d < a->hd; d++) dot += qh[d] * qmxy_f16_to_f32(kp[d]);
            scores[p] = dot * a->scale;
        }
        qmxy_softmax(scores, (size_t)a->seq_len);
        memset(oh, 0, (size_t)a->hd * sizeof(float));
        for (int p = 0; p < a->seq_len; p++) {
            float sp = scores[p];
            const uint16_t *vp = a->v_cache + (size_t)p * kv_dim + (size_t)kh * a->hd;
            for (uint32_t d = 0; d < a->hd; d++) oh[d] += sp * qmxy_f16_to_f32(vp[d]);
        }
    }
    free(scores);
}

typedef struct {
    float *gdp_slot_base;
    const float *conv_out, *g0, *beta;
    float *y_out;
    uint32_t hv, sv, hk, sk, m_hh;
    float scale;
} dory_gdp_ctx_t;

static void dory_gdp_heads_fn(int tid, int nt, void *v) {
    const dory_gdp_ctx_t *g = (const dory_gdp_ctx_t *)v;
    uint32_t vd = g->hv * g->sv, kd = g->hk * g->sk;
    uint32_t rep = g->hv / g->hk;
    for (int h = tid; h < (int)g->hv; h += nt) {
        uint32_t kh = (uint32_t)h / rep;
        float *S = g->gdp_slot_base + (size_t)h * g->sv * g->sk;
        const float *qh = g->conv_out + (size_t)g->m_hh * (vd + kd) + (size_t)kh * g->sk;
        for (uint32_t sm = 0; sm < g->m_hh; sm++) {
            if (sm == 0) {
                float dec = expf(g->g0[h]);
                size_t sn = (size_t)g->sv * g->sk;
                for (size_t i = 0; i < sn; i++) S[i] *= dec;
            }
            const float *km = g->conv_out + (size_t)g->m_hh * vd + (size_t)sm * kd + (size_t)kh * g->sk;
            const float *vm = g->conv_out + (size_t)sm * vd + (size_t)h * g->sv;
            float bh = g->beta[(size_t)sm * g->hv + (size_t)h];
            for (uint32_t j = 0; j < g->sv; j++) {
                float *sj = S + (size_t)j * g->sk;
                float dot = 0.0f;
                for (uint32_t i = 0; i < g->sk; i++) dot += sj[i] * km[i];
                float dlt = (vm[j] - dot) * bh;
                for (uint32_t i = 0; i < g->sk; i++) sj[i] += dlt * km[i];
            }
            if (sm == g->m_hh - 1) {
                for (uint32_t j = 0; j < g->sv; j++) {
                    const float *sj = S + (size_t)j * g->sk;
                    float dot = 0.0f;
                    for (uint32_t i = 0; i < g->sk; i++) dot += sj[i] * qh[i];
                    g->y_out[(size_t)h * g->sv + j] = dot * g->scale;
                }
            }
        }
    }
}

static void dory_layer_batch(const dory_model_t *m, dory_state_t *st, int il, int T,
                             float **cur, dory_snap_t *snaps, int n_threads) {
    const dory_cfg_t *c = &m->cfg;
    int p = st->physical[il];
    const dory_layer_t *l = &m->layers[p];
    uint32_t H = c->hidden_size;
    float *res[DORY_MAX_BATCH], *xn[DORY_MAX_BATCH], *out[DORY_MAX_BATCH];
    for (int t = 0; t < T; t++) {
        res[t] = (float *)malloc((size_t)H * sizeof(float));
        xn[t]  = (float *)malloc((size_t)H * sizeof(float));
        out[t] = (float *)calloc((size_t)H, sizeof(float));
        memcpy(res[t], cur[t], (size_t)H * sizeof(float));
        qmxy_rmsnorm(cur[t], l->norm->f32_cache, xn[t], H, c->rms_eps);
    }
    int cond = (p >= (int)c->n_input);
    if (cond) {
        const float *sc = st->l_scale + (size_t)il * H;
        const float *bt = st->l_beta  + (size_t)il * H;
        const float *ag = st->l_agate + (size_t)il * c->adapter_rank;
        float *ad[DORY_MAX_BATCH], *adu[DORY_MAX_BATCH];
        for (int t = 0; t < T; t++) {
            for (uint32_t i = 0; i < H; i++) xn[t][i] = xn[t][i] * sc[i] + bt[i];
            ad[t]  = (float *)malloc((size_t)c->adapter_rank * sizeof(float));
            adu[t] = (float *)malloc((size_t)H * sizeof(float));
        }
        dory_mv_batch(l->ad_down, T, (const float *const *)xn, ad, n_threads);
        for (int t = 0; t < T; t++)
            for (uint32_t i = 0; i < c->adapter_rank; i++) ad[t][i] *= ag[i];
        dory_mv_batch(l->ad_up, T, (const float *const *)ad, adu, n_threads);
        for (int t = 0; t < T; t++) {
            for (uint32_t i = 0; i < H; i++) xn[t][i] += adu[t][i];
            free(ad[t]); free(adu[t]);
        }
    }
    char kind = c->pattern[p];
    if (kind == '-') {
        float *up[DORY_MAX_BATCH];
        for (int t = 0; t < T; t++) up[t] = (float *)malloc((size_t)c->inter_size * sizeof(float));
        dory_mv_batch(l->ffn_up, T, (const float *const *)xn, up, n_threads);
        for (int t = 0; t < T; t++)
            for (uint32_t i = 0; i < c->inter_size; i++) { float v = up[t][i]; up[t][i] = (v > 0.0f) ? v * v : 0.0f; }
        dory_mv_batch(l->ffn_down, T, (const float *const *)up, out, n_threads);
        for (int t = 0; t < T; t++) free(up[t]);
    } else if (kind == '*') {
        uint32_t nh = c->n_heads, nkv = c->n_kv_heads, hd = c->head_dim;
        size_t qd = (size_t)nh * hd, kvd = (size_t)nkv * hd;
        float *qb[DORY_MAX_BATCH], *kb[DORY_MAX_BATCH], *vb[DORY_MAX_BATCH], *yb[DORY_MAX_BATCH];
        for (int t = 0; t < T; t++) {
            qb[t] = (float *)malloc(qd * sizeof(float)); kb[t] = (float *)malloc(kvd * sizeof(float));
            vb[t] = (float *)malloc(kvd * sizeof(float)); yb[t] = (float *)malloc(qd * sizeof(float));
        }
        dory_mv_batch(l->q_proj, T, (const float *const *)xn, qb, n_threads);
        dory_mv_batch(l->k_proj, T, (const float *const *)xn, kb, n_threads);
        dory_mv_batch(l->v_proj, T, (const float *const *)xn, vb, n_threads);
        int slot = st->attn_slot[il];
        size_t slot_elems = (size_t)st->max_ctx * kvd;
        uint16_t *ks = st->kv_k + (size_t)slot * slot_elems;
        uint16_t *vs = st->kv_v + (size_t)slot * slot_elems;
        float scale = 1.0f / sqrtf((float)hd);
        for (int t = 0; t < T; t++) {
            int pos_t = st->pos + t;
            if (pos_t >= st->max_ctx) { fprintf(stderr, "[FEQDOR2] max_ctx exceeded\n"); exit(1); }
            for (size_t j = 0; j < kvd; j++) {
                ks[(size_t)pos_t * kvd + j] = qmxy_f32_to_f16(kb[t][j]);
                vs[(size_t)pos_t * kvd + j] = qmxy_f32_to_f16(vb[t][j]);
            }
            dory_attn_ctx_t actx = { qb[t], ks, vs, yb[t], nh, nkv, hd, pos_t + 1, scale };
            qmxy_parallel_run((pos_t >= 32) ? n_threads : 1, dory_attn_fn, &actx);
        }
        dory_mv_batch(l->o_proj, T, (const float *const *)yb, out, n_threads);
        for (int t = 0; t < T; t++) { free(qb[t]); free(kb[t]); free(vb[t]); free(yb[t]); }
    } else if (kind == 'M') {

        uint32_t hv = c->hv, sv = c->sv, hk = c->hk, sk = c->sk, m_hh = c->m_hh;
        size_t vd = (size_t)hv * sv, kd = (size_t)hk * sk;
        size_t cd = (size_t)m_hh * vd + (size_t)(m_hh + 1) * kd;
        float *qb[DORY_MAX_BATCH], *kb[DORY_MAX_BATCH], *vb[DORY_MAX_BATCH];
        float *zb[DORY_MAX_BATCH], *ab[DORY_MAX_BATCH], *bb[DORY_MAX_BATCH], *yb[DORY_MAX_BATCH];
        for (int t = 0; t < T; t++) {
            qb[t] = (float *)malloc(kd * sizeof(float));
            kb[t] = (float *)malloc((size_t)m_hh * kd * sizeof(float));
            vb[t] = (float *)malloc((size_t)m_hh * vd * sizeof(float));
            zb[t] = (float *)malloc(vd * sizeof(float));
            ab[t] = (float *)malloc((size_t)hv * sizeof(float));
            bb[t] = (float *)malloc((size_t)m_hh * hv * sizeof(float));
            yb[t] = (float *)malloc(vd * sizeof(float));
        }
        dory_mv_batch(l->q_proj, T, (const float *const *)xn, qb, n_threads);
        dory_mv_batch(l->k_proj, T, (const float *const *)xn, kb, n_threads);
        dory_mv_batch(l->v_proj, T, (const float *const *)xn, vb, n_threads);
        dory_mv_batch(l->z_proj, T, (const float *const *)xn, zb, n_threads);
        dory_mv_batch(l->a_proj, T, (const float *const *)xn, ab, n_threads);
        dory_mv_batch(l->b_proj, T, (const float *const *)xn, bb, n_threads);
        int slot = st->gdp_slot[il];
        size_t gdp_sl_elems = (size_t)hv * sv * sk;
        size_t conv_sl_elems = (size_t)(c->conv_k - 1) * cd;
        float *gst = st->gdp_state + (size_t)slot * gdp_sl_elems;
        float *cst = st->conv_state + (size_t)slot * conv_sl_elems;
        float *mixed = (float *)malloc(cd * sizeof(float));
        float *conv_out = (float *)malloc(cd * sizeof(float));
        float *g0 = (float *)malloc((size_t)hv * sizeof(float));
        float *beta = (float *)malloc((size_t)m_hh * hv * sizeof(float));
        float scale = 1.0f / sqrtf((float)sk);
        size_t grp_sz = vd / hk;
        for (int t = 0; t < T; t++) {
            memcpy(mixed, vb[t], (size_t)m_hh * vd * sizeof(float));
            memcpy(mixed + (size_t)m_hh * vd, kb[t], (size_t)m_hh * kd * sizeof(float));
            memcpy(mixed + (size_t)m_hh * (vd + kd), qb[t], kd * sizeof(float));
            if (l->conv1d->dtype == DORY_F32)
                qmxy_causal_conv1d_step(mixed, cst, (const float *)l->conv1d->ptr, conv_out, cd, c->conv_k);
            else
                qmxy_causal_conv1d_step_f16(mixed, cst, (const uint16_t *)l->conv1d->ptr, conv_out, cd, c->conv_k);
            for (uint32_t j = 0; j < m_hh * hk; j++)
                qmxy_l2_norm(conv_out + (size_t)m_hh * vd + (size_t)j * sk, sk, 1e-6f);
            for (uint32_t j = 0; j < hk; j++)
                qmxy_l2_norm(conv_out + (size_t)m_hh * (vd + kd) + (size_t)j * sk, sk, 1e-6f);
            for (uint32_t h = 0; h < hv; h++)
                g0[h] = qmxy_softplus(ab[t][h] + l->dt_bias->f32_cache[h]) * l->ssm_a->f32_cache[h];
            for (size_t j = 0; j < (size_t)m_hh * hv; j++) beta[j] = qmxy_sigmoid(bb[t][j]);
            dory_gdp_ctx_t gctx = { gst, conv_out, g0, beta, yb[t], hv, sv, hk, sk, m_hh, scale };
            qmxy_parallel_run((hv >= 16) ? n_threads : 1, dory_gdp_heads_fn, &gctx);
            if (snaps) {
                memcpy(snaps[t].gdp_state + (size_t)slot * gdp_sl_elems, gst, gdp_sl_elems * sizeof(float));
                memcpy(snaps[t].conv_state + (size_t)slot * conv_sl_elems, cst, conv_sl_elems * sizeof(float));
            }
            for (size_t j = 0; j < vd; j++) yb[t][j] *= qmxy_silu(zb[t][j]);
            for (uint32_t g = 0; g < hk; g++)
                qmxy_rmsnorm(yb[t] + (size_t)g * grp_sz, l->mixer_norm->f32_cache + (size_t)g * grp_sz,
                             yb[t] + (size_t)g * grp_sz, grp_sz, c->rms_eps);
        }
        dory_mv_batch(l->out_proj, T, (const float *const *)yb, out, n_threads);
        free(mixed); free(conv_out); free(g0); free(beta);
        for (int t = 0; t < T; t++) {
            free(qb[t]); free(kb[t]); free(vb[t]); free(zb[t]); free(ab[t]); free(bb[t]); free(yb[t]);
        }
    }
    const float *gt = cond ? (st->l_gate + (size_t)il * H) : NULL;
    for (int t = 0; t < T; t++) {
        for (uint32_t i = 0; i < H; i++) cur[t][i] = res[t][i] + (gt ? out[t][i] * gt[i] : out[t][i]);
        free(res[t]); free(xn[t]); free(out[t]);
    }
}

static void dory_forward_batch(const dory_model_t *m, dory_state_t *st, const uint32_t *toks,
                               int T, float **logits_out, int logits_last_only,
                               dory_snap_t *snaps, int n_threads) {
    const dory_cfg_t *c = &m->cfg;
    uint32_t H = c->hidden_size;
    float *cur[DORY_MAX_BATCH], *input_h[DORY_MAX_BATCH], *state[DORY_MAX_BATCH];
    float *loop_in[DORY_MAX_BATCH], *su[DORY_MAX_BATCH];
    for (int t = 0; t < T; t++) {
        cur[t]     = (float *)malloc((size_t)H * sizeof(float));
        input_h[t] = (float *)malloc((size_t)H * sizeof(float));
        state[t]   = (float *)malloc((size_t)H * sizeof(float));
        loop_in[t] = (float *)malloc((size_t)H * sizeof(float));
        su[t]      = (float *)malloc((size_t)H * sizeof(float));
        dory_embed_row(m->embed, toks[t], cur[t]);
    }
    int il = 0;
    for (uint32_t i = 0; i < c->n_input; i++) dory_layer_batch(m, st, il++, T, cur, snaps, n_threads);
    for (int t = 0; t < T; t++) {
        memcpy(input_h[t], cur[t], (size_t)H * sizeof(float));
        memcpy(state[t],   cur[t], (size_t)H * sizeof(float));
    }
    const float *su_b = m->su_proj_b->f32_cache;
    for (int k = 0; k < st->n_loops; k++) {
        const float *es = st->entry_scale + (size_t)k * H;
        const float *eb = st->entry_beta  + (size_t)k * H;
        const float *im = st->input_mix   + (size_t)k * H;
        const float *eg = st->exit_gate   + (size_t)k * H;
        for (int t = 0; t < T; t++) {
            for (uint32_t i = 0; i < H; i++) {
                float li = state[t][i] + input_h[t][i];
                loop_in[t][i] = li;
                cur[t][i] = li;
            }
            if (k > 0) {
                qmxy_rmsnorm(cur[t], m->entry_norm->f32_cache, cur[t], H, c->rms_eps);
                for (uint32_t i = 0; i < H; i++) {
                    float v = cur[t][i] * es[i] + eb[i];
                    if (c->input_mixing) v += input_h[t][i] * im[i];
                    cur[t][i] = v;
                }
            }
        }
        for (uint32_t i = 0; i < c->n_recurrent; i++) dory_layer_batch(m, st, il++, T, cur, snaps, n_threads);
        dory_mv_batch(m->su_proj_w, T, (const float *const *)loop_in, su, n_threads);
        for (int t = 0; t < T; t++) {
            for (uint32_t i = 0; i < H; i++) {
                float beta = qmxy_sigmoid(su[t][i] + su_b[i]) * m->state_alpha[i];
                float ns = state[t][i] + beta * (cur[t][i] - state[t][i]);
                state[t][i] += (ns - state[t][i]) * eg[i];
            }
        }
    }
    for (int t = 0; t < T; t++) memcpy(cur[t], state[t], (size_t)H * sizeof(float));
    for (uint32_t i = 0; i < c->n_output; i++) dory_layer_batch(m, st, il++, T, cur, snaps, n_threads);
    if (logits_out) {
        int t0 = logits_last_only ? (T - 1) : 0;
        for (int t = t0; t < T; t++) {
            if (!logits_out[t]) continue;
            qmxy_rmsnorm(cur[t], m->norm_f->f32_cache, cur[t], H, c->rms_eps);
            dory_mv1(m->lm_head, cur[t], logits_out[t], n_threads);
        }
    }
    st->pos += T;
    for (int t = 0; t < T; t++) { free(cur[t]); free(input_h[t]); free(state[t]); free(loop_in[t]); free(su[t]); }
}

static uint32_t dory_argmax(const float *x, uint32_t n) {
    uint32_t best = 0; float bv = x[0];
    for (uint32_t i = 1; i < n; i++) { if (x[i] > bv) { bv = x[i]; best = i; } }
    return best;
}

static int parse_tokens(const char *s, uint32_t **out_toks) {
    int cap = 64, n = 0;
    uint32_t *arr = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t));
    const char *p = s;
    while (*p) {
        while (*p == ' ' || *p == ',' || *p == '\t') p++;
        if (!*p) break;
        char *end = NULL;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p) break;
        if (n >= cap) { cap *= 2; arr = (uint32_t *)realloc(arr, (size_t)cap * sizeof(uint32_t)); }
        arr[n++] = (uint32_t)v;
        p = end;
    }
    *out_toks = arr;
    return n;
}

int main(int argc, char **argv) {
    const char *model_path = NULL, *tok_str = "1", *kv_str = NULL, *parity_out = NULL;
    int n_gen = 16, loops = -1, self_spec = 0, max_ctx = 2048, n_threads = qmxy_nproc();
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) model_path = argv[++i];
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) tok_str = argv[++i];
        else if (!strcmp(argv[i], "--gen") && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--loops") && i + 1 < argc) loops = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--kv-mode") && i + 1 < argc) kv_str = argv[++i];
        else if (!strcmp(argv[i], "--self-spec") && i + 1 < argc) self_spec = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-ctx") && i + 1 < argc) max_ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--parity-out") && i + 1 < argc) parity_out = argv[++i];
    }
    if (!model_path) { fprintf(stderr, "Usage: %s --model file.bin [--tokens 1,2,3] [--gen N] [--loops K] [--kv-mode per_loop|last_loop] [--self-spec D] [--parity-out path]\n", argv[0]); return 1; }
    if (n_threads < 1) n_threads = 1;
    if (self_spec < 0 || self_spec > DORY_MAX_BATCH - 1) { fprintf(stderr, "--self-spec must be 0..7\n"); return 1; }

    uint32_t *prompt = NULL;
    int n_prompt = parse_tokens(tok_str, &prompt);
    if (n_prompt <= 0) { fprintf(stderr, "empty --tokens\n"); free(prompt); return 1; }

    dory_model_t model;
    dory_load_model(&model, model_path);
    int K = (loops > 0) ? loops : (int)model.cfg.n_loops;
    int kv_mode = kv_str ? (!strcmp(kv_str, "last_loop") ? 1 : 0) : (int)model.cfg.default_kv_mode;
    if (self_spec > 0 && K <= 1) self_spec = 0;
    if (n_prompt + n_gen + self_spec + 4 > max_ctx) max_ctx = n_prompt + n_gen + self_spec + 4;

    dory_state_t st_tgt, st_dft;
    dory_state_alloc(&model, &st_tgt, K, kv_mode, max_ctx, n_threads);
    if (self_spec > 0) dory_state_alloc(&model, &st_dft, 1, kv_mode, max_ctx, n_threads);

    uint32_t V = model.cfg.vocab_size;
    float *logits_buf[DORY_MAX_BATCH];
    for (int i = 0; i < DORY_MAX_BATCH; i++) logits_buf[i] = (float *)malloc((size_t)V * sizeof(float));
    uint32_t *gen_toks = (uint32_t *)malloc((size_t)(n_gen + 16) * sizeof(uint32_t));
    int gen_cnt = 0;
    double t0 = qmxy_now_s();
    for (int i = 0; i < n_prompt; i += DORY_MAX_BATCH) {
        int ch = n_prompt - i;
        if (ch > DORY_MAX_BATCH) ch = DORY_MAX_BATCH;
        int is_last = (i + ch == n_prompt);
        if (self_spec > 0) {
            int p_end = (i + ch == n_prompt) ? (ch - 1) : ch;
            if (p_end > 0) {
                dory_forward_batch(&model, &st_tgt, prompt + i, p_end, NULL, 1, NULL, n_threads);
                dory_forward_batch(&model, &st_dft, prompt + i, p_end, NULL, 1, NULL, n_threads);
            }
        } else {
            dory_forward_batch(&model, &st_tgt, prompt + i, ch, is_last ? logits_buf : NULL, 1, NULL, n_threads);
        }
    }
    double prefill_s = qmxy_now_s() - t0;
    int last_ch = (n_prompt % DORY_MAX_BATCH == 0) ? DORY_MAX_BATCH : (n_prompt % DORY_MAX_BATCH);
    uint32_t cur_tok = (self_spec > 0) ? prompt[n_prompt - 1] : dory_argmax(logits_buf[last_ch - 1], V);
    if (parity_out && self_spec == 0) {
        FILE *fp = fopen(parity_out, "wb");
        if (fp) { fwrite(logits_buf[last_ch - 1], sizeof(float), V, fp); fclose(fp); }
    }
    int tot_drafted = 0, tot_accepted = 0;
    double td0 = qmxy_now_s();
    if (self_spec == 0) {
        while (gen_cnt < n_gen) {
            gen_toks[gen_cnt++] = cur_tok;
            if (cur_tok == model.cfg.eos_id || gen_cnt >= n_gen) break;
            dory_forward_batch(&model, &st_tgt, &cur_tok, 1, logits_buf, 1, NULL, n_threads);
            cur_tok = dory_argmax(logits_buf[0], V);
        }
    } else {
        dory_snap_t d_snaps[DORY_MAX_BATCH], t_snaps[DORY_MAX_BATCH];
        for (int i = 0; i < DORY_MAX_BATCH; i++) {
            dory_snap_alloc(&st_dft, &d_snaps[i]);
            dory_snap_alloc(&st_tgt, &t_snaps[i]);
        }
        while (gen_cnt < n_gen) {
            int start_pos = st_tgt.pos;
            uint32_t batch[DORY_MAX_BATCH];
            batch[0] = cur_tok;
            for (int j = 0; j < self_spec; j++) {
                dory_forward_batch(&model, &st_dft, &batch[j], 1, logits_buf, 1, &d_snaps[j], n_threads);
                batch[j + 1] = dory_argmax(logits_buf[0], V);
            }
            dory_forward_batch(&model, &st_tgt, batch, self_spec + 1, logits_buf, 0, t_snaps, n_threads);
            int acc = self_spec;
            for (int j = 0; j < self_spec; j++) {
                if (dory_argmax(logits_buf[j], V) != batch[j + 1]) { acc = j; break; }
            }
            tot_drafted += self_spec;
            tot_accepted += acc;
            int hit_eos = 0;
            for (int j = 0; j < acc && gen_cnt < n_gen; j++) {
                gen_toks[gen_cnt++] = batch[j + 1];
                if (batch[j + 1] == model.cfg.eos_id) { hit_eos = 1; break; }
            }
            uint32_t nxt = dory_argmax(logits_buf[acc], V);
            if (!hit_eos && gen_cnt < n_gen) {
                gen_toks[gen_cnt++] = nxt;
                if (nxt == model.cfg.eos_id) hit_eos = 1;
            }
            if (hit_eos || gen_cnt >= n_gen) break;
            dory_snap_restore(&st_tgt, &t_snaps[acc]);
            st_tgt.pos = start_pos + acc + 1;
            if (acc < self_spec) {
                dory_snap_restore(&st_dft, &d_snaps[acc]);
                st_dft.pos = start_pos + acc + 1;
            } else {
                dory_forward_batch(&model, &st_dft, &batch[self_spec], 1, NULL, 1, NULL, n_threads);
            }
            cur_tok = nxt;
        }
        for (int i = 0; i < DORY_MAX_BATCH; i++) { dory_snap_free(&d_snaps[i]); dory_snap_free(&t_snaps[i]); }
    }
    double decode_s = qmxy_now_s() - td0;
    double kv_mib = (double)(st_tgt.kv_bytes + (self_spec ? st_dft.kv_bytes : 0)) / 1048576.0;
    double gdp_mib = (double)(st_tgt.gdp_bytes + st_tgt.conv_bytes + (self_spec ? st_dft.gdp_bytes + st_dft.conv_bytes : 0)) / 1048576.0;
    printf("{\"model\":\"");
    for (const char *mp = model_path; *mp; mp++) {
        if (*mp == '\\' || *mp == '"') fputc('\\', stdout);
        fputc(*mp, stdout);
    }
    printf("\",\"loops\":%d,\"kv_mode\":\"%s\",\"self_spec\":%d,\"prompt_len\":%d,\"gen_tokens\":[",
           K, kv_mode ? "last_loop" : "per_loop", self_spec, n_prompt);
    for (int i = 0; i < gen_cnt; i++) printf("%s%u", i ? "," : "", gen_toks[i]);
    printf("],\"prefill_s\":%.4f,\"prefill_tok_s\":%.2f,\"decode_s\":%.4f,\"decode_tok_s\":%.2f,\"accept_rate\":%.4f,\"kv_mib\":%.3f,\"gdp_mib\":%.3f,\"rss_mib\":%.2f}\n",
           prefill_s, prefill_s > 0 ? n_prompt / prefill_s : 0.0,
           decode_s, decode_s > 0 ? gen_cnt / decode_s : 0.0,
           tot_drafted > 0 ? (double)tot_accepted / tot_drafted : 0.0,
           kv_mib, gdp_mib, qmxy_maxrss_mib());
    for (int i = 0; i < DORY_MAX_BATCH; i++) free(logits_buf[i]);
    free(gen_toks); free(prompt);
    dory_state_free(&st_tgt);
    if (self_spec > 0) dory_state_free(&st_dft);
    dory_free_model(&model);
    return 0;
}
