#include "qmxy_platform.h"
#include "feq_voice.h"
#include "qmxy_f16_compat.h"
#include "qmxy_kernels.h"
#include "qmxy_ops.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct {
    const float   *norm1_w, *norm2_w;
    const uint8_t *wq, *wk, *wv, *wo;
    const uint8_t *w_gate, *w_up, *w_down;
} fv_lm_layer_t;

typedef struct {
    const float   *dw_w, *dw_b, *norm_w, *pw1_b, *pw2_b, *gamma;
    const uint8_t *pw1_w, *pw2_w;
} fv_voc_layer_t;

struct feq_voice_ctx {
    feq_voice_hdr_t hdr;
    uint8_t        *blob;
    size_t          blob_size;
    int             num_threads;
    int             is_q4;
    int             has_mtp2;
    const uint16_t *tok_emb_f16;
    const float    *spk_proj_w, *spk_proj_b, *final_norm_w;
    const uint8_t  *audio_head_w;
    const float    *mtp_norm_w;
    const uint8_t  *mtp_proj_w;
    fv_lm_layer_t  *lm_layers;
    const float    *fsq_emb_w, *fsq_emb_b, *voc_spk_w, *voc_spk_b;
    const float    *voc_in_norm_w, *voc_out_norm_w, *stft_head_w, *stft_head_b;
    fv_voc_layer_t *voc_layers;
    /* Runtime state */
    float          *spk_lm, *spk_voc;
    float          *k_cache, *v_cache;
    uint32_t        pos;
    float          *voc_conv_state;
    float          *ola_buf, *ola_norm, *hann;
    float          *tmp_x, *tmp_n, *tmp_q, *tmp_k, *tmp_v, *tmp_attn, *tmp_g, *tmp_u, *tmp_h, *tmp_m;
    float          *tmp_vx, *tmp_vy, *tmp_vg, *tmp_stft, *tmp_re, *tmp_im, *tmp_wav;
};

static size_t _fv_lin_bytes(int is_q4, size_t out_d, size_t in_d) {
    return is_q4 ? (out_d * (in_d / 256u) * (size_t)QMXY_Q4_256_BYTES) : (out_d * in_d * sizeof(float));
}

static void _fv_fsq_vec(uint32_t code, float out[5]) {
    static const uint32_t L[5] = {8u, 8u, 8u, 8u, 4u};
    uint32_t v = code;
    for (int i = 0; i < 5; i++) {
        uint32_t d = v % L[i];
        v /= L[i];
        out[i] = 2.0f * (float)d / (float)(L[i] - 1u) - 1.0f;
    }
}

static void _fv_linear_f32(const float *W, const float *b, const float *x, float *y, size_t out_d, size_t in_d) {
    for (size_t o = 0; o < out_d; o++) {
        const float *wr = W + o * in_d;
        float acc = b ? b[o] : 0.0f;
        for (size_t i = 0; i < in_d; i++) acc += wr[i] * x[i];
        y[o] = acc;
    }
}

static void _fv_linear(const uint8_t *W, int is_q4, const float *b, const float *x, float *y,
                       size_t out_d, size_t in_d, float *scratch, int nt) {
    if (!is_q4) {
        _fv_linear_f32((const float *)W, b, x, y, out_d, in_d);
        return;
    }
    if (scratch != x) memcpy(scratch, x, in_d * sizeof(float));
    qmxy_fwht_rows_inplace(scratch, in_d);
    qmxy_q4_256_matvec_mt(W, out_d, in_d, scratch, y, nt);
    if (b) {
        for (size_t o = 0; o < out_d; o++) y[o] += b[o];
    }
}

static void _fv_dw_conv1d_causal_step(const float *x, float *state, const float *weight,
                                      const float *bias, float *out, size_t dim, size_t ksz) {
    size_t hist = ksz - 1u;
    for (size_t d = 0; d < dim; d++) {
        const float *wd = weight + d * ksz;
        float acc = bias ? bias[d] : 0.0f;
        for (size_t t = 0; t < hist; t++) acc += state[t * dim + d] * wd[t];
        acc += x[d] * wd[hist];
        out[d] = acc;
    }
    if (hist > 1u) memmove(state, state + dim, (hist - 1u) * dim * sizeof(float));
    if (hist > 0u) memcpy(state + (hist - 1u) * dim, x, dim * sizeof(float));
}

/* Exact N-point (power of 2) Hermitian real iFFT matching torch.fft.irfft(..., n=N). */
static void _fv_irfft_pow2(const float *re_h, const float *im_h, float *out, size_t n, float *re, float *im) {
    size_t bins = n / 2u + 1u;
    re[0] = re_h[0]; im[0] = 0.0f;
    re[n / 2u] = re_h[bins - 1u]; im[n / 2u] = 0.0f;
    for (size_t k = 1; k < n / 2u; k++) {
        re[k] = re_h[k];       im[k] = im_h[k];
        re[n - k] = re_h[k];   im[n - k] = -im_h[k];
    }
    /* Bit-reversal permutation */
    for (size_t i = 1, j = 0; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    /* Cooley-Tukey butterflies with +2*pi/len (inverse DFT) */
    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = 2.0 * M_PI / (double)len;
        float wlen_r = (float)cos(ang), wlen_i = (float)sin(ang);
        for (size_t i = 0; i < n; i += len) {
            float wr = 1.0f, wi = 0.0f;
            size_t half = len >> 1;
            for (size_t j = 0; j < half; j++) {
                size_t u = i + j, v = u + half;
                float tr = wr * re[v] - wi * im[v];
                float ti = wr * im[v] + wi * re[v];
                re[v] = re[u] - tr; im[v] = im[u] - ti;
                re[u] += tr;        im[u] += ti;
                float nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
    float inv_n = 1.0f / (float)n;
    for (size_t i = 0; i < n; i++) out[i] = re[i] * inv_n;
}

static const uint8_t *_fv_take(const uint8_t **p, const uint8_t *end, size_t n) {
    if ((size_t)(end - *p) < n) return NULL;
    const uint8_t *res = *p;
    *p += n;
    return res;
}

static int _fv_hdr_ok(const feq_voice_hdr_t *h) {
    if (memcmp(h->magic, FEQ_VOICE_MAGIC, 8) != 0 || h->version != FEQ_VOICE_VERSION) return 0;
    if (h->d_model == 0 || h->n_layers == 0 || h->n_heads == 0 || h->n_kv_heads == 0) return 0;
    if (h->n_heads % h->n_kv_heads != 0 || h->n_heads * h->head_dim != h->d_model) return 0;
    if (h->ffn_dim == 0 || h->text_vocab == 0 || h->audio_vocab == 0 || h->spk_dim == 0) return 0;
    if (h->voc_dim == 0 || h->voc_ffn == 0 || h->voc_kernel == 0 || h->max_seq == 0) return 0;
    if (h->n_fft < 16 || h->n_fft > 1024u || (h->n_fft & (h->n_fft - 1u)) != 0 || h->hop_len == 0 || h->hop_len > h->n_fft) return 0;
    if (h->flags & FEQ_VOICE_FLAG_Q4_256) {
        if ((h->d_model % 256u) || (h->ffn_dim % 256u) || (h->voc_dim % 256u) || (h->voc_ffn % 256u)) return 0;
    }
    return 1;
}

feq_voice_ctx_t *feq_voice_load(const char *path, int num_threads) {
    if (!path) return NULL;
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz < (long)sizeof(feq_voice_hdr_t)) { fclose(fp); return NULL; }
    feq_voice_ctx_t *c = (feq_voice_ctx_t *)calloc(1, sizeof(*c));
    if (!c) { fclose(fp); return NULL; }
    c->num_threads = num_threads > 0 ? num_threads : 1;
    c->blob_size = (size_t)fsz;
    c->blob = (uint8_t *)malloc(c->blob_size);
    if (!c->blob || fread(c->blob, 1, c->blob_size, fp) != c->blob_size) { fclose(fp); feq_voice_free(c); return NULL; }
    fclose(fp);
    memcpy(&c->hdr, c->blob, sizeof(c->hdr));
    if (!_fv_hdr_ok(&c->hdr)) { feq_voice_free(c); return NULL; }
    const feq_voice_hdr_t *h = &c->hdr;
    c->has_mtp2 = (h->flags & FEQ_VOICE_FLAG_MTP2) != 0;
    c->is_q4 = (h->flags & FEQ_VOICE_FLAG_Q4_256) != 0;
    size_t dm = h->d_model, kv = h->n_kv_heads * h->head_dim, ff = h->ffn_dim;
    size_t av1 = (size_t)h->audio_vocab + 1u, tot_v = (size_t)h->text_vocab + av1;
    size_t vd = h->voc_dim, vf = h->voc_ffn, vk = h->voc_kernel, bins = h->n_fft / 2u + 1u;
    const uint8_t *p = c->blob + sizeof(feq_voice_hdr_t), *end = c->blob + c->blob_size;
    c->tok_emb_f16 = (const uint16_t *)_fv_take(&p, end, tot_v * dm * sizeof(uint16_t));
    c->spk_proj_w = (const float *)_fv_take(&p, end, dm * h->spk_dim * sizeof(float));
    c->spk_proj_b = (const float *)_fv_take(&p, end, dm * sizeof(float));
    c->lm_layers = (fv_lm_layer_t *)calloc(h->n_layers, sizeof(fv_lm_layer_t));
    if (!c->tok_emb_f16 || !c->spk_proj_w || !c->spk_proj_b || !c->lm_layers) { feq_voice_free(c); return NULL; }
    for (uint32_t l = 0; l < h->n_layers; l++) {
        fv_lm_layer_t *ly = &c->lm_layers[l];
        ly->norm1_w = (const float *)_fv_take(&p, end, dm * 4u);
        ly->wq = _fv_take(&p, end, _fv_lin_bytes(c->is_q4, dm, dm));
        ly->wk = _fv_take(&p, end, _fv_lin_bytes(c->is_q4, kv, dm));
        ly->wv = _fv_take(&p, end, _fv_lin_bytes(c->is_q4, kv, dm));
        ly->wo = _fv_take(&p, end, _fv_lin_bytes(c->is_q4, dm, dm));
        ly->norm2_w = (const float *)_fv_take(&p, end, dm * 4u);
        ly->w_gate = _fv_take(&p, end, _fv_lin_bytes(c->is_q4, ff, dm));
        ly->w_up = _fv_take(&p, end, _fv_lin_bytes(c->is_q4, ff, dm));
        ly->w_down = _fv_take(&p, end, _fv_lin_bytes(c->is_q4, dm, ff));
        if (!ly->norm1_w || !ly->wq || !ly->wk || !ly->wv || !ly->wo || !ly->norm2_w || !ly->w_gate || !ly->w_up || !ly->w_down) {
            feq_voice_free(c); return NULL;
        }
    }
    c->final_norm_w = (const float *)_fv_take(&p, end, dm * 4u);
    c->audio_head_w = _fv_take(&p, end, _fv_lin_bytes(c->is_q4, av1, dm));
    if (c->has_mtp2) {
        c->mtp_norm_w = (const float *)_fv_take(&p, end, dm * 4u);
        c->mtp_proj_w = _fv_take(&p, end, _fv_lin_bytes(c->is_q4, dm, 2u * dm));
    }
    c->fsq_emb_w = (const float *)_fv_take(&p, end, vd * 5u * 4u);
    c->fsq_emb_b = (const float *)_fv_take(&p, end, vd * 4u);
    c->voc_spk_w = (const float *)_fv_take(&p, end, vd * h->spk_dim * 4u);
    c->voc_spk_b = (const float *)_fv_take(&p, end, vd * 4u);
    c->voc_in_norm_w = (const float *)_fv_take(&p, end, vd * 4u);
    c->voc_layers = (fv_voc_layer_t *)calloc(h->voc_layers, sizeof(fv_voc_layer_t));
    if (!c->final_norm_w || !c->audio_head_w || (c->has_mtp2 && (!c->mtp_norm_w || !c->mtp_proj_w)) ||
        !c->fsq_emb_w || !c->fsq_emb_b || !c->voc_spk_w || !c->voc_spk_b || !c->voc_in_norm_w || !c->voc_layers) {
        feq_voice_free(c); return NULL;
    }
    for (uint32_t vl = 0; vl < h->voc_layers; vl++) {
        fv_voc_layer_t *v = &c->voc_layers[vl];
        v->dw_w = (const float *)_fv_take(&p, end, vd * vk * 4u);
        v->dw_b = (const float *)_fv_take(&p, end, vd * 4u);
        v->norm_w = (const float *)_fv_take(&p, end, vd * 4u);
        v->pw1_w = _fv_take(&p, end, _fv_lin_bytes(c->is_q4, vf, vd));
        v->pw1_b = (const float *)_fv_take(&p, end, vf * 4u);
        v->pw2_w = _fv_take(&p, end, _fv_lin_bytes(c->is_q4, vd, vf));
        v->pw2_b = (const float *)_fv_take(&p, end, vd * 4u);
        v->gamma = (const float *)_fv_take(&p, end, vd * 4u);
        if (!v->dw_w || !v->dw_b || !v->norm_w || !v->pw1_w || !v->pw1_b || !v->pw2_w || !v->pw2_b || !v->gamma) {
            feq_voice_free(c); return NULL;
        }
    }
    c->voc_out_norm_w = (const float *)_fv_take(&p, end, vd * 4u);
    c->stft_head_w = (const float *)_fv_take(&p, end, 2u * bins * vd * 4u);
    c->stft_head_b = (const float *)_fv_take(&p, end, 2u * bins * 4u);
    if (!c->voc_out_norm_w || !c->stft_head_w || !c->stft_head_b || p != end) { feq_voice_free(c); return NULL; }

    size_t max_in = (2u * dm > ff) ? 2u * dm : ff;
    if (vf > max_in) max_in = vf;
    if (vd > max_in) max_in = vd;
    c->spk_lm = (float *)calloc(dm, 4u);
    c->spk_voc = (float *)calloc(vd, 4u);
    c->k_cache = (float *)calloc((size_t)h->n_layers * h->max_seq * kv, 4u);
    c->v_cache = (float *)calloc((size_t)h->n_layers * h->max_seq * kv, 4u);
    c->voc_conv_state = (float *)calloc((size_t)h->voc_layers * (vk > 1u ? vk - 1u : 1u) * vd, 4u);
    c->ola_buf = (float *)calloc(h->n_fft, 4u);
    c->ola_norm = (float *)calloc(h->n_fft, 4u);
    c->hann = (float *)calloc(h->n_fft, 4u);
    c->tmp_x = (float *)calloc(dm, 4u);
    c->tmp_n = (float *)calloc(max_in, 4u);
    c->tmp_q = (float *)calloc(dm, 4u);
    c->tmp_k = (float *)calloc(kv, 4u);
    c->tmp_v = (float *)calloc(kv, 4u);
    c->tmp_attn = (float *)calloc(h->max_seq, 4u);
    c->tmp_g = (float *)calloc(ff, 4u);
    c->tmp_u = (float *)calloc(ff, 4u);
    c->tmp_h = (float *)calloc(dm, 4u);
    c->tmp_m = (float *)calloc(max_in, 4u);
    c->tmp_vx = (float *)calloc(vd, 4u);
    c->tmp_vy = (float *)calloc(vd, 4u);
    c->tmp_vg = (float *)calloc(vf, 4u);
    c->tmp_stft = (float *)calloc(2u * bins, 4u);
    c->tmp_re = (float *)calloc(h->n_fft, 4u);
    c->tmp_im = (float *)calloc(h->n_fft, 4u);
    c->tmp_wav = (float *)calloc(h->n_fft, 4u);
    if (!c->spk_lm || !c->k_cache || !c->v_cache || !c->ola_buf || !c->ola_norm || !c->hann || !c->tmp_n || !c->tmp_m || !c->tmp_wav) {
        feq_voice_free(c); return NULL;
    }
    for (uint32_t i = 0; i < h->n_fft; i++) {
        c->hann[i] = 0.5f * (1.0f - (float)cos(2.0 * M_PI * (double)i / (double)h->n_fft));
    }
    return c;
}

void feq_voice_free(feq_voice_ctx_t *c) {
    if (!c) return;
    free(c->blob); free(c->lm_layers); free(c->voc_layers);
    free(c->spk_lm); free(c->spk_voc); free(c->k_cache); free(c->v_cache);
    free(c->voc_conv_state); free(c->ola_buf); free(c->ola_norm); free(c->hann);
    free(c->tmp_x); free(c->tmp_n); free(c->tmp_q); free(c->tmp_k); free(c->tmp_v);
    free(c->tmp_attn); free(c->tmp_g); free(c->tmp_u); free(c->tmp_h); free(c->tmp_m);
    free(c->tmp_vx); free(c->tmp_vy); free(c->tmp_vg); free(c->tmp_stft);
    free(c->tmp_re); free(c->tmp_im); free(c->tmp_wav);
    free(c);
}

const feq_voice_hdr_t *feq_voice_get_header(const feq_voice_ctx_t *c) { return c ? &c->hdr : NULL; }

void feq_voice_reset(feq_voice_ctx_t *c) {
    if (!c) return;
    const feq_voice_hdr_t *h = &c->hdr;
    c->pos = 0;
    memset(c->k_cache, 0, (size_t)h->n_layers * h->max_seq * h->n_kv_heads * h->head_dim * 4u);
    memset(c->v_cache, 0, (size_t)h->n_layers * h->max_seq * h->n_kv_heads * h->head_dim * 4u);
    memset(c->voc_conv_state, 0, (size_t)h->voc_layers * (h->voc_kernel > 1u ? h->voc_kernel - 1u : 1u) * h->voc_dim * 4u);
    memset(c->ola_buf, 0, h->n_fft * 4u);
    memset(c->ola_norm, 0, h->n_fft * 4u);
}

int feq_voice_set_speaker(feq_voice_ctx_t *c, const float *spk_emb) {
    if (!c) return -1;
    if (!spk_emb) {
        memset(c->spk_lm, 0, c->hdr.d_model * 4u);
        memset(c->spk_voc, 0, c->hdr.voc_dim * 4u);
        return 0;
    }
    _fv_linear_f32(c->spk_proj_w, c->spk_proj_b, spk_emb, c->spk_lm, c->hdr.d_model, c->hdr.spk_dim);
    _fv_linear_f32(c->voc_spk_w, c->voc_spk_b, spk_emb, c->spk_voc, c->hdr.voc_dim, c->hdr.spk_dim);
    return 0;
}

int feq_voice_lm_step(feq_voice_ctx_t *c, uint32_t tok_id, float *logits_out, float *hidden_out) {
    if (!c) return -1;
    const feq_voice_hdr_t *h = &c->hdr;
    size_t tot_v = (size_t)h->text_vocab + (size_t)h->audio_vocab + 1u;
    if (tok_id >= tot_v || c->pos >= h->max_seq) return -2;
    size_t dm = h->d_model, hd = h->head_dim, kv_h = h->n_kv_heads, nh = h->n_heads;
    size_t kv = kv_h * hd, grp = nh / kv_h, ff = h->ffn_dim, pos = c->pos;
    const uint16_t *er = c->tok_emb_f16 + (size_t)tok_id * dm;
    for (size_t d = 0; d < dm; d++) c->tmp_x[d] = qmxy_f16_to_f32(er[d]) + c->spk_lm[d];
    float inv_sqrt = 1.0f / sqrtf((float)hd);
    for (uint32_t l = 0; l < h->n_layers; l++) {
        const fv_lm_layer_t *ly = &c->lm_layers[l];
        qmxy_rmsnorm(c->tmp_x, ly->norm1_w, c->tmp_n, dm, h->rms_eps);
        _fv_linear(ly->wq, c->is_q4, NULL, c->tmp_n, c->tmp_q, dm, dm, c->tmp_m, c->num_threads);
        _fv_linear(ly->wk, c->is_q4, NULL, c->tmp_n, c->tmp_k, kv, dm, c->tmp_m, c->num_threads);
        _fv_linear(ly->wv, c->is_q4, NULL, c->tmp_n, c->tmp_v, kv, dm, c->tmp_m, c->num_threads);
        qmxy_rope_partial(c->tmp_q, nh, hd, hd, pos, h->rope_theta);
        qmxy_rope_partial(c->tmp_k, kv_h, hd, hd, pos, h->rope_theta);
        float *kc_l = c->k_cache + ((size_t)l * h->max_seq) * kv;
        float *vc_l = c->v_cache + ((size_t)l * h->max_seq) * kv;
        memcpy(kc_l + pos * kv, c->tmp_k, kv * 4u);
        memcpy(vc_l + pos * kv, c->tmp_v, kv * 4u);
        for (size_t hi = 0; hi < nh; hi++) {
            size_t kvi = hi / grp;
            const float *qh = c->tmp_q + hi * hd;
            for (size_t t = 0; t <= pos; t++) {
                const float *kh = kc_l + t * kv + kvi * hd;
                float s = 0.0f;
                for (size_t d = 0; d < hd; d++) s += qh[d] * kh[d];
                c->tmp_attn[t] = s * inv_sqrt;
            }
            qmxy_softmax(c->tmp_attn, pos + 1u);
            float *oh = c->tmp_n + hi * hd;
            memset(oh, 0, hd * 4u);
            for (size_t t = 0; t <= pos; t++) {
                const float *vh = vc_l + t * kv + kvi * hd;
                float a = c->tmp_attn[t];
                for (size_t d = 0; d < hd; d++) oh[d] += a * vh[d];
            }
        }
        _fv_linear(ly->wo, c->is_q4, NULL, c->tmp_n, c->tmp_h, dm, dm, c->tmp_m, c->num_threads);
        for (size_t d = 0; d < dm; d++) c->tmp_x[d] += c->tmp_h[d];
        qmxy_rmsnorm(c->tmp_x, ly->norm2_w, c->tmp_n, dm, h->rms_eps);
        _fv_linear(ly->w_gate, c->is_q4, NULL, c->tmp_n, c->tmp_g, ff, dm, c->tmp_m, c->num_threads);
        _fv_linear(ly->w_up, c->is_q4, NULL, c->tmp_n, c->tmp_u, ff, dm, c->tmp_m, c->num_threads);
        qmxy_silu_mul_vec(c->tmp_g, c->tmp_g, c->tmp_u, ff);
        _fv_linear(ly->w_down, c->is_q4, NULL, c->tmp_g, c->tmp_h, dm, ff, c->tmp_m, c->num_threads);
        for (size_t d = 0; d < dm; d++) c->tmp_x[d] += c->tmp_h[d];
    }
    qmxy_rmsnorm(c->tmp_x, c->final_norm_w, c->tmp_h, dm, h->rms_eps);
    if (hidden_out) memcpy(hidden_out, c->tmp_h, dm * 4u);
    if (logits_out) _fv_linear(c->audio_head_w, c->is_q4, NULL, c->tmp_h, logits_out, (size_t)h->audio_vocab + 1u, dm, c->tmp_m, c->num_threads);
    c->pos++;
    return 0;
}

int feq_voice_mtp2_step(feq_voice_ctx_t *c, const float *hidden_in, uint32_t a0, float *logits2_out) {
    if (!c || !c->has_mtp2 || !hidden_in || !logits2_out) return -1;
    const feq_voice_hdr_t *h = &c->hdr;
    if (a0 > h->audio_vocab) return -2;
    size_t dm = h->d_model;
    const uint16_t *er = c->tok_emb_f16 + ((size_t)h->text_vocab + (size_t)a0) * dm;
    memcpy(c->tmp_m, hidden_in, dm * 4u);
    for (size_t d = 0; d < dm; d++) c->tmp_m[dm + d] = qmxy_f16_to_f32(er[d]) + c->spk_lm[d];
    _fv_linear(c->mtp_proj_w, c->is_q4, NULL, c->tmp_m, c->tmp_n, dm, 2u * dm, c->tmp_m, c->num_threads);
    qmxy_rmsnorm(c->tmp_n, c->mtp_norm_w, c->tmp_h, dm, h->rms_eps);
    _fv_linear(c->audio_head_w, c->is_q4, NULL, c->tmp_h, logits2_out, (size_t)h->audio_vocab + 1u, dm, c->tmp_m, c->num_threads);
    return 0;
}

int feq_voice_vocode_frame(feq_voice_ctx_t *c, uint32_t code, float *pcm_out) {
    if (!c || !pcm_out) return -1;
    const feq_voice_hdr_t *h = &c->hdr;
    if (code >= h->audio_vocab) return -2;
    size_t vd = h->voc_dim, vf = h->voc_ffn, vk = h->voc_kernel;
    size_t bins = h->n_fft / 2u + 1u, hop = h->hop_len, nf = h->n_fft, ov = nf - hop;
    float fsq[5];
    _fv_fsq_vec(code, fsq);
    _fv_linear_f32(c->fsq_emb_w, c->fsq_emb_b, fsq, c->tmp_vx, vd, 5u);
    for (size_t d = 0; d < vd; d++) c->tmp_vx[d] += c->spk_voc[d];
    qmxy_rmsnorm(c->tmp_vx, c->voc_in_norm_w, c->tmp_vx, vd, h->rms_eps);
    size_t st_stride = (vk > 1u ? vk - 1u : 1u) * vd;
    for (uint32_t vl = 0; vl < h->voc_layers; vl++) {
        const fv_voc_layer_t *v = &c->voc_layers[vl];
        float *st = c->voc_conv_state + (size_t)vl * st_stride;
        _fv_dw_conv1d_causal_step(c->tmp_vx, st, v->dw_w, v->dw_b, c->tmp_vy, vd, vk);
        qmxy_rmsnorm(c->tmp_vy, v->norm_w, c->tmp_vy, vd, h->rms_eps);
        _fv_linear(v->pw1_w, c->is_q4, v->pw1_b, c->tmp_vy, c->tmp_vg, vf, vd, c->tmp_n, c->num_threads);
        for (size_t i = 0; i < vf; i++) c->tmp_vg[i] = qmxy_silu(c->tmp_vg[i]);
        _fv_linear(v->pw2_w, c->is_q4, v->pw2_b, c->tmp_vg, c->tmp_vy, vd, vf, c->tmp_n, c->num_threads);
        for (size_t d = 0; d < vd; d++) c->tmp_vx[d] += v->gamma[d] * c->tmp_vy[d];
    }
    qmxy_rmsnorm(c->tmp_vx, c->voc_out_norm_w, c->tmp_vx, vd, h->rms_eps);
    _fv_linear_f32(c->stft_head_w, c->stft_head_b, c->tmp_vx, c->tmp_stft, 2u * bins, vd);
    float re_h[513], im_h[513];
    for (size_t k = 0; k < bins && k < 513u; k++) {
        float lm = c->tmp_stft[k];
        if (lm < -8.0f) lm = -8.0f; else if (lm > 4.0f) lm = 4.0f;
        float mag = expf(lm), ph = c->tmp_stft[bins + k];
        re_h[k] = mag * cosf(ph);
        im_h[k] = (k == 0 || k == bins - 1u) ? 0.0f : (mag * sinf(ph));
    }
    _fv_irfft_pow2(re_h, im_h, c->tmp_wav, nf, c->tmp_re, c->tmp_im);
    for (size_t i = 0; i < nf; i++) {
        float w = c->hann[i];
        c->ola_buf[i] += c->tmp_wav[i] * w;
        c->ola_norm[i] += w * w;
    }
    for (size_t i = 0; i < hop; i++) {
        pcm_out[i] = (c->ola_norm[i] > 1e-4f) ? (c->ola_buf[i] / c->ola_norm[i]) : c->ola_buf[i];
    }
    if (ov > 0u) {
        memmove(c->ola_buf, c->ola_buf + hop, ov * 4u);
        memmove(c->ola_norm, c->ola_norm + hop, ov * 4u);
    }
    memset(c->ola_buf + ov, 0, hop * 4u);
    memset(c->ola_norm + ov, 0, hop * 4u);
    return 0;
}

static uint32_t _fv_sample(const float *logits, size_t n, float temp, uint32_t top_k, uint64_t *rng) {
    if (temp <= 1e-4f || top_k == 1u) {
        uint32_t best = 0;
        for (size_t i = 1; i < n; i++) if (logits[i] > logits[best]) best = (uint32_t)i;
        return best;
    }
    uint32_t k = (top_k > 0u && top_k < n) ? top_k : (uint32_t)n;
    if (k > 64u) k = 64u;
    uint32_t idx[64]; float val[64];
    uint32_t filled = 0;
    for (size_t i = 0; i < n; i++) {
        if (filled < k) { idx[filled] = (uint32_t)i; val[filled] = logits[i]; filled++; }
        else {
            uint32_t mn = 0;
            for (uint32_t j = 1; j < k; j++) if (val[j] < val[mn]) mn = j;
            if (logits[i] > val[mn]) { idx[mn] = (uint32_t)i; val[mn] = logits[i]; }
        }
    }
    float mx = val[0], sum = 0.0f;
    for (uint32_t j = 1; j < filled; j++) if (val[j] > mx) mx = val[j];
    for (uint32_t j = 0; j < filled; j++) { val[j] = expf((val[j] - mx) / temp); sum += val[j]; }
    uint64_t x = (*rng ? *rng : 88172645463325252ULL);
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27; *rng = x;
    float r = (float)((x * 2685821657736338717ULL) >> 40) / 16777216.0f * sum, acc = 0.0f;
    for (uint32_t j = 0; j < filled; j++) { acc += val[j]; if (acc >= r) return idx[j]; }
    return idx[0];
}

int feq_voice_synth_stream(feq_voice_ctx_t *c, const char *text_utf8, uint32_t max_frames,
                           float temp, uint32_t top_k, int use_mtp2, uint64_t seed,
                           feq_voice_pcm_cb cb, void *user, feq_voice_stats_t *stats_out) {
    if (!c || !text_utf8) return -1;
    const feq_voice_hdr_t *h = &c->hdr;
    size_t av = h->audio_vocab, av1 = av + 1u;
    float *logits = (float *)malloc(av1 * 4u);
    float *logits2 = (float *)malloc(av1 * 4u);
    float *hidden = (float *)malloc(h->d_model * 4u);
    float *pcm = (float *)malloc(h->hop_len * 4u);
    if (!logits || !logits2 || !hidden || !pcm) { free(logits); free(logits2); free(hidden); free(pcm); return -2; }
    feq_voice_reset(c);
    double t0 = qmxy_now_s() * 1000.0, ttfa = -1.0;
    const uint8_t *s = (const uint8_t *)text_utf8;
    size_t tlen = strlen(text_utf8);
    if (tlen == 0) { s = (const uint8_t *)" "; tlen = 1; }
    for (size_t i = 0; i < tlen; i++) {
        uint32_t tid = (uint32_t)s[i] % h->text_vocab;
        if (feq_voice_lm_step(c, tid, (i + 1u == tlen) ? logits : NULL, hidden) != 0) break;
    }
    uint64_t rng = seed ? seed : 20261230ULL;
    uint32_t frames = 0, mtp_ok = 0;
    int pending_has = 0; uint32_t pending_tok = 0;
    while (frames < max_frames && c->pos < h->max_seq) {
        uint32_t a0 = pending_has ? pending_tok : _fv_sample(logits, av1, temp, top_k, &rng);
        pending_has = 0;
        if (a0 >= av) break;
        if (feq_voice_vocode_frame(c, a0, pcm) != 0) break;
        if (ttfa < 0.0) ttfa = (qmxy_now_s() * 1000.0) - t0;
        frames++;
        if (cb && cb(pcm, h->hop_len, user) != 0) break;
        if (frames >= max_frames || c->pos >= h->max_seq) break;
        if (use_mtp2 && c->has_mtp2 && feq_voice_mtp2_step(c, hidden, a0, logits2) == 0) {
            uint32_t a_draft = _fv_sample(logits2, av1, temp, top_k, &rng);
            if (feq_voice_lm_step(c, h->text_vocab + a0, logits, hidden) != 0) break;
            uint32_t a_ver = _fv_sample(logits, av1, temp, top_k, &rng);
            if (a_ver == a_draft) mtp_ok++;
            pending_tok = a_ver; pending_has = 1;
        } else {
            if (feq_voice_lm_step(c, h->text_vocab + a0, logits, hidden) != 0) break;
        }
    }
    double tot = (qmxy_now_s() * 1000.0) - t0;
    double aud_s = (double)frames * (double)h->hop_len / (double)(h->sample_rate ? h->sample_rate : 24000u);
    if (stats_out) {
        stats_out->ttfa_ms = ttfa >= 0.0 ? ttfa : tot;
        stats_out->total_ms = tot;
        stats_out->audio_s = aud_s;
        stats_out->rtf = (aud_s > 1e-6) ? ((tot / 1000.0) / aud_s) : 0.0;
        stats_out->frames = frames;
        stats_out->mtp2_accepted = mtp_ok;
    }
    free(logits); free(logits2); free(hidden); free(pcm);
    return 0;
}

int feq_voice_write_wav(const char *path, const float *pcm, size_t n_samples, uint32_t sample_rate) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    uint32_t data_bytes = (uint32_t)(n_samples * 2u), chunk_sz = 36u + data_bytes;
    uint32_t sr = sample_rate ? sample_rate : 24000u, byte_rate = sr * 2u;
    uint16_t audio_fmt = 1u, ch = 1u, block_align = 2u, bps = 16u;
    uint32_t sub1 = 16u;
    fwrite("RIFF", 1, 4, fp); fwrite(&chunk_sz, 4, 1, fp); fwrite("WAVEfmt ", 1, 8, fp);
    fwrite(&sub1, 4, 1, fp); fwrite(&audio_fmt, 2, 1, fp); fwrite(&ch, 2, 1, fp);
    fwrite(&sr, 4, 1, fp); fwrite(&byte_rate, 4, 1, fp); fwrite(&block_align, 2, 1, fp);
    fwrite(&bps, 2, 1, fp); fwrite("data", 1, 4, fp); fwrite(&data_bytes, 4, 1, fp);
    for (size_t i = 0; i < n_samples; i++) {
        float s = pcm[i]; if (s > 1.0f) s = 1.0f; else if (s < -1.0f) s = -1.0f;
        int16_t v = (int16_t)lrintf(s * 32767.0f);
        fwrite(&v, 2, 1, fp);
    }
    fclose(fp);
    return 0;
}

#ifndef FEQ_VOICE_NO_MAIN
typedef struct { float *buf; size_t len, cap; } fv_pcm_vec_t;
static int _fv_push_pcm(const float *pcm, size_t n, void *user) {
    fv_pcm_vec_t *v = (fv_pcm_vec_t *)user;
    if (v->len + n > v->cap) {
        size_t nc = (v->cap ? v->cap * 2u : 48000u);
        while (nc < v->len + n) nc *= 2u;
        float *nb = (float *)realloc(v->buf, nc * 4u);
        if (!nb) return -1;
        v->buf = nb; v->cap = nc;
    }
    memcpy(v->buf + v->len, pcm, n * 4u);
    v->len += n;
    return 0;
}

static int _fv_run_parity(feq_voice_ctx_t *c, const char *ids_s, const char *aud_s, const char *out_p) {
    const feq_voice_hdr_t *h = feq_voice_get_header(c);
    size_t av1 = (size_t)h->audio_vocab + 1u;
    float *logits = (float *)calloc(av1, 4u), *logits2 = (float *)calloc(av1, 4u);
    float *hidden = (float *)calloc(h->d_model, 4u);
    if (!logits || !logits2 || !hidden) { free(logits); free(logits2); free(hidden); return 2; }
    feq_voice_reset(c);
    char *copy = qmxy_strdup(ids_s), *tok = strtok(copy, ",");
    uint32_t last_a0 = 0;
    while (tok) {
        uint32_t id = (uint32_t)strtoul(tok, NULL, 10);
        if (feq_voice_lm_step(c, id, logits, hidden) != 0) { free(copy); return 3; }
        last_a0 = (id >= h->text_vocab) ? (id - h->text_vocab) : 0u;
        tok = strtok(NULL, ",");
    }
    free(copy);
    if (c->has_mtp2) feq_voice_mtp2_step(c, hidden, last_a0, logits2);
    FILE *fo = fopen(out_p, "wb");
    if (!fo) return 4;
    fwrite(logits, 4u, av1, fo);
    fwrite(logits2, 4u, av1, fo);
    if (aud_s && *aud_s) {
        feq_voice_reset(c);
        float *pcm = (float *)calloc(h->hop_len, 4u);
        char *ac = qmxy_strdup(aud_s), *at = strtok(ac, ",");
        while (at) {
            uint32_t code = (uint32_t)strtoul(at, NULL, 10);
            if (feq_voice_vocode_frame(c, code, pcm) != 0) break;
            fwrite(pcm, 4u, h->hop_len, fo);
            at = strtok(NULL, ",");
        }
        free(ac); free(pcm);
    }
    fclose(fo);
    free(logits); free(logits2); free(hidden);
    return 0;
}

int main(int argc, char **argv) {
    const char *model = NULL, *text = "Hello world", *out_wav = NULL;
    const char *par_ids = NULL, *par_aud = NULL, *par_out = NULL;
    int threads = 2, max_frames = 50, use_mtp2 = 1; float temp = 0.7f; uint32_t top_k = 16u;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--text") && i + 1 < argc) text = argv[++i];
        else if (!strcmp(argv[i], "--out-wav") && i + 1 < argc) out_wav = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-frames") && i + 1 < argc) max_frames = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--top-k") && i + 1 < argc) top_k = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-mtp2")) use_mtp2 = 0;
        else if (!strcmp(argv[i], "--parity-ids") && i + 1 < argc) par_ids = argv[++i];
        else if (!strcmp(argv[i], "--parity-audio") && i + 1 < argc) par_aud = argv[++i];
        else if (!strcmp(argv[i], "--parity-out") && i + 1 < argc) par_out = argv[++i];
    }
    if (!model) { fprintf(stderr, "Usage: feq_voice --model FILE.feqv1 [--text STR] [--out-wav OUT.wav]\n"); return 1; }
    feq_voice_ctx_t *ctx = feq_voice_load(model, threads);
    if (!ctx) { fprintf(stderr, "Failed to load FEQV1 model: %s\n", model); return 2; }
    if (par_ids && par_out) {
        int rc = _fv_run_parity(ctx, par_ids, par_aud, par_out);
        feq_voice_free(ctx); return rc;
    }
    fv_pcm_vec_t pv = {0}; feq_voice_stats_t st = {0};
    int rc = feq_voice_synth_stream(ctx, text, (uint32_t)max_frames, temp, top_k, use_mtp2, 42ULL, _fv_push_pcm, &pv, &st);
    if (rc == 0 && out_wav) rc = feq_voice_write_wav(out_wav, pv.buf, pv.len, ctx->hdr.sample_rate);
    printf("{\"rc\":%d,\"frames\":%u,\"samples\":%zu,\"ttfa_ms\":%.2f,\"total_ms\":%.2f,\"audio_s\":%.3f,\"rtf\":%.3f,\"mtp2_accepted\":%u}\n",
           rc, st.frames, pv.len, st.ttfa_ms, st.total_ms, st.audio_s, st.rtf, st.mtp2_accepted);
    free(pv.buf); feq_voice_free(ctx);
    return rc;
}
#endif
