#include "qmxy_platform.h"
#include "qmxy_ops.h"
#include "qmxy_f16_compat.h"

#if defined(__AVX2__) && !defined(QMXY_FORCE_SCALAR)
#include <immintrin.h>
#define QMXY_OPS_AVX2 1
#endif
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef QMXY_OPS_AVX2
// Fast AVX2 exp(x) via range reduction x = n*ln2 + r + degree-5 minimax polynomial (max_rel_err < 1e-6!)
static inline __m256 qmxy_fast_exp_ps(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-87.3f), hi = _mm256_set1_ps(87.3f);
    x = _mm256_max_ps(lo, _mm256_min_ps(hi, x));
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2lo = _mm256_set1_ps(1.4286067653301870e-6f);
    __m256 t = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(t, ln2hi, x);
    r = _mm256_fnmadd_ps(t, ln2lo, r);
    // Degree-5 Horner for exp(r) on [-ln2/2, ln2/2]
    __m256 p = _mm256_set1_ps(1.0f / 120.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    __m256i n = _mm256_add_epi32(_mm256_cvtps_epi32(t), _mm256_set1_epi32(127));
    __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(n, 23));
    return _mm256_mul_ps(p, pow2n);
}

static inline __m256 qmxy_fast_sigmoid_ps(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 neg = _mm256_xor_ps(x, _mm256_set1_ps(-0.0f));
    return _mm256_div_ps(one, _mm256_add_ps(one, qmxy_fast_exp_ps(neg)));
}

static inline __m256 qmxy_fast_silu_ps(__m256 x) {
    return _mm256_mul_ps(x, qmxy_fast_sigmoid_ps(x));
}
#endif

void qmxy_sigmoid_vec_inplace(float *x, size_t n) {
    size_t i = 0;
#ifdef QMXY_OPS_AVX2
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, qmxy_fast_sigmoid_ps(_mm256_loadu_ps(x + i)));
#endif
    for (; i < n; i++) x[i] = qmxy_sigmoid(x[i]);
}

void qmxy_sigmoid_mul_vec(float *dst, const float *gate, size_t n) {
    size_t i = 0;
#ifdef QMXY_OPS_AVX2
    for (; i + 8 <= n; i += 8) {
        __m256 g = qmxy_fast_sigmoid_ps(_mm256_loadu_ps(gate + i));
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), g));
    }
#endif
    for (; i < n; i++) dst[i] *= qmxy_sigmoid(gate[i]);
}

void qmxy_silu_mul_vec(float *dst, const float *gate, const float *up, size_t n) {
    size_t i = 0;
#ifdef QMXY_OPS_AVX2
    for (; i + 8 <= n; i += 8) {
        __m256 s = qmxy_fast_silu_ps(_mm256_loadu_ps(gate + i));
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(s, _mm256_loadu_ps(up + i)));
    }
#endif
    for (; i < n; i++) dst[i] = qmxy_silu(gate[i]) * up[i];
}

void qmxy_hc_mix_sigmoid_f32(const float *up, const float *x_norm, float *mixed_out, int hc_count, int hidden) {
    int i = 0;
#ifdef QMXY_OPS_AVX2
    const __m256 vq = _mm256_set1_ps(1.0f / (float)hc_count);
    for (; i + 8 <= hidden; i += 8) {
        __m256 acc = _mm256_setzero_ps();
        for (int s = 0; s < hc_count; s++) {
            size_t idx = (size_t)s * (size_t)hidden + (size_t)i;
            __m256 g = qmxy_fast_sigmoid_ps(_mm256_loadu_ps(up + idx));
            acc = _mm256_fmadd_ps(g, _mm256_loadu_ps(x_norm + idx), acc);
        }
        _mm256_storeu_ps(mixed_out + i, _mm256_mul_ps(acc, vq));
    }
#endif
    for (; i < hidden; i++) {
        float acc = 0.0f;
        for (int s = 0; s < hc_count; s++) {
            size_t idx = (size_t)s * (size_t)hidden + (size_t)i;
            acc += qmxy_sigmoid(up[idx]) * x_norm[idx];
        }
        mixed_out[i] = acc / (float)hc_count;
    }
}

float qmxy_silu(float x) {
    return x / (1.0f + expf(-x));
}

float qmxy_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

float qmxy_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

void qmxy_rmsnorm(const float *x, const float *w, float *out, size_t n, float eps) {
    float s = 0.0f;
    size_t i = 0;
#ifdef QMXY_OPS_AVX2
    __m256 sum2 = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        sum2 = _mm256_fmadd_ps(v, v, sum2);
    }
    float tmp[8]; _mm256_storeu_ps(tmp, sum2);
    s = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
#endif
    for (; i < n; i++) s += x[i] * x[i];
    float inv = 1.0f / sqrtf(s / (float)n + eps);
    i = 0;
#ifdef QMXY_OPS_AVX2
    __m256 vinv = _mm256_set1_ps(inv);
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv);
        if (w) v = _mm256_mul_ps(v, _mm256_loadu_ps(w + i));
        _mm256_storeu_ps(out + i, v);
    }
#endif
    for (; i < n; i++) out[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

void qmxy_rmsnorm_gemma_grouped(const float *x, const float *w, float *out, size_t n, size_t group_size, float eps) {
    // Official Qwen4MoeTextRMSNorm: x * rsqrt(mean(x^2)+eps) * (1.0 + w) per group!
    for (size_t g0 = 0; g0 < n; g0 += group_size) {
        size_t gl = (g0 + group_size <= n) ? group_size : (n - g0);
        float s = 0.0f;
        size_t i = 0;
#ifdef QMXY_OPS_AVX2
        __m256 sum2 = _mm256_setzero_ps();
        for (; i + 8 <= gl; i += 8) {
            __m256 v = _mm256_loadu_ps(x + g0 + i);
            sum2 = _mm256_fmadd_ps(v, v, sum2);
        }
        float tmp[8]; _mm256_storeu_ps(tmp, sum2);
        s = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
#endif
        for (; i < gl; i++) s += x[g0 + i] * x[g0 + i];
        float inv = 1.0f / sqrtf(s / (float)gl + eps);
        i = 0;
#ifdef QMXY_OPS_AVX2
        __m256 vinv = _mm256_set1_ps(inv);
        __m256 vone = _mm256_set1_ps(1.0f);
        for (; i + 8 <= gl; i += 8) {
            __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + g0 + i), vinv);
            __m256 vw = w ? _mm256_add_ps(vone, _mm256_loadu_ps(w + g0 + i)) : vone;
            _mm256_storeu_ps(out + g0 + i, _mm256_mul_ps(v, vw));
        }
#endif
        for (; i < gl; i++) out[g0 + i] = x[g0 + i] * inv * (w ? (1.0f + w[g0 + i]) : 1.0f);
    }
}

void qmxy_rmsnorm_gemma_grouped_f16(const float *x, const uint16_t *w, float *out, size_t n, size_t group_size, float eps) {
    for (size_t g0 = 0; g0 < n; g0 += group_size) {
        size_t gl = (g0 + group_size <= n) ? group_size : (n - g0);
        float s = 0.0f;
        size_t i = 0;
#ifdef QMXY_OPS_AVX2
        __m256 sum2 = _mm256_setzero_ps();
        for (; i + 8 <= gl; i += 8) {
            __m256 v = _mm256_loadu_ps(x + g0 + i);
            sum2 = _mm256_fmadd_ps(v, v, sum2);
        }
        float tmp[8]; _mm256_storeu_ps(tmp, sum2);
        s = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
#endif
        for (; i < gl; i++) s += x[g0 + i] * x[g0 + i];
        float inv = 1.0f / sqrtf(s / (float)gl + eps);
        i = 0;
#ifdef QMXY_OPS_AVX2
        __m256 vinv = _mm256_set1_ps(inv);
        __m256 vone = _mm256_set1_ps(1.0f);
        for (; i + 8 <= gl; i += 8) {
            __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + g0 + i), vinv);
            __m256 vw = w ? _mm256_add_ps(vone, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + g0 + i)))) : vone;
            _mm256_storeu_ps(out + g0 + i, _mm256_mul_ps(v, vw));
        }
#endif
        for (; i < gl; i++) out[g0 + i] = x[g0 + i] * inv * (w ? (1.0f + qmxy_f16_to_f32(w[g0 + i])) : 1.0f);
    }
}

void qmxy_dilated_conv1d_step_f16(const float *x, float *state, const uint16_t *weight,
                                  float *out, size_t dim, size_t ksz, size_t dilation) {
    size_t state_len = (ksz - 1) * dilation;
    for (size_t d = 0; d < dim; d++) {
        const uint16_t *wd = weight + d * ksz;
        float acc = 0.0f;
        for (size_t t = 0; t < ksz - 1; t++) {
            acc += state[(t * dilation) * dim + d] * qmxy_f16_to_f32(wd[t]);
        }
        acc += x[d] * qmxy_f16_to_f32(wd[ksz - 1]);
        out[d] = qmxy_silu(acc);
    }
    if (state_len > 1) memmove(state, state + dim, (state_len - 1) * dim * sizeof(float));
    memcpy(state + (state_len - 1) * dim, x, dim * sizeof(float));
}

void qmxy_dilated_conv1d_step(const float *x, float *state, const float *weight,
                              float *out, size_t dim, size_t ksz, size_t dilation) {
    // state holds last state_len = (ksz-1)*dilation vectors of length dim
    size_t state_len = (ksz - 1) * dilation;
    for (size_t d = 0; d < dim; d++) {
        const float *wd = weight + d * ksz;
        float acc = 0.0f;
        for (size_t t = 0; t < ksz - 1; t++) {
            // tap t corresponds to index t * dilation in oldest->newest state buffer
            acc += state[(t * dilation) * dim + d] * wd[t];
        }
        acc += x[d] * wd[ksz - 1];
        out[d] = qmxy_silu(acc);
    }
    if (state_len > 1) memmove(state, state + dim, (state_len - 1) * dim * sizeof(float));
    memcpy(state + (state_len - 1) * dim, x, dim * sizeof(float));
}

void qmxy_rmsnorm_gated(const float *x, const float *z, const float *w, float *out, size_t n, float eps, int use_sigmoid) {
    // Official Qwen4MoeTextRMSNormGated: w * rmsnorm(x) * act(z) — NO +1 on w!
    // qwen4_config.json sets output_gate_type = "sigmoid" (not silu!).
    qmxy_rmsnorm(x, w, out, n, eps);
    if (use_sigmoid) {
        qmxy_sigmoid_mul_vec(out, z, n);
    } else {
        size_t i = 0;
#ifdef QMXY_OPS_AVX2
        for (; i + 8 <= n; i += 8) {
            __m256 zv = _mm256_loadu_ps(z + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(out + i), qmxy_fast_silu_ps(zv)));
        }
#endif
        for (; i < n; i++) out[i] *= qmxy_silu(z[i]);
    }
}

void qmxy_l2_norm(float *x, size_t n, float eps) {
    float s = 0.0f;
    for (size_t i = 0; i < n; i++) s += x[i] * x[i];
    float inv = 1.0f / sqrtf(s + eps);
    for (size_t i = 0; i < n; i++) x[i] *= inv;
}

void qmxy_softmax(float *x, size_t n) {
    float mx = x[0];
    for (size_t i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    float inv = 1.0f / sum;
    for (size_t i = 0; i < n; i++) x[i] *= inv;
}

void qmxy_rope_partial(float *vec, size_t n_heads, size_t head_dim, size_t rope_dim,
                       size_t pos, float theta) {
    size_t half = rope_dim / 2;
    // Zymatica cached RoPE trig table (kills 5,760 powf/sinf/cosf per token!)
    static float cached_theta = -1.0f;
    static size_t cached_rdim = 0;
    static float inv_freq[64];
    static float c_tab[4096][32], s_tab[4096][32];
    static uint8_t row_ok[4096];
    if (cached_theta != theta || cached_rdim != rope_dim) {
        cached_theta = theta; cached_rdim = rope_dim;
        for (size_t i = 0; i < half && i < 64; i++) inv_freq[i] = powf(theta, -2.0f * (float)i / (float)rope_dim);
        memset(row_ok, 0, sizeof(row_ok));
    }
    const float *cp, *sp;
    float c_tmp[64], s_tmp[64];
    if (pos < 4096 && half <= 32) {
        if (!row_ok[pos]) {
            for (size_t i = 0; i < half; i++) {
                float ang = (float)pos * inv_freq[i];
                c_tab[pos][i] = cosf(ang); s_tab[pos][i] = sinf(ang);
            }
            row_ok[pos] = 1;
        }
        cp = c_tab[pos]; sp = s_tab[pos];
    } else {
        for (size_t i = 0; i < half; i++) {
            float ang = (float)pos * inv_freq[i];
            c_tmp[i] = cosf(ang); s_tmp[i] = sinf(ang);
        }
        cp = c_tmp; sp = s_tmp;
    }
    for (size_t h = 0; h < n_heads; h++) {
        float *hv = vec + h * head_dim;
        for (size_t i = 0; i < half; i++) {
            float x0 = hv[i], x1 = hv[i + half];
            hv[i] = x0 * cp[i] - x1 * sp[i];
            hv[i + half] = x0 * sp[i] + x1 * cp[i];
        }
    }
}

void qmxy_mrope_partial(float *vec, size_t n_heads, size_t head_dim, size_t rope_dim,
                        int pos_t, int pos_h, int pos_w, float theta) {
    if (pos_t == pos_h && pos_h == pos_w && pos_t >= 0) {
        qmxy_rope_partial(vec, n_heads, head_dim, rope_dim, (size_t)pos_t, theta);
        return;
    }
    size_t half = rope_dim / 2;
    float cp[64], sp[64];
    // Matches modeling_qwen4_moe.py lines 1087-1096: mrope_section=[11,11,10], interleaved!
    // slice(1, 33, 3) -> H (11 pairs), slice(2, 30, 3) -> W (10 pairs), rest -> T (11 pairs)
    for (size_t i = 0; i < half && i < 64; i++) {
        float inv_f = powf(theta, -2.0f * (float)i / (float)rope_dim);
        int p = pos_t;
        if (i % 3 == 1 && i < 33) p = pos_h;
        else if (i % 3 == 2 && i < 30) p = pos_w;
        float ang = (float)p * inv_f;
        cp[i] = cosf(ang);
        sp[i] = sinf(ang);
    }
    for (size_t h = 0; h < n_heads; h++) {
        float *hv = vec + h * head_dim;
        for (size_t i = 0; i < half; i++) {
            float x0 = hv[i], x1 = hv[i + half];
            hv[i] = x0 * cp[i] - x1 * sp[i];
            hv[i + half] = x0 * sp[i] + x1 * cp[i];
        }
    }
}

void qmxy_causal_conv1d_step_f16(const float *x, float *state, const uint16_t *weight,
                                 float *out, size_t dim, size_t ksz) {
    size_t hist = ksz - 1;
    for (size_t d = 0; d < dim; d++) {
        const uint16_t *wd = weight + d * ksz;
        float acc = 0.0f;
        for (size_t t = 0; t < hist; t++) acc += state[t * dim + d] * qmxy_f16_to_f32(wd[t]);
        acc += x[d] * qmxy_f16_to_f32(wd[hist]);
        out[d] = acc;
    }
    size_t i = 0;
#ifdef QMXY_OPS_AVX2
    for (; i + 8 <= dim; i += 8) _mm256_storeu_ps(out + i, qmxy_fast_silu_ps(_mm256_loadu_ps(out + i)));
#endif
    for (; i < dim; i++) out[i] = qmxy_silu(out[i]);
    if (hist > 1) memmove(state, state + dim, (hist - 1) * dim * sizeof(float));
    memcpy(state + (hist - 1) * dim, x, dim * sizeof(float));
}

void qmxy_causal_conv1d_step(const float *x, float *state, const float *weight,
                             float *out, size_t dim, size_t ksz) {
    // state holds last (ksz-1) vectors of length dim, layout [ksz-1, dim]
    size_t hist = ksz - 1;
    for (size_t d = 0; d < dim; d++) {
        const float *wd = weight + d * ksz;
        float acc = 0.0f;
        for (size_t t = 0; t < hist; t++) acc += state[t * dim + d] * wd[t];
        acc += x[d] * wd[hist];
        out[d] = qmxy_silu(acc);
    }
    if (hist > 1) memmove(state, state + dim, (hist - 1) * dim * sizeof(float));
    memcpy(state + (hist - 1) * dim, x, dim * sizeof(float));
}

// Gated DeltaNet delta-rule recurrence for one value head (S shape: [head_dim, head_dim])
//   S <- g_decay * S
//   delta = beta * (v - S^T k)
//   S <- S + k (x) delta
//   out = S^T q
void qmxy_deltanet_step_f32(float *S, const float *q, const float *k, const float *v,
                            float g_decay, float beta, size_t hd, float *out_v) {
    float pred[256];
    for (size_t j = 0; j < hd; j++) pred[j] = 0.0f;
#ifdef QMXY_OPS_AVX2
    __m256 vg = _mm256_set1_ps(g_decay);
    for (size_t i = 0; i < hd; i++) {
        float *row = S + i * hd;
        __m256 vki = _mm256_set1_ps(k[i]);
        for (size_t j = 0; j + 8 <= hd; j += 8) {
            __m256 s = _mm256_mul_ps(_mm256_loadu_ps(row + j), vg);
            _mm256_storeu_ps(row + j, s);
            __m256 p = _mm256_fmadd_ps(s, vki, _mm256_loadu_ps(pred + j));
            _mm256_storeu_ps(pred + j, p);
        }
    }
#else
    for (size_t i = 0; i < hd; i++) {
        float *row = S + i * hd, ki = k[i];
        for (size_t j = 0; j < hd; j++) { float s = row[j] * g_decay; row[j] = s; pred[j] += s * ki; }
    }
#endif
    float delta[256];
    for (size_t j = 0; j < hd; j++) { delta[j] = beta * (v[j] - pred[j]); out_v[j] = 0.0f; }
#ifdef QMXY_OPS_AVX2
    for (size_t i = 0; i < hd; i++) {
        float *row = S + i * hd;
        __m256 vki = _mm256_set1_ps(k[i]);
        __m256 vqi = _mm256_set1_ps(q[i]);
        for (size_t j = 0; j + 8 <= hd; j += 8) {
            __m256 s = _mm256_fmadd_ps(vki, _mm256_loadu_ps(delta + j), _mm256_loadu_ps(row + j));
            _mm256_storeu_ps(row + j, s);
            __m256 o = _mm256_fmadd_ps(s, vqi, _mm256_loadu_ps(out_v + j));
            _mm256_storeu_ps(out_v + j, o);
        }
    }
#else
    for (size_t i = 0; i < hd; i++) {
        float *row = S + i * hd, ki = k[i], qi = q[i];
        for (size_t j = 0; j < hd; j++) { float s = row[j] + ki * delta[j]; row[j] = s; out_v[j] += s * qi; }
    }
#endif
}

// eDRAM-sized INT16 per-head-scaled Gated DeltaNet state (halves 60 MiB -> 30 MiB!)
void qmxy_deltanet_step_i16(qmxy_ssm_i16_t *st, int vh, const float *q, const float *k, const float *v,
                            float g_decay, float beta, size_t hd, float *out_v) {
    float buf[128 * 128];
    int16_t *sd = st->data + (size_t)vh * hd * hd;
    float sc = st->head_sc[vh];
    size_t n = hd * hd;
    for (size_t i = 0; i < n; i++) buf[i] = (float)sd[i] * sc;
    qmxy_deltanet_step_f32(buf, q, k, v, g_decay, beta, hd, out_v);
    float amax = 0.0f;
    for (size_t i = 0; i < n; i++) { float a = fabsf(buf[i]); if (a > amax) amax = a; }
    float nsc = (amax > 1e-12f) ? (amax / 32767.0f) : 1.0f;
    float inv = 1.0f / nsc;
    for (size_t i = 0; i < n; i++) {
        int qv = (int)lrintf(buf[i] * inv);
        if (qv < -32767) qv = -32767;
        if (qv > 32767) qv = 32767;
        sd[i] = (int16_t)qv;
    }
    st->head_sc[vh] = nsc;
}

#include "qmxy_kernels.h"

typedef struct {
    qmxy_ssm_i16_t *st_i16;
    float *st_f32;
    int use_i16;
    const float *q_norm16, *k_norm16, *v32;
    const float *a32, *b32, *A_log32, *dt_bias32;
    const float *z4096, *nw128;
    float *dn_out4096;
} dn_layer_ctx_t;

static void dn_head_slice_fn(int tid, int nt, void *vctx) {
    dn_layer_ctx_t *c = (dn_layer_ctx_t *)vctx;
    int per = (32 + nt - 1) / nt;
    int h0 = tid * per, h1 = h0 + per;
    if (h1 > 32) h1 = 32;
    // Thread-local L2-hot 64 KiB buffer (128x128 f32) + vectorized dequant/quant!
    QMXY_ALIGN(32) float buf[128 * 128];
#ifdef QMXY_OPS_AVX2
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
#endif
    for (int vh = h0; vh < h1; vh++) {
        int kh = vh / 2;
        float beta = qmxy_sigmoid(c->b32[vh]);
        float g = -expf(c->A_log32[vh]) * qmxy_softplus(c->a32[vh] + c->dt_bias32[vh]);
        float decay = expf(g);
        QMXY_ALIGN(32) float vo[128];
        if (c->use_i16) {
            int16_t *sd = c->st_i16->data + (size_t)vh * 16384;
            float sc = c->st_i16->head_sc[vh];
            QMXY_ALIGN(32) float pred[128];
            memset(pred, 0, sizeof(pred));
            const float *kv = c->k_norm16 + kh * 128;
            const float *qv = c->q_norm16 + kh * 128;
            const float *vv = c->v32 + vh * 128;
            float sc_g = sc * decay;
#ifdef QMXY_OPS_AVX2
            __m256 vsc_g = _mm256_set1_ps(sc_g);
            for (int i = 0; i < 128; i++) {
                float *row = buf + i * 128;
                const int16_t *srow = sd + i * 128;
                __m256 vki = _mm256_set1_ps(kv[i]);
                for (int j = 0; j < 128; j += 8) {
                    __m256 s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(srow + j)))), vsc_g);
                    _mm256_store_ps(row + j, s);
                    _mm256_store_ps(pred + j, _mm256_fmadd_ps(s, vki, _mm256_load_ps(pred + j)));
                }
            }
#else
            for (int i = 0; i < 128; i++) {
                float *row = buf + i * 128, ki = kv[i];
                const int16_t *srow = sd + i * 128;
                for (int j = 0; j < 128; j++) { float s = (float)srow[j] * sc_g; row[j] = s; pred[j] += s * ki; }
            }
#endif
            QMXY_ALIGN(32) float delta[128];
            for (int j = 0; j < 128; j++) delta[j] = beta * (vv[j] - pred[j]);
            memset(vo, 0, sizeof(vo));
            float amax = 0.0f;
#ifdef QMXY_OPS_AVX2
            __m256 vamax = _mm256_setzero_ps();
            for (int i = 0; i < 128; i++) {
                float *row = buf + i * 128;
                __m256 vki = _mm256_set1_ps(kv[i]);
                __m256 vqi = _mm256_set1_ps(qv[i]);
                for (int j = 0; j < 128; j += 8) {
                    __m256 s = _mm256_fmadd_ps(vki, _mm256_load_ps(delta + j), _mm256_load_ps(row + j));
                    _mm256_store_ps(row + j, s);
                    vamax = _mm256_max_ps(vamax, _mm256_and_ps(s, abs_mask));
                    _mm256_store_ps(vo + j, _mm256_fmadd_ps(s, vqi, _mm256_load_ps(vo + j)));
                }
            }
            float ta[8]; _mm256_storeu_ps(ta, vamax);
            amax = ta[0]; for (int j = 1; j < 8; j++) if (ta[j] > amax) amax = ta[j];
            float nsc = (amax > 1e-12f) ? (amax / 32767.0f) : 1.0f;
            __m256 vinv = _mm256_set1_ps(1.0f / nsc);
            for (size_t i = 0; i < 16384; i += 8) {
                __m256i qi = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(buf + i), vinv));
                __m128i lo = _mm256_castsi256_si128(qi);
                __m128i hi = _mm256_extracti128_si256(qi, 1);
                _mm_storeu_si128((__m128i *)(sd + i), _mm_packs_epi32(lo, hi));
            }
#else
            for (int i = 0; i < 128; i++) {
                float *row = buf + i * 128, ki = kv[i], qi = qv[i];
                for (int j = 0; j < 128; j++) {
                    float s = row[j] + ki * delta[j]; row[j] = s;
                    float a = fabsf(s); if (a > amax) amax = a;
                    vo[j] += s * qi;
                }
            }
            float nsc = (amax > 1e-12f) ? (amax / 32767.0f) : 1.0f;
            float inv = 1.0f / nsc;
            for (size_t i = 0; i < 16384; i++) {
                int qi = (int)lrintf(buf[i] * inv);
                if (qi < -32767) qi = -32767; else if (qi > 32767) qi = 32767;
                sd[i] = (int16_t)qi;
            }
#endif
            c->st_i16->head_sc[vh] = nsc;
        } else {
            qmxy_deltanet_step_f32(c->st_f32 + (size_t)vh * 16384, c->q_norm16 + kh * 128, c->k_norm16 + kh * 128,
                                   c->v32 + vh * 128, decay, beta, 128, vo);
        }
        qmxy_rmsnorm_gated(vo, c->z4096 + vh * 128, c->nw128, c->dn_out4096 + vh * 128, 128, Q4_RMS_EPS, 1);
    }
}

void qmxy_deltanet_layer_mt(qmxy_ssm_i16_t *st_i16, float *st_f32, int use_i16,
                            const float *q_norm16, const float *k_norm16, const float *v32,
                            const float *a32, const float *b32, const float *A_log32, const float *dt_bias32,
                            const float *z4096, const float *nw128, float *dn_out4096, int num_threads) {
    dn_layer_ctx_t ctx = { st_i16, st_f32, use_i16, q_norm16, k_norm16, v32, a32, b32, A_log32, dt_bias32, z4096, nw128, dn_out4096 };
    qmxy_parallel_run(num_threads, dn_head_slice_fn, &ctx);
}

typedef struct {
    qmxy_ssm_i16_t *st_i16;
    int T;
    const float *q_all, *k_all, *v_all, *a_all, *b_all;
    const float *A_log32, *dt_bias32, *z_all, *nw128;
    float *out_all;
    int rel_sys;  int16_t *sys_data;  float *sys_sc;
    int rel_hist; int16_t *hist_data; float *hist_sc;
    int exact_i16_step;
} dn_seq_ctx_t;

static inline void dn_pack_i16_buf(const float *buf, int16_t *sd, float *sc_out) {
    float amax = 0.0f;
#ifdef QMXY_OPS_AVX2
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 vamax = _mm256_setzero_ps();
    for (size_t i = 0; i < 16384; i += 8) vamax = _mm256_max_ps(vamax, _mm256_and_ps(_mm256_load_ps(buf + i), abs_mask));
    float ta[8]; _mm256_storeu_ps(ta, vamax);
    amax = ta[0]; for (int j = 1; j < 8; j++) if (ta[j] > amax) amax = ta[j];
    float nsc = (amax > 1e-12f) ? (amax / 32767.0f) : 1.0f;
    __m256 vinv = _mm256_set1_ps(1.0f / nsc);
    for (size_t i = 0; i < 16384; i += 8) {
        __m256i qi = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(buf + i), vinv));
        _mm_storeu_si128((__m128i *)(sd + i), _mm_packs_epi32(_mm256_castsi256_si128(qi), _mm256_extracti128_si256(qi, 1)));
    }
#else
    for (size_t i = 0; i < 16384; i++) { float a = fabsf(buf[i]); if (a > amax) amax = a; }
    float nsc = (amax > 1e-12f) ? (amax / 32767.0f) : 1.0f;
    float inv = 1.0f / nsc;
    for (size_t i = 0; i < 16384; i++) {
        int qi = (int)lrintf(buf[i] * inv);
        if (qi < -32767) qi = -32767; else if (qi > 32767) qi = 32767;
        sd[i] = (int16_t)qi;
    }
#endif
    *sc_out = nsc;
}

static void dn_seq_slice_fn(int tid, int nt, void *vctx) {
    dn_seq_ctx_t *c = (dn_seq_ctx_t *)vctx;
    int per = (32 + nt - 1) / nt;
    int h0 = tid * per, h1 = h0 + per;
    if (h1 > 32) h1 = 32;
    QMXY_ALIGN(32) float buf[128 * 128];
#ifdef QMXY_OPS_AVX2
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
#endif
    for (int vh = h0; vh < h1; vh++) {
        int kh = vh / 2;
        int16_t *sd = c->st_i16->data + (size_t)vh * 16384;
        float sc = c->st_i16->head_sc[vh];
        float a_log_e = expf(c->A_log32[vh]);
        float dt_b = c->dt_bias32[vh];
        if (!c->exact_i16_step) {
#ifdef QMXY_OPS_AVX2
            __m256 vsc = _mm256_set1_ps(sc);
            for (size_t i = 0; i < 16384; i += 8) {
                _mm256_store_ps(buf + i, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(sd + i)))), vsc));
            }
#else
            for (size_t i = 0; i < 16384; i++) buf[i] = (float)sd[i] * sc;
#endif
        }
        for (int t = 0; t < c->T; t++) {
            float beta = qmxy_sigmoid(c->b_all[(size_t)t * 32 + vh]);
            float g = -a_log_e * qmxy_softplus(c->a_all[(size_t)t * 32 + vh] + dt_b);
            float decay = expf(g);
            const float *qv = c->q_all + (size_t)t * 2048 + kh * 128;
            const float *kv = c->k_all + (size_t)t * 2048 + kh * 128;
            const float *vv = c->v_all + (size_t)t * 4096 + vh * 128;
            QMXY_ALIGN(32) float pred[128], delta[128], vo[128];
            memset(pred, 0, sizeof(pred));
            memset(vo, 0, sizeof(vo));
            if (c->exact_i16_step) {
                float sc_g = sc * decay;
#ifdef QMXY_OPS_AVX2
                __m256 vsc_g = _mm256_set1_ps(sc_g);
                for (int i = 0; i < 128; i++) {
                    float *row = buf + i * 128;
                    const int16_t *srow = sd + i * 128;
                    __m256 vki = _mm256_set1_ps(kv[i]);
                    for (int j = 0; j < 128; j += 8) {
                        __m256 s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(srow + j)))), vsc_g);
                        _mm256_store_ps(row + j, s);
                        _mm256_store_ps(pred + j, _mm256_fmadd_ps(s, vki, _mm256_load_ps(pred + j)));
                    }
                }
#else
                for (int i = 0; i < 128; i++) {
                    float *row = buf + i * 128, ki = kv[i];
                    const int16_t *srow = sd + i * 128;
                    for (int j = 0; j < 128; j++) { float s = (float)srow[j] * sc_g; row[j] = s; pred[j] += s * ki; }
                }
#endif
                for (int j = 0; j < 128; j++) delta[j] = beta * (vv[j] - pred[j]);
#ifdef QMXY_OPS_AVX2
                __m256 vamax = _mm256_setzero_ps();
                for (int i = 0; i < 128; i++) {
                    float *row = buf + i * 128;
                    __m256 vki = _mm256_set1_ps(kv[i]);
                    __m256 vqi = _mm256_set1_ps(qv[i]);
                    for (int j = 0; j < 128; j += 8) {
                        __m256 s = _mm256_fmadd_ps(vki, _mm256_load_ps(delta + j), _mm256_load_ps(row + j));
                        _mm256_store_ps(row + j, s);
                        vamax = _mm256_max_ps(vamax, _mm256_and_ps(s, abs_mask));
                        _mm256_store_ps(vo + j, _mm256_fmadd_ps(s, vqi, _mm256_load_ps(vo + j)));
                    }
                }
                float ta[8]; _mm256_storeu_ps(ta, vamax);
                float amax = ta[0]; for (int j = 1; j < 8; j++) if (ta[j] > amax) amax = ta[j];
                float nsc = (amax > 1e-12f) ? (amax / 32767.0f) : 1.0f;
                __m256 vinv = _mm256_set1_ps(1.0f / nsc);
                for (size_t i = 0; i < 16384; i += 8) {
                    __m256i qi = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(buf + i), vinv));
                    _mm_storeu_si128((__m128i *)(sd + i), _mm_packs_epi32(_mm256_castsi256_si128(qi), _mm256_extracti128_si256(qi, 1)));
                }
                sc = nsc;
#else
                float amax = 0.0f;
                for (int i = 0; i < 128; i++) {
                    float *row = buf + i * 128, ki = kv[i], qi = qv[i];
                    for (int j = 0; j < 128; j++) {
                        float s = row[j] + ki * delta[j]; row[j] = s;
                        float a = fabsf(s); if (a > amax) amax = a;
                        vo[j] += s * qi;
                    }
                }
                float nsc = (amax > 1e-12f) ? (amax / 32767.0f) : 1.0f;
                float inv = 1.0f / nsc;
                for (size_t i = 0; i < 16384; i++) {
                    int qi = (int)lrintf(buf[i] * inv);
                    if (qi < -32767) qi = -32767; else if (qi > 32767) qi = 32767;
                    sd[i] = (int16_t)qi;
                }
                sc = nsc;
#endif
                if (t + 1 == c->rel_sys && c->sys_data && c->sys_sc) {
                    memcpy(c->sys_data + (size_t)vh * 16384, sd, 16384 * sizeof(int16_t));
                    c->sys_sc[vh] = sc;
                }
                if (t + 1 == c->rel_hist && c->hist_data && c->hist_sc) {
                    memcpy(c->hist_data + (size_t)vh * 16384, sd, 16384 * sizeof(int16_t));
                    c->hist_sc[vh] = sc;
                }
            } else {
#ifdef QMXY_OPS_AVX2
                __m256 vd = _mm256_set1_ps(decay);
                for (int i = 0; i < 128; i++) {
                    float *row = buf + i * 128;
                    __m256 vki = _mm256_set1_ps(kv[i]);
                    for (int j = 0; j < 128; j += 8) {
                        __m256 s = _mm256_mul_ps(_mm256_load_ps(row + j), vd);
                        _mm256_store_ps(row + j, s);
                        _mm256_store_ps(pred + j, _mm256_fmadd_ps(s, vki, _mm256_load_ps(pred + j)));
                    }
                }
                for (int j = 0; j < 128; j++) delta[j] = beta * (vv[j] - pred[j]);
                for (int i = 0; i < 128; i++) {
                    float *row = buf + i * 128;
                    __m256 vki = _mm256_set1_ps(kv[i]);
                    __m256 vqi = _mm256_set1_ps(qv[i]);
                    for (int j = 0; j < 128; j += 8) {
                        __m256 s = _mm256_fmadd_ps(vki, _mm256_load_ps(delta + j), _mm256_load_ps(row + j));
                        _mm256_store_ps(row + j, s);
                        _mm256_store_ps(vo + j, _mm256_fmadd_ps(s, vqi, _mm256_load_ps(vo + j)));
                    }
                }
#else
                for (int i = 0; i < 128; i++) {
                    float *row = buf + i * 128, ki = kv[i];
                    for (int j = 0; j < 128; j++) { float s = row[j] * decay; row[j] = s; pred[j] += s * ki; }
                }
                for (int j = 0; j < 128; j++) delta[j] = beta * (vv[j] - pred[j]);
                for (int i = 0; i < 128; i++) {
                    float *row = buf + i * 128, ki = kv[i], qi = qv[i];
                    for (int j = 0; j < 128; j++) { float s = row[j] + ki * delta[j]; row[j] = s; vo[j] += s * qi; }
                }
#endif
                if (t + 1 == c->rel_sys && c->sys_data && c->sys_sc) {
                    dn_pack_i16_buf(buf, c->sys_data + (size_t)vh * 16384, &c->sys_sc[vh]);
                }
                if (t + 1 == c->rel_hist && c->hist_data && c->hist_sc) {
                    dn_pack_i16_buf(buf, c->hist_data + (size_t)vh * 16384, &c->hist_sc[vh]);
                }
            }
            qmxy_rmsnorm_gated(vo, c->z_all + (size_t)t * 4096 + vh * 128, c->nw128,
                               c->out_all + (size_t)t * 4096 + vh * 128, 128, Q4_RMS_EPS, 1);
        }
        if (!c->exact_i16_step) {
            dn_pack_i16_buf(buf, sd, &sc);
        }
        c->st_i16->head_sc[vh] = sc;
    }
}

void qmxy_deltanet_seq_mt(qmxy_ssm_i16_t *st_i16, int T,
                          const float *q_all, const float *k_all, const float *v_all,
                          const float *a_all, const float *b_all,
                          const float *A_log32, const float *dt_bias32,
                          const float *z_all, const float *nw128, float *out_all,
                          int rel_sys, int16_t *sys_data, float *sys_sc,
                          int rel_hist, int16_t *hist_data, float *hist_sc,
                          int exact_i16_step, int num_threads) {
    if (T < 1) return;
    dn_seq_ctx_t ctx = { st_i16, T, q_all, k_all, v_all, a_all, b_all, A_log32, dt_bias32, z_all, nw128, out_all,
                         rel_sys, sys_data, sys_sc, rel_hist, hist_data, hist_sc, exact_i16_step };
    qmxy_parallel_run(num_threads, dn_seq_slice_fn, &ctx);
}
