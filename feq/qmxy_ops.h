#ifndef QMXY_OPS_H
#define QMXY_OPS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Exact Qwen/Qwen4-35B-A3B constants (from qwen4_config.json)
#define Q4_HIDDEN          2048
#define Q4_MOE_INTER       512
#define Q4_NUM_LAYERS      40
#define Q4_NUM_EXPERTS     256
#define Q4_TOP_K           8
#define Q4_HC_COUNT        4
#define Q4_HC_DIM          (Q4_HIDDEN * Q4_HC_COUNT) // 8192
#define Q4_HC_LOWRANK      256
#define Q4_VOCAB           248320
#define Q4_FULL_Q_HEADS    16
#define Q4_FULL_KV_HEADS   2
#define Q4_FULL_HEAD_DIM   256
#define Q4_ROPE_DIM        64   // partial_rotary_factor 0.25 * 256
#define Q4_LIN_K_HEADS     16
#define Q4_LIN_V_HEADS     32
#define Q4_LIN_HEAD_DIM    128
#define Q4_LIN_CONV_K      4
#define Q4_LIN_QKV_DIM     (2 * Q4_LIN_K_HEADS * Q4_LIN_HEAD_DIM + Q4_LIN_V_HEADS * Q4_LIN_HEAD_DIM) // 8192
#define Q4_RMS_EPS         1e-6f

// Exact elementwise / norm ops
void  qmxy_rmsnorm(const float *x, const float *w, float *out, size_t n, float eps);
void  qmxy_rmsnorm_gemma_grouped(const float *x, const float *w, float *out, size_t n, size_t group_size, float eps);
void  qmxy_rmsnorm_gemma_grouped_f16(const float *x, const uint16_t *w, float *out, size_t n, size_t group_size, float eps);
void  qmxy_rmsnorm_gated(const float *x, const float *z, const float *w, float *out, size_t n, float eps, int use_sigmoid);
// Dilated causal depthwise conv1d step (PLE uses dilation=3, kernel=4 -> state_len=(4-1)*3=9)
void  qmxy_dilated_conv1d_step(const float *x, float *state, const float *weight,
                               float *out, size_t dim, size_t kernel_size, size_t dilation);
void  qmxy_dilated_conv1d_step_f16(const float *x, float *state, const uint16_t *weight,
                                   float *out, size_t dim, size_t kernel_size, size_t dilation);
// Exact Qwen4 GatedResidual (hyper_connection) helper
void  qmxy_qwen4_hc_mix_inject(const float *x_hyper, const float *hc_norm_w,
                               const uint8_t *down_q4, const uint8_t *up_q4, const float *inject_f32,
                               float *mixed_out, float *inject_out, int num_threads);
float qmxy_silu(float x);
float qmxy_sigmoid(float x);
float qmxy_softplus(float x);
// Fast AVX2 vectorized exp/sigmoid/silu (max_rel_err < 1e-6; kills 1M+ scalar libm expf/tok!)
void  qmxy_sigmoid_vec_inplace(float *x, size_t n);
void  qmxy_sigmoid_mul_vec(float *dst, const float *gate, size_t n);
void  qmxy_silu_mul_vec(float *dst, const float *gate, const float *up, size_t n);
void  qmxy_hc_mix_sigmoid_f32(const float *up, const float *x_norm, float *mixed_out, int hc_count, int hidden);
void  qmxy_l2_norm(float *x, size_t n, float eps);
void  qmxy_softmax(float *x, size_t n);
void  qmxy_rope_partial(float *vec, size_t n_heads, size_t head_dim, size_t rope_dim,
                        size_t pos, float theta);
// Exact Qwen4 interleaved 3D M-RoPE (mrope_section=[11,11,10], T=0, H=1, W=2)
void  qmxy_mrope_partial(float *vec, size_t n_heads, size_t head_dim, size_t rope_dim,
                         int pos_t, int pos_h, int pos_w, float theta);

// Causal depthwise conv1d step (k=4, ring/shift history of size (k-1)*dim)
void  qmxy_causal_conv1d_step(const float *x, float *state, const float *weight,
                              float *out, size_t dim, size_t kernel_size);
void  qmxy_causal_conv1d_step_f16(const float *x, float *state, const uint16_t *weight,
                                  float *out, size_t dim, size_t kernel_size);

// Exact Gated DeltaNet recurrent state step (FP32 reference vs INT16-per-head-scaled eDRAM state!)
// State shape per layer: [32 value heads, 128 key dim, 128 value dim]
// FP32 = 2.00 MiB/layer (60 MiB total across 30L)
// INT16 + FP32 head scales = 1.00 MiB/layer (30 MiB total across 30L -> fits 64 MB eDRAM!)
typedef struct {
    int16_t *data;      // [32 * 128 * 128]
    float   *head_sc;   // [32]
} qmxy_ssm_i16_t;

void qmxy_deltanet_step_f32(float *state_f32, const float *q, const float *k, const float *v,
                            float g_decay, float beta, size_t head_dim, float *out_v);
void qmxy_deltanet_step_i16(qmxy_ssm_i16_t *st, int v_head, const float *q, const float *k, const float *v,
                            float g_decay, float beta, size_t head_dim, float *out_v);
// Parallel 4-thread fused 32-head DeltaNet + RMSNormGated(sigmoid) for a whole layer!
void qmxy_deltanet_layer_mt(qmxy_ssm_i16_t *st_i16, float *st_f32, int use_i16,
                            const float *q_norm16, const float *k_norm16, const float *v32,
                            const float *a32, const float *b32, const float *A_log32, const float *dt_bias32,
                            const float *z4096, const float *nw128, float *dn_out4096, int num_threads);
// Multi-token L2-hot DeltaNet prefill: runs ALL T tokens in ONE barrier-free parallel pass across 32 heads!
void qmxy_deltanet_seq_mt(qmxy_ssm_i16_t *st_i16, int T,
                          const float *q_all, const float *k_all, const float *v_all,
                          const float *a_all, const float *b_all,
                          const float *A_log32, const float *dt_bias32,
                          const float *z_all, const float *nw128, float *out_all,
                          int rel_sys, int16_t *sys_data, float *sys_sc,
                          int rel_hist, int16_t *hist_data, float *hist_sc,
                          int exact_i16_step, int num_threads);

#ifdef __cplusplus
}
#endif
#endif
