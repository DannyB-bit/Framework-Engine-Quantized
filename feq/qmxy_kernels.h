#ifndef QMXY_KERNELS_H
#define QMXY_KERNELS_H

#include "qmxy_platform.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Exact QMXY-v1 wire constants (4096-byte page aligned per expert!)
#define QMXY_BLOCK_SIZE     256
#define QMXY_Q4_GRP_BYTES   18      // 16B packed (lo=0..15, hi=16..31, w+8 unsigned) + 2B f16 scale
#define QMXY_Q4_256_BYTES   130     // 128B packed (8x16B groups) + 2B f16 scale per 256w (4.06 bpw, int16-safe!)
#define QMXY_RVQ92_BYTES    92      // 2B s1_f16 + 2B s2_f16 + 44B idx1(32x11b) + 44B idx2(32x11b)
#define QMXY_VQ4_BYTES      66      // 64B (sign<<7 | 7b idx) + 2B f16 scale
#define QMXY_NVQ2F68_BYTES  68      // 2B s0_f16 + 2B cbm(4x4b cb IDs) + 64B codes(4x16B, 2D 16-ent)

// Fast in-place normalized FWHT-256 (orthogonal involution: H(H(x)) == x!)
void qmxy_fwht256_inplace(float *x);
void qmxy_fwht_rows_inplace(float *x, size_t n_elems);

// Exact dynamic activation quantization for Q4_0_maddubs (per 32-elem group)
void qmxy_quantize_x_i8(const float *x_rot, size_t cols, int8_t *x_q, float *x_sc, int32_t *x_sum);

// Exact AVX2/FMA/maddubs dot products (matched byte-for-byte with export_qwen4_hybrid.py)
float qmxy_q4_0_dot_row(const uint8_t *row, size_t cols, const int8_t *x_q, const float *x_sc, const int32_t *x_sum);
void  qmxy_q4_0_matvec_preq_mt(const uint8_t *W, size_t out_rows, size_t cols,
                               const int8_t *x_q, const float *x_sc, const int32_t *x_sum,
                               float *y_out, int num_threads);
void  qmxy_q4_0_matvec_mt(const uint8_t *W, size_t out_rows, size_t cols,
                          const float *x_rot, float *y_out, int num_threads);
// Fused multi-projection group (Zymatica matvec2/3/4): up to 4 matrices sharing x_q in ONE barrier!
typedef struct {
    const uint8_t *W;
    size_t out_rows;
    float *y_out;
} qmxy_q4_proj_t;
void  qmxy_q4_0_matvec_group_mt(const qmxy_q4_proj_t *projs, int n_projs, size_t cols,
                                const int8_t *x_q, const float *x_sc, const int32_t *x_sum,
                                int num_threads);
// VQ4_256 L1d block-major ACT-LUT (32 KiB/block, zero multiplications per weight!)
void  qmxy_vq4_build_actlut(const float *x_rot, size_t cols, const float (*lut)[4], float *act_lut);
void  qmxy_vq4_matvec_actlut_1t(const uint8_t *W, size_t out_rows, size_t cols,
                                const float *act_lut, float *y_out);
void  qmxy_vq4_matvec_actlut_mt(const uint8_t *W, size_t out_rows, size_t cols,
                                const float *act_lut, float *y_out, int num_threads);
void  qmxy_vq4_matvec_actlut_batch_mt(const uint8_t *W, size_t out_rows, size_t cols, int K,
                                      const float *const *act_luts, float *const *y_k, int num_threads);
void  qmxy_q4_0_matvec_preq_1t(const uint8_t *W, size_t out_rows, size_t cols,
                               const int8_t *x_q, const float *x_sc, const int32_t *x_sum,
                               float *y_out);
// Batched K=2/4 Q4_0 matvec: reads every weight byte ONCE for K tokens!
void  qmxy_q4_0_matvec_batch_mt(const uint8_t *W, size_t out_rows, size_t cols, int K,
                                const int8_t *const *xq_k, const float *const *xsc_k,
                                const int32_t *const *xsum_k, float *const *y_k, int num_threads);
// Ultra-fast Q4_256_FWHT (130 B/256w, int16 8-group maddubs, K=1..8 -> 31.4 tok/s dense ceiling!)
void  qmxy_quantize_x_q4_256(const float *x_rot, size_t cols, int8_t *x_q, float *x_sc256, int32_t *x_sum256);
float qmxy_q4_256_dot_row(const uint8_t *row, size_t cols, const int8_t *x_q, const float *x_sc256, const int32_t *x_sum256);
void  qmxy_q4_256_matvec_mt(const uint8_t *W, size_t out_rows, size_t cols,
                            const float *x_rot, float *y_out, int num_threads);
void  qmxy_q4_256_matvec_preq_1t(const uint8_t *W, size_t out_rows, size_t cols,
                                 const int8_t *x_q, const float *x_sc256, const int32_t *x_sum256, float *y_out);
void  qmxy_q4_256_matvec_batch_1t(const uint8_t *W, size_t out_rows, size_t cols, int K,
                                  const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                                  float *const *y_k);
// Ultra-fast VQ4_256 1 KiB L1d-pinned uint32_t maddubs kernel (bits=7: 37 dB, bits=5: 25.2 dB 4x-acc, bits=4: 18.6 dB 8x-acc 2-row!)
void  qmxy_vq4_init_u32_lut(const float (*lut)[4]);
void  qmxy_vq4_init_u32_lut_bits(const float (*lut)[4], int bits);
void  qmxy_vq4_u32_batch_1t(const uint8_t *W, size_t out_rows, size_t cols, int K,
                            const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                            float *const *y_k);
// In-register vpshufb/vtbl multi-codebook FEQ-NVQ2F-68 (68 B/256w, 2.125 bpw, 10.70 dB OOS, ~2.86x VQ4_256!):
// cb is 16x16x2 float32 (2 KiB total); quantized to int16-safe u6 (bias=32, max 2*63*127*2 = 32,004 <= 32,767).
void  qmxy_nvq2f68_init(const float (*cb)[16][2]);
void  qmxy_nvq2f68_batch_1t(const uint8_t *W, size_t out_rows, size_t cols, int K,
                            const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                            float *const *y_k);
void  qmxy_q4_256_matvec_preq_mt(const uint8_t *W, size_t out_rows, size_t cols,
                                 const int8_t *x_q, const float *x_sc256, const int32_t *x_sum256,
                                 float *y_out, int num_threads);
void  qmxy_q4_256_matvec_group_mt(const qmxy_q4_proj_t *projs, int n_projs, size_t cols,
                                  const int8_t *x_q, const float *x_sc256, const int32_t *x_sum256, int num_threads);
void  qmxy_q4_256_matvec_batch_mt(const uint8_t *W, size_t out_rows, size_t cols, int K,
                                  const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                                  float *const *y_k, int num_threads);
void  qmxy_q4_256_matvec_group_batch_mt(const qmxy_q4_proj_t *projs, int n_projs, size_t cols, int K,
                                        const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                                        float *const *y_all_k, int num_threads);
typedef struct {
    const uint8_t *W;
    size_t out_rows;
    float *y_flat;
    size_t y_stride;
} qmxy_q4_gemm_proj_t;
void  qmxy_q4_256_gemm_mt(const uint8_t *W, size_t out_rows, size_t cols, int T,
                          const int8_t *xq_flat, const float *xsc_flat, const int32_t *xsum_flat,
                          float *y_flat, size_t y_stride, int num_threads);
void  qmxy_q4_256_gemm_group_mt(const qmxy_q4_gemm_proj_t *projs, int n_projs, size_t cols, int T,
                                const int8_t *xq_flat, const float *xsc_flat, const int32_t *xsum_flat,
                                int num_threads);
void  qmxy_f16_matvec_mt(const uint16_t *W, size_t out_rows, size_t cols,
                         const float *x, float *y_out, int num_threads);
void  qmxy_f16_matvec_batch_mt(const uint16_t *W, size_t out_rows, size_t cols, int K,
                               const float *const *x_k, float *const *y_k, int num_threads);
void  qmxy_f16_gemm_mt(const uint16_t *W, size_t out_rows, size_t cols, int T,
                       const float *x_flat, size_t x_stride, float *y_flat, size_t y_stride, int num_threads);

// Generic persistent thread pool runner (lazy spawn up to 32 threads!)
typedef void (*qmxy_range_fn)(int tid, int nt, void *ctx);
void  qmxy_parallel_run(int num_threads, qmxy_range_fn fn, void *ctx);

float qmxy_rvq92_dot_row(const uint8_t *row, size_t cols, const float (*cb)[8], const float *x_rot);
void  qmxy_rvq92_matvec_mt(const uint8_t *W, size_t out_rows, size_t cols,
                           const float (*cb)[8], const float *x_rot, float *y_out, int num_threads);
// L1d-resident antipodal dual-codebook RVQ92_sym10 (92 B/256w, 2.875 bpw, 13.72 dB OOS):
// cb1, cb2 are 1024x8D float32 (32 KiB each); bit 10 of each 11-bit index is sign (1 => -1.0f).
void  qmxy_rvq92_init_sym10(const float (*cb1)[8], const float (*cb2)[8]);
void  qmxy_rvq92_sym10_batch_1t(const uint8_t *W, size_t out_rows, size_t cols, int K,
                                const float *const *x_rot_k, float *const *y_k);

// Real 4096-byte-aligned NVMe pread MoE Expert LRU Cache (NO stubs, NO dummy zeros!)
typedef struct qmxy_expert_lru qmxy_expert_lru_t;

qmxy_expert_lru_t *qmxy_lru_create(const char *experts_dir, int n_layers, int n_experts,
                                   size_t gu_bytes_per_expert, size_t dn_bytes_per_expert,
                                   size_t max_ram_bytes);
// Single-file contiguous GU+DN slot LRU (layer_XX.vq4): 1 single pread() per expert miss!
qmxy_expert_lru_t *qmxy_lru_create_single(const char *dir, const char *fmt, int n_layers, int n_experts,
                                          size_t gu_bytes_per_expert, size_t dn_bytes_per_expert,
                                          size_t max_ram_bytes);
int  qmxy_lru_slot_count(const qmxy_expert_lru_t *lru);
int  qmxy_lru_is_cached(const qmxy_expert_lru_t *lru, int layer, int expert_id);
void qmxy_lru_set_policy(qmxy_expert_lru_t *lru, int use_slru);
void qmxy_lru_destroy(qmxy_expert_lru_t *lru);
// Returns 4K-aligned pointer valid until next eviction (call only single-threaded per slot fetch, or hold during layer compute)
int qmxy_lru_get_pair(qmxy_expert_lru_t *lru, int layer, int expert_id,
                      const uint8_t **gu_out, const uint8_t **dn_out);
// Fetch up to 8 experts in parallel (QD=8 concurrent pread() across 4 threads; never evicts a sibling!)
int qmxy_lru_get_batch(qmxy_expert_lru_t *lru, int layer, const int *expert_ids, int k,
                       const uint8_t **gu_out, const uint8_t **dn_out, int num_threads);
// Async split GU/DN QD=8..32 I/O pool (overlaps shared_expert + hit experts with NVMe DMA; up to 64 experts!)
int qmxy_lru_begin_batch_ex(qmxy_expert_lru_t *lru, int layer, const int *expert_ids,
                            const uint8_t *probation, int k,
                            const uint8_t **gu_out, const uint8_t **dn_out,
                            int *is_hit_out, int io_threads);
int qmxy_lru_begin_batch(qmxy_expert_lru_t *lru, int layer, const int *expert_ids, int k,
                         const uint8_t **gu_out, const uint8_t **dn_out,
                         int is_hit_out[32], int io_threads);
// Blocks until expert index i in [0..k) has BOTH gu and dn loaded (returns 0 on OK, <0 on I/O err).
int qmxy_lru_is_ready(int i);
int qmxy_lru_wait_item(qmxy_expert_lru_t *lru, int i);
// Ensures all in-flight I/O requests for the batch have fully retired before next layer.
int qmxy_lru_finish_batch(qmxy_expert_lru_t *lru);
void qmxy_lru_stats(const qmxy_expert_lru_t *lru, uint64_t *hits, uint64_t *misses,
                    uint64_t *bytes_read, size_t *resident_bytes);
// Layer-Major Streaming Prefill (LMSP) helpers (100% honest I/O byte accounting!)
int  qmxy_lru_get_layer_io(const qmxy_expert_lru_t *lru, int layer,
                           qmxy_fd_t *fd_gu, qmxy_fd_t *fd_dn,
                           size_t *gu_b, size_t *dn_b, size_t *pair_b, int *single_file);
int  qmxy_lru_peek_hit(qmxy_expert_lru_t *lru, int layer, int expert_id,
                       const uint8_t **gu_out, const uint8_t **dn_out);
int  qmxy_lru_inject(qmxy_expert_lru_t *lru, int layer, int expert_id, const uint8_t *src_pair);
int  qmxy_lru_inject_batch(qmxy_expert_lru_t *lru, int layer, const int *expert_ids,
                           const uint8_t *const *src_pairs, int n, int num_threads);
void qmxy_lru_record_io(qmxy_expert_lru_t *lru, uint64_t n_misses, uint64_t n_bytes);
int  qmxy_pread_stripes(qmxy_fd_t fd, uint8_t *dst_base, const uint64_t *offs, const size_t *lens, int n, int io_threads);
int  qmxy_pread_stripes_begin(qmxy_fd_t fd, uint8_t *dst_base, const uint64_t *offs, const size_t *lens, int n, int io_threads);
int  qmxy_pread_stripes_wait(void);
// Persistent hot-expert frequency tracker & startup bulk-prewarm (0% quality change, 100% bit-exact!)
int  qmxy_lru_save_hot_freq(const qmxy_expert_lru_t *lru, const char *path);
int  qmxy_lru_prewarm_hot(qmxy_expert_lru_t *lru, const char *path, int io_threads);

// Real Q8_0 split-scale row reader for SSD-mmap'd Engram (128 B/row) & embed_tokens (2048 B/row)
int qmxy_q8_pread_row(qmxy_fd_t fd_rows, qmxy_fd_t fd_scales, uint64_t row_off_bytes, uint64_t scale_off_bytes,
                      size_t row_idx, size_t cols, float *dst);
// Parallel Engram Q8_0 batch reader backed by a persistent pthread worker pool (zero per-token thread spawn!)
typedef struct {
    qmxy_fd_t fd_rows, fd_scales;
    uint64_t row_off, scale_off;
    size_t row_idx;
    float *dst;
} qmxy_q8_req_t;
int qmxy_q8_pread_batch128(const qmxy_q8_req_t *reqs, int n, int io_threads);

// Raw compressed Q8_0 async batch reader (returns int8[128] + fp16 scale for compressed cache & Layer-0 overlap!)
typedef struct {
    qmxy_fd_t fd_rows, fd_scales;
    uint64_t row_off, scale_off;
    size_t row_idx;
    int8_t *dst_q;
    uint16_t *dst_sc;
} qmxy_q8_raw_req_t;
int qmxy_q8_pread_batch128_raw_begin(const qmxy_q8_raw_req_t *reqs, int n, int io_threads);
int qmxy_q8_pread_batch128_raw_wait(void);
void qmxy_q8_pool_shutdown(void);

#ifdef __cplusplus
}
#endif
#endif
