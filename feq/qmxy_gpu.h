#ifndef QMXY_GPU_H
#define QMXY_GPU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Unified optional GPU offload API (Metal on macOS, CUDA on NVIDIA, HIP on AMD ROCm).
// All functions are safe no-op stubs when no GPU backend is compiled in.
int         qmxy_gpu_available(char *name_out, size_t name_cap, uint64_t *vram_bytes);
int         qmxy_gpu_init(const uint8_t *dense_base, size_t dense_sz, const float (*vq4_lut)[4]);
void        qmxy_gpu_shutdown(void);
int         qmxy_gpu_is_active(void);
void        qmxy_gpu_set_active(int on);
const char *qmxy_gpu_backend_name(void);

// Returns 0 if executed on GPU, non-zero to fall back cleanly to CPU.
// W must lie inside [dense_base, dense_base + dense_sz) for zero-copy / resident VRAM lookup.
int qmxy_gpu_q4_256_batch(const uint8_t *W, size_t out_rows, size_t cols, int K,
                          const float *const *x_k, float *const *y_k);

// Fast int8-quantized batch matvec (4x less host->GPU bandwidth; matches CPU maddubs exact rounding!).
int qmxy_gpu_q4_256_i8_batch(const uint8_t *W, size_t out_rows, size_t cols, int K,
                             const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                             float *const *y_k);

// Optional arbitrary-buffer VQ4/Q4_256 execution used by self-test & startup tuner.
int qmxy_gpu_q4_256_run_raw(const uint8_t *W, size_t out_rows, size_t cols, int K,
                            const float *const *x_k, float *const *y_k);
int qmxy_gpu_vq4_run_raw(const uint8_t *W, size_t out_rows, size_t cols, int K,
                         const float (*lut)[4], const float *const *x_k, float *const *y_k);

// Runs parity + speed race against CPU caller-provided references.
// Returns 0 if GPU passed sanity check (max_err <= 0.05 for VQ4 / <= 0.02 for Q4_256).
int qmxy_gpu_bench_q4_256(size_t out_rows, size_t cols, int iters,
                          float *gpu_ms_out, float *max_err_out, const float *cpu_ref_y);

#ifdef __cplusplus
}
#endif

#endif
