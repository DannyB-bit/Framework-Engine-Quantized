// No-op GPU stub linked when Metal / CUDA / ROCm-HIP backend is not compiled in.
#include "qmxy_gpu.h"

int qmxy_gpu_available(char *name_out, size_t name_cap, uint64_t *vram_bytes) {
    (void)name_out; (void)name_cap; (void)vram_bytes;
    return 0;
}
int qmxy_gpu_init(const uint8_t *dense_base, size_t dense_sz, const float (*vq4_lut)[4]) {
    (void)dense_base; (void)dense_sz; (void)vq4_lut;
    return -1;
}
void qmxy_gpu_shutdown(void) {}
int qmxy_gpu_is_active(void) { return 0; }
void qmxy_gpu_set_active(int on) { (void)on; }
const char *qmxy_gpu_backend_name(void) { return "none"; }
int qmxy_gpu_q4_256_batch(const uint8_t *W, size_t out_rows, size_t cols, int K,
                          const float *const *x_k, float *const *y_k) {
    (void)W; (void)out_rows; (void)cols; (void)K; (void)x_k; (void)y_k;
    return -1;
}
int qmxy_gpu_q4_256_i8_batch(const uint8_t *W, size_t out_rows, size_t cols, int K,
                             const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                             float *const *y_k) {
    (void)W; (void)out_rows; (void)cols; (void)K; (void)xq_k; (void)xsc_t8; (void)xsum_t8; (void)y_k;
    return -1;
}
int qmxy_gpu_q4_256_run_raw(const uint8_t *W, size_t out_rows, size_t cols, int K,
                            const float *const *x_k, float *const *y_k) {
    (void)W; (void)out_rows; (void)cols; (void)K; (void)x_k; (void)y_k;
    return -1;
}
int qmxy_gpu_vq4_run_raw(const uint8_t *W, size_t out_rows, size_t cols, int K,
                         const float (*lut)[4], const float *const *x_k, float *const *y_k) {
    (void)W; (void)out_rows; (void)cols; (void)K; (void)lut; (void)x_k; (void)y_k;
    return -1;
}
int qmxy_gpu_bench_q4_256(size_t out_rows, size_t cols, int iters,
                          float *gpu_ms_out, float *max_err_out, const float *cpu_ref_y) {
    (void)out_rows; (void)cols; (void)iters; (void)gpu_ms_out; (void)max_err_out; (void)cpu_ref_y;
    return -1;
}
