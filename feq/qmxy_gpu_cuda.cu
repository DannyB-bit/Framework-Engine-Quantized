// Single-source NVIDIA CUDA / AMD ROCm HIP GPU backend for Qwen4-35b-a3b-Anywhere.
// Build CUDA: nvcc -O3 -shared -Xcompiler -fPIC qmxy_gpu_cuda.cu -o libqmxy_gpu.so
// Build ROCm: hipcc -O3 -DQMXY_USE_HIP -shared -fPIC qmxy_gpu_cuda.cu -o libqmxy_gpu.so
#include "qmxy_gpu_compat.h"
#include "qmxy_gpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Warp-per-row coalesced kernels: 32 lanes cooperate on every 256-weight block
// (128-byte packed payload + 2-byte FP16 scale), reducing via sub-warp shuffle
// with zero shared memory and zero __syncthreads() (safe on both NVIDIA warp32 & AMD wave64).
#define QMXY_ROWS_PER_BLK 4

__device__ __forceinline__ float warp32_sum_f32(float v) {
    v += gpuShflDown32(v, 16);
    v += gpuShflDown32(v, 8);
    v += gpuShflDown32(v, 4);
    v += gpuShflDown32(v, 2);
    v += gpuShflDown32(v, 1);
    return v;
}

__device__ __forceinline__ int32_t warp32_sum_i32(int32_t v) {
    v += gpuShflDown32(v, 16);
    v += gpuShflDown32(v, 8);
    v += gpuShflDown32(v, 4);
    v += gpuShflDown32(v, 2);
    v += gpuShflDown32(v, 1);
    return v;
}

__global__ void q4_256_batch_kernel(const uint8_t *__restrict__ W,
                                    const float *__restrict__ X,
                                    float *__restrict__ Y,
                                    int out_rows, int cols, int rb) {
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * QMXY_ROWS_PER_BLK + (threadIdx.x >> 5);
    int k    = blockIdx.y;
    if (row >= out_rows) return;
    int n_blk = cols >> 8;
    const uint8_t *rp = W + (size_t)row * rb;
    const float *xp = X + (size_t)k * cols;
    int g   = lane >> 2;            // 0..7
    int w4  = lane & 3;             // 0..3
    int off = g * 16 + w4 * 4;      // 0..124 (2-byte aligned inside 130-B block)
    int xoff_lo = g * 32 + w4 * 4;
    int xoff_hi = xoff_lo + 16;
    float acc = 0.0f;
    for (int b = 0; b < n_blk; b++) {
        const uint8_t *bp = rp + (size_t)b * 130u;
        uint32_t v0 = bp[off], v1 = bp[off + 1], v2 = bp[off + 2], v3 = bp[off + 3];
        int base = b << 8;
        float4 xl = *reinterpret_cast<const float4 *>(xp + base + xoff_lo);
        float4 xh = *reinterpret_cast<const float4 *>(xp + base + xoff_hi);
        float bs = ((float)((int)(v0 & 0x0Fu) - 8) * xl.x +
                    (float)((int)(v1 & 0x0Fu) - 8) * xl.y +
                    (float)((int)(v2 & 0x0Fu) - 8) * xl.z +
                    (float)((int)(v3 & 0x0Fu) - 8) * xl.w) +
                   ((float)((int)(v0 >> 4) - 8) * xh.x +
                    (float)((int)(v1 >> 4) - 8) * xh.y +
                    (float)((int)(v2 >> 4) - 8) * xh.z +
                    (float)((int)(v3 >> 4) - 8) * xh.w);
        float sum = warp32_sum_f32(bs);
        if (lane == 0) {
            uint16_t hb = (uint16_t)bp[128] | ((uint16_t)bp[129] << 8);
            acc += gpuHalf2Float(gpuHalfBits(hb)) * sum;
        }
    }
    if (lane == 0) Y[(size_t)k * out_rows + row] = acc;
}

__global__ void vq4_batch_kernel(const uint8_t *__restrict__ W,
                                 const float4 *__restrict__ lut,
                                 const float *__restrict__ X,
                                 float *__restrict__ Y,
                                 int out_rows, int cols, int rb) {
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * QMXY_ROWS_PER_BLK + (threadIdx.x >> 5);
    int k    = blockIdx.y;
    if (row >= out_rows) return;
    int n_blk = cols >> 8;
    const uint8_t *rp = W + (size_t)row * rb;
    const float *xp = X + (size_t)k * cols;
    int c0 = lane * 2;
    float acc = 0.0f;
    for (int b = 0; b < n_blk; b++) {
        const uint8_t *cd = rp + (size_t)b * 66u;
        uint8_t code0 = cd[c0];
        uint8_t code1 = cd[c0 + 1];
        int base = (b << 8) + c0 * 4;
        float4 l0 = lut[code0 & 0x7Fu];
        float4 l1 = lut[code1 & 0x7Fu];
        float s0 = (code0 & 0x80u) ? -1.0f : 1.0f;
        float s1 = (code1 & 0x80u) ? -1.0f : 1.0f;
        float4 x0 = *reinterpret_cast<const float4 *>(xp + base);
        float4 x1 = *reinterpret_cast<const float4 *>(xp + base + 4);
        float bs = s0 * (l0.x * x0.x + l0.y * x0.y + l0.z * x0.z + l0.w * x0.w) +
                   s1 * (l1.x * x1.x + l1.y * x1.y + l1.z * x1.z + l1.w * x1.w);
        float sum = warp32_sum_f32(bs);
        if (lane == 0) {
            uint16_t hb = (uint16_t)cd[64] | ((uint16_t)cd[65] << 8);
            acc += gpuHalf2Float(gpuHalfBits(hb)) * sum;
        }
    }
    if (lane == 0) Y[(size_t)k * out_rows + row] = acc;
}

__global__ void q4_256_i8_batch_kernel(const uint8_t *__restrict__ W,
                                       const int8_t *__restrict__ Xq,
                                       const float *__restrict__ Xsc,
                                       const int32_t *__restrict__ Xsum,
                                       float *__restrict__ Y,
                                       int out_rows, int cols, int rb) {
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * QMXY_ROWS_PER_BLK + (threadIdx.x >> 5);
    int k    = blockIdx.y;
    if (row >= out_rows) return;
    int n_blk = cols >> 8;
    const uint8_t *rp = W + (size_t)row * rb;
    const int8_t *xp = Xq + (size_t)k * cols;
    int g   = lane >> 2;
    int w4  = lane & 3;
    int off = g * 16 + w4 * 4;
    int xoff_lo = g * 32 + w4 * 4;
    int xoff_hi = xoff_lo + 16;
    float acc = 0.0f;
    for (int b = 0; b < n_blk; b++) {
        const uint8_t *bp = rp + (size_t)b * 130u;
        uint32_t pk = (uint32_t)bp[off] | ((uint32_t)bp[off + 1] << 8) |
                      ((uint32_t)bp[off + 2] << 16) | ((uint32_t)bp[off + 3] << 24);
        uint32_t lo_u = pk & 0x0F0F0F0Fu;
        uint32_t hi_u = (pk >> 4) & 0x0F0F0F0Fu;
        int base = b << 8;
        int32_t xl = *reinterpret_cast<const int32_t *>(xp + base + xoff_lo);
        int32_t xh = *reinterpret_cast<const int32_t *>(xp + base + xoff_hi);
        int32_t s = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
        s = __dp4a((int)lo_u, xl, 0);
        s = __dp4a((int)hi_u, xh, s);
#else
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            s += (int32_t)((lo_u >> (j * 8)) & 0xFFu) * (int32_t)(int8_t)((xl >> (j * 8)) & 0xFF);
            s += (int32_t)((hi_u >> (j * 8)) & 0xFFu) * (int32_t)(int8_t)((xh >> (j * 8)) & 0xFF);
        }
#endif
        int32_t blk_s = warp32_sum_i32(s);
        if (lane == 0) {
            uint16_t hb = (uint16_t)bp[128] | ((uint16_t)bp[129] << 8);
            int32_t ex = blk_s - 8 * Xsum[b * 8 + k];
            acc += gpuHalf2Float(gpuHalfBits(hb)) * Xsc[b * 8 + k] * (float)ex;
        }
    }
    if (lane == 0) Y[(size_t)k * out_rows + row] = acc;
}

static uint8_t *g_d_dense = NULL;
static float4  *g_d_lut = NULL;
static float   *g_d_x = NULL;
static int8_t  *g_d_xq = NULL;
static float   *g_d_xsc = NULL;
static int32_t *g_d_xsum = NULL;
static float   *g_d_y = NULL;
static size_t   g_x_cap = 0, g_y_cap = 0;
static const uint8_t *g_dense_base = NULL;
static size_t g_dense_sz = 0;
static int g_active = 0;

static int ensure_xy(size_t xb, size_t yb) {
    if (xb > g_x_cap) {
        if (g_d_x) gpuFree(g_d_x);
        g_x_cap = xb * 2;
        if (gpuMalloc(&g_d_x, g_x_cap) != gpuSuccess) return -1;
    }
    if (yb > g_y_cap) {
        if (g_d_y) gpuFree(g_d_y);
        g_y_cap = yb * 2;
        if (gpuMalloc(&g_d_y, g_y_cap) != gpuSuccess) return -1;
    }
    return 0;
}

extern "C" {

int qmxy_gpu_available(char *name_out, size_t name_cap, uint64_t *vram_bytes) {
    int cnt = 0;
    if (gpuGetDeviceCount(&cnt) != gpuSuccess || cnt <= 0) return 0;
    gpuDeviceProp prop;
    if (gpuGetDeviceProperties(&prop, 0) != gpuSuccess) return 0;
    if (name_out && name_cap > 0) snprintf(name_out, name_cap, "%s", prop.name);
    if (vram_bytes) *vram_bytes = (uint64_t)prop.totalGlobalMem;
    return 1;
}

const char *qmxy_gpu_backend_name(void) { return GPU_BACKEND_NAME; }
int qmxy_gpu_is_active(void) { return g_active; }
void qmxy_gpu_set_active(int on) { g_active = (on && g_d_dense != NULL) ? 1 : 0; }

int qmxy_gpu_init(const uint8_t *dense_base, size_t dense_sz, const float (*vq4_lut)[4]) {
    int cnt = 0;
    if (gpuGetDeviceCount(&cnt) != gpuSuccess || cnt <= 0) return -1;
    if (dense_base && dense_sz > 0) {
        if (gpuMalloc(&g_d_dense, dense_sz) != gpuSuccess) return -2;
        if (gpuMemcpy(g_d_dense, dense_base, dense_sz, gpuMemcpyHostToDevice) != gpuSuccess) return -3;
        g_dense_base = dense_base;
        g_dense_sz = dense_sz;
    }
    if (vq4_lut) {
        if (gpuMalloc(&g_d_lut, 128 * sizeof(float4)) != gpuSuccess) return -4;
        if (gpuMemcpy(g_d_lut, vq4_lut, 128 * sizeof(float4), gpuMemcpyHostToDevice) != gpuSuccess) return -5;
    }
    if (ensure_xy(8 * 8192 * sizeof(float), 8 * 248320 * sizeof(float)) != 0) return -6;
    return 0;
}

void qmxy_gpu_shutdown(void) {
    g_active = 0;
    if (g_d_dense) { gpuFree(g_d_dense); g_d_dense = NULL; }
    if (g_d_lut) { gpuFree(g_d_lut); g_d_lut = NULL; }
    if (g_d_x) { gpuFree(g_d_x); g_d_x = NULL; }
    if (g_d_xq) { gpuFree(g_d_xq); g_d_xq = NULL; }
    if (g_d_xsc) { gpuFree(g_d_xsc); g_d_xsc = NULL; }
    if (g_d_xsum) { gpuFree(g_d_xsum); g_d_xsum = NULL; }
    if (g_d_y) { gpuFree(g_d_y); g_d_y = NULL; }
    g_x_cap = g_y_cap = 0; g_dense_base = NULL; g_dense_sz = 0;
}

static int run_q4_dev(const uint8_t *d_W, size_t out_rows, size_t cols, int K,
                      const float *const *x_k, float *const *y_k) {
    if (!d_W || K < 1 || K > 8) return -1;
    size_t xb = (size_t)K * cols * sizeof(float);
    size_t yb = (size_t)K * out_rows * sizeof(float);
    if (ensure_xy(xb, yb) != 0) return -2;
    static float hx[8 * 8192];
    static float hy[8 * 248320];
    if (xb > sizeof(hx) || yb > sizeof(hy)) return -3;
    for (int t = 0; t < K; t++) memcpy(hx + (size_t)t * cols, x_k[t], cols * sizeof(float));
    if (gpuMemcpy(g_d_x, hx, xb, gpuMemcpyHostToDevice) != gpuSuccess) return -4;
    dim3 grid((unsigned)((out_rows + QMXY_ROWS_PER_BLK - 1) / QMXY_ROWS_PER_BLK), (unsigned)K, 1);
    int threads = QMXY_ROWS_PER_BLK * 32;
    q4_256_batch_kernel<<<grid, threads>>>(d_W, g_d_x, g_d_y, (int)out_rows, (int)cols, (int)((cols / 256) * 130));
    if (gpuGetLastError() != gpuSuccess || gpuDeviceSynchronize() != gpuSuccess) return -5;
    if (gpuMemcpy(hy, g_d_y, yb, gpuMemcpyDeviceToHost) != gpuSuccess) return -6;
    for (int t = 0; t < K; t++) memcpy(y_k[t], hy + (size_t)t * out_rows, out_rows * sizeof(float));
    return 0;
}

int qmxy_gpu_q4_256_batch(const uint8_t *W, size_t out_rows, size_t cols, int K,
                          const float *const *x_k, float *const *y_k) {
    if (!g_active || !g_d_dense || !g_dense_base) return -1;
    if (W < g_dense_base || W >= g_dense_base + g_dense_sz) return -1;
    return run_q4_dev(g_d_dense + (size_t)(W - g_dense_base), out_rows, cols, K, x_k, y_k);
}

int qmxy_gpu_q4_256_i8_batch(const uint8_t *W, size_t out_rows, size_t cols, int K,
                             const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                             float *const *y_k) {
    if (!g_active || !g_d_dense || !g_dense_base || K < 1 || K > 8) return -1;
    if (W < g_dense_base || W >= g_dense_base + g_dense_sz) return -1;
    size_t n_blk = cols / 256;
    if (cols > 8192 || n_blk > 32) return -1;
    size_t yb = (size_t)K * out_rows * sizeof(float);
    if (ensure_xy(8 * 8192 * sizeof(float), yb) != 0) return -2;
    if (!g_d_xq && gpuMalloc(&g_d_xq, 8 * 8192) != gpuSuccess) return -2;
    if (!g_d_xsc && gpuMalloc(&g_d_xsc, 32 * 8 * sizeof(float)) != gpuSuccess) return -2;
    if (!g_d_xsum && gpuMalloc(&g_d_xsum, 32 * 8 * sizeof(int32_t)) != gpuSuccess) return -2;
    static int8_t hxq[8 * 8192];
    static float hy[8 * 248320];
    if (yb > sizeof(hy)) return -3;
    for (int t = 0; t < K; t++) memcpy(hxq + (size_t)t * cols, xq_k[t], cols);
    if (gpuMemcpy(g_d_xq, hxq, (size_t)K * cols, gpuMemcpyHostToDevice) != gpuSuccess) return -4;
    if (gpuMemcpy(g_d_xsc, xsc_t8, n_blk * 8 * sizeof(float), gpuMemcpyHostToDevice) != gpuSuccess) return -4;
    if (gpuMemcpy(g_d_xsum, xsum_t8, n_blk * 8 * sizeof(int32_t), gpuMemcpyHostToDevice) != gpuSuccess) return -4;
    dim3 grid((unsigned)((out_rows + QMXY_ROWS_PER_BLK - 1) / QMXY_ROWS_PER_BLK), (unsigned)K, 1);
    int threads = QMXY_ROWS_PER_BLK * 32;
    q4_256_i8_batch_kernel<<<grid, threads>>>(g_d_dense + (size_t)(W - g_dense_base),
                                              g_d_xq, g_d_xsc, g_d_xsum, g_d_y,
                                              (int)out_rows, (int)cols, (int)(n_blk * 130));
    if (gpuGetLastError() != gpuSuccess || gpuDeviceSynchronize() != gpuSuccess) return -5;
    if (gpuMemcpy(hy, g_d_y, yb, gpuMemcpyDeviceToHost) != gpuSuccess) return -6;
    for (int t = 0; t < K; t++) memcpy(y_k[t], hy + (size_t)t * out_rows, out_rows * sizeof(float));
    return 0;
}

int qmxy_gpu_q4_256_run_raw(const uint8_t *W, size_t out_rows, size_t cols, int K,
                            const float *const *x_k, float *const *y_k) {
    size_t wb = out_rows * (cols / 256) * 130;
    uint8_t *d_W = NULL;
    if (gpuMalloc(&d_W, wb) != gpuSuccess) return -1;
    gpuMemcpy(d_W, W, wb, gpuMemcpyHostToDevice);
    int rc = run_q4_dev(d_W, out_rows, cols, K, x_k, y_k);
    gpuFree(d_W);
    return rc;
}

int qmxy_gpu_vq4_run_raw(const uint8_t *W, size_t out_rows, size_t cols, int K,
                         const float (*lut)[4], const float *const *x_k, float *const *y_k) {
    if (K < 1 || K > 8) return -1;
    size_t wb = out_rows * (cols / 256) * 66;
    size_t xb = (size_t)K * cols * sizeof(float);
    size_t yb = (size_t)K * out_rows * sizeof(float);
    uint8_t *d_W = NULL; float4 *d_l = NULL;
    if (gpuMalloc(&d_W, wb) != gpuSuccess) return -1;
    if (gpuMalloc(&d_l, 128 * sizeof(float4)) != gpuSuccess) { gpuFree(d_W); return -2; }
    if (ensure_xy(xb, yb) != 0) { gpuFree(d_W); gpuFree(d_l); return -3; }
    gpuMemcpy(d_W, W, wb, gpuMemcpyHostToDevice);
    gpuMemcpy(d_l, lut, 128 * sizeof(float4), gpuMemcpyHostToDevice);
    float *hx = (float *)malloc(xb), *hy = (float *)malloc(yb);
    for (int t = 0; t < K; t++) memcpy(hx + (size_t)t * cols, x_k[t], cols * sizeof(float));
    gpuMemcpy(g_d_x, hx, xb, gpuMemcpyHostToDevice);
    dim3 grid((unsigned)((out_rows + QMXY_ROWS_PER_BLK - 1) / QMXY_ROWS_PER_BLK), (unsigned)K, 1);
    int threads = QMXY_ROWS_PER_BLK * 32;
    vq4_batch_kernel<<<grid, threads>>>(d_W, d_l, g_d_x, g_d_y, (int)out_rows, (int)cols, (int)((cols / 256) * 66));
    gpuDeviceSynchronize();
    gpuMemcpy(hy, g_d_y, yb, gpuMemcpyDeviceToHost);
    for (int t = 0; t < K; t++) memcpy(y_k[t], hy + (size_t)t * out_rows, out_rows * sizeof(float));
    free(hx); free(hy); gpuFree(d_W); gpuFree(d_l);
    return 0;
}

int qmxy_gpu_bench_q4_256(size_t out_rows, size_t cols, int iters,
                          float *gpu_ms_out, float *max_err_out, const float *cpu_ref_y) {
    size_t rb = (cols / 256) * 130, wb = out_rows * rb;
    uint8_t *W = (uint8_t *)malloc(wb);
    float *x = (float *)malloc(cols * sizeof(float));
    float *y = (float *)malloc(out_rows * sizeof(float));
    for (size_t i = 0; i < wb; i++) W[i] = (uint8_t)((i * 37 + 13) & 0xFF);
    for (size_t r = 0; r < out_rows; r++)
        for (size_t b = 0; b < cols / 256; b++) { W[r*rb + b*130 + 128] = 0x00; W[r*rb + b*130 + 129] = 0x24; }
    for (size_t i = 0; i < cols; i++) x[i] = sinf((float)i * 0.013f);
    uint8_t *d_W = NULL;
    if (gpuMalloc(&d_W, wb) != gpuSuccess || ensure_xy(cols * sizeof(float), out_rows * sizeof(float)) != 0) {
        free(W); free(x); free(y); return -1;
    }
    gpuMemcpy(d_W, W, wb, gpuMemcpyHostToDevice);
    gpuMemcpy(g_d_x, x, cols * sizeof(float), gpuMemcpyHostToDevice);
    dim3 grid((unsigned)((out_rows + QMXY_ROWS_PER_BLK - 1) / QMXY_ROWS_PER_BLK), 1, 1);
    int threads = QMXY_ROWS_PER_BLK * 32;
    q4_256_batch_kernel<<<grid, threads>>>(d_W, g_d_x, g_d_y, (int)out_rows, (int)cols, (int)rb);
    gpuDeviceSynchronize();
    gpuEvent_t e0, e1; gpuEventCreate(&e0); gpuEventCreate(&e1);
    gpuEventRecord(e0);
    for (int it = 0; it < iters; it++)
        q4_256_batch_kernel<<<grid, threads>>>(d_W, g_d_x, g_d_y, (int)out_rows, (int)cols, (int)rb);
    gpuEventRecord(e1); gpuEventSynchronize(e1);
    float ms = 0.0f; gpuEventElapsedTime(&ms, e0, e1);
    gpuEventDestroy(e0); gpuEventDestroy(e1);
    gpuMemcpy(y, g_d_y, out_rows * sizeof(float), gpuMemcpyDeviceToHost);
    float me = 0.0f;
    if (cpu_ref_y) {
        for (size_t r = 0; r < out_rows; r++) {
            float e = fabsf(y[r] - cpu_ref_y[r]);
            if (e > me) me = e;
        }
    }
    if (gpu_ms_out) *gpu_ms_out = ms / (iters > 0 ? iters : 1);
    if (max_err_out) *max_err_out = me;
    gpuFree(d_W); free(W); free(x); free(y);
    return (me <= 0.05f) ? 0 : -2;
}

} // extern "C"
