// Runtime-compiled Metal GPU backend for macOS (Apple Silicon unified memory + Intel GPUs).
// Compiles MSL shaders via [MTLDevice newLibraryWithSource:] — works with Xcode CLT (no xcrun metal required!).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "qmxy_gpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static NSString *const kQmxyMSL = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"kernel void q4_256_batch_matvec(\n"
"    device const uchar *W       [[buffer(0)]],\n"
"    device const float *X       [[buffer(1)]],\n"
"    device float       *Y       [[buffer(2)]],\n"
"    constant uint4     &params  [[buffer(3)]], // x=out_rows, y=cols, z=K, w=row_bytes\n"
"    uint2 gid  [[threadgroup_position_in_grid]],\n"
"    uint2 tid2 [[thread_position_in_threadgroup]],\n"
"    uint2 tgs2 [[threads_per_threadgroup]]) {\n"
"    uint tid = tid2.x, tgs = tgs2.x;\n"
"    uint row = gid.x;\n"
"    uint k   = gid.y;\n"
"    uint out_rows = params.x, cols = params.y, rb = params.w;\n"
"    if (row >= out_rows) return;\n"
"    uint n_blk = cols >> 8;\n"
"    device const uchar *rp = W + (size_t)row * rb;\n"
"    device const float *xp = X + (size_t)k * cols;\n"
"    float acc = 0.0f;\n"
"    for (uint b = tid; b < n_blk; b += tgs) {\n"
"        device const uchar *bp = rp + (size_t)b * 130u;\n"
"        ushort hb = (ushort)bp[128] | ((ushort)bp[129] << 8);\n"
"        float sc = float(as_type<half>(hb));\n"
"        float bs = 0.0f;\n"
"        uint base = b << 8;\n"
"        for (uint g = 0; g < 8u; g++) {\n"
"            device const uchar *pk = bp + g * 16u;\n"
"            uint xo = base + g * 32u;\n"
"            for (uint j = 0; j < 16u; j++) {\n"
"                uchar v = pk[j];\n"
"                bs += float(int(v & 0x0Fu) - 8) * xp[xo + j];\n"
"                bs += float(int(v >> 4)    - 8) * xp[xo + 16u + j];\n"
"            }\n"
"        }\n"
"        acc += sc * bs;\n"
"    }\n"
"    threadgroup float smem[256];\n"
"    smem[tid] = acc;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint s = tgs >> 1; s > 0; s >>= 1) {\n"
"        if (tid < s) smem[tid] += smem[tid + s];\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    if (tid == 0) Y[(size_t)k * out_rows + row] = smem[0];\n"
"}\n"
"kernel void q4_256_i8_batch_matvec(\n"
"    device const uchar *W      [[buffer(0)]],\n"
"    device const char  *Xq     [[buffer(1)]],\n"
"    device const float *Xsc    [[buffer(2)]],\n"
"    device const int   *Xsum   [[buffer(3)]],\n"
"    device float       *Y      [[buffer(4)]],\n"
"    constant uint4     &params [[buffer(5)]],\n"
"    uint2 gid  [[threadgroup_position_in_grid]],\n"
"    uint2 tid2 [[thread_position_in_threadgroup]],\n"
"    uint2 tgs2 [[threads_per_threadgroup]]) {\n"
"    uint tid = tid2.x, tgs = tgs2.x;\n"
"    uint row = gid.x, k = gid.y;\n"
"    uint out_rows = params.x, cols = params.y, rb = params.w;\n"
"    if (row >= out_rows) return;\n"
"    uint n_blk = cols >> 8;\n"
"    device const uchar *rp = W + (size_t)row * rb;\n"
"    device const char  *xp = Xq + (size_t)k * cols;\n"
"    float acc = 0.0f;\n"
"    for (uint b = tid; b < n_blk; b += tgs) {\n"
"        device const uchar *bp = rp + (size_t)b * 130u;\n"
"        ushort hb = (ushort)bp[128] | ((ushort)bp[129] << 8);\n"
"        float sc = float(as_type<half>(hb));\n"
"        int s = 0;\n"
"        uint base = b << 8;\n"
"        for (uint g = 0; g < 8u; g++) {\n"
"            device const uchar *pk = bp + g * 16u;\n"
"            uint xo = base + g * 32u;\n"
"            for (uint j = 0; j < 16u; j++) {\n"
"                uchar v = pk[j];\n"
"                s += int(v & 0x0Fu) * int(xp[xo + j]);\n"
"                s += int(v >> 4)    * int(xp[xo + 16u + j]);\n"
"            }\n"
"        }\n"
"        int exact = s - 8 * Xsum[b * 8u + k];\n"
"        acc += sc * Xsc[b * 8u + k] * float(exact);\n"
"    }\n"
"    threadgroup float smem[256];\n"
"    smem[tid] = acc;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint s = tgs >> 1; s > 0; s >>= 1) {\n"
"        if (tid < s) smem[tid] += smem[tid + s];\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    if (tid == 0) Y[(size_t)k * out_rows + row] = smem[0];\n"
"}\n"
"kernel void vq4_batch_matvec(\n"
"    device const uchar  *W      [[buffer(0)]],\n"
"    device const float4 *lut    [[buffer(1)]],\n"
"    device const float  *X      [[buffer(2)]],\n"
"    device float        *Y      [[buffer(3)]],\n"
"    constant uint4      &params [[buffer(4)]],\n"
"    uint2 gid  [[threadgroup_position_in_grid]],\n"
"    uint2 tid2 [[thread_position_in_threadgroup]],\n"
"    uint2 tgs2 [[threads_per_threadgroup]]) {\n"
"    uint tid = tid2.x, tgs = tgs2.x;\n"
"    uint row = gid.x, k = gid.y;\n"
"    uint out_rows = params.x, cols = params.y, rb = params.w;\n"
"    if (row >= out_rows) return;\n"
"    uint n_blk = cols >> 8;\n"
"    device const uchar *rp = W + (size_t)row * rb;\n"
"    device const float *xp = X + (size_t)k * cols;\n"
"    float acc = 0.0f;\n"
"    for (uint b = tid; b < n_blk; b += tgs) {\n"
"        device const uchar *cd = rp + (size_t)b * 66u;\n"
"        ushort hb = (ushort)cd[64] | ((ushort)cd[65] << 8);\n"
"        float sc = float(as_type<half>(hb));\n"
"        float bs = 0.0f;\n"
"        uint base = b << 8;\n"
"        for (uint c = 0; c < 64u; c++) {\n"
"            uchar code = cd[c];\n"
"            float4 lv = lut[code & 0x7Fu];\n"
"            float sgn = (code & 0x80u) ? -1.0f : 1.0f;\n"
"            uint xo = base + c * 4u;\n"
"            bs += sgn * (lv.x*xp[xo] + lv.y*xp[xo+1] + lv.z*xp[xo+2] + lv.w*xp[xo+3]);\n"
"        }\n"
"        acc += sc * bs;\n"
"    }\n"
"    threadgroup float smem[256];\n"
"    smem[tid] = acc;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint s = tgs >> 1; s > 0; s >>= 1) {\n"
"        if (tid < s) smem[tid] += smem[tid + s];\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    if (tid == 0) Y[(size_t)k * out_rows + row] = smem[0];\n"
"}\n";

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_q = nil;
static id<MTLComputePipelineState> g_pso_q4 = nil;
static id<MTLComputePipelineState> g_pso_q4_i8 = nil;
static id<MTLComputePipelineState> g_pso_vq4 = nil;
static id<MTLBuffer> g_dense_buf = nil;
static id<MTLBuffer> g_lut_buf = nil;
static id<MTLBuffer> g_x_buf = nil;
static id<MTLBuffer> g_xq_buf = nil;
static id<MTLBuffer> g_xsc_buf = nil;
static id<MTLBuffer> g_xsum_buf = nil;
static id<MTLBuffer> g_y_buf = nil;
static const uint8_t *g_dense_base = NULL;
static size_t g_dense_sz = 0;
static int g_active = 0;
static size_t g_x_cap = 0, g_y_cap = 0;

static id<MTLDevice> pick_metal_device(void) {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    if (d) return d;
    NSArray<id<MTLDevice>> *all = MTLCopyAllDevices();
    id<MTLDevice> best = nil;
    uint64_t best_ws = 0;
    for (id<MTLDevice> cand in all) {
        if (!best) { best = cand; best_ws = [cand recommendedMaxWorkingSetSize]; continue; }
        BOOL cand_hp = ![cand isLowPower], best_hp = ![best isLowPower];
        uint64_t cws = [cand recommendedMaxWorkingSetSize];
        if ((cand_hp && !best_hp) || (cand_hp == best_hp && cws > best_ws)) {
            best = cand; best_ws = cws;
        }
    }
    return best;
}

static int ensure_device(void) {
    if (g_dev && g_pso_q4 && g_pso_vq4) return 0;
    @autoreleasepool {
        g_dev = pick_metal_device();
        if (!g_dev) return -1;
        g_q = [g_dev newCommandQueue];
        if (!g_q) return -2;
        NSError *err = nil;
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:kQmxyMSL options:nil error:&err];
        if (!lib) {
            if (err) fprintf(stderr, "[metal] compile error: %s\n", [[err localizedDescription] UTF8String]);
            return -3;
        }
        id<MTLFunction> fq4 = [lib newFunctionWithName:@"q4_256_batch_matvec"];
        id<MTLFunction> fq4i = [lib newFunctionWithName:@"q4_256_i8_batch_matvec"];
        id<MTLFunction> fvq = [lib newFunctionWithName:@"vq4_batch_matvec"];
        if (!fq4 || !fq4i || !fvq) return -4;
        g_pso_q4 = [g_dev newComputePipelineStateWithFunction:fq4 error:&err];
        g_pso_q4_i8 = [g_dev newComputePipelineStateWithFunction:fq4i error:&err];
        g_pso_vq4 = [g_dev newComputePipelineStateWithFunction:fvq error:&err];
        if (!g_pso_q4 || !g_pso_q4_i8 || !g_pso_vq4) return -5;
    }
    return 0;
}

static void ensure_xy(size_t x_bytes, size_t y_bytes) {
    if (x_bytes > g_x_cap) {
        g_x_cap = x_bytes * 2;
        g_x_buf = [g_dev newBufferWithLength:g_x_cap options:MTLResourceStorageModeShared];
    }
    if (y_bytes > g_y_cap) {
        g_y_cap = y_bytes * 2;
        g_y_buf = [g_dev newBufferWithLength:g_y_cap options:MTLResourceStorageModeShared];
    }
    if (!g_xq_buf) g_xq_buf = [g_dev newBufferWithLength:8 * 8192 options:MTLResourceStorageModeShared];
    if (!g_xsc_buf) g_xsc_buf = [g_dev newBufferWithLength:32 * 8 * sizeof(float) options:MTLResourceStorageModeShared];
    if (!g_xsum_buf) g_xsum_buf = [g_dev newBufferWithLength:32 * 8 * sizeof(int32_t) options:MTLResourceStorageModeShared];
}

int qmxy_gpu_available(char *name_out, size_t name_cap, uint64_t *vram_bytes) {
    @autoreleasepool {
        id<MTLDevice> d = g_dev ? g_dev : pick_metal_device();
        if (!d) return 0;
        if (name_out && name_cap > 0) snprintf(name_out, name_cap, "%s", [[d name] UTF8String]);
        if (vram_bytes) *vram_bytes = (uint64_t)[d recommendedMaxWorkingSetSize];
        return 1;
    }
}

const char *qmxy_gpu_backend_name(void) { return "Metal"; }
int qmxy_gpu_is_active(void) { return g_active; }
void qmxy_gpu_set_active(int on) { g_active = (on && g_pso_q4 != nil) ? 1 : 0; }

int qmxy_gpu_init(const uint8_t *dense_base, size_t dense_sz, const float (*vq4_lut)[4]) {
    if (ensure_device() != 0) return -1;
    @autoreleasepool {
        g_dense_base = dense_base;
        g_dense_sz = dense_sz;
        if (dense_base && dense_sz > 0) {
            // Try zero-copy shared buffer on unified memory; fall back to copy if unaligned for Metal.
            g_dense_buf = [g_dev newBufferWithBytesNoCopy:(void *)dense_base length:dense_sz
                                                  options:MTLResourceStorageModeShared deallocator:nil];
            if (!g_dense_buf) {
                g_dense_buf = [g_dev newBufferWithBytes:dense_base length:dense_sz options:MTLResourceStorageModeShared];
            }
        }
        if (vq4_lut) {
            g_lut_buf = [g_dev newBufferWithBytes:vq4_lut length:128 * 4 * sizeof(float) options:MTLResourceStorageModeShared];
        }
        ensure_xy(8 * 8192 * sizeof(float), 8 * 248320 * sizeof(float));
    }
    return 0;
}

void qmxy_gpu_shutdown(void) {
    g_active = 0;
    g_dense_buf = nil; g_lut_buf = nil; g_x_buf = nil; g_xq_buf = nil; g_xsc_buf = nil; g_xsum_buf = nil; g_y_buf = nil;
    g_pso_q4 = nil; g_pso_q4_i8 = nil; g_pso_vq4 = nil; g_q = nil; g_dev = nil;
    g_dense_base = NULL; g_dense_sz = 0; g_x_cap = 0; g_y_cap = 0;
}

static int dispatch_q4(id<MTLBuffer> wbuf, size_t woff, size_t out_rows, size_t cols, int K,
                       const float *const *x_k, float *const *y_k) {
    if (!wbuf || K < 1 || K > 8) return -1;
    @autoreleasepool {
        size_t xb = (size_t)K * cols * sizeof(float);
        size_t yb = (size_t)K * out_rows * sizeof(float);
        ensure_xy(xb, yb);
        float *xd = (float *)[g_x_buf contents];
        for (int t = 0; t < K; t++) memcpy(xd + (size_t)t * cols, x_k[t], cols * sizeof(float));
        uint32_t params[4] = { (uint32_t)out_rows, (uint32_t)cols, (uint32_t)K, (uint32_t)((cols / 256) * 130) };
        id<MTLCommandBuffer> cb = [g_q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_pso_q4];
        [enc setBuffer:wbuf offset:woff atIndex:0];
        [enc setBuffer:g_x_buf offset:0 atIndex:1];
        [enc setBuffer:g_y_buf offset:0 atIndex:2];
        [enc setBytes:params length:sizeof(params) atIndex:3];
        uint32_t tgs = (cols / 256 >= 16) ? 16u : 8u;
        [enc dispatchThreadgroups:MTLSizeMake(out_rows, (NSUInteger)K, 1)
            threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -2;
        const float *yd = (const float *)[g_y_buf contents];
        for (int t = 0; t < K; t++) memcpy(y_k[t], yd + (size_t)t * out_rows, out_rows * sizeof(float));
    }
    return 0;
}

int qmxy_gpu_q4_256_batch(const uint8_t *W, size_t out_rows, size_t cols, int K,
                          const float *const *x_k, float *const *y_k) {
    if (!g_active || !g_dense_buf || !g_dense_base) return -1;
    if (W < g_dense_base || W >= g_dense_base + g_dense_sz) return -1;
    return dispatch_q4(g_dense_buf, (size_t)(W - g_dense_base), out_rows, cols, K, x_k, y_k);
}

int qmxy_gpu_q4_256_i8_batch(const uint8_t *W, size_t out_rows, size_t cols, int K,
                             const int8_t *const *xq_k, const float *xsc_t8, const int32_t *xsum_t8,
                             float *const *y_k) {
    if (!g_active || !g_dense_buf || !g_dense_base || !g_pso_q4_i8 || K < 1 || K > 8) return -1;
    if (W < g_dense_base || W >= g_dense_base + g_dense_sz) return -1;
    size_t n_blk = cols / 256;
    if (cols > 8192 || n_blk > 32) return -1;
    @autoreleasepool {
        size_t yb = (size_t)K * out_rows * sizeof(float);
        ensure_xy(8 * 8192 * sizeof(float), yb);
        int8_t *xqd = (int8_t *)[g_xq_buf contents];
        for (int t = 0; t < K; t++) memcpy(xqd + (size_t)t * cols, xq_k[t], cols);
        memcpy([g_xsc_buf contents], xsc_t8, n_blk * 8 * sizeof(float));
        memcpy([g_xsum_buf contents], xsum_t8, n_blk * 8 * sizeof(int32_t));
        uint32_t params[4] = { (uint32_t)out_rows, (uint32_t)cols, (uint32_t)K, (uint32_t)(n_blk * 130) };
        id<MTLCommandBuffer> cb = [g_q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_pso_q4_i8];
        [enc setBuffer:g_dense_buf offset:(size_t)(W - g_dense_base) atIndex:0];
        [enc setBuffer:g_xq_buf offset:0 atIndex:1];
        [enc setBuffer:g_xsc_buf offset:0 atIndex:2];
        [enc setBuffer:g_xsum_buf offset:0 atIndex:3];
        [enc setBuffer:g_y_buf offset:0 atIndex:4];
        [enc setBytes:params length:sizeof(params) atIndex:5];
        uint32_t tgs = (n_blk >= 16) ? 16u : 8u;
        [enc dispatchThreadgroups:MTLSizeMake(out_rows, (NSUInteger)K, 1)
            threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -2;
        const float *yd = (const float *)[g_y_buf contents];
        for (int t = 0; t < K; t++) memcpy(y_k[t], yd + (size_t)t * out_rows, out_rows * sizeof(float));
    }
    return 0;
}

int qmxy_gpu_q4_256_run_raw(const uint8_t *W, size_t out_rows, size_t cols, int K,
                            const float *const *x_k, float *const *y_k) {
    if (ensure_device() != 0) return -1;
    size_t wb = out_rows * (cols / 256) * 130;
    id<MTLBuffer> wbuf = [g_dev newBufferWithBytes:W length:wb options:MTLResourceStorageModeShared];
    if (!wbuf) return -2;
    return dispatch_q4(wbuf, 0, out_rows, cols, K, x_k, y_k);
}

int qmxy_gpu_vq4_run_raw(const uint8_t *W, size_t out_rows, size_t cols, int K,
                         const float (*lut)[4], const float *const *x_k, float *const *y_k) {
    if (ensure_device() != 0 || K < 1 || K > 8) return -1;
    @autoreleasepool {
        size_t wb = out_rows * (cols / 256) * 66;
        id<MTLBuffer> wbuf = [g_dev newBufferWithBytes:W length:wb options:MTLResourceStorageModeShared];
        id<MTLBuffer> lbuf = [g_dev newBufferWithBytes:lut length:128 * 4 * sizeof(float) options:MTLResourceStorageModeShared];
        size_t xb = (size_t)K * cols * sizeof(float);
        size_t yb = (size_t)K * out_rows * sizeof(float);
        ensure_xy(xb, yb);
        float *xd = (float *)[g_x_buf contents];
        for (int t = 0; t < K; t++) memcpy(xd + (size_t)t * cols, x_k[t], cols * sizeof(float));
        uint32_t params[4] = { (uint32_t)out_rows, (uint32_t)cols, (uint32_t)K, (uint32_t)((cols / 256) * 66) };
        id<MTLCommandBuffer> cb = [g_q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_pso_vq4];
        [enc setBuffer:wbuf offset:0 atIndex:0];
        [enc setBuffer:lbuf offset:0 atIndex:1];
        [enc setBuffer:g_x_buf offset:0 atIndex:2];
        [enc setBuffer:g_y_buf offset:0 atIndex:3];
        [enc setBytes:params length:sizeof(params) atIndex:4];
        uint32_t tgs = (cols / 256 >= 16) ? 16u : 8u;
        [enc dispatchThreadgroups:MTLSizeMake(out_rows, (NSUInteger)K, 1)
            threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -2;
        const float *yd = (const float *)[g_y_buf contents];
        for (int t = 0; t < K; t++) memcpy(y_k[t], yd + (size_t)t * out_rows, out_rows * sizeof(float));
    }
    return 0;
}

int qmxy_gpu_bench_q4_256(size_t out_rows, size_t cols, int iters,
                          float *gpu_ms_out, float *max_err_out, const float *cpu_ref_y) {
    if (ensure_device() != 0) return -1;
    size_t rb = (cols / 256) * 130, wb = out_rows * rb;
    uint8_t *W = (uint8_t *)malloc(wb);
    float *x = (float *)malloc(cols * sizeof(float));
    float *y = (float *)malloc(out_rows * sizeof(float));
    if (!W || !x || !y) { free(W); free(x); free(y); return -2; }
    for (size_t i = 0; i < wb; i++) W[i] = (uint8_t)((i * 37 + 13) & 0xFF);
    for (size_t r = 0; r < out_rows; r++)
        for (size_t b = 0; b < cols / 256; b++) { W[r*rb + b*130 + 128] = 0x00; W[r*rb + b*130 + 129] = 0x24; }
    for (size_t i = 0; i < cols; i++) x[i] = sinf((float)i * 0.013f);
    id<MTLBuffer> wbuf = [g_dev newBufferWithBytes:W length:wb options:MTLResourceStorageModeShared];
    const float *xk[1] = { x }; float *yk[1] = { y };
    // Warmup
    if (dispatch_q4(wbuf, 0, out_rows, cols, 1, xk, yk) != 0) { free(W); free(x); free(y); return -3; }
    double t0 = CFAbsoluteTimeGetCurrent();
    for (int it = 0; it < iters; it++) dispatch_q4(wbuf, 0, out_rows, cols, 1, xk, yk);
    double dt_ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0 / (iters > 0 ? iters : 1);
    float me = 0.0f;
    if (cpu_ref_y) {
        for (size_t r = 0; r < out_rows; r++) {
            float e = fabsf(y[r] - cpu_ref_y[r]);
            if (e > me) me = e;
        }
    }
    if (gpu_ms_out) *gpu_ms_out = (float)dt_ms;
    if (max_err_out) *max_err_out = me;
    free(W); free(x); free(y);
    return (me <= 0.05f) ? 0 : -4;
}
