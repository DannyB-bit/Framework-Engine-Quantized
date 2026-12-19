// Real startup hardware microbenchmark sweep for Qwen4-35b-a3b-Anywhere.
// Cross-platform: macOS, Linux, Android (Termux/NDK), and Windows (_WIN32 MSVC/MinGW).
// Measures:
//   1. Compute thread pool scaling on 4096x2048 Q4_256 matvec (T = 1, 2, 4, ... <= min(logical, 32))
//   2. NVMe pread() queue depth sweep (QD = 2, 4, 8, 12, 16) on real layer_00.vq4
//   3. Active GPU backend (Metal / CUDA / HIP) parity + CPU-vs-GPU race
#include "qmxy_kernels.h"
#include "qmxy_gpu.h"
#include "qmxy_f16_compat.h"
#include "qmxy_platform.h"

#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double now_ms(void) { return qmxy_now_s() * 1e3; }

typedef struct {
    qmxy_fd_t fd;
    size_t file_sz, blk_sz;
    int total_reads;
    _Atomic int next_i;
    uint8_t *bufs[32];
} nvme_ctx_t;

typedef struct { nvme_ctx_t *ctx; int tid; } nvme_arg_t;

static void *nvme_worker(void *vp) {
    nvme_arg_t *a = (nvme_arg_t *)vp;
    nvme_ctx_t *c = a->ctx;
    uint8_t *buf = c->bufs[a->tid];
    size_t n_slots = c->file_sz / c->blk_sz;
    if (n_slots == 0) return NULL;
    for (;;) {
        int idx = atomic_fetch_add(&c->next_i, 1);
        if (idx >= c->total_reads) break;
        size_t slot = ((size_t)idx * 97u + 13u) % n_slots;
        qmxy_off_t off = (qmxy_off_t)(slot * c->blk_sz);
        size_t got = 0;
        while (got < c->blk_sz) {
            int64_t r = qmxy_pread_once(c->fd, buf + got, c->blk_sz - got, off + (qmxy_off_t)got);
            if (r <= 0) break;
            got += (size_t)r;
        }
    }
    return NULL;
}

static double bench_nvme_qd(const char *path, int qd, int n_reads) {
    qmxy_fd_t fd = qmxy_open_ro(path, 1);
    if (!qmxy_fd_valid(fd)) return -1.0;
    int64_t fsz = qmxy_file_size(fd);
    if (fsz < 811008) { qmxy_close_fd(fd); return -1.0; }
    nvme_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.fd = fd;
    ctx.file_sz = (size_t)fsz;
    ctx.blk_sz = 811008;
    ctx.total_reads = n_reads;
    atomic_store(&ctx.next_i, 0);
    for (int t = 0; t < qd; t++) {
        ctx.bufs[t] = (uint8_t *)qmxy_aligned_alloc(4096, ctx.blk_sz);
        if (!ctx.bufs[t]) {
            for (int k = 0; k < t; k++) qmxy_aligned_free(ctx.bufs[k]);
            qmxy_close_fd(fd); return -1.0;
        }
    }
    qmxy_thread_t th[32];
    nvme_arg_t args[32];
    double t0 = now_ms();
    for (int t = 0; t < qd; t++) {
        args[t].ctx = &ctx; args[t].tid = t;
        qmxy_thread_create(&th[t], nvme_worker, &args[t]);
    }
    for (int t = 0; t < qd; t++) qmxy_thread_join(&th[t]);
    double dt_s = (now_ms() - t0) * 1e-3;
    for (int t = 0; t < qd; t++) qmxy_aligned_free(ctx.bufs[t]);
    qmxy_close_fd(fd);
    double mib = (double)n_reads * (double)ctx.blk_sz / 1048576.0;
    return dt_s > 0 ? mib / dt_s : -1.0;
}

int main(int argc, char **argv) {
    const char *vq4_file = NULL;
    int max_t = qmxy_nproc();
    if (max_t < 1) max_t = 2;
    if (max_t > 32) max_t = 32;
    const char *out_path = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--vq4-file") && i + 1 < argc) vq4_file = argv[++i];
        else if (!strcmp(argv[i], "--max-threads") && i + 1 < argc) { max_t = atoi(argv[++i]); if (max_t > 32) max_t = 32; if (max_t < 1) max_t = 1; }
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
    }

    const size_t R = 4096, C = 2048;
    const size_t rb = (C / 256) * QMXY_Q4_256_BYTES, wb = R * rb;
    uint8_t *W = (uint8_t *)qmxy_aligned_alloc(32, wb);
    float *x = (float *)qmxy_aligned_alloc(32, C * sizeof(float));
    float *y = (float *)qmxy_aligned_alloc(32, R * sizeof(float));
    float *y_ref = (float *)qmxy_aligned_alloc(32, R * sizeof(float));
    if (!W || !x || !y || !y_ref) {
        fprintf(stderr, "qmxy_tune: allocation failed\n");
        qmxy_aligned_free(W); qmxy_aligned_free(x); qmxy_aligned_free(y); qmxy_aligned_free(y_ref);
        return 1;
    }
    for (size_t i = 0; i < wb; i++) W[i] = (uint8_t)((i * 37 + 13) & 0xFF);
    for (size_t r = 0; r < R; r++)
        for (size_t b = 0; b < C / 256; b++) { W[r*rb + b*130 + 128] = 0x00; W[r*rb + b*130 + 129] = 0x24; }
    for (size_t i = 0; i < C; i++) x[i] = sinf((float)i * 0.013f);
    qmxy_q4_256_matvec_mt(W, R, C, x, y_ref, 1);

    int t_cands[10], nt_c = 0;
    for (int t = 1; t <= max_t && nt_c < 10; t *= 2) t_cands[nt_c++] = t;
    if (nt_c > 0 && t_cands[nt_c - 1] != max_t && nt_c < 10) t_cands[nt_c++] = max_t;
    int best_t = 1; double best_t_ms = 1e30;
    double t_ms[10] = {0};
    for (int ci = 0; ci < nt_c; ci++) {
        int t = t_cands[ci];
        qmxy_q4_256_matvec_mt(W, R, C, x, y, t);
        int iters = 16;
        double t0 = now_ms();
        for (int it = 0; it < iters; it++) qmxy_q4_256_matvec_mt(W, R, C, x, y, t);
        double dt = (now_ms() - t0) / iters;
        t_ms[ci] = dt;
        if (dt < best_t_ms) { best_t_ms = dt; best_t = t; }
    }

    int qd_cands[5] = {2, 4, 8, 12, 16};
    double qd_mib[5] = {-1, -1, -1, -1, -1};
    int best_qd = 8; double best_qd_mib = -1.0;
    if (vq4_file && qmxy_access_ro(vq4_file) == 0) {
        for (int qi = 0; qi < 5; qi++) {
            double bw = bench_nvme_qd(vq4_file, qd_cands[qi], 48);
            qd_mib[qi] = bw;
            if (bw > best_qd_mib) { best_qd_mib = bw; best_qd = qd_cands[qi]; }
        }
    }

    char gpu_name[128] = "none";
    uint64_t gpu_vram = 0;
    int gpu_avail = qmxy_gpu_available(gpu_name, sizeof(gpu_name), &gpu_vram);
    float gpu_ms = -1.0f, gpu_err = -1.0f;
    int gpu_ok = 0, use_gpu = 0;
    if (gpu_avail) {
        int rc = qmxy_gpu_bench_q4_256(R, C, 8, &gpu_ms, &gpu_err, y_ref);
        gpu_ok = (rc == 0);
        use_gpu = (gpu_ok && gpu_ms > 0.0f && gpu_ms < (float)best_t_ms);
    }
    const char *simd =
#if defined(__AVX2__) && !defined(QMXY_FORCE_SCALAR)
        "AVX2+FMA+F16C";
#elif (defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64)) && !defined(QMXY_FORCE_SCALAR)
        "ARM64-NEON";
#else
        "SCALAR-C11";
#endif

    char json[4096];
    int n = 0;
    n += snprintf(json + n, sizeof(json) - (size_t)n,
        "{\n  \"simd\": \"%s\",\n  \"best_threads\": %d,\n  \"best_thread_ms\": %.3f,\n  \"thread_sweep\": {",
        simd, best_t, best_t_ms);
    for (int ci = 0; ci < nt_c; ci++)
        n += snprintf(json + n, sizeof(json) - (size_t)n, "%s\"%d\": %.3f", ci ? ", " : "", t_cands[ci], t_ms[ci]);
    n += snprintf(json + n, sizeof(json) - (size_t)n, "},\n  \"best_qd\": %d,\n  \"best_qd_mib_s\": %.1f,\n  \"qd_sweep\": {", best_qd, best_qd_mib);
    for (int qi = 0; qi < 5; qi++)
        n += snprintf(json + n, sizeof(json) - (size_t)n, "%s\"%d\": %.1f", qi ? ", " : "", qd_cands[qi], qd_mib[qi]);
    n += snprintf(json + n, sizeof(json) - (size_t)n,
        "},\n  \"gpu_backend\": \"%s\",\n  \"gpu_name\": \"%s\",\n  \"gpu_vram_mib\": %.1f,\n  \"gpu_parity_ok\": %s,\n  \"gpu_max_err\": %.6f,\n  \"gpu_ms\": %.3f,\n  \"prefer_gpu\": %s\n}\n",
        qmxy_gpu_backend_name(), gpu_name, (double)gpu_vram / 1048576.0,
        gpu_ok ? "true" : "false", gpu_err, gpu_ms, use_gpu ? "true" : "false");
    fputs(json, stdout);
    if (out_path) {
        FILE *fp = fopen(out_path, "w");
        if (fp) { fputs(json, fp); fclose(fp); }
    }
    qmxy_aligned_free(W); qmxy_aligned_free(x); qmxy_aligned_free(y); qmxy_aligned_free(y_ref);
    return 0;
}
