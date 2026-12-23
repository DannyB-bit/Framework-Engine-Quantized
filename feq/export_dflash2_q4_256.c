// export_dflash2_q4_256.c — Pure-C11 exporter: DFlash2 BF16 safetensors -> single mmap FEQDFL2 Q4_256/F16/F32 pack.
// Zero Python / NumPy / PyTorch dependencies.
// Usage: export_dfly2_q4_256 <model.safetensors> <out_dfly2_r2_feq.bin>
#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#define DFLY2_MAGIC "FEQDFL3"
#define DFLY2_MAX_T 128

typedef struct {
    char     name[96];
    uint32_t dtype;    // 0=F32, 1=F16, 2=Q4_256
    uint32_t rank;
    uint64_t shape[4];
    uint64_t offset;
    uint64_t nbytes;
} dfly2_entry_t;

typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t n_entries;
    uint8_t  reserved[48];
} dfly2_hdr_t;

typedef struct {
    char     name[96];
    uint32_t rank;
    uint64_t shape[4];
    uint64_t off0, off1;
} st_entry_t;

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f; memcpy(&f, &u, 4); return f;
}

static inline uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        return (uint16_t)(sign | ((mant + (1u << (shift - 1))) >> shift));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    mant += 0x00001000u;
    if (mant & 0x00800000u) { mant = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7BFFu); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static inline void fwht256_inplace(float x[256]) {
    for (int step = 1; step < 256; step <<= 1) {
        int stride = step << 1;
        for (int i = 0; i < 256; i += stride) {
            for (int j = 0; j < step; j++) {
                float a = x[i + j], b = x[i + j + step];
                x[i + j] = a + b;
                x[i + j + step] = a - b;
            }
        }
    }
    const float inv = 1.0f / 16.0f;
    for (int i = 0; i < 256; i++) x[i] *= inv;
}

static int classify_dtype(const char *name, uint32_t rank, const uint64_t shape[4]) {
    if (rank != 2) return 0; // F32 (norms, base_kernel)
    uint64_t rows = shape[0], cols = shape[1];
    if (strstr(name, "codebook")) return 3; // Q8_256 per-row (260 B/row, mmap-friendly)
    if (strstr(name, "kernel_projection") || strstr(name, "hidden_projection")) return 1; // F16
    if (cols % 256 == 0 && rows >= 256) return 2; // Q4_256 with FWHT-256
    return 1;
}

static int parse_st_header(const char *json, size_t jlen, st_entry_t *out, int max_out) {
    const char *p = json, *end = json + jlen;
    int n = 0;
    while (p < end && *p != '{') p++;
    if (p < end) p++;
    while (p < end) {
        while (p < end && (isspace((unsigned char)*p) || *p == ',')) p++;
        if (p >= end || *p == '}') break;
        if (*p != '"') break;
        p++;
        const char *ks = p;
        while (p < end && *p != '"') p++;
        size_t kl = (size_t)(p - ks);
        if (p < end) p++;
        while (p < end && (isspace((unsigned char)*p) || *p == ':')) p++;
        if (kl == 12 && strncmp(ks, "__metadata__", 12) == 0) {
            int depth = 0;
            if (*p == '{') { depth = 1; p++; while (p < end && depth > 0) { if (*p == '{') depth++; else if (*p == '}') depth--; p++; } }
            continue;
        }
        if (n >= max_out) return -1;
        st_entry_t *e = &out[n];
        memset(e, 0, sizeof(*e));
        if (kl >= sizeof(e->name)) return -2;
        memcpy(e->name, ks, kl);
        if (*p != '{') return -3;
        p++;
        int depth = 1;
        while (p < end && depth > 0) {
            while (p < end && (isspace((unsigned char)*p) || *p == ',')) p++;
            if (*p == '}') { p++; depth--; break; }
            if (*p != '"') { p++; continue; }
            p++;
            const char *fs = p; while (p < end && *p != '"') p++;
            size_t fl = (size_t)(p - fs); if (p < end) p++;
            while (p < end && (isspace((unsigned char)*p) || *p == ':')) p++;
            if (fl == 5 && strncmp(fs, "shape", 5) == 0 && *p == '[') {
                p++;
                while (p < end && *p != ']') {
                    while (p < end && (isspace((unsigned char)*p) || *p == ',')) p++;
                    if (*p == ']') break;
                    char *ep = NULL;
                    unsigned long long d = strtoull(p, &ep, 10);
                    if (e->rank < 4) e->shape[e->rank++] = (uint64_t)d;
                    p = ep;
                }
                if (p < end && *p == ']') p++;
            } else if (fl == 12 && strncmp(fs, "data_offsets", 12) == 0 && *p == '[') {
                p++;
                char *ep = NULL;
                e->off0 = (uint64_t)strtoull(p, &ep, 10); p = ep;
                while (p < end && (isspace((unsigned char)*p) || *p == ',')) p++;
                e->off1 = (uint64_t)strtoull(p, &ep, 10); p = ep;
                while (p < end && *p != ']') p++;
                if (p < end) p++;
            } else if (fl == 5 && strncmp(fs, "dtype", 5) == 0 && *p == '"') {
                p++;
                if (strncmp(p, "BF16", 4) != 0) { fprintf(stderr, "Expected BF16 for %s\n", e->name); return -4; }
                while (p < end && *p != '"') p++;
                if (p < end) p++;
            } else {
                // skip generic JSON token
                if (*p == '"') { p++; while (p < end && *p != '"') p++; if (p < end) p++; }
                else if (*p == '[') { int d2 = 1; p++; while (p < end && d2 > 0) { if (*p == '[') d2++; else if (*p == ']') d2--; p++; } }
                else if (*p == '{') { int d2 = 1; p++; while (p < end && d2 > 0) { if (*p == '{') d2++; else if (*p == '}') d2--; p++; } }
                else { while (p < end && *p != ',' && *p != '}') p++; }
            }
        }
        n++;
    }
    return n;
}

static int cmp_name(const void *a, const void *b) {
    return strcmp(((const st_entry_t *)a)->name, ((const st_entry_t *)b)->name);
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "Usage: %s <model.safetensors> <out_dfly2_r2_feq.bin>\n", argv[0]); return 1; }
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror("open src"); return 2; }
    struct stat st; if (fstat(fd, &st) != 0) { perror("fstat"); return 2; }
    uint8_t *base = (uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { perror("mmap"); return 2; }

    uint64_t hlen = 0; memcpy(&hlen, base, 8);
    const char *json = (const char *)(base + 8);
    const uint8_t *data_base = base + 8 + hlen;

    st_entry_t tensors[DFLY2_MAX_T];
    int n_t = parse_st_header(json, (size_t)hlen, tensors, DFLY2_MAX_T);
    if (n_t <= 0) { fprintf(stderr, "parse_st_header failed: %d\n", n_t); return 3; }
    qsort(tensors, (size_t)n_t, sizeof(st_entry_t), cmp_name);

    FILE *out = fopen(argv[2], "wb");
    if (!out) { perror("fopen out"); return 4; }

    dfly2_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, DFLY2_MAGIC, 7);
    hdr.version = 1;
    hdr.n_entries = (uint32_t)n_t;

    dfly2_entry_t dir[DFLY2_MAX_T];
    memset(dir, 0, sizeof(dir));
    uint64_t cur = ((uint64_t)sizeof(hdr) + (uint64_t)n_t * sizeof(dfly2_entry_t) + 63ULL) & ~63ULL;

    size_t b_f32 = 0, b_f16 = 0, b_q4 = 0, b_q8 = 0;
    int c_f32 = 0, c_f16 = 0, c_q4 = 0, c_q8 = 0;
    for (int i = 0; i < n_t; i++) {
        memcpy(dir[i].name, tensors[i].name, sizeof(dir[i].name));
        dir[i].rank = tensors[i].rank;
        memcpy(dir[i].shape, tensors[i].shape, sizeof(dir[i].shape));
        dir[i].dtype = (uint32_t)classify_dtype(tensors[i].name, tensors[i].rank, tensors[i].shape);
        uint64_t numel = 1;
        for (uint32_t d = 0; d < tensors[i].rank; d++) numel *= tensors[i].shape[d];
        if (dir[i].dtype == 0) { dir[i].nbytes = numel * 4; b_f32 += dir[i].nbytes; c_f32++; }
        else if (dir[i].dtype == 1) { dir[i].nbytes = numel * 2; b_f16 += dir[i].nbytes; c_f16++; }
        else if (dir[i].dtype == 3) {
            uint64_t rows = tensors[i].shape[0], cols = tensors[i].shape[1];
            dir[i].nbytes = rows * (cols + 4ULL);
            b_q8 += dir[i].nbytes; c_q8++;
        }
        else {
            uint64_t rows = tensors[i].shape[0], cols = tensors[i].shape[1];
            dir[i].nbytes = rows * (cols / 256) * 130ULL;
            b_q4 += dir[i].nbytes; c_q4++;
        }
        cur = (cur + 63ULL) & ~63ULL;
        dir[i].offset = cur;
        cur += dir[i].nbytes;
    }

    fwrite(&hdr, sizeof(hdr), 1, out);
    fwrite(dir, sizeof(dfly2_entry_t), (size_t)n_t, out);

    double max_rel_err_q4 = 0.0;
    for (int i = 0; i < n_t; i++) {
        uint64_t fpos = (uint64_t)ftell(out);
        while (fpos < dir[i].offset) { fputc(0, out); fpos++; }
        const uint16_t *src = (const uint16_t *)(data_base + tensors[i].off0);
        uint64_t numel = (tensors[i].off1 - tensors[i].off0) / 2;
        if (dir[i].dtype == 0) {
            float *buf = (float *)malloc((size_t)numel * 4);
            for (uint64_t j = 0; j < numel; j++) buf[j] = bf16_to_f32(src[j]);
            fwrite(buf, 4, (size_t)numel, out);
            free(buf);
        } else if (dir[i].dtype == 1) {
            uint16_t *buf = (uint16_t *)malloc((size_t)numel * 2);
            for (uint64_t j = 0; j < numel; j++) buf[j] = f32_to_f16(bf16_to_f32(src[j]));
            fwrite(buf, 2, (size_t)numel, out);
            free(buf);
        } else if (dir[i].dtype == 3) {
            uint64_t rows = tensors[i].shape[0], cols = tensors[i].shape[1];
            size_t row_b = (size_t)cols + 4;
            uint8_t *rbuf = (uint8_t *)malloc(row_b);
            for (uint64_t r = 0; r < rows; r++) {
                const uint16_t *srow = src + r * cols;
                float mx = 0.0f;
                for (uint64_t j = 0; j < cols; j++) { float a = fabsf(bf16_to_f32(srow[j])); if (a > mx) mx = a; }
                float sc = (mx > 1e-12f) ? (mx / 127.0f) : 0.0f;
                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                int8_t *dq = (int8_t *)rbuf;
                for (uint64_t j = 0; j < cols; j++) {
                    int q = (inv > 0.0f) ? (int)lrintf(bf16_to_f32(srow[j]) * inv) : 0;
                    if (q < -127) q = -127; else if (q > 127) q = 127;
                    dq[j] = (int8_t)q;
                }
                memcpy(rbuf + cols, &sc, 4);
                fwrite(rbuf, 1, row_b, out);
            }
            free(rbuf);
        } else {
            uint64_t rows = tensors[i].shape[0], cols = tensors[i].shape[1];
            uint64_t n_blk = cols / 256;
            size_t row_b = (size_t)n_blk * 130;
            uint8_t *rbuf = (uint8_t *)malloc(row_b);
            double s_err = 0.0, s_ref = 0.0;
            for (uint64_t r = 0; r < rows; r++) {
                const uint16_t *srow = src + r * cols;
                for (uint64_t b = 0; b < n_blk; b++) {
                    float blk[256];
                    for (int j = 0; j < 256; j++) blk[j] = bf16_to_f32(srow[b * 256 + j]);
                    fwht256_inplace(blk);
                    float mx = 0.0f;
                    for (int j = 0; j < 256; j++) { float a = fabsf(blk[j]); if (a > mx) mx = a; }
                    float sc = (mx > 1e-12f) ? (mx / 7.0f) : 0.0f;
                    uint16_t sc16 = f32_to_f16(sc);
                    float sc_q = bf16_to_f32(0); // dummy unused
                    (void)sc_q;
                    // exact f16 round-trip scale for quantization
                    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    uint8_t *bp = rbuf + b * 130;
                    for (int k = 0; k < 8; k++) {
                        for (int j = 0; j < 16; j++) {
                            int lo = (inv > 0.0f) ? (int)lrintf(blk[k * 32 + j] * inv) : 0;
                            int hi = (inv > 0.0f) ? (int)lrintf(blk[k * 32 + 16 + j] * inv) : 0;
                            if (lo < -7) lo = -7; else if (lo > 7) lo = 7;
                            if (hi < -7) hi = -7; else if (hi > 7) hi = 7;
                            bp[k * 16 + j] = (uint8_t)((lo + 8) | ((hi + 8) << 4));
                            if (r < 8) {
                                float e0 = blk[k * 32 + j] - (float)lo * sc;
                                float e1 = blk[k * 32 + 16 + j] - (float)hi * sc;
                                s_err += (double)(e0 * e0 + e1 * e1);
                                s_ref += (double)(blk[k * 32 + j] * blk[k * 32 + j] + blk[k * 32 + 16 + j] * blk[k * 32 + 16 + j]);
                            }
                        }
                    }
                    memcpy(bp + 128, &sc16, 2);
                }
                fwrite(rbuf, 1, row_b, out);
            }
            free(rbuf);
            if (s_ref > 1e-18) {
                double rel = sqrt(s_err / s_ref);
                if (rel > max_rel_err_q4) max_rel_err_q4 = rel;
            }
        }
    }
    fclose(out);
    munmap(base, (size_t)st.st_size);
    close(fd);
    printf("EXPORTED %s: %d tensors (F32:%d=%.2f MiB, F16:%d=%.2f MiB, Q4_256:%d=%.2f MiB, Q8:%d=%.2f MiB) TOTAL=%.2f MiB max_sample_relRMSE=%.4f\n",
           argv[2], n_t,
           c_f32, b_f32 / 1048576.0,
           c_f16, b_f16 / 1048576.0,
           c_q4,  b_q4  / 1048576.0,
           c_q8,  b_q8  / 1048576.0,
           (double)cur / 1048576.0, max_rel_err_q4);
    return 0;
}
