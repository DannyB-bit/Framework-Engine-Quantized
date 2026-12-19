#include <fcntl.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static inline void repack_block(const uint8_t inb[144], uint8_t outb[130],
                                double *s_ref, double *s_err, double *s_dot, double *s_rec, int measure) {
    float w[256];
    float am = 0.0f;
    for (int g = 0; g < 8; g++) {
        float sc = _cvtsh_ss(*(const uint16_t *)(inb + g * 18 + 16));
        for (int j = 0; j < 16; j++) {
            uint8_t pk = inb[g * 18 + j];
            float v0 = (float)((int)(pk & 15) - 8) * sc;
            float v1 = (float)((int)(pk >> 4) - 8) * sc;
            w[g * 32 + j] = v0;
            w[g * 32 + j + 16] = v1;
            float a0 = fabsf(v0), a1 = fabsf(v1);
            if (a0 > am) am = a0;
            if (a1 > am) am = a1;
        }
    }
    float sc256 = (am > 1e-8f) ? (am / 7.0f) : 1e-8f;
    float inv = 1.0f / sc256;
    int8_t q[256];
    double num = 0.0, den = 0.0;
    for (int i = 0; i < 256; i++) {
        int qi = (int)lrintf(w[i] * inv);
        if (qi < -8) qi = -8; if (qi > 7) qi = 7;
        q[i] = (int8_t)qi;
        num += (double)w[i] * (double)qi;
        den += (double)qi * (double)qi;
    }
    float opt_sc = (den > 1e-12) ? (float)(num / den) : sc256;
    uint16_t hsc = _cvtss_sh(opt_sc, 0);
    for (int g = 0; g < 8; g++) {
        for (int j = 0; j < 16; j++) {
            uint8_t u0 = (uint8_t)(q[g * 32 + j] + 8);
            uint8_t u1 = (uint8_t)(q[g * 32 + j + 16] + 8);
            outb[g * 16 + j] = (uint8_t)(u0 | (u1 << 4));
        }
    }
    memcpy(outb + 128, &hsc, 2);
    if (measure) {
        float rsc = _cvtsh_ss(hsc);
        for (int i = 0; i < 256; i++) {
            double wr = w[i], wq = (double)q[i] * rsc;
            *s_ref += wr * wr; *s_rec += wq * wq; *s_dot += wr * wq;
            *s_err += (wr - wq) * (wr - wq);
        }
    }
}

static const char *g_dir_a, *g_out_dir;
static _Atomic int g_next_l = 0;

static void *exp_worker(void *arg) {
    (void)arg;
    const size_t q4_gu = 8192ULL * 144ULL, q4_dn = 4096ULL * 144ULL;
    const size_t q2_gu = 8192ULL * 130ULL, q2_dn = 4096ULL * 130ULL;
    uint8_t *bg = malloc(q4_gu), *bd = malloc(q4_dn);
    uint8_t *og = malloc(q2_gu), *od = malloc(q2_dn);
    for (;;) {
        int l = atomic_fetch_add(&g_next_l, 1);
        if (l >= 40) break;
        char pg[1024], pd[1024], po[1024];
        snprintf(pg, sizeof(pg), "%s/experts/layer_%02d_gate_up.bin", g_dir_a, l);
        snprintf(pd, sizeof(pd), "%s/experts/layer_%02d_down.bin", g_dir_a, l);
        snprintf(po, sizeof(po), "%s/experts/layer_%02d.q4_256", g_out_dir, l);
        int fg = open(pg, O_RDONLY), fd = open(pd, O_RDONLY);
        int fo = open(po, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fg < 0 || fd < 0 || fo < 0) { fprintf(stderr, "open fail L%02d\n", l); exit(5); }
        double sr=0, se=0, sd=0, sc=0;
        for (int e = 0; e < 256; e++) {
            if (pread(fg, bg, q4_gu, (off_t)e * (off_t)q4_gu) != (ssize_t)q4_gu ||
                pread(fd, bd, q4_dn, (off_t)e * (off_t)q4_dn) != (ssize_t)q4_dn) {
                fprintf(stderr, "read fail L%02d e%d\n", l, e); exit(6);
            }
            for (size_t b = 0; b < 8192; b++) repack_block(bg + b*144, og + b*130, &sr, &se, &sd, &sc, (e == 0 && (l == 0 || l == 19 || l == 39)));
            for (size_t b = 0; b < 4096; b++) repack_block(bd + b*144, od + b*130, &sr, &se, &sd, &sc, (e == 0 && (l == 0 || l == 19 || l == 39)));
            if (write(fo, og, q2_gu) != (ssize_t)q2_gu || write(fo, od, q2_dn) != (ssize_t)q2_dn) {
                fprintf(stderr, "write fail L%02d e%d\n", l, e); exit(7);
            }
        }
        close(fg); close(fd); close(fo);
        if (l == 0 || l == 19 || l == 39)
            printf("  L%02d e0 vs Q4_0_FWHT: SNR=%.2f dB cos=%.5f\n", l, 10.0*log10(sr/(se+1e-30)), sd/sqrt(sr*sc+1e-30));
        fflush(stdout);
    }
    free(bg); free(bd); free(og); free(od);
    return NULL;
}

static int repack_blob_by_manifest(const char *man_in, const char *blob_in, const char *blob_out,
                                   const char *man_out, const char *tier_key) {
    FILE *fm = fopen(man_in, "rb"); if (!fm) { perror(man_in); return -1; }
    fseek(fm, 0, SEEK_END); long sz = ftell(fm); fseek(fm, 0, SEEK_SET);
    char *buf = malloc((size_t)sz + 1); fread(buf, 1, (size_t)sz, fm); buf[sz] = 0; fclose(fm);

    int fi = open(blob_in, O_RDONLY), fo = open(blob_out, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fi < 0 || fo < 0) return -2;
    FILE *fmo = fopen(man_out, "w"); if (!fmo) return -3;
    fprintf(fmo, "{\n  \"format\": \"QMXY-Q4_256_FWHT-v1\",\n  \"tensors\": {\n");

    const char *p = strstr(buf, "\"tensors\""); p = strchr(p, '{') + 1;
    int first = 1, cnt = 0;
    uint64_t cur_off = 0;
    double sr = 0, se = 0, sd = 0, sc = 0;
    uint8_t *inb = NULL, *outb = NULL; size_t cap = 0;
    while (*p) {
        const char *q1 = strchr(p, '"'); if (!q1) break;
        const char *q2 = strchr(q1 + 1, '"'); if (!q2) break;
        char name[200]; size_t nl = (size_t)(q2 - q1 - 1);
        if (nl == 0 || nl >= sizeof(name)) break;
        memcpy(name, q1 + 1, nl); name[nl] = 0;
        const char *obj = strchr(q2, '{'); if (!obj) break;
        const char *end = strchr(obj, '}'); if (!end) break;
        char sl[1024]; size_t sll = (size_t)(end - obj + 1); if (sll >= sizeof(sl)) sll = sizeof(sl) - 1;
        memcpy(sl, obj, sll); sl[sll] = 0;
        if (strstr(sl, tier_key)) {
            uint64_t off = strtoull(strstr(sl, "\"offset\":") + 9, NULL, 10);
            uint64_t nb  = strtoull(strstr(sl, "\"nbytes\":") + 9, NULL, 10);
            if (nb % 144 != 0) { fprintf(stderr, "BAD nbytes %llu for %s\n", (unsigned long long)nb, name); return -4; }
            size_t nblk = nb / 144, ob = nblk * 130;
            if (nb > cap) { cap = nb; inb = realloc(inb, cap); outb = realloc(outb, cap); }
            if (pread(fi, inb, nb, (off_t)off) != (ssize_t)nb) return -5;
            int meas = (strstr(name, "lm_head") != NULL || cnt < 20);
            for (size_t b = 0; b < nblk; b++) repack_block(inb + b*144, outb + b*130, &sr, &se, &sd, &sc, meas);
            uint64_t pad = ((cur_off + 4095) & ~4095ULL) - cur_off;
            if (pad) { uint8_t z[4096] = {0}; write(fo, z, pad); cur_off += pad; }
            if (write(fo, outb, ob) != (ssize_t)ob) return -6;
            fprintf(fmo, "%s    \"%s\": {\"offset\": %llu, \"nbytes\": %zu}", first ? "" : ",\n", name, (unsigned long long)cur_off, ob);
            first = 0; cur_off += ob; cnt++;
        }
        p = end + 1;
        while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == ',') p++;
        if (*p == '}') break;
    }
    fprintf(fmo, "\n  }\n}\n");
    fclose(fmo); close(fi); close(fo); free(buf); free(inb); free(outb);
    printf("Repacked %s: %d tensors -> %.2f MiB | vs Q4_0_FWHT: SNR=%.2f dB cos=%.5f\n",
           blob_out, cnt, (double)cur_off/1048576.0, 10.0*log10(sr/(se+1e-30)), sd/sqrt(sr*sc+1e-30));
    fflush(stdout);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 4) return 1;
    g_dir_a = argv[1]; const char *mtp_dir = argv[2]; g_out_dir = argv[3];
    char mi[1024], bi[1024], bo[1024], mo[1024];
    snprintf(mi, sizeof(mi), "%s/manifest.json", g_dir_a);
    snprintf(bi, sizeof(bi), "%s/dense_q4_fwht.bin", g_dir_a);
    snprintf(bo, sizeof(bo), "%s/dense_q4_256.bin", g_out_dir);
    snprintf(mo, sizeof(mo), "%s/manifest_dense_q4_256.json", g_out_dir);
    if (repack_blob_by_manifest(mi, bi, bo, mo, "\"ram_dense\"") != 0) return 2;

    snprintf(mi, sizeof(mi), "%s/manifest.json", mtp_dir);
    snprintf(bi, sizeof(bi), "%s/mtp_dense_q4.bin", mtp_dir);
    snprintf(bo, sizeof(bo), "%s/mtp_dense_q4_256.bin", g_out_dir);
    snprintf(mo, sizeof(mo), "%s/manifest_mtp_q4_256.json", g_out_dir);
    if (repack_blob_by_manifest(mi, bi, bo, mo, "\"mtp_dense\"") != 0) return 3;

    double sr=0, se=0, sd=0, sc=0;
    const char *ins[2] = {"mtp_exp_gu_q4.bin", "mtp_exp_dn_q4.bin"};
    const char *outs[2] = {"mtp_exp_gu_q4_256.bin", "mtp_exp_dn_q4_256.bin"};
    for (int k = 0; k < 2; k++) {
        snprintf(bi, sizeof(bi), "%s/%s", mtp_dir, ins[k]);
        snprintf(bo, sizeof(bo), "%s/%s", g_out_dir, outs[k]);
        FILE *fi = fopen(bi, "rb"), *fo = fopen(bo, "wb");
        if (!fi || !fo) return 4;
        uint8_t ib[144], ob[130]; size_t cnt = 0;
        while (fread(ib, 1, 144, fi) == 144) { repack_block(ib, ob, &sr, &se, &sd, &sc, cnt < 10000); fwrite(ob, 1, 130, fo); cnt++; }
        fclose(fi); fclose(fo);
        printf("Repacked %s -> %.2f MiB\n", outs[k], (double)cnt*130.0/1048576.0);
    }
    printf("  MTP experts sample vs Q4_0_FWHT: SNR=%.2f dB cos=%.5f\n", 10.0*log10(sr/(se+1e-30)), sd/sqrt(sr*sc+1e-30));

    printf("Repacking 40L x 256 experts -> contiguous 4K-aligned .q4_256 (4 threads)...\n");
    fflush(stdout);
    pthread_t th[4];
    for (int t = 0; t < 4; t++) pthread_create(&th[t], NULL, exp_worker, NULL);
    for (int t = 0; t < 4; t++) pthread_join(th[t], NULL);
    printf("ALL 40L Q4_256_FWHT COMPLETE!\n");
    return 0;
}
