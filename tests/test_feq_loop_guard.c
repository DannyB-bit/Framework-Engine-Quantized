#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* Standalone mirror of feq_detect_tok_loop from qmxy_qwen4_256.c / qmxy_muse_glimmer_30b.c */
static int feq_detect_tok_loop(const int *hist, int n) {
    if (!hist || n < 12) return 0;
    for (int p = 1; p <= 3; p++) {
        if (n < p * 12) break;
        if (hist[n - 1] != hist[n - 1 - p]) continue;
        int ok = 1;
        for (int k = 1; k < 12 && ok; k++) {
            for (int j = 0; j < p; j++) {
                if (hist[n - 1 - j] != hist[n - 1 - k * p - j]) { ok = 0; break; }
            }
        }
        if (ok) return p;
    }
    for (int p = 4; p <= 64; p++) {
        if (n < p * 4) break;
        if (hist[n - 1] != hist[n - 1 - p]) continue;
        int ok = 1;
        for (int k = 1; k < 4 && ok; k++) {
            for (int j = 0; j < p; j++) {
                if (hist[n - 1 - j] != hist[n - 1 - k * p - j]) { ok = 0; break; }
            }
        }
        if (ok) return p;
    }
    return 0;
}

int main(void) {
    int buf[2048];
    /* 1. p=1 x12 trips, x11 does not */
    for (int i = 0; i < 11; i++) buf[i] = 42;
    assert(feq_detect_tok_loop(buf, 11) == 0);
    buf[11] = 42;
    assert(feq_detect_tok_loop(buf, 12) == 1);

    /* 2. p=3 x12 trips with minimal period 3 (at 23 tokens < 4*6 it does not trip) */
    for (int i = 0; i < 36; i++) buf[i] = 100 + (i % 3);
    assert(feq_detect_tok_loop(buf, 23) == 0);
    assert(feq_detect_tok_loop(buf, 24) == 6); /* 4x period-6 = 8x period-3 */
    assert(feq_detect_tok_loop(buf, 36) == 3);

    /* 3. p=8 x4 trips, x3 does not */
    for (int i = 0; i < 32; i++) buf[i] = 500 + (i % 8);
    assert(feq_detect_tok_loop(buf, 24) == 0);
    assert(feq_detect_tok_loop(buf, 32) == 8);

    /* 4. p=32 x4 trips */
    for (int i = 0; i < 128; i++) buf[i] = 1000 + (i % 32);
    assert(feq_detect_tok_loop(buf, 96) == 0);
    assert(feq_detect_tok_loop(buf, 128) == 32);

    /* 5. p=64 x4 trips */
    for (int i = 0; i < 256; i++) buf[i] = 2000 + (i % 64);
    assert(feq_detect_tok_loop(buf, 192) == 0);
    assert(feq_detect_tok_loop(buf, 256) == 64);

    /* 6. 2048-token pseudo-random non-looping stream does not trip */
    uint64_t rng = 0x123456789abcdef0ULL;
    for (int i = 0; i < 2048; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        buf[i] = (int)((rng >> 33) % 248000ULL);
        assert(feq_detect_tok_loop(buf, i + 1) == 0);
    }

    printf("TEST_FEQ_LOOP_GUARD: PASS (6/6 gates)\n");
    return 0;
}
