#ifndef FEQ_VOICE_H
#define FEQ_VOICE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FEQ_VOICE_MAGIC       "FEQV1\0\0\0"
#define FEQ_VOICE_VERSION     1u
#define FEQ_VOICE_FLAG_MTP2   (1u << 0)
#define FEQ_VOICE_FLAG_Q4_256 (1u << 1)

/* Exact 128-byte little-endian FEQV1 wire header (PyTorch <-> C11 exact match). */
typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t d_model;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t ffn_dim;
    uint32_t text_vocab;
    uint32_t audio_vocab;
    uint32_t spk_dim;
    uint32_t voc_layers;
    uint32_t voc_dim;
    uint32_t voc_ffn;
    uint32_t voc_kernel;
    uint32_t sample_rate;
    uint32_t n_fft;
    uint32_t hop_len;
    uint32_t flags;
    uint32_t max_seq;
    float    rope_theta;
    float    rms_eps;
    uint32_t reserved[9];
} feq_voice_hdr_t;

_Static_assert(sizeof(feq_voice_hdr_t) == 128, "feq_voice_hdr_t must be exactly 128 bytes");

typedef struct feq_voice_ctx feq_voice_ctx_t;

typedef struct {
    double ttfa_ms;
    double total_ms;
    double audio_s;
    double rtf;
    uint32_t frames;
    uint32_t mtp2_accepted;
} feq_voice_stats_t;

/* Streaming PCM callback: return 0 to continue, non-zero to cancel cleanly. */
typedef int (*feq_voice_pcm_cb)(const float *pcm, size_t n_samples, void *user);

feq_voice_ctx_t *feq_voice_load(const char *path, int num_threads);
void             feq_voice_free(feq_voice_ctx_t *ctx);
const feq_voice_hdr_t *feq_voice_get_header(const feq_voice_ctx_t *ctx);
void             feq_voice_reset(feq_voice_ctx_t *ctx);
int              feq_voice_set_speaker(feq_voice_ctx_t *ctx, const float *spk_emb);

int feq_voice_lm_step(feq_voice_ctx_t *ctx, uint32_t tok_id, float *logits_out, float *hidden_out);
int feq_voice_mtp2_step(feq_voice_ctx_t *ctx, const float *hidden_in, uint32_t a0, float *logits2_out);
int feq_voice_vocode_frame(feq_voice_ctx_t *ctx, uint32_t code, float *pcm_out);
int feq_voice_synth_stream(feq_voice_ctx_t *ctx, const char *text_utf8, uint32_t max_frames,
                           float temp, uint32_t top_k, int use_mtp2, uint64_t seed,
                           feq_voice_pcm_cb cb, void *user, feq_voice_stats_t *stats_out);
int feq_voice_write_wav(const char *path, const float *pcm, size_t n_samples, uint32_t sample_rate);

#ifdef __cplusplus
}
#endif
#endif
