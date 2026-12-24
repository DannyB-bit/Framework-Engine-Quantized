#ifndef FEQ_EMBEDDED_H
#define FEQ_EMBEDDED_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Return non-zero from tok_cb to abort generation early. */
typedef int (*feq_tok_cb)(int token_id, void *ctx);
typedef void (*feq_stats_cb)(const char *phase, int done, int total,
                             double tps, double lru_pct, double nvme_gib, void *ctx);

double feq_host_avail_ram_mib(void);
int    feq_host_nproc(void);
double feq_free_disk_gib(const char *path);

/* Muse-Glimmer-1.5-30B-Anywhere embedded C11 API */
void *feq_mg_init(const char *weights_dir, int use_rvq92, int lru_mb, int threads, int max_ctx);
int   feq_mg_run_turn(void *handle, const int *prompt, int n_prompt, int gen_max,
                      float temp, float top_p, int top_k, float rep_pen, uint64_t seed,
                      feq_tok_cb tok_cb, feq_stats_cb stats_cb, void *cb_ctx);
void  feq_mg_free(void *handle);

/* Qwen4-35B-A3B-Anywhere embedded C11 API */
void *feq_q4_init(const char *weights_dir, int lru_mb, int threads, int io_threads,
                  int max_ctx, int moe_top_k, int kv_i8);
int   feq_q4_run_turn(void *handle, const int *prompt, int n_prompt, int gen_max,
                      int moe_top_k, float temp, float top_p, int top_k, float rep_pen,
                      uint64_t seed, feq_tok_cb tok_cb, feq_stats_cb stats_cb, void *cb_ctx);
void  feq_q4_free(void *handle);

#ifdef __cplusplus
}
#endif

#endif /* FEQ_EMBEDDED_H */
