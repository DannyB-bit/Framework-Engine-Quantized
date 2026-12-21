/*
 * feq_gguf.h — GGUF-native expert ingestion codec for Framework-Engine-Quantized (FEQ)
 *
 * THE FEATURE: FEQ today runs Qwen4-35B-A3B only in its own proprietary Q4_256/VQ4
 * layout. The Hugging Face ecosystem for this exact model is ~1,873 GGUF quantizations
 * (Q4_K_M / Q5_K_M / Q6_K / Q8_0 / IQ*, 101.9M downloads) that FEQ cannot read at all.
 *
 * This module is the bridge: a real GGUF container reader + MoE expert mapper +
 * faithful llama.cpp-compatible dequantizer that turns any GGUF-quantized MoE expert
 * tensor into plain float buffers — exactly the shape FEQ's existing kernels / LRU /
 * prefetch machinery already consume. It unlocks the whole GGUF ecosystem for FEQ's
 * NVMe-streaming engine without re-quantizing a single model.
 *
 * Verified against real ecosystem files (unsloth/Qwen4-35B-A3B-GGUF) and the
 * authoritative ggml reference (block layouts, get_scale_min_k4, dequant kernels).
 *
 * Pure C11, no dependencies, ARM64/x86 portable. Part of the FEQ repo.
 */
#ifndef FEQ_GGUF_H
#define FEQ_GGUF_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- ggml tensor type enum (authoritative, verified from ggml.h) ---- */
typedef enum {
    FEQ_T_F32 = 0, FEQ_T_F16 = 1, FEQ_T_Q4_0 = 2, FEQ_T_Q4_1 = 3,
    FEQ_T_Q5_0 = 6, FEQ_T_Q5_1 = 7, FEQ_T_Q8_0 = 8, FEQ_T_Q8_1 = 9,
    FEQ_T_Q2_K = 10, FEQ_T_Q3_K = 11, FEQ_T_Q4_K = 12, FEQ_T_Q5_K = 13,
    FEQ_T_Q6_K = 14, FEQ_T_Q8_K = 15, FEQ_T_IQ2_XXS = 16, FEQ_T_IQ2_XS = 17,
    FEQ_T_IQ3_XXS = 18, FEQ_T_IQ1_S = 19, FEQ_T_IQ4_NL = 20, FEQ_T_IQ3_S = 21,
    FEQ_T_IQ2_S = 22, FEQ_T_IQ4_XS = 23, FEQ_T_I8 = 24, FEQ_T_I16 = 25,
    FEQ_T_I32 = 26, FEQ_T_I64 = 27, FEQ_T_F64 = 28, FEQ_T_IQ1_M = 29,
    FEQ_T_BF16 = 30, FEQ_T_TQ1_0 = 31, FEQ_T_TQ2_0 = 32,
    FEQ_T_UNKNOWN = 0x7fffffff
} feq_gguf_type;

#define FEQ_GGUF_MAX_DIMS 4
#define FEQ_GGUF_MAX_NAME 256
#define FEQ_GGUF_MAX_TENSORS 4096

typedef struct {
    char          name[FEQ_GGUF_MAX_NAME];
    int           ndims;
    uint64_t      dims[FEQ_GGUF_MAX_DIMS];
    feq_gguf_type type;
    uint64_t      offset;     /* absolute byte offset of tensor data in file */
    uint64_t      nelement;   /* total element count */
    uint64_t      nbytes;     /* byte size of the quantized payload */
} feq_gguf_tensor;

typedef struct {
    char arch[64];
    char name[128];
    int  file_type;
    int  block_count;
    int  expert_count;
    int  experts_per_token;
    int  embedding_length;
    int  feed_forward_length;
    int  head_count;
} feq_gguf_meta;

typedef struct {
    int   fd;
    int   version;             /* GGUF version (2 or 3) */
    uint64_t tensor_count;
    uint64_t kv_count;
    uint64_t data_start;       /* byte offset where aligned tensor data begins */
    feq_gguf_meta   meta;
    feq_gguf_tensor *tensors;   /* heap array of tensor_count entries */
    int   ntensors;
    int   tensor_cap;
    /* reusable I/O scratch */
    uint8_t *buf;
    size_t   buf_cap;
    char   *err;
} feq_gguf;

/* ---- lifecycle ---- */
int  feq_gguf_open(const char *path, feq_gguf *g);   /* 0 on success, <0 on error */
void feq_gguf_close(feq_gguf *g);

/* ---- introspection ---- */
const feq_gguf_tensor *feq_gguf_find(const feq_gguf *g, const char *name);
const char *feq_gguf_type_name(feq_gguf_type t);
int   feq_gguf_type_bpw_x1000(feq_gguf_type t);     /* bits/weight * 1000 (0 = unknown) */
int   feq_gguf_type_block_size(feq_gguf_type t);    /* bytes per block (0 = not block-quant) */
int   feq_gguf_type_elems_per_block(feq_gguf_type t);
int   feq_gguf_type_dequantizable(feq_gguf_type t); /* 1 if a dequant kernel exists */

/* ---- core: dequantize a tensor (or a contiguous element slice) to float ----
 * elem_start/nelem index into the tensor's logical element array.
 * out must hold >= nelem floats. Returns elements written, or <0 on error. */
long feq_gguf_dequant(const feq_gguf *g, const feq_gguf_tensor *t,
                      uint64_t elem_start, uint64_t nelem, float *out);

/* ---- MoE expert mapping (the FEQ integration point) ----
 * Classifies a tensor as a stacked MoE expert tensor:
 *   blk.{N}.ffn_{gate,up,down}_exps.weight  with an expert axis of size n_experts.
 * Fills m and returns 1 if it is an expert tensor, else 0. */
typedef struct {
    int is_moe;
    int layer;             /* N */
    int proj;              /* 0=gate 1=up 2=down */
    int expert_axis;       /* which dims[] index is the expert axis */
    int n_experts;         /* experts along that axis */
    int rows;              /* dim0 of the per-expert 2D slice */
    int cols;              /* dim1 of the per-expert 2D slice */
    uint64_t expert_stride_elems; /* element stride between consecutive experts */
} feq_gguf_moe;
int feq_gguf_moe_classify(const feq_gguf_tensor *t, feq_gguf_moe *m);

/* Dequantize ONE expert's projection slice [rows x cols] of a stacked expert tensor
 * into out (rows*cols floats). This is exactly the buffer FEQ's MoE kernels consume.
 * Returns 0 on success, <0 on error/unsupported type. */
int feq_gguf_dequant_expert(const feq_gguf *g, const feq_gguf_tensor *t,
                            int expert, float *out);

#ifdef __cplusplus
}
#endif
#endif /* FEQ_GGUF_H */
