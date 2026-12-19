#ifndef QMXY_VISION_H
#define QMXY_VISION_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Lazy-load authentic 27-layer Qwen/Qwen4-35B-A3B vision tower (Q8_row + exact FP32 norms/biases/pos_embed/patch_embed),
// encode raw RGB image patches [grid_h * grid_w, 3 * 2 * 16 * 16] (already normalized (px/255 - 0.5)/0.5 in Qwen4 merge order)
// into merged visual embeddings [n_merged, 2048] (where n_merged = (grid_h/2) * (grid_w/2)),
// then IMMEDIATELY munmap/free ALL ~446 MiB of vision weights before returning! (0.0 MiB steady-state LLM overhead!)
int qmxy_vision_encode_patches(const char *vision_dir,
                               const float *patches_f32,
                               int grid_h,
                               int grid_w,
                               int num_threads,
                               float **out_embeds_f32,
                               int *out_n_merged);

// Same, reading raw patches from a binary float32 file (with header: uint32_t grid_h, grid_w, 0, 0).
int qmxy_vision_encode_file(const char *vision_dir,
                            const char *patches_bin_path,
                            int num_threads,
                            float **out_embeds_f32,
                            int *out_grid_h_merged,
                            int *out_grid_w_merged);

#ifdef __cplusplus
}
#endif
#endif
