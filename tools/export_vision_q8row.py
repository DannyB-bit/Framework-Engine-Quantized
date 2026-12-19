#!/usr/bin/env python3
"""Export authentic Qwen/Qwen4-35B-A3B 27-layer model.visual via HF HTTP Range reads -> Q8_row + FP32.
Also runs official transformers Qwen4MoeVisionModel on a crisp test image to save exact golden reference!
"""
import hashlib, inspect, json, math, os, struct, subprocess, sys, time, urllib.request
from pathlib import Path
import numpy as np

MODEL_ID = "Qwen/Qwen4-35B-A3B"
BASE_URL = f"https://huggingface.co/{MODEL_ID}/resolve/main"
OUT = Path("/kaggle/working/qmxy_vision")
OUT.mkdir(parents=True, exist_ok=True)
ALIGN = 64

def http_get(url, start=None, end=None, retries=5):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url)
            if start is not None and end is not None:
                req.add_header("Range", f"bytes={start}-{end}")
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)

def bf16_bytes_to_f32(b: bytes, shape):
    u16 = np.frombuffer(b, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape).copy()

def main():
    t0 = time.time()
    cfg = json.loads(http_get(f"{BASE_URL}/config.json").decode())
    idx = json.loads(http_get(f"{BASE_URL}/model.safetensors.index.json").decode())["weight_map"]
    vkeys = sorted([k for k in idx if k.startswith("model.visual.")])
    print(f"Found {len(vkeys)} model.visual.* tensors")
    by_shard = {}
    for k in vkeys:
        by_shard.setdefault(idx[k], []).append(k)

    # Fetch each shard's safetensors header, then HTTP-Range read ONLY model.visual.* tensors!
    raw_f32 = {}
    for sname, keys in sorted(by_shard.items()):
        url = f"{BASE_URL}/{sname}"
        hlen = struct.unpack("<Q", http_get(url, 0, 7))[0]
        hdr = json.loads(http_get(url, 8, 8 + hlen - 1).decode())
        doff = 8 + hlen
        print(f"  {sname}: reading {len(keys)} visual tensors (hdr={hlen} B)")
        # Coalesce adjacent ranges isn't even needed for 333 tensors? Wait: coalesce within 64KB gaps makes it 10x faster!
        items = []
        for k in keys:
            info = hdr[k]
            s0, s1 = info["data_offsets"]
            items.append((s0, s1, k, info["shape"], info["dtype"]))
        items.sort()
        total_b = 0
        # Batch contiguous chunks up to 32 MiB
        i = 0
        while i < len(items):
            g_start = items[i][0]
            g_end = items[i][1]
            j = i + 1
            while j < len(items) and (items[j][0] - g_end) <= 65536 and (items[j][1] - g_start) <= 32 * 1024 * 1024:
                g_end = items[j][1]
                j += 1
            blob = http_get(url, doff + g_start, doff + g_end - 1)
            total_b += len(blob)
            for s0, s1, k, shape, dt in items[i:j]:
                assert dt == "BF16", f"Unexpected dtype {dt} for {k}"
                raw_f32[k] = bf16_bytes_to_f32(blob[s0 - g_start:s1 - g_start], shape)
            i = j
        print(f"    fetched {total_b / 1048576:.2f} MiB in {time.time() - t0:.1f}s")

    assert len(raw_f32) == 333, f"Expected 333 tensors, got {len(raw_f32)}"

    # Pack Q8_row for 2D linear weights (except pos_embed!), exact FP32 for patch_embed, pos_embed, norms, biases
    bin_path = OUT / "vision_weights.bin"
    manifest = {
        "format": "QMXY-VISION-Q8ROW-v1",
        "vision_config": cfg["vision_config"],
        "tensors": {},
    }
    def write_aligned(fh, data: bytes):
        pos = fh.tell()
        pad = ((pos + ALIGN - 1) // ALIGN) * ALIGN - pos
        if pad:
            fh.write(b"\x00" * pad)
            pos += pad
        fh.write(data)
        return pos, len(data)

    sr_all = se_all = 0.0
    with open(bin_path, "wb") as fh:
        for k in sorted(raw_f32.keys()):
            arr = raw_f32[k]
            is_q8 = (arr.ndim == 2 and k != "model.visual.pos_embed.weight")
            if is_q8:
                R, C = arr.shape
                amax = np.max(np.abs(arr), axis=1, keepdims=True)
                sc = np.where(amax > 1e-12, amax / 127.0, 1.0).astype(np.float32)
                q = np.clip(np.rint(arr / sc), -127, 127).astype(np.int8)
                # Measure exact Q8_row SNR vs BF16->FP32
                rec = q.astype(np.float32) * sc
                sr_all += float(np.sum(arr * arr))
                se_all += float(np.sum((arr - rec) ** 2))
                off, nb = write_aligned(fh, q.tobytes())
                soff, snb = write_aligned(fh, sc.reshape(-1).astype("<f4").tobytes())
                manifest["tensors"][k] = {
                    "codec": "q8_row", "shape": [R, C],
                    "offset": off, "nbytes": nb,
                    "scale_offset": soff, "scale_nbytes": snb,
                }
            else:
                off, nb = write_aligned(fh, arr.astype("<f4").tobytes())
                manifest["tensors"][k] = {
                    "codec": "f32", "shape": list(arr.shape),
                    "offset": off, "nbytes": nb,
                }

    snr = 10.0 * math.log10(sr_all / (se_all + 1e-30))
    manifest["q8_row_snr_db"] = round(snr, 2)
    fsize = bin_path.stat().st_size
    print(f"Packed {bin_path}: {fsize/1048576:.2f} MiB | Q8_row SNR vs BF16 = {snr:.2f} dB")

    # Build a crisp test image (224x224: top-left RED, top-right GREEN, bottom-left BLUE, bottom-right WHITE + bold '17+23=40')
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (224, 224), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    dr.rectangle([0, 0, 111, 111], fill=(220, 40, 40))
    dr.rectangle([112, 0, 223, 111], fill=(40, 190, 60))
    dr.rectangle([0, 112, 111, 223], fill=(40, 80, 220))
    dr.rectangle([112, 112, 223, 223], fill=(250, 250, 250))
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 36)
    except Exception:
        font = ImageFont.load_default()
    dr.text((14, 150), "391", fill=(0, 0, 0), font=font)
    dr.text((120, 150), "OK", fill=(0, 0, 0), font=font)
    img.save(OUT / "golden_image.png")

    # Install transformers (Qwen4 support) to inspect exact defaults & save golden pooler_output!
    golden_ok = False
    try:
        import torch
        # Check if Qwen4MoeVisionModel is in installed transformers; if not, install git HEAD
        try:
            from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel, Qwen4MoeVisionConfig
        except Exception:
            print("Installing latest transformers for Qwen4MoeVisionModel...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/huggingface/transformers.git"])
            from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel, Qwen4MoeVisionConfig
        import transformers.models.qwen4_moe.modeling_qwen4_moe as mq
        vcfg_d = dict(cfg["vision_config"])
        vcfg = Qwen4MoeVisionConfig(**vcfg_d)
        rope_info = {
            "rope_parameters": dict(vcfg.rope_parameters),
            "num_position_embeddings": vcfg.num_position_embeddings,
            "patch_size": vcfg.patch_size,
            "temporal_patch_size": vcfg.temporal_patch_size,
            "spatial_merge_size": vcfg.spatial_merge_size,
            "hidden_size": vcfg.hidden_size,
            "intermediate_size": vcfg.intermediate_size,
            "num_heads": vcfg.num_heads,
            "depth": vcfg.depth,
            "out_hidden_size": vcfg.out_hidden_size,
            "hidden_act": vcfg.hidden_act,
            "interp_fn_src": inspect.getsource(mq.get_vision_interpolation_indices_and_weights),
            "pos_fn_src": inspect.getsource(mq.get_vision_position_ids),
            "rope_class_src": inspect.getsource(mq.Qwen4MoeVisionRotaryEmbedding),
        }
        (OUT / "golden_rope_info.json").write_text(json.dumps(rope_info, indent=2))
        manifest["rope_parameters"] = dict(vcfg.rope_parameters)

        # Build exact official pixel_values (patchify 224x224, T=1 -> temporal_patch_size=2, merge_size=2)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5  # [224, 224, 3]
        arr = np.transpose(arr, (2, 0, 1))  # [3, 224, 224]
        patches = np.stack([arr, arr], axis=1)  # [3, 2, 224, 224]
        grid_t, grid_h, grid_w = 1, 224 // 16, 224 // 16  # 1, 14, 14
        ms = 2
        # Reshape into Qwen2VL/Qwen4 patch order: (grid_t, grid_h//ms, ms, grid_w//ms, ms, C, tp, p, p)
        p = patches.reshape(3, 2, grid_h // ms, ms, 16, grid_w // ms, ms, 16)
        p = p.transpose(2, 5, 3, 6, 0, 1, 4, 7)  # (gh//2, gw//2, 2, 2, 3, 2, 16, 16)
        p = p.reshape(grid_t * grid_h * grid_w, 3 * 2 * 16 * 16).astype(np.float32)
        grid_thw = torch.tensor([[grid_t, grid_h, grid_w]], dtype=torch.long)

        # Instantiate model and load exact BF16->FP32 weights (zero mocks!)
        vcfg._attn_implementation = "eager"
        vmodel = Qwen4MoeVisionModel(vcfg).float().eval()
        sd = {k.replace("model.visual.", ""): torch.from_numpy(v) for k, v in raw_f32.items()}
        missing, unexpected = vmodel.load_state_dict(sd, strict=True)
        print(f"Loaded exact vision weights: missing={missing} unexpected={unexpected}")
        with torch.no_grad():
            pv = torch.from_numpy(p)
            out = vmodel(pv, grid_thw=grid_thw)
            pool = out.pooler_output.numpy().astype("<f4")
            # Also save exact patch_embed output & interp indices/weights & block 0 output for surgical debugging!
            ii, iw = mq.get_vision_interpolation_indices_and_weights(
                grid_thw, num_grid_per_side=vmodel.num_grid_per_side,
                mode=vmodel.interpolation_mode, align_corners=vmodel.interpolation_align_corners,
                spatial_merge_size=ms, kwargs={}
            )
            pids = mq.get_vision_position_ids(grid_thw, ms, kwargs={})
            p.astype("<f4").tofile(OUT / "golden_patches_f32.bin")
            pool.tofile(OUT / "golden_pooler_f32.bin")
            (OUT / "golden_grid_thw.json").write_text(json.dumps({
                "grid_thw": [grid_t, grid_h, grid_w],
                "pooler_shape": list(pool.shape),
                "patches_shape": list(p.shape),
                "interp_indices_0": ii[0].tolist(),
                "interp_weights_0": iw[0].tolist(),
                "pos_ids_first8": pids[:8].tolist(),
            }, indent=2))
            golden_ok = True
            print(f"Saved golden_pooler_f32.bin shape={pool.shape} norm={float(np.linalg.norm(pool)):.4f}")
    except Exception as e:
        import traceback
        print("GOLDEN REF SKIPPED:", e)
        traceback.print_exc()

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"DONE in {time.time() - t0:.1f}s | golden_ok={golden_ok}")
    print(subprocess.check_output("ls -lh /kaggle/working/qmxy_vision", shell=True, text=True))

if __name__ == "__main__":
    main()
