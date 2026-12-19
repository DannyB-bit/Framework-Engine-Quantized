#!/usr/bin/env python3
"""Qwen4 image -> patch_embed binary converter (portable: macOS sips zero-dep, Linux/Windows Pillow+NumPy).
Supports PNG, JPG, HEIC, WebP, TIFF, BMP, GIF.
Header: 4 x uint32_t little-endian = (grid_h, grid_w, 0, 0), followed by float32[grid_h*grid_w, 3*2*16*16].
"""
from __future__ import annotations
import argparse, array, struct, subprocess, sys, tempfile
from pathlib import Path

def read_bmp_rgb(bmp_path: str) -> tuple[int, int, list[int]]:
    data = Path(bmp_path).read_bytes()
    if data[:2] != b"BM":
        raise ValueError("Expected BMP from sips")
    pix_off = struct.unpack_from("<I", data, 10)[0]
    dib_sz  = struct.unpack_from("<I", data, 14)[0]
    w, h    = struct.unpack_from("<ii", data, 18)
    bpp     = struct.unpack_from("<H", data, 28)[0]
    comp    = struct.unpack_from("<I", data, 30)[0] if dib_sz >= 40 else 0
    if bpp not in (24, 32) or comp not in (0, 3):
        raise ValueError(f"Unsupported BMP format bpp={bpp} comp={comp}")
    top_down = h < 0
    h = abs(h)
    step = bpp // 8
    row_stride = ((w * step + 3) // 4) * 4
    rgb = [0] * (h * w * 3)
    for y in range(h):
        sy = y if top_down else (h - 1 - y)
        base = pix_off + sy * row_stride
        out_base = y * w * 3
        for x in range(w):
            p = base + x * step
            b, g, r = data[p], data[p + 1], data[p + 2]
            oi = out_base + x * 3
            rgb[oi] = r
            rgb[oi + 1] = g
            rgb[oi + 2] = b
    return w, h, rgb

def _load_resized_rgb(img_path: str, max_side: int) -> tuple[int, int, list[int]]:
    if sys.platform == "darwin":
        try:
            info = subprocess.check_output(
                ["sips", "-g", "pixelWidth", "-g", "pixelHeight", img_path],
                text=True, stderr=subprocess.DEVNULL,
            )
            w = h = 0
            for ln in info.splitlines():
                if "pixelWidth:" in ln: w = int(ln.split(":")[1].strip())
                if "pixelHeight:" in ln: h = int(ln.split(":")[1].strip())
            if w <= 0 or h <= 0:
                raise ValueError(f"Could not read dimensions of {img_path}: {info}")
            scale = min(1.0, max_side / max(w, h))
            nw = max(32, int(round(w * scale / 32.0)) * 32)
            nh = max(32, int(round(h * scale / 32.0)) * 32)
            with tempfile.NamedTemporaryFile(suffix=".bmp", delete=True) as tf:
                subprocess.check_call(
                    ["sips", "-s", "format", "bmp", "-z", str(nh), str(nw), img_path, "--out", tf.name],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                bw, bh, rgb = read_bmp_rgb(tf.name)
            assert bw == nw and bh == nh, f"sips size mismatch {bw}x{bh} vs {nw}x{nh}"
            return nw, nh, rgb
        except FileNotFoundError:
            pass
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Image preprocessing requires macOS built-in `sips` or Pillow (`pip install pillow`)."
        ) from exc
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = min(1.0, max_side / max(w, h))
        nw = max(32, int(round(w * scale / 32.0)) * 32)
        nh = max(32, int(round(h * scale / 32.0)) * 32)
        if (nw, nh) != (w, h):
            resample = getattr(getattr(Image, "Resampling", Image), "BICUBIC")
            im = im.resize((nw, nh), resample)
        raw = im.tobytes()
    return nw, nh, list(raw)

def convert_image_to_patches(img_path: str, out_bin: str, max_side: int = 224) -> tuple[int, int]:
    nw, nh, rgb = _load_resized_rgb(img_path, max_side)
    gh, gw = nh // 16, nw // 16
    # Exact Qwen4 patch order: [gh//2, gw//2, 2, 2, 3, 2, 16, 16] normalized (px/255 - 0.5)/0.5
    inv = 2.0 / 255.0
    out = array.array("f")
    for mr in range(gh // 2):
        for mc in range(gw // 2):
            for dr in range(2):
                for dc in range(2):
                    pr = mr * 2 + dr
                    pc = mc * 2 + dc
                    for ch in range(3):
                        # Same 16x16 spatial block duplicated across tp=0 and tp=1
                        blk = []
                        for y in range(16):
                            iy = pr * 16 + y
                            row_off = (iy * nw + pc * 16) * 3 + ch
                            for x in range(16):
                                blk.append(rgb[row_off + x * 3] * inv - 1.0)
                        out.extend(blk)
                        out.extend(blk)
    Path(out_bin).write_bytes(struct.pack("<IIII", gh, gw, 0, 0) + out.tobytes())
    return gh, gw

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("out_bin")
    ap.add_argument("--max-side", type=int, default=224, help="Max edge in px (224=49 img toks, 448=196 img toks)")
    args = ap.parse_args()
    gh, gw = convert_image_to_patches(args.image, args.out_bin, args.max_side)
    print(f"Wrote {args.out_bin}: grid=({gh}x{gw}) -> {(gh//2)*(gw//2)} vision tokens")

if __name__ == "__main__":
    main()
