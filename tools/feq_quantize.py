#!/usr/bin/env python3
"""FEQ (Framework, Engine & Quantized Packaging) generic codec tool.

Implements the authentic FEQ binary specs (see docs/SPEC.md) for ANY model:
  - FWHT-256      : normalized 256-point Fast Walsh-Hadamard pre-rotation
  - Q4_256_FWHT   : 130 B / 256 weights (4.0625 bpw, LS-fitted FP16 scale)
  - VQ4_256       :  66 B / 256 weights (2.0625 bpw, 128x4 antipodal LUT + FP16 scale)
  - Q8_row        : symmetric int8 per-row + float32 row scale

`--selftest` runs with ZERO third-party dependencies (pure Python stdlib).
`encode-tensor` supports real `.safetensors` shards (requires `numpy` + `safetensors`).
"""
from __future__ import annotations
import argparse, math, struct, sys
from pathlib import Path


def fwht256_inplace(buf: list[float], off: int = 0) -> None:
    """Normalized self-inverse 256-point Fast Walsh-Hadamard Transform."""
    step = 1
    while step < 256:
        stride = step << 1
        for i in range(0, 256, stride):
            base = off + i
            for j in range(step):
                a = buf[base + j]
                b = buf[base + j + step]
                buf[base + j] = a + b
                buf[base + j + step] = a - b
        step = stride
    inv = 1.0 / 16.0
    for j in range(256):
        buf[off + j] *= inv


def f32_to_f16_bytes(val: float) -> bytes:
    return struct.pack("<e", val)


def f16_bytes_to_f32(raw: bytes, off: int = 0) -> float:
    return float(struct.unpack_from("<e", raw, off)[0])


def fit_q4_256_scale(w256: list[float]) -> tuple[float, list[int]]:
    """Least-squares-fitted Q4_256 scale + quantized nibbles u in [0, 15]."""
    amax = max(abs(v) for v in w256)
    if amax < 1e-12:
        return 0.0, [8] * 256
    sc = amax / 7.0
    q = [0] * 256
    for _ in range(3):
        inv = 1.0 / sc if sc > 1e-20 else 0.0
        num = 0.0
        den = 0.0
        for i, v in enumerate(w256):
            qi = int(round(v * inv))
            if qi < -8:
                qi = -8
            elif qi > 7:
                qi = 7
            q[i] = qi
            num += v * qi
            den += qi * qi
        if den > 0.0 and num > 0.0:
            sc = num / den
    # Round-trip through IEEE-754 FP16 so reported SNR matches exact on-disk scale!
    sc_f16 = float(struct.unpack("<e", struct.pack("<e", sc))[0])
    return sc_f16, [qi + 8 for qi in q]


def encode_q4_256_row(row: list[float]) -> bytes:
    if len(row) % 256 != 0:
        raise ValueError(f"Q4_256 requires cols % 256 == 0, got {len(row)}")
    out = bytearray()
    work = list(row)
    for b in range(0, len(work), 256):
        fwht256_inplace(work, b)
        sc, u = fit_q4_256_scale(work[b : b + 256])
        for g in range(8):
            go = g * 32
            for j in range(16):
                out.append((u[go + j] & 0x0F) | ((u[go + 16 + j] & 0x0F) << 4))
        out.extend(f32_to_f16_bytes(sc))
    return bytes(out)


def decode_q4_256_row(blob: bytes, cols: int) -> list[float]:
    n_blk = cols // 256
    out = [0.0] * cols
    for b in range(n_blk):
        bo = b * 130
        sc = f16_bytes_to_f32(blob, bo + 128)
        base = b * 256
        for g in range(8):
            po = bo + g * 16
            go = base + g * 32
            for j in range(16):
                v = blob[po + j]
                out[go + j] = float((v & 0x0F) - 8) * sc
                out[go + 16 + j] = float((v >> 4) - 8) * sc
        fwht256_inplace(out, base)
    return out


def load_vq4_lut(path: Path) -> list[tuple[float, float, float, float]]:
    raw = path.read_bytes()
    if len(raw) != 128 * 4 * 4:
        raise ValueError(f"Expected 2048-byte 128x4 f32 LUT, got {len(raw)} bytes at {path}")
    vals = struct.unpack("<512f", raw)
    return [(vals[i * 4], vals[i * 4 + 1], vals[i * 4 + 2], vals[i * 4 + 3]) for i in range(128)]


def encode_vq4_256_row(row: list[float], lut: list[tuple[float, float, float, float]]) -> bytes:
    """Exact antipodal 4D VQ4_256 encoder (64 bytes codes + 2 bytes LS-fitted FP16 scale)."""
    if len(row) % 256 != 0:
        raise ValueError(f"VQ4_256 requires cols % 256 == 0, got {len(row)}")
    lut_n2 = [v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3] for v in lut]
    out = bytearray()
    for b in range(0, len(row), 256):
        codes = bytearray(64)
        num = 0.0
        den = 0.0
        for c in range(64):
            o = b + c * 4
            w0, w1, w2, w3 = row[o], row[o + 1], row[o + 2], row[o + 3]
            best_score = -1.0
            best_code = 0
            best_dot = 0.0
            for idx, (l0, l1, l2, l3) in enumerate(lut):
                d = w0 * l0 + w1 * l1 + w2 * l2 + w3 * l3
                ad = abs(d)
                n2 = lut_n2[idx]
                sc_val = (ad * ad) / n2 if n2 > 1e-20 else 0.0
                if sc_val > best_score:
                    best_score = sc_val
                    best_code = idx | (0x80 if d < 0.0 else 0)
                    best_dot = ad
            codes[c] = best_code
            num += best_dot
            den += lut_n2[best_code & 0x7F]
        sc = (num / den) if den > 1e-20 else 0.0
        out.extend(codes)
        out.extend(f32_to_f16_bytes(sc))
    return bytes(out)


def decode_vq4_256_row(blob: bytes, cols: int, lut: list[tuple[float, float, float, float]]) -> list[float]:
    n_blk = cols // 256
    out = [0.0] * cols
    for b in range(n_blk):
        bo = b * 66
        sc = f16_bytes_to_f32(blob, bo + 64)
        base = b * 256
        for c in range(64):
            code = blob[bo + c]
            sgn = -sc if (code & 0x80) else sc
            l0, l1, l2, l3 = lut[code & 0x7F]
            o = base + c * 4
            out[o] = l0 * sgn
            out[o + 1] = l1 * sgn
            out[o + 2] = l2 * sgn
            out[o + 3] = l3 * sgn
    return out


def encode_q8_row(row: list[float]) -> tuple[bytes, float]:
    amax = max(abs(v) for v in row)
    sc = (amax / 127.0) if amax > 1e-12 else 1.0
    inv = 1.0 / sc
    q = bytearray(len(row))
    for i, v in enumerate(row):
        qi = int(round(v * inv))
        qi = -127 if qi < -127 else (127 if qi > 127 else qi)
        q[i] = qi & 0xFF
    return bytes(q), sc


def decode_q8_row(q: bytes, sc: float) -> list[float]:
    return [float(b - 256 if b >= 128 else b) * sc for b in q]


def metrics(ref: list[float], rec: list[float]) -> tuple[float, float, float]:
    sig = sum(a * a for a in ref)
    err = sum((a - b) * (a - b) for a, b in zip(ref, rec))
    dot = sum(a * b for a, b in zip(ref, rec))
    rec_n = sum(b * b for b in rec)
    snr_db = 10.0 * math.log10(sig / err) if err > 1e-30 else float("inf")
    cos = dot / math.sqrt(sig * rec_n) if sig > 0 and rec_n > 0 else 0.0
    max_e = max(abs(a - b) for a, b in zip(ref, rec))
    return snr_db, cos, max_e


def cmd_selftest(lut_path: Path | None) -> None:
    # Deterministic heavy-tailed Gaussian-like test row with 2 outliers (proves FWHT lift!)
    import random
    rng = random.Random(42)
    row = [rng.gauss(0.0, 0.02) for _ in range(1024)]
    row[17] = 0.45
    row[519] = -0.38

    # 1. FWHT self-inverse check
    tmp = list(row)
    for b in range(0, 1024, 256):
        fwht256_inplace(tmp, b)
        fwht256_inplace(tmp, b)
    _, _, fwht_err = metrics(row, tmp)
    print(f"FWHT-256 roundtrip max_err : {fwht_err:.3e}")

    # 2. Q4_256_FWHT (130 B / 256w)
    q4_blob = encode_q4_256_row(row)
    q4_rec = decode_q4_256_row(q4_blob, 1024)
    snr, cos, me = metrics(row, q4_rec)
    print(f"Q4_256_FWHT ({len(q4_blob):4d} B, 4.06 bpw): SNR={snr:6.2f} dB  cos={cos:.6f}  max_err={me:.4e}")

    # 3. Q8_row
    q8_b, q8_sc = encode_q8_row(row)
    q8_rec = decode_q8_row(q8_b, q8_sc)
    snr, cos, me = metrics(row, q8_rec)
    print(f"Q8_row      ({len(q8_b)+4:4d} B, 8.03 bpw): SNR={snr:6.2f} dB  cos={cos:.6f}  max_err={me:.4e}")

    # 4. VQ4_256 (66 B / 256w) using real antipodal codebook
    if lut_path and lut_path.exists():
        lut = load_vq4_lut(lut_path)
        vq_blob = encode_vq4_256_row(row, lut)
        vq_rec = decode_vq4_256_row(vq_blob, 1024, lut)
        snr, cos, me = metrics(row, vq_rec)
        print(f"VQ4_256     ({len(vq_blob):4d} B, 2.06 bpw): SNR={snr:6.2f} dB  cos={cos:.6f}  max_err={me:.4e}")
    else:
        print("VQ4_256     : skipped (pass --lut feq/vq4_lut_128x4_f32.bin)")

    assert fwht_err < 1e-12, f"FWHT inverse error too high: {fwht_err}"
    print("FEQ_QUANTIZE_SELFTEST_PASS")


def cmd_encode_tensor(args: argparse.Namespace) -> None:
    try:
        import numpy as np
        from safetensors import safe_open
    except ImportError:
        sys.exit("ERROR: encode-tensor requires `numpy` and `safetensors`: pip install numpy safetensors")

    with safe_open(str(args.input), framework="numpy", device="cpu") as f:
        mat = np.asarray(f.get_tensor(args.tensor), dtype=np.float32)
    if mat.ndim != 2:
        sys.exit(f"ERROR: expected 2D tensor, got shape {mat.shape}")
    rows, cols = mat.shape
    if args.format in ("q4_256", "vq4_256") and cols % 256 != 0:
        sys.exit(f"ERROR: {args.format} requires cols % 256 == 0, got {cols}")

    lut = load_vq4_lut(args.lut) if args.format == "vq4_256" else None
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sig_sum = 0.0
    err_sum = 0.0
    with out_p.open("wb") as wf:
        if args.format == "q8_row":
            scales = bytearray()
            for r in range(rows):
                rv = mat[r].tolist()
                qb, sc = encode_q8_row(rv)
                wf.write(qb)
                scales.extend(struct.pack("<f", sc))
                rec = decode_q8_row(qb, sc)
                sig_sum += sum(x * x for x in rv)
                err_sum += sum((x - y) * (x - y) for x, y in zip(rv, rec))
            out_p.with_suffix(out_p.suffix + ".scales_f32").write_bytes(scales)
        elif args.format == "q4_256":
            for r in range(rows):
                rv = mat[r].tolist()
                b = encode_q4_256_row(rv)
                wf.write(b)
                rec = decode_q4_256_row(b, cols)
                sig_sum += sum(x * x for x in rv)
                err_sum += sum((x - y) * (x - y) for x, y in zip(rv, rec))
        elif args.format == "vq4_256":
            assert lut is not None
            for r in range(rows):
                rv = mat[r].tolist()
                b = encode_vq4_256_row(rv, lut)
                wf.write(b)
                rec = decode_vq4_256_row(b, cols, lut)
                sig_sum += sum(x * x for x in rv)
                err_sum += sum((x - y) * (x - y) for x, y in zip(rv, rec))
    snr_db = 10.0 * math.log10(sig_sum / err_sum) if err_sum > 1e-30 else float("inf")
    print(f"Encoded {args.tensor} {mat.shape} -> {out_p} ({out_p.stat().st_size} B, SNR={snr_db:.2f} dB)")


def main() -> None:
    ap = argparse.ArgumentParser(description="FEQ generic weight codec (Q4_256_FWHT, VQ4_256, Q8_row)")
    sub = ap.add_subparsers(dest="cmd")

    ap.add_argument("--selftest", action="store_true", help="Run zero-dep self-test (roundtrip + SNR)")
    ap.add_argument("--lut", type=Path, default=Path(__file__).resolve().parent.parent / "feq/vq4_lut_128x4_f32.bin")

    et = sub.add_parser("encode-tensor", help="Encode a single 2D .safetensors tensor to FEQ format")
    et.add_argument("--input", type=Path, required=True)
    et.add_argument("--tensor", required=True)
    et.add_argument("--format", choices=["q4_256", "vq4_256", "q8_row"], required=True)
    et.add_argument("--lut", type=Path, default=Path(__file__).resolve().parent.parent / "feq/vq4_lut_128x4_f32.bin")
    et.add_argument("--out", type=Path, required=True)

    args = ap.parse_args()
    if args.selftest or args.cmd is None:
        cmd_selftest(args.lut)
    elif args.cmd == "encode-tensor":
        cmd_encode_tensor(args)


if __name__ == "__main__":
    main()
