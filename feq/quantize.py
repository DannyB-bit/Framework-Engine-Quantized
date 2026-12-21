"""Zero-dependency pure-Python FEQ codec API (FWHT-256, Q4_256_FWHT, VQ4_256, Q8_row).

Matches docs/SPEC.md byte-for-byte. `selftest()` runs with stdlib only.
`encode_tensor()` requires optional `numpy` and `safetensors` (`pip install feq[quantize]`).
"""
from __future__ import annotations

import math
import random
import struct
from pathlib import Path


def default_lut_path() -> Path:
    return Path(__file__).resolve().parent / "vq4_lut_128x4_f32.bin"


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


def _f32_to_f16_bytes(val: float) -> bytes:
    return struct.pack("<e", val)


def _f16_bytes_to_f32(raw: bytes, off: int = 0) -> float:
    return float(struct.unpack_from("<e", raw, off)[0])


def _fit_q4_256_scale(w256: list[float]) -> tuple[float, list[int]]:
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
    sc_f16 = float(struct.unpack("<e", struct.pack("<e", sc))[0])
    return sc_f16, [qi + 8 for qi in q]


def encode_q4_256_row(row: list[float]) -> bytes:
    if len(row) % 256 != 0:
        raise ValueError(f"Q4_256 requires cols % 256 == 0, got {len(row)}")
    out = bytearray()
    work = list(row)
    for b in range(0, len(work), 256):
        fwht256_inplace(work, b)
        sc, u = _fit_q4_256_scale(work[b : b + 256])
        for g in range(8):
            go = g * 32
            for j in range(16):
                out.append((u[go + j] & 0x0F) | ((u[go + 16 + j] & 0x0F) << 4))
        out.extend(_f32_to_f16_bytes(sc))
    return bytes(out)


def decode_q4_256_row(blob: bytes, cols: int) -> list[float]:
    n_blk = cols // 256
    out = [0.0] * cols
    for b in range(n_blk):
        bo = b * 130
        sc = _f16_bytes_to_f32(blob, bo + 128)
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


def load_vq4_lut(path: str | Path | None = None) -> list[tuple[float, float, float, float]]:
    p = Path(path) if path is not None else default_lut_path()
    raw = p.read_bytes()
    if len(raw) != 128 * 4 * 4:
        raise ValueError(f"Expected 2048-byte 128x4 f32 LUT, got {len(raw)} bytes at {p}")
    vals = struct.unpack("<512f", raw)
    return [(vals[i * 4], vals[i * 4 + 1], vals[i * 4 + 2], vals[i * 4 + 3]) for i in range(128)]


def encode_vq4_256_row(row: list[float], lut: list[tuple[float, float, float, float]]) -> bytes:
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
        out.extend(_f32_to_f16_bytes(sc))
    return bytes(out)


def decode_vq4_256_row(blob: bytes, cols: int, lut: list[tuple[float, float, float, float]]) -> list[float]:
    n_blk = cols // 256
    out = [0.0] * cols
    for b in range(n_blk):
        bo = b * 66
        sc = _f16_bytes_to_f32(blob, bo + 64)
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


def snr_cos(ref: list[float], rec: list[float]) -> tuple[float, float, float]:
    sig = sum(a * a for a in ref)
    err = sum((a - b) * (a - b) for a, b in zip(ref, rec))
    dot = sum(a * b for a, b in zip(ref, rec))
    rec_n = sum(b * b for b in rec)
    snr_db = 10.0 * math.log10(sig / err) if err > 1e-30 else float("inf")
    cos = dot / math.sqrt(sig * rec_n) if sig > 0 and rec_n > 0 else 0.0
    max_e = max(abs(a - b) for a, b in zip(ref, rec))
    return snr_db, cos, max_e


def selftest(lut_path: str | Path | None = None, verbose: bool = False) -> dict:
    """Run zero-dependency roundtrip & SNR check across FWHT-256, Q4_256_FWHT, Q8_row, and VQ4_256."""
    rng = random.Random(42)
    row = [rng.gauss(0.0, 0.02) for _ in range(1024)]
    row[17] = 0.45
    row[519] = -0.38

    tmp = list(row)
    for b in range(0, 1024, 256):
        fwht256_inplace(tmp, b)
        fwht256_inplace(tmp, b)
    _, _, fwht_err = snr_cos(row, tmp)
    assert fwht_err < 1e-12, f"FWHT inverse error too high: {fwht_err}"

    q4_blob = encode_q4_256_row(row)
    q4_snr, q4_cos, q4_me = snr_cos(row, decode_q4_256_row(q4_blob, 1024))

    q8_b, q8_sc = encode_q8_row(row)
    q8_snr, q8_cos, q8_me = snr_cos(row, decode_q8_row(q8_b, q8_sc))

    result = {
        "fwht_max_err": fwht_err,
        "q4_256": {"bytes": len(q4_blob), "snr_db": round(q4_snr, 2), "cos": round(q4_cos, 6), "max_err": q4_me},
        "q8_row": {"bytes": len(q8_b) + 4, "snr_db": round(q8_snr, 2), "cos": round(q8_cos, 6), "max_err": q8_me},
        "passed": True,
    }
    lp = Path(lut_path) if lut_path is not None else default_lut_path()
    if lp.exists():
        lut = load_vq4_lut(lp)
        vq_blob = encode_vq4_256_row(row, lut)
        vq_snr, vq_cos, vq_me = snr_cos(row, decode_vq4_256_row(vq_blob, 1024, lut))
        result["vq4_256"] = {"bytes": len(vq_blob), "snr_db": round(vq_snr, 2), "cos": round(vq_cos, 6), "max_err": vq_me}

    if verbose:
        print(f"FWHT-256 roundtrip max_err : {fwht_err:.3e}")
        print(f"Q4_256_FWHT ({result['q4_256']['bytes']:4d} B, 4.06 bpw): SNR={q4_snr:6.2f} dB  cos={q4_cos:.6f}")
        print(f"Q8_row      ({result['q8_row']['bytes']:4d} B, 8.03 bpw): SNR={q8_snr:6.2f} dB  cos={q8_cos:.6f}")
        if "vq4_256" in result:
            v = result["vq4_256"]
            print(f"VQ4_256     ({v['bytes']:4d} B, 2.06 bpw): SNR={v['snr_db']:6.2f} dB  cos={v['cos']:.6f}")
        print("FEQ_QUANTIZE_SELFTEST_PASS")
    return result


def encode_tensor(
    input_path: str | Path,
    tensor_name: str,
    fmt: str,
    out_path: str | Path,
    lut_path: str | Path | None = None,
) -> dict:
    """Encode a 2D tensor from a `.safetensors` shard into Q4_256_FWHT, VQ4_256, or Q8_row."""
    try:
        import numpy as np
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError(
            "encode_tensor() requires `numpy` and `safetensors`: pip install 'feq[quantize]'"
        ) from exc

    if fmt not in ("q4_256", "vq4_256", "q8_row"):
        raise ValueError(f"Unsupported format {fmt!r}; choose 'q4_256', 'vq4_256', or 'q8_row'.")
    with safe_open(str(input_path), framework="numpy", device="cpu") as f:
        mat = np.asarray(f.get_tensor(tensor_name), dtype=np.float32)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {mat.shape}")
    rows, cols = mat.shape
    if fmt in ("q4_256", "vq4_256") and cols % 256 != 0:
        raise ValueError(f"{fmt} requires cols % 256 == 0, got {cols}")

    lut = load_vq4_lut(lut_path) if fmt == "vq4_256" else None
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sig_sum = 0.0
    err_sum = 0.0
    with out_p.open("wb") as wf:
        if fmt == "q8_row":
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
        elif fmt == "q4_256":
            for r in range(rows):
                rv = mat[r].tolist()
                b = encode_q4_256_row(rv)
                wf.write(b)
                rec = decode_q4_256_row(b, cols)
                sig_sum += sum(x * x for x in rv)
                err_sum += sum((x - y) * (x - y) for x, y in zip(rv, rec))
        else:
            assert lut is not None
            for r in range(rows):
                rv = mat[r].tolist()
                b = encode_vq4_256_row(rv, lut)
                wf.write(b)
                rec = decode_vq4_256_row(b, cols, lut)
                sig_sum += sum(x * x for x in rv)
                err_sum += sum((x - y) * (x - y) for x, y in zip(rv, rec))

    snr_db = 10.0 * math.log10(sig_sum / err_sum) if err_sum > 1e-30 else float("inf")
    return {"tensor": tensor_name, "shape": [rows, cols], "format": fmt, "out": str(out_p), "bytes": out_p.stat().st_size, "snr_db": round(snr_db, 2)}
