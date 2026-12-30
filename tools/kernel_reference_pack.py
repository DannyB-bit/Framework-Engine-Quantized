#!/usr/bin/env python3
"""Index & validate OpenFrontier-10K's 1,440 CUDA/Triton kernel solutions for FEQ GPU work.

Categorizes kernels by GPU optimization pattern mapped to feq/qmxy_gpu_cuda.cu targets:
  - warp_shuffle       -> q4_256_batch_kernel / vq4_batch_kernel reductions
  - shared_mem_tiling  -> GEMV / MoE batched tile reuse
  - fused_norm_act     -> RMSNorm + SiLU/SwiGLU fusion
  - vectorized_io      -> float4 / int4 / uint4 coalesced loads
  - triton_autotune    -> autotuned block-size references
  - cuda_load_inline   -> PyTorch C++/CUDA inline extension reference.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

FEQ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FEQ_ROOT / "benchmarks"))

from openfrontier_verifiers import ensure_parquet, strip_think, verify_kernel_ast

PATTERNS = {
    "warp_shuffle": re.compile(r"__shfl_down_sync|__shfl_xor_sync|__shfl_sync"),
    "shared_mem_tiling": re.compile(r"__shared__"),
    "fused_norm_act": re.compile(r"(?:rms_?norm|layernorm).{0,200}(?:silu|gelu|swiglu|rsqrt)", re.S | re.I),
    "vectorized_io": re.compile(r"\b(?:float4|half2|bfloat162|uint4|int4)\b"),
    "triton_autotune": re.compile(r"@triton\.autotune|triton\.jit"),
    "cuda_load_inline": re.compile(r"\bload_inline\b"),
}

FEQ_CUDA_TARGETS = {
    "warp_shuffle": "feq/qmxy_gpu_cuda.cu:warp32_sum_f32 / warp32_sum_i32",
    "shared_mem_tiling": "feq/qmxy_gpu_cuda.cu:q4_256_batch_kernel (tile activation reuse)",
    "fused_norm_act": "feq/qmxy_gpu_cuda.cu (future fused RMSNorm+quantize pass)",
    "vectorized_io": "feq/qmxy_gpu_cuda.cu:q4_256_batch_kernel (float4/uint4 loads)",
    "triton_autotune": "FEQ block/warp sizing sweep reference",
    "cuda_load_inline": "PyTorch parity/benchmark harness template",
}


def build_kernel_pack(cache_dir: str | None = None, out_path: Path | None = None) -> dict:
    import pyarrow.parquet as pq

    tbl = pq.read_table(ensure_parquet("default", cache_dir), columns=["id", "domain", "source", "solution"])
    cat_counts: Counter[str] = Counter()
    valid_ast = 0
    total = 0
    entries: list[dict] = []
    for i in range(tbl.num_rows):
        if tbl["domain"][i].as_py() != "kernel":
            continue
        total += 1
        sol = strip_think(tbl["solution"][i].as_py() or "")
        ast_ok = verify_kernel_ast(sol)["ok"]
        if ast_ok:
            valid_ast += 1
        tags = [k for k, rx in PATTERNS.items() if rx.search(sol)]
        for t in tags:
            cat_counts[t] += 1
        entries.append({
            "id": tbl["id"][i].as_py(),
            "source": tbl["source"][i].as_py(),
            "ast_valid": ast_ok,
            "patterns": tags,
            "chars": len(sol),
        })
    pack = {
        "schema": "feq-kernel-reference-pack/v1",
        "total_kernels": total,
        "ast_valid_kernels": valid_ast,
        "pattern_counts": dict(cat_counts.most_common()),
        "feq_cuda_targets": FEQ_CUDA_TARGETS,
        "entries": entries,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(pack, indent=2), encoding="utf-8")
    return pack


def _self_test(cache_dir: str | None = None) -> int:
    pack = build_kernel_pack(cache_dir=cache_dir)
    assert pack["total_kernels"] >= 1400, pack["total_kernels"]
    assert pack["ast_valid_kernels"] >= 1000, pack["ast_valid_kernels"]
    assert pack["pattern_counts"].get("warp_shuffle", 0) > 0
    assert pack["pattern_counts"].get("vectorized_io", 0) > 0
    print(
        f"KERNEL_REFERENCE_PACK_SELF_TEST: PASS "
        f"(total={pack['total_kernels']}, ast_valid={pack['ast_valid_kernels']}, patterns={pack['pattern_counts']})"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _self_test(args.cache_dir)
    pack = build_kernel_pack(args.cache_dir, Path(args.out) if args.out else None)
    print(json.dumps({k: v for k, v in pack.items() if k != "entries"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
