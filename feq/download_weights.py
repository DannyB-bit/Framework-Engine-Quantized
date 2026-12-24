#!/usr/bin/env python3
"""Cross-platform resumable weight downloader for FEQ Anywhere model packs.

Supports:
  - qwen4-35b-a3b        -> TheAiCollectiveART/Qwen4-35b-a3b-Anywhere
  - muse-glimmer-1.5-30b -> TheAiCollectiveART/Muse-Glimmer-1.5-30B-Anywhere
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

DEFAULT_REPO = "TheAiCollectiveART/Qwen4-35b-a3b-Anywhere"
CORE_PATTERNS = [
    "weights/kernel_a/*",
    "weights/q4_256/*",
    "weights/mtp_bhdr/*",
    "weights/vision/*",
    "weights/vq4_experts/*",
    "weights/engram_a/*",
    "weights/engram_b/*",
]

MUSE_CORE_PATTERNS = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "LICENSE",
    "NOTICE",
    "README.md",
    "weights/manifest.json",
    "weights/bf16_parity_receipt.json",
    "weights/exact_norms.bin",
    "weights/embed_q8_rows.bin",
    "weights/embed_q8_scales.bin",
    "weights/lm_head.q4_256",
    "weights/attn_q4_256/*",
    "weights/codebooks/*",
]

MODEL_REGISTRY: dict[str, dict] = {
    "qwen4-35b-a3b": {
        "repo_id": "TheAiCollectiveART/Qwen4-35b-a3b-Anywhere",
        "arch": "qwen4_35b_a3b",
        "core_patterns": CORE_PATTERNS,
    },
    "muse-glimmer-1.5-30b": {
        "repo_id": "TheAiCollectiveART/Muse-Glimmer-1.5-30B-Anywhere",
        "arch": "muse_glimmer_1_5_30b",
        "core_patterns": MUSE_CORE_PATTERNS,
    },
}

MODEL_ALIASES: dict[str, str] = {
    "qwen4": "qwen4-35b-a3b",
    "qwen4-35b": "qwen4-35b-a3b",
    "qwen4-35b-a3b": "qwen4-35b-a3b",
    "muse": "muse-glimmer-1.5-30b",
    "muse-glimmer": "muse-glimmer-1.5-30b",
    "muse-glimmer-1.5": "muse-glimmer-1.5-30b",
    "muse-glimmer-1.5-30b": "muse-glimmer-1.5-30b",
}


def resolve_model_key(name: str | None) -> str:
    if not name:
        return "qwen4-35b-a3b"
    key = name.strip().lower()
    if key in MODEL_ALIASES:
        return MODEL_ALIASES[key]
    raise ValueError(f"Unknown model {name!r}; choose from: {', '.join(MODEL_REGISTRY)}")


def resolve_repo_for_model(name: str | None) -> tuple[str, str]:
    key = resolve_model_key(name)
    return key, MODEL_REGISTRY[key]["repo_id"]


def patterns_for_repo(repo_id: str, *, nvq2f68: bool = False, rvq92: bool = False, full: bool = False) -> tuple[list[str], list[str]]:
    if "muse-glimmer" in repo_id.lower():
        patterns = list(MUSE_CORE_PATTERNS)
        if rvq92:
            patterns.append("weights/mlp_rvq92/*")
        if nvq2f68 or not rvq92:
            patterns.append("weights/mlp_nvq2f68/*")
        return patterns, []
    patterns = list(CORE_PATTERNS)
    if rvq92:
        patterns.append("weights/rvq92_experts/*")
    if nvq2f68:
        patterns.append("weights/nvq2f68_experts/*")
    ignore = [] if full else ["weights/q4_256/experts/*"]
    return patterns, ignore


def main() -> None:
    ap = argparse.ArgumentParser(description="Download FEQ Anywhere weights from Hugging Face (resumable)")
    ap.add_argument("--model", default=None, help="Model shortcut: qwen4-35b-a3b | muse-glimmer-1.5-30b")
    ap.add_argument("--repo-id", default=None, help="Explicit Hugging Face repo ID (overrides --model)")
    ap.add_argument("--weights-dir", default=None, help="Destination weights directory")
    ap.add_argument("--full", action="store_true", help="Also download optional exact Q4_256 experts (Qwen4)")
    ap.add_argument("--rvq92", action="store_true", help="Download RVQ92_sym10 quality-tier weights")
    ap.add_argument("--nvq2f68", action="store_true", help="Download FEQ-NVQ2F-68 fast-tier weights")
    args = ap.parse_args()

    if args.repo_id:
        repo_id = args.repo_id
    elif args.model:
        _, repo_id = resolve_repo_for_model(args.model)
    else:
        repo_id = os.environ.get("HF_REPO_ID", DEFAULT_REPO)

    if args.weights_dir:
        out_dir = Path(args.weights_dir).expanduser().resolve()
    elif "muse-glimmer" in repo_id.lower():
        slug = repo_id.replace("/", "--")
        out_dir = (Path.home() / ".cache" / "feq" / "weights" / slug / "weights").resolve()
    else:
        out_dir = Path(os.environ.get("QWEN4_ANYWHERE_DIR", str(Path(__file__).resolve().parent.parent / "weights"))).expanduser().resolve()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        import subprocess
        print("==> Installing huggingface_hub...", flush=True)
        for cmd in (
            [sys.executable, "-m", "pip", "install", "--user", "-U", "huggingface_hub"],
            [sys.executable, "-m", "pip", "install", "--user", "--break-system-packages", "-U", "huggingface_hub"],
            [sys.executable, "-m", "pip", "install", "--break-system-packages", "-U", "huggingface_hub"],
        ):
            if subprocess.call(cmd) == 0:
                break
        else:
            sys.exit("ERROR: Could not install huggingface_hub automatically. Run: pip install huggingface_hub")
        from huggingface_hub import snapshot_download

    out_dir.mkdir(parents=True, exist_ok=True)
    local_root = out_dir.parent if out_dir.name == "weights" else out_dir
    patterns, ignore = patterns_for_repo(repo_id, nvq2f68=args.nvq2f68, rvq92=args.rvq92, full=args.full)

    is_muse = "muse-glimmer" in repo_id.lower()
    if is_muse:
        parts = ["Muse-Glimmer CORE (~4.0 GiB)"]
        if args.nvq2f68 or not args.rvq92:
            parts.append("FEQ-NVQ2F-68 MLP (~5.1 GiB)")
        if args.rvq92:
            parts.append("RVQ92_sym10 MLP (~6.9 GiB)")
    else:
        parts = ["CORE (~29.6 GiB)"]
        if args.nvq2f68:
            parts.append("FEQ-NVQ2F-68 (~8.0 GiB)")
        if args.rvq92:
            parts.append("RVQ92_sym10 (~10.8 GiB)")
        if args.full:
            parts.append("EXACT Q4_256 (~15.2 GiB)")

    print(f"==> Downloading {' + '.join(parts)} from {repo_id} -> {local_root / 'weights'}", flush=True)
    print("    (Resumable: safe to interrupt with Ctrl-C and re-run anytime.)", flush=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_root),
        allow_patterns=patterns,
        ignore_patterns=ignore,
    )
    print(f"==> Weights ready at {local_root / 'weights'}", flush=True)


if __name__ == "__main__":
    main()
