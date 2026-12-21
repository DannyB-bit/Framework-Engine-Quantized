#!/usr/bin/env python3
"""Cross-platform resumable weight downloader for Qwen4-35b-a3b-Anywhere.
Used identically by build_and_run.sh (macOS/Linux), build_windows.ps1 (Windows), and build_android.sh (Android).
"""
from __future__ import annotations
import argparse, os, sys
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Download Qwen4-35b-a3b-Anywhere weights from Hugging Face (resumable)")
    ap.add_argument("--repo-id", default=os.environ.get("HF_REPO_ID", DEFAULT_REPO))
    ap.add_argument("--weights-dir", default=os.environ.get("QWEN4_ANYWHERE_DIR", str(Path(__file__).resolve().parent.parent / "weights")))
    ap.add_argument("--full", action="store_true", help="Also download optional 15.23 GiB exact Q4_256 experts (--exact-q4)")
    ap.add_argument("--rvq92", action="store_true", help="Also download optional 10.78 GiB RVQ92_sym10 middle-tier experts (--rvq92)")
    ap.add_argument("--nvq2f68", action="store_true", help="Also download optional 7.97 GiB FEQ-NVQ2F-68 fast vpshufb experts (--nvq2f68)")
    args = ap.parse_args()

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
            sys.exit("ERROR: Could not install huggingface_hub automatically. Create a venv or run: pip install huggingface_hub")
        from huggingface_hub import snapshot_download

    out_dir = Path(args.weights_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # snapshot_download places repo folder weights/* into <local_dir>/weights/
    local_root = out_dir.parent if out_dir.name == "weights" else out_dir
    patterns = list(CORE_PATTERNS)
    if args.rvq92:
        patterns.append("weights/rvq92_experts/*")
    if args.nvq2f68:
        patterns.append("weights/nvq2f68_experts/*")
    ignore = [] if args.full else ["weights/q4_256/experts/*"]
    parts = ["CORE (~29.6 GiB)"]
    if args.nvq2f68:
        parts.append("FEQ-NVQ2F-68 (~8.0 GiB)")
    if args.rvq92:
        parts.append("RVQ92_sym10 (~10.8 GiB)")
    if args.full:
        parts.append("EXACT Q4_256 (~15.2 GiB)")
    label = " + ".join(parts)
    print(f"==> Downloading {label} from {args.repo_id} -> {local_root / 'weights'}", flush=True)
    print("    (Resumable: safe to interrupt with Ctrl-C and re-run anytime.)", flush=True)
    snapshot_download(
        repo_id=args.repo_id,
        local_dir=str(local_root),
        allow_patterns=patterns,
        ignore_patterns=ignore,
    )
    print(f"==> Weights ready at {local_root / 'weights'}", flush=True)


if __name__ == "__main__":
    main()
