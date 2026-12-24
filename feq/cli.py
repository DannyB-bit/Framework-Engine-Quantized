"""Unified `feq` command-line interface (TheAiCollective.art — Autonomous Recycled Tech)."""
from __future__ import annotations

import argparse
import sys

from . import __version__
from ._build import ensure_built
from .download_weights import resolve_repo_for_model
from .model import Model
from .quantize import encode_tensor, selftest
from .server import serve


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(
            f"feq v{__version__} — TheAiCollective.art (Autonomous Recycled Tech)\n\n"
            "Commands:\n"
            "  feq chat [args...]        Interactive multimodal terminal chat (+ /mode auto|exact|turbo|canp)\n"
            "  feq run \"prompt\" [opts]   One-shot text/vision generation\n"
            "  feq serve [opts]          OpenAI-compatible /v1/chat/completions HTTP server\n"
            "  feq tune [args...]        Inspect hardware & run microbenchmark tuner\n"
            "  feq build [--force]       Compile pure-C11 SIMD/GPU binaries into ~/.cache/feq/bin\n"
            "  feq download [args...]    Resumable Hugging Face weight pack downloader\n"
            "  feq selftest              Zero-dependency codec roundtrip & SNR self-test\n"
            "  feq quantize [opts]       Encode a 2D .safetensors tensor to FEQ format\n"
            "  feq --version             Print installed FEQ version\n"
        )
        return

    cmd, rest = argv[0], argv[1:]
    if cmd in ("--version", "-V", "version"):
        print(f"feq {__version__}")
        return
    if cmd == "chat":
        from . import chat_qwen4
        sys.argv = ["feq chat"] + rest
        chat_qwen4.main()
        return
    if cmd == "tune":
        from . import autotune
        sys.argv = ["feq tune"] + rest
        autotune.main()
        return
    if cmd == "download":
        from . import download_weights
        sys.argv = ["feq download"] + rest
        download_weights.main()
        return
    if cmd == "selftest":
        selftest(verbose=True)
        return
    if cmd == "build":
        ap = argparse.ArgumentParser(prog="feq build")
        ap.add_argument("--force", action="store_true")
        ap.add_argument("--target", choices=["all", "qwen4", "muse-glimmer"], default="all")
        args = ap.parse_args(rest)
        if args.target in ("all", "qwen4"):
            p = ensure_built("qmxy_qwen4_256", force=args.force)
            print(f"Built FEQ Qwen4 engine -> {p}")
        if args.target in ("all", "muse-glimmer"):
            p2 = ensure_built("qmxy_muse_glimmer_30b", force=args.force)
            print(f"Built FEQ Muse-Glimmer engine -> {p2}")
        return
    if cmd == "quantize":
        ap = argparse.ArgumentParser(prog="feq quantize")
        ap.add_argument("--input", required=True)
        ap.add_argument("--tensor", required=True)
        ap.add_argument("--format", choices=["q4_256", "vq4_256", "q8_row"], required=True)
        ap.add_argument("--out", required=True)
        ap.add_argument("--lut", default=None)
        args = ap.parse_args(rest)
        res = encode_tensor(args.input, args.tensor, args.format, args.out, lut_path=args.lut)
        print(f"Encoded {res['tensor']} {res['shape']} -> {res['out']} ({res['bytes']} B, SNR={res['snr_db']:.2f} dB)")
        return
    if cmd == "run":
        ap = argparse.ArgumentParser(prog="feq run")
        ap.add_argument("prompt")
        ap.add_argument("--model", default=None, help="Model shortcut: qwen4-35b-a3b | muse-glimmer-1.5-30b")
        ap.add_argument("--weights-dir", default=None)
        ap.add_argument("--mode", choices=["auto", "exact", "turbo", "canp"], default="auto")
        ap.add_argument("--gen", type=int, default=256)
        ap.add_argument("--no-think", action="store_true")
        ap.add_argument("--nvq2f68", action="store_true", default=False)
        ap.add_argument("--rvq92", action="store_true", default=False)
        ap.add_argument("--image", default=None)
        ap.add_argument("--lru-mb", type=int, default=None)
        ap.add_argument("--threads", type=int, default=None)
        ap.add_argument("--io-threads", type=int, default=None)
        args = ap.parse_args(rest)
        _, default_repo = resolve_repo_for_model(args.model)
        wdir = args.weights_dir or default_repo
        use_nvq = True if (not args.rvq92 and not args.nvq2f68) else args.nvq2f68
        llm = Model.from_pretrained(
            wdir, mode=args.mode, nvq2f68=use_nvq, rvq92=args.rvq92,
            lru_mb=args.lru_mb, threads=args.threads, io_threads=args.io_threads,
        )
        for delta in llm.stream(args.prompt, think=not args.no_think, max_tokens=args.gen, image=args.image):
            sys.stdout.write(delta)
            sys.stdout.flush()
        print()
        return
    if cmd == "serve":
        ap = argparse.ArgumentParser(prog="feq serve")
        ap.add_argument("--model", default=None, help="Model shortcut: qwen4-35b-a3b | muse-glimmer-1.5-30b")
        ap.add_argument("--weights-dir", default=None)
        ap.add_argument("--mode", choices=["auto", "exact", "turbo", "canp"], default="auto")
        ap.add_argument("--host", default="127.0.0.1")
        ap.add_argument("--port", type=int, default=8080)
        ap.add_argument("--model-name", default=None)
        ap.add_argument("--nvq2f68", action="store_true", default=False)
        ap.add_argument("--rvq92", action="store_true", default=False)
        ap.add_argument("--lru-mb", type=int, default=None)
        ap.add_argument("--threads", type=int, default=None)
        ap.add_argument("--io-threads", type=int, default=None)
        args = ap.parse_args(rest)
        mkey, default_repo = resolve_repo_for_model(args.model)
        wdir = args.weights_dir or default_repo
        use_nvq = True if (not args.rvq92 and not args.nvq2f68) else args.nvq2f68
        llm = Model.from_pretrained(
            wdir, mode=args.mode, nvq2f68=use_nvq, rvq92=args.rvq92,
            lru_mb=args.lru_mb, threads=args.threads, io_threads=args.io_threads,
        )
        default_name = "muse-glimmer-1.5-30b" if llm.is_muse else mkey
        serve(llm, host=args.host, port=args.port, model_name=args.model_name or default_name)
        return

    sys.exit(f"Unknown command: {cmd!r}. Run `feq --help` for usage.")


if __name__ == "__main__":
    main()
