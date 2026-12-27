#!/usr/bin/env python3
"""Interactive terminal chat wrapper for local full 40-layer Qwen/Qwen4-35B-A3B.

Streams tokens live from qmxy_qwen4_256 with multi-turn history and <think> toggle.
Commands inside chat:
  /mode exact|turbo|canp   Switch FEQ v3.0 routing mode live
  /think on | /think off   Toggle reasoning mode (default: on)
  /reset                   Clear conversation history
  /stats                   Toggle per-turn speed/RAM stats
  /exit (or Ctrl-D)        Quit
"""
from __future__ import annotations
import argparse, os, re, select, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qwen4_bpe import SimpleBPE
from prep_image_patches import convert_image_to_patches
from autotune import find_bin, probe_memory_only, recommend_config, validate_lru_cap

EXE_SUFFIX = ".exe" if os.name == "nt" else ""
BIN = find_bin("qmxy_qwen4_256")
DEFAULT_WEIGHTS = Path(os.environ.get("QWEN4_ANYWHERE_DIR", HERE.parent / "weights"))


def _resolve_sub(base: Path, sentinel: str, *candidates: str) -> Path:
    for rel in candidates:
        p = base / rel
        if (p / sentinel).exists():
            return p
    return base / candidates[0]


def resolve_paths(weights_dir: Path) -> dict[str, Path]:
    return {
        "d256":    _resolve_sub(weights_dir, "dense_q4_256.bin", "q4_256"),
        "da":      _resolve_sub(weights_dir, "manifest.json", "kernel_a", "kernel_a/qmxy_q4fwht_full40l"),
        "dea":     _resolve_sub(weights_dir, "manifest.json", "engram_a", "engram_a/engram_q8_part_a"),
        "deb":     _resolve_sub(weights_dir, "manifest.json", "engram_b", "engram_b/engram_q8_part_b"),
        "mtp":     _resolve_sub(weights_dir, "manifest.json", "mtp_bhdr", "mtp_bhdr/qmxy_mtp_bhdr"),
        "vq4":     _resolve_sub(weights_dir, "layer_00.vq4", "vq4_experts", "vq4_experts/qmxy_vq4_256_experts"),
        "nvq2f68": _resolve_sub(weights_dir, "layer_00.nvq2f68", "nvq2f68_experts"),
        "rvq92":   _resolve_sub(weights_dir, "layer_00.rvq92", "rvq92_experts"),
        "vis":     _resolve_sub(weights_dir, "vision_weights.bin", "vision", "vision/qmxy_vision"),
    }

IM_END = 248046
EOS_ID = 248044
VISION_START = 248053
VISION_END = 248054
IMAGE_PAD = 248056
THINK_OPEN = 248068
THINK_CLOSE = 248069

def build_prompt_ids(tok: SimpleBPE, history: list[tuple[str, str]], think: bool, system: str | None) -> list[int]:
    ids: list[int] = []
    effort = "high" if think else "off"
    effort_hdr = f"Reasoning effort is set to {effort}."
    sys_txt = (system or "").strip()
    if sys_txt:
        full_sys = sys_txt if sys_txt.startswith("Reasoning effort is set to ") else f"{effort_hdr}\n\n{sys_txt}"
    else:
        full_sys = effort_hdr
    ids += tok.encode(f"<|im_start|>system\n{full_sys}<|im_end|>\n")
    for role, content in history:
        r_norm = "system" if role == "developer" else role
        if r_norm == "tool":
            ids += tok.encode(f"<|im_start|>tool\n{content}\n<|im_end|>\n")
        elif r_norm == "assistant":
            ids += tok.encode("<|im_start|>assistant\n")
            if not content.lstrip().startswith("<think>"):
                ids += [THINK_OPEN, THINK_CLOSE]
            ids += tok.encode(f"{content}<|im_end|>\n")
        else:
            ids += tok.encode(f"<|im_start|>{r_norm}\n{content}<|im_end|>\n")
    ids += tok.encode("<|im_start|>assistant\n")
    ids.append(THINK_OPEN)
    if not think:
        ids.append(THINK_CLOSE)
    return ids

def stream_reply(tok: SimpleBPE, prompt_ids: list[int], args, paths: dict[str, Path], show_stats: bool, image_patches: str | None = None) -> tuple[str, list[int]]:
    cmd = [
        str(BIN), str(paths["d256"]), str(paths["da"]), str(paths["dea"]), str(paths["deb"]),
        "--tokens", ",".join(str(x) for x in prompt_ids),
        "--gen", str(args.gen),
        "--lru-mb", str(args.lru_mb),
        "--lru-policy", str(args.lru_policy),
        "--moe-top-k", str(args.moe_top_k),
        "--threads", str(args.threads),
        "--io-threads", str(args.io_threads),
        "--main-bhdr-k", "0",
        "--max-ctx", str(getattr(args, "max_ctx", 4096)),
    ]
    if getattr(args, "kv_i8", True):
        cmd.append("--kv-i8")
    if args.cache_tail_min and args.cache_tail_min > 0:
        cmd += ["--cache-tail-min", str(args.cache_tail_min)]
        if args.cache_tail_prob and args.cache_tail_prob > 0.0:
            cmd += ["--cache-tail-prob", str(args.cache_tail_prob)]
    if args.mtp_k and args.mtp_k > 1:
        cmd += [
            "--mtp-dir", str(paths["mtp"]),
            "--mtp-k", str(args.mtp_k),
        ]
        if not getattr(args, "no_adaptive", False):
            cmd += [
                "--bhdr-k", "0",
                "--draft-vocab", str(args.draft_vocab),
                "--mtp-top-k", str(args.mtp_top_k),
                "--adaptive-mtp",
                "--mtp-p-stop", "0.50",
                "--mtp-p-cum", "0.25",
                "--ngram-draft",
            ]
        else:
            cmd += [
                "--bhdr-k", "8",
                "--mtp-top-k", str(args.mtp_top_k),
                "--mtp-min-margin", "1.5",
            ]
    if getattr(args, "nvq2f68", False):
        cmd += ["--nvq2f68-dir", str(paths["nvq2f68"])]
    elif getattr(args, "rvq92", False):
        cmd += ["--rvq92-dir", str(paths["rvq92"])]
    elif not args.exact_q4:
        cmd += ["--vq4-dir", str(paths["vq4"]), "--vq4-bits", str(args.bits)]
    if image_patches:
        cmd += ["--vision-dir", str(paths["vis"]), "--image-patches", image_patches]
    if args.gpu:
        cmd += ["--gpu", str(args.gpu)]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=False, bufsize=0)
    assert proc.stdout is not None

    buf = b""
    in_gen = False
    num_buf = ""
    gen_ids: list[int] = []
    printed_len = 0
    tail_lines: list[str] = []

    def emit_tok(tid: int):
        nonlocal printed_len
        gen_ids.append(tid)
        if tid in (IM_END, EOS_ID):
            return
        full = tok.decode([x for x in gen_ids if x not in (IM_END, EOS_ID)])
        if len(full) > printed_len:
            sys.stdout.write(full[printed_len:])
            sys.stdout.flush()
            printed_len = len(full)

    while True:
        chunk = proc.stdout.read(1)
        if not chunk:
            break
        if not in_gen:
            buf += chunk
            if buf.endswith(b"GEN_IDS: "):
                in_gen = True
                buf = b""
            elif chunk == b"\n":
                line = buf.decode("utf-8", errors="replace").strip()
                if show_stats and line.startswith("VISION ENCODED"):
                    print(f"\033[2m  {line}\033[0m", flush=True)
                buf = b""
        else:
            ch = chunk.decode("ascii", errors="ignore")
            if ch.isdigit():
                num_buf += ch
            elif ch == ",":
                if num_buf:
                    emit_tok(int(num_buf))
                    num_buf = ""
            elif ch == "\n":
                if num_buf:
                    emit_tok(int(num_buf))
                    num_buf = ""
                in_gen = False
                rest = proc.stdout.read().decode("utf-8", errors="replace")
                tail_lines = rest.splitlines()
                break

    rc = proc.wait()
    print()
    if rc != 0:
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        print(f"[engine exited rc={rc}] {err.strip()}", file=sys.stderr)
    elif show_stats:
        for ln in tail_lines:
            if ln.startswith(("DECODE ", "MTP STATS:", "LRU STATS:", "CANP STATS:", "ROUTING:", "[RSS]")):
                print(f"\033[2m  {ln}\033[0m")

    clean_text = tok.decode([x for x in gen_ids if x not in (IM_END, EOS_ID)]).strip()
    return clean_text, gen_ids

def main():
    ap = argparse.ArgumentParser(description="Interactive chat with local Qwen/Qwen4-35B-A3B")
    ap.add_argument("--weights-dir", type=str, default=str(DEFAULT_WEIGHTS), help="Path to weights directory (env: QWEN4_ANYWHERE_DIR)")
    ap.add_argument("--no-auto", action="store_true", help="Disable hardware auto-configuration (use conservative fallback defaults)")
    ap.add_argument("--fixed-config", action="store_true", help="Lock RAM/LRU settings from startup instead of re-probing every turn")
    ap.add_argument("--retune", action="store_true", help="Re-run cached startup microbenchmark sweep (threads, NVMe QD, GPU vs CPU)")
    ap.add_argument("--gpu", choices=["auto", "off", "force"], default=None, help="GPU offload mode (auto picks GPU only when parity OK & faster than CPU)")
    ap.add_argument("--lru-mb", type=int, default=None, help="Expert LRU RAM cap in MiB (auto-sized by default)")
    ap.add_argument("--lru-policy", choices=["lru", "slru"], default="lru", help="Expert cache policy (default: lru; opt-in Spec-Shield: slru)")
    ap.add_argument("--mode", choices=["exact", "turbo", "canp"], default=None, help="FEQ v3.0 routing preset: exact (K=8), turbo (Eq.4 K=6, 8/8 exam), canp (CANP-Route M=6)")
    ap.add_argument("--moe-top-k", type=int, default=None, help="Active MoE experts per token 4..8 (default 8; 6 uses EMNLP 2026 Eq. 4)")
    ap.add_argument("--cache-tail-min", type=int, default=None, help="CANP-Route mandatory core experts 0 or 4..7 (default 0=off)")
    ap.add_argument("--cache-tail-prob", type=float, default=0.0, help="CANP-Route high-mass safety threshold (0.0=off)")
    ap.add_argument("--gen", type=int, default=512, help="Max new tokens per reply")
    ap.add_argument("--bits", type=int, choices=[4, 5, 7], default=None, help="VQ4 u-table bits: 5=balanced, 4=faster, 7=sharpest (auto by default)")
    ap.add_argument("--exact-q4", action="store_true", default=None, help="Use pure Q4_256 experts (requires --full download)")
    ap.add_argument("--nvq2f68", action="store_true", default=None, help="Use FEQ-NVQ2F-68 (2.125 bpw, 10.70 dB, vpshufb/vtbl) fast experts")
    ap.add_argument("--rvq92", action="store_true", default=None, help="Use RVQ92_sym10 (2.88 bpw, 13.72 dB) middle-tier experts (requires --rvq92 download)")
    ap.add_argument("--vq4", action="store_true", help="Force VQ4_256 experts even when auto-tune would pick Q4_256/RVQ92/NVQ2F-68")
    ap.add_argument("--mtp-k", type=int, default=None, help="MTP speculative draft window 1..8 (auto=8)")
    ap.add_argument("--draft-vocab", type=int, default=65536, help="eDRAM BPE-prefix draft vocab size (0=full 248K, default 65536)")
    ap.add_argument("--mtp-top-k", type=int, default=4, help="MTP top-k token candidates per draft step (default 4)")
    ap.add_argument("--no-adaptive", action="store_true", help="Disable FEQ v2.0 adaptive MTP + eDRAM draft vocab + n-gram drafter")
    ap.add_argument("--threads", type=int, default=None, help="Compute threads 1..32 (auto by default)")
    ap.add_argument("--io-threads", type=int, default=None, help="NVMe I/O queue depth 1..32 (auto by default)")
    ap.add_argument("--no-think", action="store_true", help="Start with <think> disabled (faster, less accurate on logic/math)")
    ap.add_argument("--system", type=str, default=None, help="Optional system prompt")
    ap.add_argument("--quiet", action="store_true", help="Hide per-turn speed/RAM stats")
    ap.add_argument("--once", type=str, default=None, help="Send a single message and exit")
    ap.add_argument("--image", type=str, default=None, help="Path to an image (PNG/JPG/HEIC/WebP) to attach")
    ap.add_argument("--max-side", type=int, default=224, help="Max image side in px (224=49 toks fast, 448=196 toks OCR)")
    args = ap.parse_args()

    weights_dir = Path(args.weights_dir).expanduser().resolve()
    if not BIN.exists():
        print(f"ERROR: Compiled engine not found at {BIN}. Build it with:\n  make -C {HERE}  (or run {HERE/'build_and_run.sh'})", file=sys.stderr)
        sys.exit(1)
    paths = resolve_paths(weights_dir)
    if not (paths["d256"] / "dense_q4_256.bin").exists():
        print(f"ERROR: Weights not found under {weights_dir}.\nRun {HERE/'build_and_run.sh'} to download ~29.6 GiB of weights from Hugging Face.", file=sys.stderr)
        sys.exit(1)

    user_locked_lru = args.lru_mb is not None
    user_locked_bits = args.bits is not None
    user_locked_exact = args.exact_q4 is not None
    user_locked_nvq = args.nvq2f68 is not None
    user_locked_rvq92 = args.rvq92 is not None
    hw_info = None
    auto_banner = ""
    if not args.no_auto:
        info = recommend_config(weights_dir, retune=args.retune)
        rec = info["recommended"]
        hw_info = info["hw"]
        if args.nvq2f68 is None:
            args.nvq2f68 = (not args.vq4 and not args.exact_q4 and not args.rvq92 and rec.get("expert_tier") == "nvq2f68")
        if args.rvq92 is None:
            args.rvq92 = (not args.vq4 and not args.exact_q4 and not args.nvq2f68 and rec.get("expert_tier") == "rvq92")
        if args.exact_q4 is None:
            args.exact_q4 = False if (args.vq4 or args.rvq92 or args.nvq2f68) else rec["exact_q4"]
        if args.bits is None:
            args.bits = rec["bits"]
        if args.lru_mb is None:
            args.lru_mb = rec["lru_mb"]
        else:
            args.lru_mb, lru_warn = validate_lru_cap(args.lru_mb, hw_info["total_ram_mib"], hw_info["avail_ram_mib"], hw_info.get("is_android", False))
            if lru_warn:
                print(f"[safety] {lru_warn}", file=sys.stderr)
        if args.threads is None:
            args.threads = rec["threads"]
        if args.io_threads is None:
            args.io_threads = rec["io_threads"]
        if args.mtp_k is None:
            args.mtp_k = rec["mtp_k"]
        if args.gpu is None:
            args.gpu = rec["gpu"]
        args.max_ctx = int(rec.get("max_ctx", 4096))
        args.kv_i8 = bool(rec.get("kv_i8", True))
        rec_top_k = int(rec.get("moe_top_k", 6))
        auto_banner = (
            f"[auto] {hw_info['os']} | {hw_info['cpu_brand']} ({hw_info['simd_path']}, {hw_info['physical_cores']}C/{hw_info['logical_threads']}T, "
            f"{hw_info['total_ram_mib']/1024:.1f} GiB RAM, {hw_info['avail_ram_mib']/1024:.1f} GiB free) -> "
            f"T={args.threads} QD={args.io_threads} LRU={args.lru_mb} MiB gpu={args.gpu} ({info['notes']['mode']})"
        )
        for w in info["warnings"]:
            print(f"[auto warn] {w}", file=sys.stderr)
    else:
        if args.exact_q4 is None:
            args.exact_q4 = False
        if args.bits is None:
            args.bits = 5
        if args.lru_mb is None:
            args.lru_mb = 1600
        if args.threads is None:
            args.threads = 2
        if args.io_threads is None:
            args.io_threads = 8
        if args.mtp_k is None:
            args.mtp_k = 8
        if args.gpu is None:
            args.gpu = "off"
        args.max_ctx = 4096
        args.kv_i8 = True
        rec_top_k = 6

    if args.mode == "exact":
        if args.moe_top_k is None:
            args.moe_top_k = 8
        if args.cache_tail_min is None:
            args.cache_tail_min = 0
    elif args.mode == "turbo":
        if args.moe_top_k is None:
            args.moe_top_k = 6
        if args.cache_tail_min is None:
            args.cache_tail_min = 0
    elif args.mode == "canp":
        if args.moe_top_k is None:
            args.moe_top_k = 8
        if args.cache_tail_min is None:
            args.cache_tail_min = 6
    if args.moe_top_k is None:
        args.moe_top_k = rec_top_k
    if args.cache_tail_min is None:
        args.cache_tail_min = 0

    def mode_label() -> str:
        if args.cache_tail_min > 0:
            tp = f" p>={args.cache_tail_prob:.2f}" if args.cache_tail_prob > 0 else ""
            return f"canp M={args.cache_tail_min}{tp}"
        if args.moe_top_k < 8:
            return f"turbo K={args.moe_top_k} Eq.4"
        return "exact K=8"

    tok = SimpleBPE()
    history: list[tuple[str, str]] = []
    think = not args.no_think
    show_stats = not args.quiet

    def refresh_dynamic_resources():
        if args.no_auto or args.fixed_config or hw_info is None:
            return
        total_m, avail_m = probe_memory_only()
        if total_m <= 0:
            return
        hw_now = dict(hw_info)
        hw_now["total_ram_mib"] = total_m
        hw_now["avail_ram_mib"] = avail_m
        dyn = recommend_config(weights_dir, hw=hw_now, allow_bench=False)["recommended"]
        old_lru, old_bits, old_exact, old_rvq, old_nvq = args.lru_mb, args.bits, args.exact_q4, args.rvq92, args.nvq2f68
        if not user_locked_lru:
            args.lru_mb = dyn["lru_mb"]
        if not user_locked_bits:
            args.bits = dyn["bits"]
        if not user_locked_nvq and not user_locked_rvq92 and not user_locked_exact and not args.vq4:
            args.nvq2f68 = (dyn.get("expert_tier") == "nvq2f68")
        if not user_locked_rvq92 and not user_locked_exact and not args.vq4:
            args.rvq92 = (not args.nvq2f68 and dyn.get("expert_tier") == "rvq92")
        if not user_locked_exact and not args.vq4:
            args.exact_q4 = False if (args.rvq92 or args.nvq2f68) else dyn["exact_q4"]
        if show_stats and (abs(args.lru_mb - old_lru) >= 200 or args.bits != old_bits or args.exact_q4 != old_exact or args.rvq92 != old_rvq or args.nvq2f68 != old_nvq):
            t_lbl = "Q4_256" if args.exact_q4 else ("NVQ2F-68" if args.nvq2f68 else ("RVQ92_sym10" if args.rvq92 else f"VQ4 u{args.bits}"))
            print(f"\033[2m  [dyn] live free RAM {avail_m/1024:.2f} GiB -> resized LRU {old_lru} -> {args.lru_mb} MiB ({t_lbl})\033[0m", flush=True)

    def run_turn(msg: str, img_path: str | None = None):
        refresh_dynamic_resources()
        if img_path:
            if not (paths["vis"] / "vision_weights.bin").exists():
                print(f"ERROR: Vision weights not found at {paths['vis']}.", file=sys.stderr)
                return ""
            with tempfile.NamedTemporaryFile(suffix=".q4img", delete=True) as tf:
                gh, gw = convert_image_to_patches(img_path, tf.name, args.max_side)
                if show_stats:
                    print(f"\033[2m  [image: {img_path} -> {gh}x{gw} grid, {(gh//2)*(gw//2)} vision tokens]\033[0m", flush=True)
                # Engine auto-expands single <|image_pad|> -> <|vision_start|> + N*<|image_pad|> + <|vision_end|>
                history.append(("user", f"<|vision_start|><|image_pad|><|vision_end|>\n{msg}"))
                pids = build_prompt_ids(tok, history, think, args.system)
                reply, _ = stream_reply(tok, pids, args, paths, show_stats, image_patches=tf.name)
                return reply
        history.append(("user", msg))
        pids = build_prompt_ids(tok, history, think, args.system)
        reply, _ = stream_reply(tok, pids, args, paths, show_stats)
        return reply

    if args.once is not None:
        if show_stats and auto_banner:
            print(f"\033[2m{auto_banner}\033[0m", flush=True)
        run_turn(args.once, args.image)
        return

    tier = "Q4_256 (exact)" if args.exact_q4 else ("FEQ-NVQ2F-68 (10.70 dB, vpshufb)" if args.nvq2f68 else ("RVQ92_sym10 (13.72 dB)" if args.rvq92 else f"VQ4_256 u{args.bits}"))
    if auto_banner:
        print(f"\033[2m{auto_banner}\033[0m")
    print(f"Qwen4-35B-A3B local chat (+VISION) | {tier} | route={mode_label()} | LRU={args.lru_mb} MiB ({args.lru_policy}) | T={args.threads} | QD={args.io_threads} | MTP K={args.mtp_k} | think={'on' if think else 'off'}")
    print("Commands: /mode exact|turbo|canp  /image <path> [question]  /think on|off  /reset  /stats  /exit\n")

    while True:
        try:
            user_msg = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not user_msg:
            continue
        if user_msg in ("/exit", "/quit"):
            break
        if user_msg == "/reset":
            history.clear()
            print("[history cleared]")
            continue
        if user_msg == "/stats":
            show_stats = not show_stats
            print(f"[stats {'on' if show_stats else 'off'}]")
            continue
        if user_msg.startswith("/mode"):
            parts = user_msg.split()
            if len(parts) > 1 and parts[1] in ("exact", "turbo", "canp"):
                m = parts[1]
                if m == "exact":
                    args.moe_top_k, args.cache_tail_min = 8, 0
                elif m == "turbo":
                    args.moe_top_k, args.cache_tail_min = 6, 0
                else:
                    args.moe_top_k, args.cache_tail_min = 8, 6
                print(f"[mode -> {mode_label()}]")
            else:
                print(f"[mode: {mode_label()} — usage: /mode exact|turbo|canp]")
            continue
        if user_msg.startswith("/think"):
            parts = user_msg.split()
            if len(parts) > 1 and parts[1] in ("on", "off"):
                think = (parts[1] == "on")
            else:
                think = not think
            print(f"[think {'on' if think else 'off'}]")
            continue
        if user_msg.startswith("/image "):
            rest = user_msg[7:].strip()
            parts = rest.split(None, 1)
            img_p = os.path.expanduser(parts[0])
            q = parts[1] if len(parts) > 1 else "Describe this image in detail."
            if not os.path.exists(img_p):
                print(f"[image not found: {img_p}]")
                continue
            print("Qwen4> ", end="", flush=True)
            reply = run_turn(q, img_p)
            history.append(("assistant", reply))
            print()
            continue

        print("Qwen4> ", end="", flush=True)
        reply = run_turn(user_msg, None)
        history.append(("assistant", reply))
        print()

if __name__ == "__main__":
    main()
