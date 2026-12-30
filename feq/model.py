"""High-level Python API (`feq.Model`) wrapping the pure-C11 FEQ v3.0 engine."""
from __future__ import annotations

import atexit
import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Iterator

from ._build import ensure_built
from .autotune import probe_memory_only, recommend_config, validate_lru_cap
from .chat_qwen4 import EOS_ID, IM_END, build_prompt_ids, resolve_paths
from .download_weights import CORE_PATTERNS, DEFAULT_REPO, patterns_for_repo, resolve_repo_for_model
from .loop_guard import StreamingLoopGuard
from .muse_glimmer_chat import (
    EOS_IDS as MG_EOS_IDS,
    MuseGlimmerTokenizer,
    build_muse_glimmer_prompt,
    build_muse_glimmer_prompt_ids,
    detect_manifest,
    find_tokenizer_json,
    split_muse_glimmer_output,
)
from .prep_image_patches import convert_image_to_patches
from .qwen4_bpe import SimpleBPE

MODES = {
    "exact": (8, 0),
    "turbo": (6, 0),
    "canp": (8, 6),
}
VALID_MODES = ("auto", "exact", "turbo", "canp")

_EXACT_RE = re.compile(
    r"\b(prove|proof|theorem|derive|integral|derivative|equation|security|audit|"
    r"vulnerabilit|exploit|verify|double[- ]check|exact|rigorous|formal|crypto|"
    r"invariant|benchmark|complexit)\b|\\\(|\\\[|\$\$",
    re.I,
)
_WORK_RE = re.compile(
    r"```|\b(bug|fix|error|crash|panic|compile|refactor|implement|write|build|"
    r"rust|c\+\+|code|sql|function|struct|class|regex|calculate|solve|math)\b",
    re.I,
)


def choose_auto_mode(
    user_text: str,
    *,
    think: bool,
    has_image: bool,
    lru_mb: int,
    avail_ram_mib: float | None = None,
) -> tuple[str, str]:
    """Pick (resolved_mode, reason) automatically from hardware headroom and prompt stakes."""
    if lru_mb >= 8000 or (avail_ram_mib is not None and avail_ram_mib >= 12000):
        return "exact", "ram-abundant"
    # Stay on turbo (Eq. 4 moe_top_k=6, 8/8 exam accuracy, -44% NVMe) on constrained RAM
    # so "audit"/"benchmark"/"verify" keywords don't trigger 43 GiB SSD storms or bust prefix cache.
    return "turbo", "constrained-ram-turbo"


def _parse_stats(tail_lines: list[str], prompt_tokens: int, gen_tokens: int) -> dict:
    txt = "\n".join(tail_lines)
    stats: dict = {"prompt_tokens": prompt_tokens, "gen_tokens": gen_tokens}
    m_dec = re.search(r"DECODE\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+s\s+->\s+([\d.]+)\s+tok/s", txt)
    if m_dec:
        stats["gen_tokens"] = int(m_dec.group(1))
        stats["decode_s"] = float(m_dec.group(2))
        stats["decode_tps"] = float(m_dec.group(3))
    m_pf = re.search(r"PREFILL\s+\d+\s+tokens\s+in\s+[\d.]+\s+s\s+\(([\d.]+)\s+tok/s\)", txt)
    if m_pf:
        stats["prefill_tps"] = float(m_pf.group(1))
    m_lru = re.search(r"hit_rate=([\d.]+)%\)\s+nvme_read=([\d.]+)\s+GiB", txt)
    if m_lru:
        stats["lru_hit_pct"] = float(m_lru.group(1))
        stats["nvme_gib"] = float(m_lru.group(2))
    m_canp = re.search(r"tail_kept=(\d+)\s+tail_skipped=(\d+)\s+\(skip_rate=([\d.]+)%\)", txt)
    if m_canp:
        stats["canp_tail_kept"] = int(m_canp.group(1))
        stats["canp_tail_skipped"] = int(m_canp.group(2))
        stats["canp_skip_pct"] = float(m_canp.group(3))
    return stats


def _split_think(text: str) -> tuple[str, str]:
    if "</think>" in text:
        head, tail = text.split("</think>", 1)
        return tail.strip(), head.replace("<think>", "").strip()
    return text.strip(), ""


class Model:
    """Thread-safe local handle to a FEQ v3.0 quantized model (text + 27L vision)."""

    def __init__(
        self,
        weights_dir: str | Path,
        *,
        mode: str = "auto",
        moe_top_k: int | None = None,
        cache_tail_min: int | None = None,
        cache_tail_prob: float = 0.0,
        lru_policy: str = "lru",
        lru_mb: int | None = None,
        threads: int | None = None,
        io_threads: int | None = None,
        mtp_k: int | None = None,
        gpu: str | None = None,
        nvq2f68: bool | None = None,
        rvq92: bool | None = None,
        exact_q4: bool | None = None,
        vq4: bool = False,
        bits: int | None = None,
        draft_vocab: int = 65536,
        mtp_top_k: int = 4,
        adaptive: bool = True,
        repeat_penalty: float = 1.0,
        repeat_window: int = 96,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: int = 0,
        max_ctx: int | None = None,
        kv_i8: bool = True,
        kv_glyph: bool = False,
        pfx_cache_dir: str | Path | None = None,
        auto_tune: bool = True,
        retune: bool = False,
    ) -> None:
        self.weights_dir = Path(weights_dir).expanduser().resolve()
        manifest, resolved_wdir = detect_manifest(self.weights_dir)
        self.manifest = manifest
        self.is_muse = bool(manifest and manifest.get("arch") == "muse_glimmer_1_5_30b")
        self.arch = "muse_glimmer_1_5_30b" if self.is_muse else "qwen4_35b_a3b"
        if self.is_muse:
            self.weights_dir = resolved_wdir
            if not (self.weights_dir / "exact_norms.bin").exists():
                raise FileNotFoundError(f"Muse-Glimmer FEQ weights incomplete under {self.weights_dir} (missing exact_norms.bin).")
            self.paths = {"weights": self.weights_dir}
            self.bin = ensure_built("qmxy_muse_glimmer_30b")
            self.tok = MuseGlimmerTokenizer(find_tokenizer_json(self.weights_dir))
            self._eos_ids = MG_EOS_IDS
        else:
            self.paths = resolve_paths(self.weights_dir)
            if not (self.paths["d256"] / "dense_q4_256.bin").exists():
                raise FileNotFoundError(
                    f"FEQ weights not found under {self.weights_dir}. "
                    f"Use Model.from_pretrained('{DEFAULT_REPO}') or pass a valid local weights_dir."
                )
            self.bin = ensure_built("qmxy_qwen4_256")
            self.tok = SimpleBPE()
            self._eos_ids = (IM_END, EOS_ID)
        if lru_policy not in ("lru", "slru"):
            raise ValueError(f"lru_policy must be 'lru' or 'slru', got {lru_policy!r}")
        self._lock = threading.Lock()
        self.draft_vocab = int(draft_vocab)
        self.mtp_top_k = int(mtp_top_k)
        self.adaptive = bool(adaptive)
        self.lru_policy = lru_policy
        self.cache_tail_prob = float(cache_tail_prob)
        self.repeat_penalty = float(repeat_penalty)
        self.repeat_window = int(repeat_window)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.sample_top_k = int(top_k)
        self.seed = int(seed)
        self.kv_i8 = bool(kv_i8)
        self.kv_glyph = bool(kv_glyph)
        if pfx_cache_dir is None:
            self.pfx_cache_dir: Path | None = Path.home() / ".cache" / "feq" / "pfx_cache"
        elif str(pfx_cache_dir):
            self.pfx_cache_dir = Path(pfx_cache_dir).expanduser()
        else:
            self.pfx_cache_dir = None
        if self.pfx_cache_dir is not None:
            try:
                self.pfx_cache_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                self.pfx_cache_dir = None
        self._user_locked_lru = lru_mb is not None
        self.last_stats: dict = {}
        self.hw_info: dict | None = None
        self.tune_info: dict | None = None

        if auto_tune:
            if self.is_muse:
                total_m, avail_m = probe_memory_only()
                self.hw_info = {"total_ram_mib": total_m, "avail_ram_mib": avail_m}
                self.tune_info = None
                has_rvq = (self.weights_dir / "mlp_rvq92" / "layer_00.rvq92").is_file()
                has_nvq = (self.weights_dir / "mlp_nvq2f68" / "layer_00.nvq2f68").is_file()
                self.rvq92 = bool(rvq92) if rvq92 is not None else (has_rvq and not has_nvq)
                self.nvq2f68 = not self.rvq92 if nvq2f68 is None else bool(nvq2f68 and not self.rvq92)
                self.exact_q4 = False
                self.bits = 4
                self.lru_mb = int(lru_mb) if lru_mb is not None else max(1024, min(16384, int((avail_m or 4096) * 0.55)))
                self.threads = int(threads) if threads is not None else max(1, os.cpu_count() or 2)
                self.io_threads = int(io_threads) if io_threads is not None else 2
                self.mtp_k = 0
                self.gpu = "off"
                self.max_ctx = 4096 if max_ctx is None else int(max_ctx)
            else:
                info = recommend_config(self.weights_dir, retune=retune)
                rec = info["recommended"]
                self.hw_info = info["hw"]
                self.tune_info = info
                self.nvq2f68 = (not vq4 and not exact_q4 and not rvq92 and rec.get("expert_tier") == "nvq2f68") if nvq2f68 is None else nvq2f68
                self.rvq92 = (not vq4 and not exact_q4 and not self.nvq2f68 and rec.get("expert_tier") == "rvq92") if rvq92 is None else rvq92
                self.exact_q4 = (False if (vq4 or self.rvq92 or self.nvq2f68) else rec["exact_q4"]) if exact_q4 is None else exact_q4
                self.bits = rec["bits"] if bits is None else bits
                if lru_mb is None:
                    self.lru_mb = rec["lru_mb"]
                else:
                    self.lru_mb, _ = validate_lru_cap(
                        lru_mb, self.hw_info["total_ram_mib"], self.hw_info["avail_ram_mib"], self.hw_info.get("is_android", False)
                    )
                self.threads = rec["threads"] if threads is None else threads
                self.io_threads = rec["io_threads"] if io_threads is None else io_threads
                self.mtp_k = rec["mtp_k"] if mtp_k is None else mtp_k
                self.gpu = rec["gpu"] if gpu is None else gpu
                self.max_ctx = int(rec.get("max_ctx", 4096)) if max_ctx is None else int(max_ctx)
        else:
            self.nvq2f68 = bool(nvq2f68)
            self.rvq92 = bool(rvq92)
            self.exact_q4 = bool(exact_q4)
            self.bits = 5 if bits is None else bits
            self.lru_mb = 1600 if lru_mb is None else lru_mb
            self.threads = 2 if threads is None else threads
            self.io_threads = 8 if io_threads is None else io_threads
            self.mtp_k = 8 if mtp_k is None else mtp_k
            self.gpu = "off" if gpu is None else gpu
            self.max_ctx = 4096 if max_ctx is None else int(max_ctx)

        self.mode = mode
        self.set_mode(mode)
        if moe_top_k is not None:
            self.moe_top_k = int(moe_top_k)
        if cache_tail_min is not None:
            self.cache_tail_min = int(cache_tail_min)
        self._daemon_proc: subprocess.Popen | None = None
        self._daemon_lru_mb: int = 0
        self._daemon_err_thread: threading.Thread | None = None
        self._daemon_err_lines: list[str] = []
        self._daemon_base_stats: dict = {}
        atexit.register(self.close)

    def _stop_daemon(self) -> None:
        proc = self._daemon_proc
        self._daemon_proc = None
        self._daemon_lru_mb = 0
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(b"QUIT\n")
                    proc.stdin.flush()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.5)
                    except Exception:
                        proc.kill()
                        proc.wait(timeout=1.5)
        except Exception:
            pass
        finally:
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
        self._daemon_err_thread = None

    def close(self) -> None:
        self._stop_daemon()

    def _ensure_daemon(self, live_lru_mb: int) -> subprocess.Popen:
        # Restart daemon if missing, crashed, or free RAM dropped sharply below allocated cache
        if self._daemon_proc is not None and self._daemon_proc.poll() is None:
            total_m = float(self.hw_info.get("total_ram_mib", 0)) if isinstance(self.hw_info, dict) else 0.0
            avail_m = float(self.hw_info.get("avail_ram_mib", 0)) if isinstance(self.hw_info, dict) else 0.0
            if total_m > 0 and avail_m > 0 and avail_m < 450 and self._daemon_lru_mb > 1000:
                self._stop_daemon()
            else:
                return self._daemon_proc
        else:
            self._stop_daemon()

        cmd = self._build_cmd([], max_tokens=1, image_patches=None, lru_mb_override=live_lru_mb)
        # Drop --tokens ... from daemon startup command and add --serve-stdio
        clean_cmd: list[str] = []
        skip_next = False
        for tok in cmd:
            if skip_next:
                skip_next = False
                continue
            if tok == "--tokens":
                skip_next = True
                continue
            clean_cmd.append(tok)
        clean_cmd.append("--serve-stdio")

        self._daemon_err_lines = []
        proc = subprocess.Popen(
            clean_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=False,
            bufsize=0,
        )
        self._daemon_proc = proc
        self._daemon_lru_mb = int(live_lru_mb)

        def _read_daemon_stderr() -> None:
            if proc.stderr is None:
                return
            for raw_line in iter(proc.stderr.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line.startswith("PREFILL_STATS "):
                    parts = line.split()
                    if len(parts) >= 6:
                        try:
                            prev = self.last_stats if isinstance(self.last_stats, dict) else {}
                            self.last_stats = {
                                **prev,
                                **self._daemon_base_stats,
                                "phase": "prefill",
                                "prefill_tps": float(parts[1]),
                                "lru_hit_pct": float(parts[2]),
                                "nvme_gib": float(parts[3]),
                                "prefill_done": int(parts[4]),
                                "prefill_total": int(parts[5]),
                            }
                        except ValueError:
                            pass
                elif line.startswith("LIVE_STATS "):
                    parts = line.split()
                    if len(parts) >= 5:
                        try:
                            self.last_stats = {
                                **self._daemon_base_stats,
                                "phase": "decode",
                                "decode_tps": float(parts[1]),
                                "lru_hit_pct": float(parts[2]),
                                "nvme_gib": float(parts[3]),
                                "gen_tokens": int(parts[4]),
                            }
                        except ValueError:
                            pass
                elif line:
                    self._daemon_err_lines.append(line)

        t = threading.Thread(target=_read_daemon_stderr, daemon=True)
        t.start()
        self._daemon_err_thread = t

        assert proc.stdout is not None
        while True:
            raw = proc.stdout.readline()
            if not raw:
                err = "\n".join(self._daemon_err_lines).strip()
                self._stop_daemon()
                raise RuntimeError(f"FEQ warm daemon failed to start: {err}")
            if raw.strip() == b"FEQ_DAEMON_READY":
                break
        return proc

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str | Path = DEFAULT_REPO,
        *,
        weights_dir: str | Path | None = None,
        mode: str = "auto",
        nvq2f68: bool = True,
        rvq92: bool = False,
        exact_q4: bool = False,
        download: bool = True,
        **kwargs,
    ) -> "Model":
        cand = Path(repo_or_dir).expanduser()
        if cand.exists():
            return cls(cand, mode=mode, nvq2f68=nvq2f68 if kwargs.get("nvq2f68") is None else kwargs.pop("nvq2f68"), rvq92=rvq92, exact_q4=exact_q4, **kwargs)

        if not download:
            raise FileNotFoundError(f"Local weights path does not exist: {cand}")

        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                "Downloading weights from Hugging Face requires `huggingface_hub`: pip install 'feq[hub]'"
            ) from exc

        repo_id = str(repo_or_dir)
        slug = repo_id.replace("/", "--")
        target = Path(weights_dir).expanduser().resolve() if weights_dir else Path.home() / ".cache" / "feq" / "weights" / slug
        target.mkdir(parents=True, exist_ok=True)
        local_root = target.parent if target.name == "weights" else target
        patterns, ignore = patterns_for_repo(repo_id, nvq2f68=nvq2f68, rvq92=rvq92, full=exact_q4)
        snapshot_download(repo_id=repo_id, local_dir=str(local_root), allow_patterns=patterns, ignore_patterns=ignore)
        return cls(local_root / "weights", mode=mode, nvq2f68=nvq2f68, rvq92=rvq92, exact_q4=exact_q4, **kwargs)

    def set_mode(self, mode: str) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {mode!r}; choose from {list(VALID_MODES)}")
        self.mode = mode
        if mode == "auto":
            self.moe_top_k, self.cache_tail_min = MODES["turbo"]
        else:
            self.moe_top_k, self.cache_tail_min = MODES[mode]

    def _build_cmd(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        image_patches: str | None = None,
        mode_override: str | None = None,
        lru_mb_override: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        sample_top_k: int | None = None,
        repeat_penalty: float | None = None,
        seed: int | None = None,
    ) -> list[str]:
        if mode_override is not None:
            if mode_override not in MODES:
                raise ValueError(f"Unknown mode {mode_override!r}; choose from {sorted(MODES)}")
            top_k, tail_min = MODES[mode_override]
        else:
            top_k, tail_min = self.moe_top_k, self.cache_tail_min

        lru_mb = int(lru_mb_override) if lru_mb_override is not None else self.lru_mb
        if self.is_muse:
            eff_rp = self.repeat_penalty if repeat_penalty is None else float(repeat_penalty)
            eff_temp = self.temperature if temperature is None else float(temperature)
            eff_top_p = self.top_p if top_p is None else float(top_p)
            eff_top_k = self.sample_top_k if sample_top_k is None else int(sample_top_k)
            eff_seed = self.seed if seed is None else int(seed)
            cmd = [
                str(self.bin),
                "--weights-dir", str(self.weights_dir),
                "--rvq92" if self.rvq92 else "--nvq2f68",
                "--tokens", ",".join(str(x) for x in prompt_ids),
                "--gen", str(max_tokens),
                "--lru-mb", str(lru_mb),
                "--threads", str(self.threads),
                "--max-ctx", str(self.max_ctx),
                "--live-stats",
            ]
            if eff_rp > 1.0:
                cmd += ["--repeat-penalty", f"{eff_rp:.3f}"]
            if eff_temp > 0.0:
                cmd += ["--temp", f"{eff_temp:.4f}", "--top-p", f"{eff_top_p:.4f}", "--top-k", str(eff_top_k)]
                if eff_seed:
                    cmd += ["--seed", str(eff_seed)]
            return cmd
        if lru_mb_override is None and not self._user_locked_lru and self.hw_info is not None:
            total_m, avail_m = probe_memory_only()
            if total_m > 0:
                hw_now = dict(self.hw_info, total_ram_mib=total_m, avail_ram_mib=avail_m)
                lru_mb = recommend_config(self.weights_dir, hw=hw_now, allow_bench=False)["recommended"]["lru_mb"]

        cmd = [
            str(self.bin),
            str(self.paths["d256"]),
            str(self.paths["da"]),
            str(self.paths["dea"]),
            str(self.paths["deb"]),
            "--tokens", ",".join(str(x) for x in prompt_ids),
            "--gen", str(max_tokens),
            "--lru-mb", str(lru_mb),
            "--lru-policy", str(self.lru_policy),
            "--moe-top-k", str(top_k),
            "--threads", str(self.threads),
            "--io-threads", str(self.io_threads),
            "--main-bhdr-k", "0",
            "--max-ctx", str(self.max_ctx),
            "--live-stats",
        ]
        if self.kv_glyph:
            cmd.append("--kv-glyph")
        elif self.kv_i8:
            cmd.append("--kv-i8")
        if self.pfx_cache_dir is not None:
            cmd += ["--pfx-cache-dir", str(self.pfx_cache_dir)]
        eff_rp = self.repeat_penalty if repeat_penalty is None else float(repeat_penalty)
        eff_temp = self.temperature if temperature is None else float(temperature)
        eff_top_p = self.top_p if top_p is None else float(top_p)
        eff_top_k = self.sample_top_k if sample_top_k is None else int(sample_top_k)
        eff_seed = self.seed if seed is None else int(seed)
        if eff_rp > 1.0:
            cmd += ["--repeat-penalty", f"{eff_rp:.3f}", "--repeat-window", str(self.repeat_window)]
        if eff_temp > 0.0:
            cmd += ["--temp", f"{eff_temp:.4f}", "--top-p", f"{eff_top_p:.4f}", "--top-k", str(eff_top_k)]
            if eff_seed:
                cmd += ["--seed", str(eff_seed)]
        if tail_min > 0:
            cmd += ["--cache-tail-min", str(tail_min)]
            if self.cache_tail_prob > 0.0:
                cmd += ["--cache-tail-prob", str(self.cache_tail_prob)]
        dfly2_path = Path(self.weights_dir) / "dfly2_r2_feq.bin"
        use_dfly2 = (
            self.mtp_k and self.mtp_k > 1
            and dfly2_path.is_file()
            and os.environ.get("FEQ_DRAFTER", "auto").lower() != "mtp"
        )
        if use_dfly2:
            cmd += [
                "--mtp-dir", str(self.paths["mtp"]),
                "--dfly2-path", str(dfly2_path),
                "--dfly2-disable-mtp",
                "--dfly2-gamma", str(min(7, max(1, self.mtp_k - 1))),
                "--dfly2-bhdr-k", "24",
                "--dfly2-p-stop", "0.68",
                "--draft-vocab", str(self.draft_vocab),
                "--ngram-draft",
            ]
        elif self.mtp_k and self.mtp_k > 1:
            cmd += ["--mtp-dir", str(self.paths["mtp"]), "--mtp-k", str(self.mtp_k)]
            if self.adaptive:
                cmd += [
                    "--bhdr-k", "0",
                    "--draft-vocab", str(self.draft_vocab),
                    "--mtp-top-k", str(self.mtp_top_k),
                    "--adaptive-mtp", "--mtp-p-stop", "0.50", "--mtp-p-cum", "0.25",
                    "--ngram-draft",
                ]
            else:
                cmd += ["--bhdr-k", "8", "--mtp-top-k", str(self.mtp_top_k), "--mtp-min-margin", "1.5"]
        if self.nvq2f68:
            cmd += ["--nvq2f68-dir", str(self.paths["nvq2f68"])]
        elif self.rvq92:
            cmd += ["--rvq92-dir", str(self.paths["rvq92"])]
        elif not self.exact_q4:
            cmd += ["--vq4-dir", str(self.paths["vq4"]), "--vq4-bits", str(self.bits)]
        if image_patches:
            cmd += ["--vision-dir", str(self.paths["vis"]), "--image-patches", image_patches]
        if self.gpu:
            cmd += ["--gpu", str(self.gpu)]
        return cmd

    def stream(
        self,
        prompt: str | None = None,
        *,
        messages: list[dict | tuple[str, str]] | None = None,
        system: str | None = None,
        image: str | Path | None = None,
        max_side: int = 224,
        think: bool = True,
        max_tokens: int = 512,
        mode: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repeat_penalty: float | None = None,
        seed: int | None = None,
        loop_guard: bool = False,
        stats_out: dict | None = None,
    ) -> Iterator[str]:
        history: list[tuple[str, str]] = []
        if messages is not None:
            for msg in messages:
                if isinstance(msg, tuple):
                    role, content = msg
                else:
                    role = str(msg.get("role", "user"))
                    content = msg.get("content", "")
                    if isinstance(content, list):
                        content = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
                if role == "system":
                    system = str(content)
                else:
                    if role == "tool" and isinstance(msg, dict) and self.is_muse:
                        tname = str(msg.get("name") or "").strip()
                        c_str = str(content)
                        if tname and "<tool_output" not in c_str:
                            content = f'<tool_output name="{tname}">\n{c_str}\n</tool_output>'
                    history.append((role, str(content)))
        elif prompt is not None:
            history.append(("user", prompt))
        else:
            raise ValueError("Provide either `prompt` or `messages`.")

        with self._lock:
            tf_ctx = None
            img_patches_path: str | None = None
            proc: subprocess.Popen | None = None
            try:
                if image is not None:
                    tf_ctx = tempfile.NamedTemporaryFile(suffix=".q4img", delete=True)
                    convert_image_to_patches(str(image), tf_ctx.name, max_side)
                    img_patches_path = tf_ctx.name
                    if history and history[-1][0] == "user" and "<|image_pad|>" not in history[-1][1]:
                        history[-1] = ("user", f"<|vision_start|><|image_pad|><|vision_end|>\n{history[-1][1]}")
                req_mode = mode or self.mode
                if req_mode not in VALID_MODES:
                    raise ValueError(f"Unknown mode {req_mode!r}; choose from {list(VALID_MODES)}")
                live_lru_mb = self.lru_mb
                avail_mib = None
                if isinstance(self.hw_info, dict):
                    raw_avail = self.hw_info.get("avail_ram_mib")
                    if isinstance(raw_avail, (int, float)):
                        avail_mib = float(raw_avail)
                if not self._user_locked_lru and self.hw_info is not None and not self.is_muse:
                    total_m, avail_m = probe_memory_only()
                    if total_m > 0:
                        avail_mib = float(avail_m)
                        self.hw_info["total_ram_mib"] = float(total_m)
                        self.hw_info["avail_ram_mib"] = float(avail_m)
                        live_lru_mb = int(recommend_config(self.weights_dir, hw=self.hw_info, allow_bench=False)["recommended"]["lru_mb"])
                        self.lru_mb = live_lru_mb
                if req_mode == "auto":
                    last_user = next((c for r, c in reversed(history) if r == "user"), "")
                    resolved_mode, auto_reason = choose_auto_mode(
                        last_user,
                        think=think,
                        has_image=bool(img_patches_path),
                        lru_mb=live_lru_mb,
                        avail_ram_mib=avail_mib,
                    )
                else:
                    resolved_mode, auto_reason = req_mode, "manual"
                if self.is_muse:
                    prompt_ids = build_muse_glimmer_prompt_ids(self.tok, history, think=think, system=system)
                else:
                    prompt_ids = build_prompt_ids(self.tok, history, think=think, system=system)
                top_k_moe, tail_min = MODES[resolved_mode]
                base_stats = {
                    "mode": req_mode,
                    "resolved_mode": resolved_mode,
                    "auto_reason": auto_reason,
                    "lru_mb": self._daemon_lru_mb if (image is None and self._daemon_proc is not None and self._daemon_proc.poll() is None) else live_lru_mb,
                    "prompt_tokens": len(prompt_ids),
                }
                self.last_stats = dict(base_stats)

                use_daemon = (image is None)
                err_thread: threading.Thread | None = None
                err_lines: list[str] = []
                turn_completed = False

                eff_temp = self.temperature if temperature is None else max(0.0, float(temperature))
                eff_top_p = self.top_p if top_p is None else float(top_p)
                eff_sample_k = self.sample_top_k if top_k is None else int(top_k)
                eff_rp = self.repeat_penalty if repeat_penalty is None else max(1.0, float(repeat_penalty))
                eff_seed = self.seed if seed is None else int(seed)
                if use_daemon:
                    proc = self._ensure_daemon(live_lru_mb)
                    base_stats["lru_mb"] = self._daemon_lru_mb
                    self._daemon_base_stats = dict(base_stats)
                    self.last_stats = dict(base_stats)
                    assert proc.stdin is not None and proc.stdout is not None
                    tokens_csv = ",".join(str(x) for x in prompt_ids)
                    opts = f"temp={eff_temp:.4f} top_p={eff_top_p:.4f} top_k={eff_sample_k} rp={eff_rp:.3f}"
                    if eff_seed:
                        opts += f" seed={eff_seed}"
                    proc.stdin.write(f"RUN {int(max_tokens)} {int(top_k_moe)} {int(tail_min)} {opts} {tokens_csv}\n".encode("ascii"))
                    proc.stdin.flush()
                else:
                    total_m = float(self.hw_info.get("total_ram_mib", 0)) if isinstance(self.hw_info, dict) else 0.0
                    if total_m > 0 and total_m <= 12000:
                        self._stop_daemon()
                    cmd = self._build_cmd(
                        prompt_ids,
                        max_tokens=max_tokens,
                        image_patches=img_patches_path,
                        mode_override=resolved_mode,
                        lru_mb_override=live_lru_mb,
                        temperature=eff_temp,
                        top_p=eff_top_p,
                        sample_top_k=eff_sample_k,
                        repeat_penalty=eff_rp,
                        seed=eff_seed,
                    )
                    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=False, bufsize=0)
                    assert proc.stdout is not None

                    def _read_stderr() -> None:
                        if proc.stderr is None:
                            return
                        for raw_line in iter(proc.stderr.readline, b""):
                            line = raw_line.decode("utf-8", errors="replace").strip()
                            if line.startswith("LIVE_STATS "):
                                parts = line.split()
                                if len(parts) >= 5:
                                    try:
                                        self.last_stats = {
                                            **base_stats,
                                            "decode_tps": float(parts[1]),
                                            "lru_hit_pct": float(parts[2]),
                                            "nvme_gib": float(parts[3]),
                                            "gen_tokens": int(parts[4]),
                                        }
                                    except ValueError:
                                        pass
                            elif line:
                                err_lines.append(line)

                    err_thread = threading.Thread(target=_read_stderr, daemon=True)
                    err_thread.start()

                buf = b""
                in_gen = False
                num_buf = ""
                guard = StreamingLoopGuard() if loop_guard else None
                loop_trip = None
                gen_ids: list[int] = []
                printed_len = 0
                tail_lines: list[str] = []
                prefix_reused = 0
                prefix_total = len(prompt_ids)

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
                            hdr = buf.decode("utf-8", errors="replace").strip()
                            if hdr.startswith("PREFIX_CACHE_HIT reused="):
                                try:
                                    r_part = hdr.split("reused=", 1)[1].split()[0]
                                    rr, tt = r_part.split("/", 1)
                                    prefix_reused = int(rr)
                                    prefix_total = int(tt)
                                except Exception:
                                    pass
                            buf = b""
                    else:
                        ch = chunk.decode("ascii", errors="ignore")
                        if ch.isdigit():
                            num_buf += ch
                        elif ch == "," or ch == "\n":
                            if num_buf:
                                tid = int(num_buf)
                                num_buf = ""
                                gen_ids.append(tid)
                                if tid not in self._eos_ids:
                                    full = self.tok.decode([x for x in gen_ids if x not in self._eos_ids])
                                    if len(full) > printed_len:
                                        delta = full[printed_len:]
                                        printed_len = len(full)
                                        if guard is not None:
                                            loop_trip = guard.push(delta)
                                        yield delta
                                        if loop_trip is not None:
                                            if not use_daemon:
                                                proc.terminate()
                                            break
                            if ch == "\n":
                                if use_daemon:
                                    while True:
                                        tline = proc.stdout.readline()
                                        if not tline:
                                            break
                                        s_line = tline.decode("utf-8", errors="replace").rstrip("\r\n")
                                        if s_line == "FEQ_TURN_END":
                                            turn_completed = True
                                            break
                                        tail_lines.append(s_line)
                                else:
                                    tail_lines = proc.stdout.read().decode("utf-8", errors="replace").splitlines()
                                    turn_completed = True
                                break
                if not use_daemon:
                    rc = proc.wait()
                    if err_thread is not None:
                        err_thread.join(timeout=2.0)
                    if rc != 0:
                        err = "\n".join(err_lines).strip()
                        raise RuntimeError(f"FEQ engine exited with code {rc}: {err}")
                elif not turn_completed:
                    err = "\n".join(self._daemon_err_lines).strip()
                    self._stop_daemon()
                    raise RuntimeError(f"FEQ warm daemon disconnected mid-turn: {err}")
                parsed_stats = _parse_stats(tail_lines, len(prompt_ids), len(gen_ids))
                parsed_stats["mode"] = req_mode
                parsed_stats["resolved_mode"] = resolved_mode
                parsed_stats["auto_reason"] = auto_reason
                parsed_stats["lru_mb"] = base_stats["lru_mb"]
                parsed_stats["warm_daemon"] = use_daemon
                parsed_stats["prefix_cache_reused"] = prefix_reused
                parsed_stats["prefix_cache_total"] = prefix_total
                if loop_trip is not None:
                    parsed_stats["loop_guard"] = loop_trip.to_dict()
                self.last_stats = dict(parsed_stats)
                if stats_out is not None:
                    stats_out.clear()
                    stats_out.update(parsed_stats)
                if use_daemon and turn_completed and gen_ids and os.environ.get("FEQ_NO_BG_WARM", "") != "1":
                    raw_out = self.tok.decode([x for x in gen_ids if x not in self._eos_ids])
                    content_out, _ = split_muse_glimmer_output(raw_out) if self.is_muse else _split_think(raw_out)
                    if content_out:
                        if self.is_muse:
                            warm_ids = build_muse_glimmer_prompt_ids(self.tok, history + [("assistant", content_out)], think=think, system=system)
                        else:
                            warm_ids = build_prompt_ids(self.tok, history + [("assistant", content_out)], think=think, system=system)
                            # Replace trailing assistant generation prompt with the actual assistant turn end
                            if warm_ids and warm_ids[-1] in (248068, 248069):
                                cut = len(warm_ids) - 2 if (not think and len(warm_ids) >= 2 and warm_ids[-2] == 248068) else len(warm_ids) - 1
                                warm_ids = warm_ids[:cut] + self.tok.encode(f"{content_out}<|im_end|>")
                        if 16 <= len(warm_ids) <= 2048:
                            self._schedule_bg_warm(warm_ids, top_k_moe, tail_min)
            finally:
                if proc is not None and proc is self._daemon_proc:
                    if not locals().get("turn_completed", False):
                        self._stop_daemon()
                elif proc is not None:
                    if proc.poll() is None:
                        try:
                            proc.terminate()
                            proc.wait(timeout=1.5)
                        except Exception:
                            try:
                                proc.kill()
                                proc.wait(timeout=1.5)
                            except Exception:
                                pass
                    for pipe in (proc.stdout, proc.stderr):
                        if pipe is not None:
                            try:
                                pipe.close()
                            except Exception:
                                pass
                if tf_ctx is not None:
                    tf_ctx.close()

    def _schedule_bg_warm(self, warm_ids: list[int], top_k_moe: int, tail_min: int) -> None:
        def _worker() -> None:
            time.sleep(0.12)
            if not self._lock.acquire(blocking=False):
                return
            try:
                proc = self._daemon_proc
                if proc is None or proc.poll() is not None or proc.stdin is None or proc.stdout is None:
                    return
                csv = ",".join(str(x) for x in warm_ids)
                proc.stdin.write(f"WARM {int(top_k_moe)} {int(tail_min)} {csv}\n".encode("ascii"))
                proc.stdin.flush()
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        break
                    if line.decode("utf-8", errors="replace").rstrip("\r\n") == "FEQ_TURN_END":
                        break
            except Exception:
                pass
            finally:
                self._lock.release()

        threading.Thread(target=_worker, daemon=True).start()

    def warm(
        self,
        messages: list[dict | tuple[str, str]],
        *,
        system: str | None = None,
        think: bool = False,
        mode: str | None = None,
    ) -> dict:
        """Non-blocking KV-prefix warm-up (returns skipped='busy' if a turn is active)."""
        history: list[tuple[str, str]] = []
        for msg in messages:
            if isinstance(msg, tuple):
                role, content = msg
            else:
                role = str(msg.get("role", "user"))
                content = msg.get("content", "")
                if isinstance(content, list):
                    content = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
            if role == "system":
                system = str(content)
            else:
                history.append((role, str(content)))
        if not history and not system:
            return {"ok": True, "skipped": "empty"}
        if not self._lock.acquire(blocking=False):
            return {"ok": True, "skipped": "busy"}
        try:
            req_mode = mode or self.mode
            resolved_mode = "turbo" if req_mode == "auto" else (req_mode if req_mode in MODES else "turbo")
            top_k_moe, tail_min = MODES[resolved_mode]
            if self.is_muse:
                warm_ids = build_muse_glimmer_prompt_ids(self.tok, history, think=think, system=system)
            else:
                warm_ids = build_prompt_ids(self.tok, history, think=think, system=system)
            if not warm_ids or len(warm_ids) > 2048:
                return {"ok": True, "skipped": "length", "total": len(warm_ids)}
            proc = self._ensure_daemon(self.lru_mb)
            if proc.stdin is None or proc.stdout is None:
                return {"ok": False, "error": "daemon pipe unavailable"}
            csv = ",".join(str(x) for x in warm_ids)
            proc.stdin.write(f"WARM {int(top_k_moe)} {int(tail_min)} {csv}\n".encode("ascii"))
            proc.stdin.flush()
            reused, total, ms = 0, len(warm_ids), 0.0
            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                s_line = line.decode("utf-8", errors="replace").rstrip("\r\n")
                if s_line.startswith("FEQ_WARM_DONE "):
                    m_r = re.search(r"reused=(\d+)/(\d+)", s_line)
                    m_ms = re.search(r"ms=([\d.]+)", s_line)
                    if m_r:
                        reused, total = int(m_r.group(1)), int(m_r.group(2))
                    if m_ms:
                        ms = float(m_ms.group(1))
                if s_line == "FEQ_TURN_END":
                    break
            return {"ok": True, "reused": reused, "total": total, "ms": ms}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            self._lock.release()

    def generate(self, prompt: str | None = None, **kwargs) -> str:
        return "".join(self.stream(prompt, **kwargs)).strip()

    def chat(
        self,
        messages: list[dict | tuple[str, str]],
        *,
        system: str | None = None,
        think: bool = True,
        max_tokens: int = 512,
        image: str | Path | None = None,
        mode: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repeat_penalty: float | None = None,
        seed: int | None = None,
    ) -> dict:
        stats: dict = {}
        raw = "".join(
            self.stream(
                messages=messages, system=system, think=think, max_tokens=max_tokens, image=image, mode=mode,
                temperature=temperature, top_p=top_p, top_k=top_k, repeat_penalty=repeat_penalty, seed=seed,
                stats_out=stats,
            )
        )
        content, reasoning = split_muse_glimmer_output(raw) if self.is_muse else _split_think(raw)
        pt = stats.get("prompt_tokens", 0)
        ct = stats.get("gen_tokens", 0)
        return {
            "content": content,
            "reasoning": reasoning,
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
            "stats": stats,
        }

    def info(self) -> dict:
        tier = "q4_256" if self.exact_q4 else ("nvq2f68" if self.nvq2f68 else ("rvq92" if self.rvq92 else f"vq4_u{self.bits}"))
        return {
            "arch": self.arch,
            "weights_dir": str(self.weights_dir),
            "binary": str(self.bin),
            "tier": tier,
            "mode": self.mode,
            "moe_top_k": self.moe_top_k,
            "cache_tail_min": self.cache_tail_min,
            "cache_tail_prob": self.cache_tail_prob,
            "lru_policy": self.lru_policy,
            "lru_mb": self.lru_mb,
            "max_ctx": self.max_ctx,
            "kv_i8": self.kv_i8,
            "kv_glyph": self.kv_glyph,
            "pfx_cache_dir": str(self.pfx_cache_dir) if self.pfx_cache_dir else "",
            "threads": self.threads,
            "io_threads": self.io_threads,
            "gpu": self.gpu,
            "mtp_k": self.mtp_k,
            "last_stats": dict(self.last_stats),
            "hw": self.hw_info,
        }
