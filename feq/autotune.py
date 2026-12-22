#!/usr/bin/env python3
"""Zero-dependency cross-platform hardware detector & cached startup microbenchmark tuner
for Qwen4-35b-a3b-Anywhere (macOS, Linux, Windows, Android/Termux, BSD).

Probes CPU architecture, SIMD flags (AVX2/FMA/F16C, ARM64 NEON), physical/logical
cores, total & live available RAM, installed weight tiers, and compiled GPU backend,
then runs engine/qmxy_tune(.exe) once per hardware signature (cached in ~/.cache/qwen4_anywhere/)
to pick *measured* optimal threads, NVMe queue depth, and CPU-vs-GPU selection.

Supports live per-turn RAM re-probing in chat_qwen4.py so closing or opening apps
immediately scales the expert LRU cache safely without restarting chat!
"""
from __future__ import annotations
import argparse, ctypes, hashlib, json, os, platform, re, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXE_SUFFIX = ".exe" if os.name == "nt" else ""


def find_bin(name: str) -> Path:
    fname = f"{name}{EXE_SUFFIX}"
    for cand in (
        HERE / fname,
        HERE.parent / "build" / fname,
        HERE.parent / "build" / "Release" / fname,
        HERE.parent / "build" / "Debug" / fname,
        Path(os.environ.get("FEQ_BIN_DIR", Path.home() / ".cache" / "feq" / "bin")) / fname,
    ):
        if cand.exists():
            return cand
    return HERE / fname


TUNE_BIN = find_bin("qmxy_tune")
CACHE_DIR = Path.home() / ".cache" / "qwen4_anywhere"

FIXED_ENGINE_MIB = 1850
VQ4_ALL_EXPERTS_MIB = 7950
NVQ2F68_ALL_EXPERTS_MIB = 8200
RVQ92_ALL_EXPERTS_MIB = 11200
Q4_ALL_EXPERTS_MIB = 15650


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def _win_mem_mib() -> tuple[float, float]:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return st.ullTotalPhys / (1024.0 * 1024.0), st.ullAvailPhys / (1024.0 * 1024.0)
    return 0.0, 0.0


def _win_cpu_brand() -> str:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    except Exception:
        return platform.processor() or "Windows CPU"


def _win_avx2() -> bool:
    try:
        # PF_AVX2_INSTRUCTIONS_AVAILABLE = 40 on Windows 10/11
        return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))
    except Exception:
        return False


def probe_memory_only() -> tuple[float, float]:
    """Ultra-fast (<1 ms) live RAM probe for per-turn dynamic LRU resizing."""
    sys_name = platform.system().lower()
    if sys_name == "darwin":
        ms = _run(["sysctl", "-n", "hw.memsize"])
        total = int(ms) / (1024.0 * 1024.0) if ms.isdigit() else 0.0
        vm = _run(["vm_stat"])
        page_sz = 4096
        m_ps = re.search(r"page size of (\d+) bytes", vm)
        if m_ps:
            page_sz = int(m_ps.group(1))
        pages = 0
        for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
            m = re.search(rf"{re.escape(key)}:\s+(\d+)\.", vm)
            if m:
                pages += int(m.group(1))
        return total, (pages * page_sz) / (1024.0 * 1024.0)
    if sys_name == "windows":
        return _win_mem_mib()
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        txt = meminfo.read_text(encoding="utf-8", errors="ignore")
        m_t = re.search(r"^MemTotal:\s+(\d+)\s+kB", txt, re.M)
        m_a = re.search(r"^MemAvailable:\s+(\d+)\s+kB", txt, re.M)
        total = int(m_t.group(1)) / 1024.0 if m_t else 0.0
        avail = int(m_a.group(1)) / 1024.0 if m_a else 0.0
        return total, avail
    return 0.0, 0.0


def probe_hardware() -> dict:
    sys_name = platform.system().lower()
    is_android = ("ANDROID_ROOT" in os.environ) or ("TERMUX_VERSION" in os.environ) or Path("/system/build.prop").exists()
    machine = platform.machine().lower()
    logical = os.cpu_count() or 2
    phys = logical
    brand = platform.processor() or machine
    isa: set[str] = set()
    total_mib, avail_mib = probe_memory_only()

    if sys_name == "darwin":
        brand = _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or brand
        pc = _run(["sysctl", "-n", "hw.physicalcpu"])
        lc = _run(["sysctl", "-n", "hw.logicalcpu"])
        if pc.isdigit():
            phys = int(pc)
        if lc.isdigit():
            logical = int(lc)
        f1 = _run(["sysctl", "-n", "machdep.cpu.features"]).upper().split()
        f2 = _run(["sysctl", "-n", "machdep.cpu.leaf7_features"]).upper().split()
        isa = set(f1) | set(f2)
        if machine in ("arm64", "aarch64"):
            isa.add("NEON")
    elif sys_name == "windows":
        brand = _win_cpu_brand()
        if machine in ("x86_64", "amd64") and _win_avx2():
            isa |= {"AVX2", "FMA", "F16C"}
        elif machine in ("arm64", "aarch64"):
            isa.add("NEON")
    elif sys_name == "linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            txt = cpuinfo.read_text(encoding="utf-8", errors="ignore")
            m_b = re.search(r"^(?:model name|Hardware)\s*:\s*(.+)$", txt, re.M)
            if m_b:
                brand = m_b.group(1).strip()
            m_f = re.search(r"^(?:flags|Features)\s*:\s*(.+)$", txt, re.M)
            if m_f:
                isa = {x.upper() for x in m_f.group(1).split()}
            phys_ids = set()
            cur_p = "0"
            for ln in txt.splitlines():
                if ln.startswith("physical id"):
                    cur_p = ln.split(":", 1)[1].strip()
                elif ln.startswith("core id"):
                    phys_ids.add((cur_p, ln.split(":", 1)[1].strip()))
            if phys_ids:
                phys = len(phys_ids)
        if is_android:
            dev_model = _run(["getprop", "ro.product.model"])
            if dev_model:
                brand = f"Android {dev_model} ({brand})"
        if machine in ("arm64", "aarch64"):
            isa.add("NEON")

    is_x86 = machine in ("x86_64", "amd64")
    is_arm64 = machine in ("arm64", "aarch64")
    has_avx2 = "AVX2" in isa
    has_fma = "FMA" in isa
    has_f16c = "F16C" in isa
    has_neon = is_arm64 or ("NEON" in isa) or ("ASIMD" in isa)
    simd_path = (
        "AVX2+FMA+F16C" if (is_x86 and has_avx2 and has_fma and has_f16c)
        else ("ARM64-NEON" if has_neon else "SCALAR-C11")
    )

    return {
        "os": "android" if is_android else sys_name,
        "is_android": is_android,
        "arch": machine,
        "is_x86_64": is_x86,
        "is_arm64": is_arm64,
        "cpu_brand": brand,
        "physical_cores": max(1, phys),
        "logical_threads": max(1, logical),
        "has_avx2": has_avx2,
        "has_fma": has_fma,
        "has_f16c": has_f16c,
        "has_neon": has_neon,
        "simd_path": simd_path,
        "total_ram_mib": round(total_mib, 1),
        "avail_ram_mib": round(avail_mib, 1),
    }


def _find_vq4_file(weights_dir: Path | None) -> Path | None:
    if weights_dir is None:
        return None
    for rel in ("vq4_experts/layer_00.vq4", "vq4_experts/qmxy_vq4_256_experts/layer_00.vq4"):
        p = weights_dir / rel
        if p.exists():
            return p
    return None


def _hw_cache_path(hw: dict, weights_dir: Path | None) -> Path:
    vq4 = _find_vq4_file(weights_dir)
    mtime = TUNE_BIN.stat().st_mtime if TUNE_BIN.exists() else 0
    sig = f"{hw['os']}|{hw['arch']}|{hw['cpu_brand']}|{hw['physical_cores']}|{hw['logical_threads']}|{hw['simd_path']}|{bool(vq4)}|{mtime}"
    h = hashlib.sha256(sig.encode()).hexdigest()[:12]
    return CACHE_DIR / f"tune_{h}.json"


def run_or_load_tune(hw: dict, weights_dir: Path | None, retune: bool = False, allow_bench: bool = True) -> dict | None:
    if not TUNE_BIN.exists():
        return None
    cache_p = _hw_cache_path(hw, weights_dir)
    if cache_p.exists() and not retune:
        try:
            return json.loads(cache_p.read_text(encoding="utf-8"))
        except Exception:
            pass
    if not allow_bench:
        return None
    cmd = [str(TUNE_BIN), "--max-threads", str(min(32, hw["logical_threads"]))]
    vq4 = _find_vq4_file(weights_dir)
    if vq4 is not None:
        cmd += ["--vq4-file", str(vq4)]
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=60)
        data = json.loads(out)
        cache_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data
    except Exception:
        return None


def compute_ram_budget(total_mib: float, avail_mib: float, is_android: bool = False) -> float:
    if is_android:
        os_reserve = 1400.0 if total_mib <= 10000 else 2048.0
    elif total_mib <= 9000:
        os_reserve = 1200.0
    elif total_mib <= 18000:
        os_reserve = 1200.0
    else:
        os_reserve = 2048.0
    effective_free = avail_mib if avail_mib > 0 else max(0.0, total_mib * 0.55)
    hard_cap = max(512.0, total_mib - FIXED_ENGINE_MIB - os_reserve) if total_mib > 0 else 2200.0
    if not is_android and total_mib > 0 and total_mib <= 9000:
        hard_cap = min(hard_cap, 1600.0)
    return min(hard_cap, max(512.0, effective_free - FIXED_ENGINE_MIB * 0.35))


def validate_lru_cap(requested_mb: int, total_mib: float, avail_mib: float, is_android: bool = False) -> tuple[int, str | None]:
    """Check user-supplied --lru-mb against safe physical RAM ceiling."""
    if total_mib <= 0:
        return requested_mb, None
    safe_max = int(compute_ram_budget(total_mib, max(avail_mib, total_mib * 0.70), is_android))
    if requested_mb > total_mib - FIXED_ENGINE_MIB * 0.7:
        return max(512, safe_max), f"Clamped unsafe --lru-mb {requested_mb} -> {max(512, safe_max)} MiB (host has only {total_mib/1024:.1f} GiB RAM)."
    if requested_mb > safe_max + 1024:
        return requested_mb, f"Warning: --lru-mb {requested_mb} MiB exceeds recommended safe cap (~{safe_max} MiB); may trigger OS swap/OOM."
    return requested_mb, None


def recommend_config(weights_dir: str | Path | None = None, hw: dict | None = None,
                     retune: bool = False, allow_bench: bool = True) -> dict:
    if weights_dir is not None and not isinstance(weights_dir, Path):
        weights_dir = Path(weights_dir).expanduser()
    hw = hw or probe_hardware()
    has_q4_exp = False
    has_rvq92_exp = False
    has_nvq2f68_exp = False
    has_vq4_exp = False
    if weights_dir is not None:
        has_q4_exp = (weights_dir / "q4_256" / "experts" / "layer_00.q4_256").exists()
        has_rvq92_exp = (weights_dir / "rvq92_experts" / "layer_00.rvq92").exists()
        has_nvq2f68_exp = (weights_dir / "nvq2f68_experts" / "layer_00.nvq2f68").exists()
        has_vq4_exp = _find_vq4_file(weights_dir) is not None

    total = hw["total_ram_mib"]
    avail = hw["avail_ram_mib"]
    budget_mib = compute_ram_budget(total, avail, hw.get("is_android", False))

    exact_q4 = False
    expert_tier = "vq4_256"
    all_pinned = False
    bits = 5
    if has_q4_exp and budget_mib >= Q4_ALL_EXPERTS_MIB:
        exact_q4 = True; expert_tier = "q4_256"; lru_mb = Q4_ALL_EXPERTS_MIB; all_pinned = True
        mode_note = "all 10,240 exact Q4_256 experts pinned in RAM (0 NVMe reads)"
    elif has_rvq92_exp and budget_mib >= RVQ92_ALL_EXPERTS_MIB:
        exact_q4 = False; expert_tier = "rvq92"; lru_mb = RVQ92_ALL_EXPERTS_MIB; all_pinned = True
        mode_note = "all 10,240 RVQ92_sym10 (13.72 dB) experts pinned in RAM (0 NVMe reads)"
    elif has_nvq2f68_exp and budget_mib >= NVQ2F68_ALL_EXPERTS_MIB:
        exact_q4 = False; expert_tier = "nvq2f68"; lru_mb = NVQ2F68_ALL_EXPERTS_MIB; all_pinned = True
        mode_note = "all 10,240 FEQ-NVQ2F-68 (10.70 dB, vpshufb) experts pinned in RAM (0 NVMe reads)"
    elif has_vq4_exp and budget_mib >= VQ4_ALL_EXPERTS_MIB:
        exact_q4 = False; expert_tier = "vq4_256"; bits = 7; lru_mb = VQ4_ALL_EXPERTS_MIB; all_pinned = True
        mode_note = "all 10,240 VQ4_256 u7 experts pinned in RAM (0 NVMe reads)"
    elif has_nvq2f68_exp:
        exact_q4 = False; expert_tier = "nvq2f68"
        cap_lru = min(budget_mib, NVQ2F68_ALL_EXPERTS_MIB)
        if total <= 9000:
            cap_lru = min(cap_lru, 1200.0 if hw.get("is_android") else 2600.0)
        lru_mb = int(max(512, (cap_lru // 100) * 100))
        mode_note = "streaming FEQ-NVQ2F-68 (10.70 dB, vpshufb) experts from storage"
    elif not has_vq4_exp and has_rvq92_exp:
        exact_q4 = False; expert_tier = "rvq92"; lru_mb = int(max(512, min(budget_mib, RVQ92_ALL_EXPERTS_MIB)) // 100 * 100)
        mode_note = "streaming RVQ92_sym10 experts from storage"
    elif not has_vq4_exp and has_q4_exp:
        exact_q4 = True; expert_tier = "q4_256"; lru_mb = int(max(512, min(budget_mib, Q4_ALL_EXPERTS_MIB)) // 100 * 100)
        mode_note = "streaming Q4_256 experts from storage"
    else:
        exact_q4 = False; expert_tier = "vq4_256"
        bits = 7 if budget_mib >= 4096 else 5
        cap_lru = min(budget_mib, VQ4_ALL_EXPERTS_MIB)
        if total <= 9000:
            cap_lru = min(cap_lru, 1200.0 if hw.get("is_android") else 2600.0)
        lru_mb = int(max(512, (cap_lru // 100) * 100))
        mode_note = f"streaming VQ4_256 u{bits} experts from storage"

    tune = run_or_load_tune(hw, weights_dir, retune=retune, allow_bench=allow_bench)
    if tune:
        mt = int(tune.get("best_threads", 2))
        threads = min(mt, hw["physical_cores"]) if (not all_pinned and hw["physical_cores"] <= 2) else max(1, min(32, mt))
        raw_qd = int(tune.get("best_qd", 12))
        io_threads = 2 if all_pinned else (raw_qd if hw.get("is_android") else max(12, min(16, raw_qd)))
        gpu_mode = "auto" if tune.get("prefer_gpu") else "off"
        thread_note = f"microbench-tuned (sweep={tune.get('thread_sweep')}, qd_bw={tune.get('best_qd_mib_s')} MiB/s)"
    else:
        threads = (2 if hw["logical_threads"] >= 2 else 1) if hw["physical_cores"] <= 2 else min(hw["physical_cores"], 32)
        io_threads = 2 if all_pinned else (4 if hw.get("is_android") else 12)
        gpu_mode = "auto"
        thread_note = "heuristic (build qmxy_tune for live microbenchmark sweep)"

    warnings: list[str] = []
    if not has_q4_exp and not has_rvq92_exp and not has_nvq2f68_exp and not has_vq4_exp and weights_dir is not None:
        warnings.append(f"No expert weights found under {weights_dir}. Run build_and_run.sh / build_windows.ps1 / build_android.sh.")
    if hw.get("is_android") and total > 0 and total < 5500:
        warnings.append(f"Android device reports only {total/1024:.1f} GiB RAM; Android LMK may terminate 35B inference (<6 GiB RAM is tight).")

    if total > 36000:
        max_ctx = 32768
    elif total > 18000:
        max_ctx = 16384
    elif total > 9000:
        max_ctx = 8192
    else:
        max_ctx = 4096

    default_top_k = 8 if (all_pinned or lru_mb >= 8000) else 6
    return {
        "hw": hw,
        "tune": tune,
        "recommended": {
            "exact_q4": exact_q4,
            "expert_tier": expert_tier,
            "bits": bits,
            "lru_mb": lru_mb,
            "max_ctx": max_ctx,
            "kv_i8": True,
            "threads": threads,
            "io_threads": io_threads,
            "mtp_k": 8,
            "gpu": gpu_mode,
            "all_pinned": all_pinned,
            "lru_policy": "lru",
            "moe_top_k": default_top_k,
            "cache_tail_min": 0,
        },
        "notes": {
            "mode": mode_note,
            "threads": thread_note,
            "budget_mib": round(budget_mib, 1),
        },
        "warnings": warnings,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect hardware & run cached startup microbenchmark sweep")
    ap.add_argument("--weights-dir", type=str, default=None)
    ap.add_argument("--retune", action="store_true", help="Force fresh microbenchmark sweep")
    ap.add_argument("--no-bench", action="store_true", help="Skip live microbenchmark (use cached or heuristic)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    wd = Path(args.weights_dir) if args.weights_dir else HERE.parent / "weights"
    res = recommend_config(wd, retune=args.retune, allow_bench=not args.no_bench)
    if args.json:
        print(json.dumps(res, indent=2))
        return
    hw, rec, tune = res["hw"], res["recommended"], res["tune"]
    print(f"OS/CPU:  {hw['os']} | {hw['cpu_brand']} ({hw['arch']}, {hw['physical_cores']}C/{hw['logical_threads']}T)")
    print(f"SIMD:    {hw['simd_path']} (AVX2={hw['has_avx2']} NEON={hw['has_neon']})")
    print(f"RAM:     {hw['total_ram_mib']/1024:.2f} GiB total, {hw['avail_ram_mib']/1024:.2f} GiB available (LRU budget ~{res['notes']['budget_mib']:.0f} MiB)")
    if tune:
        print(f"GPU:     {tune.get('gpu_backend')} ({tune.get('gpu_name')}, parity={tune.get('gpu_parity_ok')}, {tune.get('gpu_ms')}ms vs CPU {tune.get('best_thread_ms')}ms -> prefer_gpu={tune.get('prefer_gpu')})")
    tier = "Q4_256 (exact)" if rec["expert_tier"] == "q4_256" else ("FEQ-NVQ2F-68 (10.70 dB, vpshufb)" if rec["expert_tier"] == "nvq2f68" else ("RVQ92_sym10 (13.72 dB)" if rec["expert_tier"] == "rvq92" else f"VQ4_256 u{rec['bits']}"))
    print(f"Config:  tier={tier} | --lru-mb {rec['lru_mb']} | --lru-policy {rec['lru_policy']} | --moe-top-k {rec['moe_top_k']} | --threads {rec['threads']} | --io-threads {rec['io_threads']} | --gpu {rec['gpu']} | --mtp-k {rec['mtp_k']}")
    print(f"Mode:    {res['notes']['mode']} | {res['notes']['threads']}")
    if not rec["all_pinned"]:
        print("Tip:     SSD-streaming host detected -> use --mode turbo (--moe-top-k 6, 8/8 exam) or --mode canp (--cache-tail-min 6) for +20-28% faster decode!")
    for w in res["warnings"]:
        print(f"WARNING: {w}", file=sys.stderr)


if __name__ == "__main__":
    main()
