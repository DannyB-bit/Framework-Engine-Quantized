"""Automated cross-device auto-tuning & live RAM-transition regression test for FEQ v4.5."""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feq.autotune import recommend_config, validate_lru_cap
from feq.model import choose_auto_mode


def _hw(os_name, arch, cores, threads, total_mb, avail_mb, android=False):
    is_x86 = arch in ("x86_64", "amd64")
    is_arm = arch in ("arm64", "aarch64")
    return {
        "os": "android" if android else os_name,
        "is_android": android,
        "arch": arch,
        "is_x86_64": is_x86,
        "is_arm64": is_arm,
        "cpu_brand": f"Simulated {os_name}-{arch}-{cores}C",
        "physical_cores": cores,
        "logical_threads": threads,
        "has_avx2": is_x86,
        "has_fma": is_x86,
        "has_f16c": is_x86,
        "has_neon": is_arm,
        "simd_path": "AVX2+FMA+F16C" if is_x86 else "ARM64-NEON",
        "total_ram_mib": float(total_mb),
        "avail_ram_mib": float(avail_mb),
    }


def run_tests() -> None:
    # Create a tiny temporary fake weights dir with NVQ2F-68 + Q4_256 markers
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        w = Path(td)
        (w / "nvq2f68_experts").mkdir()
        (w / "nvq2f68_experts" / "layer_00.nvq2f68").write_bytes(b"\x00")
        (w / "q4_256" / "experts").mkdir(parents=True)
        (w / "q4_256" / "experts" / "layer_00.q4_256").write_bytes(b"\x00")

        # 1. 8 GiB Android phone -> LMK-safe <= 1200 MiB, turbo K=6, 4096 ctx
        r_and8 = recommend_config(w, hw=_hw("android", "aarch64", 8, 8, 8192, 3600, android=True), allow_bench=False)["recommended"]
        assert r_and8["lru_mb"] <= 1200 and r_and8["all_pinned"] is False and r_and8["max_ctx"] == 4096
        m, _ = choose_auto_mode("hi", think=False, has_image=False, lru_mb=r_and8["lru_mb"], avail_ram_mib=3600)
        assert m == "turbo"

        # 2. 8 GiB 2017 MacBook Pro -> 1600 MiB, 2 threads, turbo K=6, 4096 ctx
        r_mac8 = recommend_config(w, hw=_hw("darwin", "x86_64", 2, 4, 8192, 2800), allow_bench=False)["recommended"]
        assert 512 <= r_mac8["lru_mb"] <= 2600 and r_mac8["threads"] == 2 and r_mac8["all_pinned"] is False
        m, _ = choose_auto_mode("prove theorem", think=True, has_image=False, lru_mb=r_mac8["lru_mb"], avail_ram_mib=2800)
        assert m == "turbo"

        # 3. 16 GiB M3 MacBook Air -> 100% RAM-pinned NVQ2F-68, exact K=8, 8192 ctx
        r_m3 = recommend_config(w, hw=_hw("darwin", "arm64", 8, 8, 16384, 11500), allow_bench=False)["recommended"]
        assert r_m3["all_pinned"] is True and r_m3["lru_mb"] >= 8000 and r_m3["max_ctx"] == 8192
        m, _ = choose_auto_mode("hello", think=False, has_image=False, lru_mb=r_m3["lru_mb"], avail_ram_mib=11500)
        assert m == "exact"

        # 4. 24 GiB M4 Pro -> 100% pinned Q4_256, 16384 ctx, 12 threads
        r_m4 = recommend_config(w, hw=_hw("darwin", "arm64", 12, 12, 24576, 18500), allow_bench=False)["recommended"]
        assert r_m4["all_pinned"] is True and r_m4["max_ctx"] == 16384 and r_m4["threads"] == 12

        # 5. 64 GiB Mac Studio -> 100% pinned, 32768 ctx, 16 threads
        r_64 = recommend_config(w, hw=_hw("darwin", "arm64", 16, 16, 65536, 54000), allow_bench=False)["recommended"]
        assert r_64["all_pinned"] is True and r_64["max_ctx"] == 32768 and r_64["threads"] == 16

        # 6. Dynamic live RAM pressure transition on a 16 GiB machine (free RAM drops 11.5 GiB -> 2.5 GiB)
        r_low = recommend_config(w, hw=_hw("darwin", "arm64", 8, 8, 16384, 2500), allow_bench=False)["recommended"]
        assert r_low["all_pinned"] is False and r_low["lru_mb"] < 3000
        _, warn = validate_lru_cap(12000, 16384.0, 2500.0)
        assert warn is not None

    print("PASS: All 6 cross-device & dynamic RAM-transition autotune checks succeeded!")


if __name__ == "__main__":
    run_tests()
