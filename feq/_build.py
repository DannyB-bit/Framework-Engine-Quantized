"""Build & binary discovery helpers for the FEQ pure-C11 engine."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXE_SUFFIX = ".exe" if os.name == "nt" else ""
SRC_EXTS = {".c", ".h", ".m", ".cu"}
SRC_FILES = {"Makefile", "CMakeLists.txt"}


def cache_bin_dir() -> Path:
    return Path(os.environ.get("FEQ_BIN_DIR", Path.home() / ".cache" / "feq" / "bin"))


def find_bin(name: str) -> Path:
    fname = f"{name}{EXE_SUFFIX}"
    candidates = [
        HERE / fname,
        HERE.parent / "build" / fname,
        HERE.parent / "build" / "Release" / fname,
        HERE.parent / "build" / "Debug" / fname,
        cache_bin_dir() / fname,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return HERE / fname


def ensure_built(name: str = "qmxy_qwen4_256", force: bool = False) -> Path:
    """Locate compiled FEQ binary, building into ~/.cache/feq/bin if missing (read-only site-packages safe)."""
    existing = find_bin(name)
    if existing.exists() and not force:
        return existing

    out_dir = cache_bin_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="feq_build_") as td:
        tmp = Path(td)
        for item in HERE.iterdir():
            if item.is_file() and (item.suffix in SRC_EXTS or item.name in SRC_FILES):
                shutil.copy2(item, tmp / item.name)
        if os.name == "nt":
            build_dir = tmp / "cmake_build"
            subprocess.check_call(["cmake", "-S", str(tmp), "-B", str(build_dir)])
            subprocess.check_call(["cmake", "--build", str(build_dir), "--config", "Release"])
            for bname in ("qmxy_qwen4_256", "qmxy_muse_glimmer_30b", "qmxy_tune"):
                for cand in (
                    build_dir / f"{bname}{EXE_SUFFIX}",
                    build_dir / "Release" / f"{bname}{EXE_SUFFIX}",
                    tmp / f"{bname}{EXE_SUFFIX}",
                ):
                    if cand.exists():
                        shutil.copy2(cand, out_dir / f"{bname}{EXE_SUFFIX}")
                        break
        else:
            subprocess.check_call(["make", "-C", str(tmp)])
            for bname in ("qmxy_qwen4_256", "qmxy_muse_glimmer_30b", "qmxy_tune"):
                src = tmp / bname
                if src.exists():
                    dst = out_dir / bname
                    shutil.copy2(src, dst)
                    dst.chmod(0o755)

    built = out_dir / f"{name}{EXE_SUFFIX}"
    if not built.exists():
        raise RuntimeError(f"FEQ build finished but {built} was not found.")
    return built
