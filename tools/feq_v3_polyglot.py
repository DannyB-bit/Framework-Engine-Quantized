#!/usr/bin/env python3
"""FEQ-V3.2 Live-Compiled Polyglot Systems, Blood v0.0.28 & WebGL2/WGSL Verifiers.

Zero AST faking — compiles and runs every language in an isolated temp sandbox:
  - Rust: rustc -O --edition 2021 -D warnings (+ rustc --test / hidden stdin_stdout)
  - C++20 / C11: g++ -O2 -std=c++20 -Wall -Wextra -fsanitize=address,undefined / gcc -std=c11
  - Blood v0.0.28 (MIT anomalyco/blood): blood check + blood lint + blood test / run
  - JS / TS / WASM: node (V8 ES2024+ / --experimental-strip-types)
  - WebGL2 (GLSL ES 3.00) & WebGPU (WGSL): glslangValidator / naga + stateful JS<->GLSL contract
  - Zig 0.14: zig build-exe -OReleaseFast / zig test
  - Go: go build / go test -race.

Strictly public specs & clean-room tasks only (zero private repository dumps).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

BLOOD_V029_SPEC_PROMPT = (
    "Blood v0.0.30-feq.1 Syntax Reference (MIT DannyB-bit/blood — v0.0.30 + 84 merged/rebased PRs + P1 fixes #13023/#12971/#9960/#3068/#3911/#8515 + #2585/#7804/#5817 + pkg/{actor,im,asn1}):\n"
    "- Visibility: `pub` exported, `priv` hidden (no bare new items); `@sealed` closes `trait`/`service`/`struct`.\n"
    "- Types: `@derive(Copy)` / `linear struct`; mutability: `let i: u64 = 0; i += 1` (NOT `let mut`).\n"
    "- Loops: `loop (i: u64 = 0) { ... continue(i + 1) }` (NOT `recur(..)`).\n"
    "- Arenas & Layers: `provide { std.mem.Arena } { .. }`; omit `?` inside `provide { Layer(...) }` (implicit propagation, #2585 fixed).\n"
    "- Methods: `s.len()`, `v.len()`, `m.len()`, `get_view` / `get_cloned`; FFI: `Ffi.links`; Logs: `std.Log.Sim`.\n"
    "- Variants/Errors: `.Some(x)`, `.None`, `.Ok(x)`, `.Err(e)`; `f()?`, `f() catch { E { .. } => v }`, `f() ?? v`.\n"
    "- Verified v0.0.30-feq.1 semantics: `std.ffi.CStr` is `@repr(transparent) pub struct CStr { priv addr: u64 }` (8-byte pointer ABI in `Ptr<CStr>`, `@repr(C)` structs, `extern service`, `@export`); `@inline` `f(cb) ?? d` / `try f(cb)` (#13023), `v.clone()[f(mut v)]` (#12971), unqualified `fn scope(...)` (#3911), and file-private `priv` companions (#8515) all work natively; do NOT rebind a borrowed/lent local while an inline slot borrow derived from it is still live, and do NOT return/store a `view buf<T>` formed from a lent local (`view_escapes`).\n"
    "- Design idioms: use `Channel.recv_timeout` / `Receiver.recv_timeout` for zero-drop timed channel receives (#4415); inside `defer`, `fails { E }` `?` propagates on normal exit and stops later statements in that block (handle with `catch`/`??` when later cleanup must still run, #9334).\n"
    "- Entry: `pub fn main() -> u8` (exit code); args: `std.os.args()[0]`; gates: `blood check`, `blood lint`, `blood test`, `blood build`.\n"
)
BLOOD_V028_SPEC_PROMPT = BLOOD_V029_SPEC_PROMPT

_LANG_FENCE_MAP = {
    "rust": ("rust", "rs"),
    "cpp": ("cpp", "c++", "cc", "cxx", "c"),
    "c11": ("c", "c11"),
    "blood": ("blood",),
    "js": ("javascript", "js", "mjs", "typescript", "ts"),
    "glsl": ("glsl", "vert", "frag", "comp", "webgl"),
    "wgsl": ("wgsl", "webgpu"),
    "zig": ("zig",),
    "go": ("go", "golang"),
    "sql": ("sql", "sqlite"),
}


def _safe_env() -> dict[str, str]:
    keep = ("PATH", "PATHEXT", "SYSTEMROOT", "TEMP", "TMP", "HOME", "CARGO_HOME", "RUSTUP_HOME", "GOPATH", "GOCACHE", "BLOOD_DB", "BLOOD_STD_STORE")
    return {k: v for k, v in os.environ.items() if k in keep}


def _norm_out(s: str) -> str:
    return "\n".join(ln.rstrip() for ln in (s or "").replace("\r\n", "\n").strip().splitlines())


def extract_code_fence(text: str, lang_key: str) -> tuple[str, str]:
    """Return (code, matched_tag) for the largest matching markdown code fence."""
    tags = _LANG_FENCE_MAP.get(lang_key, (lang_key,))
    best_code, best_tag = "", ""
    for m in re.finditer(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", text or "", re.S):
        tag = m.group(1).strip().lower()
        body = m.group(2)
        if tag in tags and len(body) > len(best_code):
            best_code, best_tag = body, tag
    return best_code, best_tag


def _run_cmd(cmd: list[str], cwd: Path | None = None, inp: str | None = None, timeout_s: int = 15) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd, cwd=str(cwd) if cwd else None, input=inp,
            capture_output=True, text=True, timeout=timeout_s, env=_safe_env(),
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired:
        return -9, "", "TIMEOUT"
    except FileNotFoundError as exc:
        return -127, "", f"MISSING:{exc.filename}"


def probe_installed_toolchains() -> dict[str, str]:
    """Detect all polyglot compilers/runtimes and report version strings."""
    specs = {
        "rustc": (["rustc", "--version"],),
        "g++": (["g++", "--version"],),
        "gcc": (["gcc", "--version"],),
        "blood": (["blood", "--version"],),
        "zig": (["zig", "version"],),
        "go": (["go", "version"],),
        "node": (["node", "--version"],),
        "glslangValidator": (["glslangValidator", "--version"],),
        "naga": (["naga", "--version"],),
    }
    out: dict[str, str] = {}
    for name, (cmd,) in specs.items():
        if shutil.which(cmd[0]) is None:
            out[name] = "MISSING"
            continue
        rc, so, se = _run_cmd(cmd, timeout_s=5)
        first = ((so or se).strip().splitlines() or ["UNKNOWN"])[0][:80]
        out[name] = first if rc == 0 else f"ERR({rc}):{first}"
    return out


def verify_rust_live(completion: str, test_cases: list[dict[str, Any]] | None = None, timeout_s: int = 15) -> dict[str, Any]:
    """Compile with rustc -O --edition 2021 -D warnings and run hidden tests or --test."""
    src, _ = extract_code_fence(completion, "rust")
    if not src.strip():
        return {"ok": False, "mode": "no_rust_fence", "r_verify": 0.0, "compiler_diag": "Missing ```rust code block."}
    if shutil.which("rustc") is None:
        return {"ok": False, "mode": "toolchain_missing", "r_verify": 0.0, "compiler_diag": "rustc not installed"}
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        sf = tp / "main.rs"
        exe = tp / ("main.exe" if os.name == "nt" else "main")
        sf.write_text(src, encoding="utf-8")
        warn_free = True
        rc, _, se = _run_cmd(["rustc", "-O", "--edition", "2021", "-D", "warnings", str(sf), "-o", str(exe)], tp, timeout_s=timeout_s)
        if rc != 0:
            warn_free = False
            rc, _, se = _run_cmd(["rustc", "-O", "--edition", "2021", str(sf), "-o", str(exe)], tp, timeout_s=timeout_s)
            if rc != 0:
                return {"ok": False, "mode": "compile_err", "r_verify": 0.0, "compiler_diag": se[-600:]}
        base_r = 0.30 if warn_free else 0.20
        if test_cases:
            passed = 0
            total = min(len(test_cases), 16)
            for tc in test_cases[:total]:
                trc, tso, tse = _run_cmd([str(exe)], tp, inp=str(tc.get("input", "")), timeout_s=timeout_s)
                if trc == 0 and _norm_out(tso) == _norm_out(str(tc.get("output", ""))):
                    passed += 1
            frac = passed / float(max(1, total))
            return {"ok": passed == total and warn_free, "mode": "rust_hidden", "r_verify": round(base_r + 0.70 * frac, 4), "passed": passed, "total": total, "warn_free": warn_free, "compiler_diag": se[-300:] if not warn_free else ""}
        if "#[test]" in src:
            texe = tp / ("t_main.exe" if os.name == "nt" else "t_main")
            trc, _, tse = _run_cmd(["rustc", "--test", "--edition", "2021", str(sf), "-o", str(texe)], tp, timeout_s=timeout_s)
            if trc != 0:
                return {"ok": False, "mode": "test_compile_err", "r_verify": base_r, "compiler_diag": tse[-500:]}
            trc, tso, tse = _run_cmd([str(texe)], tp, timeout_s=timeout_s)
            return {"ok": trc == 0 and warn_free, "mode": "rust_test", "r_verify": round(base_r + (0.70 if trc == 0 else 0.0), 4), "compiler_diag": (tse or tso)[-400:] if trc != 0 else ""}
        return {"ok": warn_free, "mode": "rust_compile_only", "r_verify": round(base_r, 4), "warn_free": warn_free, "compiler_diag": se[-300:] if not warn_free else ""}


def verify_cpp_live(completion: str, test_cases: list[dict[str, Any]] | None = None, timeout_s: int = 15) -> dict[str, Any]:
    """Compile C++20 (ASan+UBSan on POSIX) or C11 and run hidden tests."""
    src, tag = extract_code_fence(completion, "cpp")
    if not src.strip():
        return {"ok": False, "mode": "no_cpp_fence", "r_verify": 0.0, "compiler_diag": "Missing ```cpp or ```c code block."}
    is_c = tag in ("c", "c11")
    comp = "gcc" if is_c else "g++"
    if shutil.which(comp) is None:
        return {"ok": False, "mode": "toolchain_missing", "r_verify": 0.0, "compiler_diag": f"{comp} not installed"}
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        sf = tp / ("main.c" if is_c else "main.cpp")
        exe = tp / ("main.exe" if os.name == "nt" else "main")
        sf.write_text(src, encoding="utf-8")
        std = "-std=c11" if is_c else "-std=c++20"
        san = [] if os.name == "nt" else ["-fsanitize=address,undefined"]
        rc, _, se = _run_cmd([comp, "-O2", std, "-Wall", "-Wextra", *san, str(sf), "-lm", "-o", str(exe)], tp, timeout_s=timeout_s)
        if rc != 0 and san:
            rc, _, se = _run_cmd([comp, "-O2", std, "-Wall", "-Wextra", str(sf), "-lm", "-o", str(exe)], tp, timeout_s=timeout_s)
        if rc != 0:
            return {"ok": False, "mode": "compile_err", "r_verify": 0.0, "compiler_diag": se[-600:]}
        warn_free = "warning:" not in se.lower()
        base_r = 0.20 + (0.10 if warn_free else 0.0)
        if not test_cases:
            rrc, rso, rse = _run_cmd([str(exe)], tp, timeout_s=timeout_s)
            asan_hit = "AddressSanitizer" in rse or "runtime error:" in rse
            ok = (rrc == 0) and (not asan_hit) and warn_free
            return {"ok": ok, "mode": "cpp_self_run", "r_verify": round(base_r + (0.70 if rrc == 0 and not asan_hit else 0.0), 4), "compiler_diag": rse[-400:] if (rrc != 0 or asan_hit) else ""}
        passed = 0
        total = min(len(test_cases), 16)
        asan_err = ""
        for tc in test_cases[:total]:
            trc, tso, tse = _run_cmd([str(exe)], tp, inp=str(tc.get("input", "")), timeout_s=timeout_s)
            if "AddressSanitizer" in tse or "runtime error:" in tse:
                asan_err = tse[-300:]
                continue
            if trc == 0 and _norm_out(tso) == _norm_out(str(tc.get("output", ""))):
                passed += 1
        frac = passed / float(max(1, total))
        return {"ok": passed == total and warn_free and not asan_err, "mode": "cpp_hidden", "r_verify": round(base_r + 0.70 * frac, 4), "passed": passed, "total": total, "compiler_diag": asan_err or (se[-300:] if not warn_free else "")}


def verify_blood_live(completion: str, test_cases: list[dict[str, Any]] | None = None, timeout_s: int = 15) -> dict[str, Any]:
    """Verify Blood v0.0.28 via blood check + blood lint + blood test / blood run."""
    src, _ = extract_code_fence(completion, "blood")
    if not src.strip():
        return {"ok": False, "mode": "no_blood_fence", "r_verify": 0.0, "compiler_diag": "Missing ```blood code block."}
    if shutil.which("blood") is None:
        return {"ok": False, "mode": "toolchain_missing", "r_verify": 0.0, "compiler_diag": "blood v0.0.28 not installed"}
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        sf = tp / "main.blood"
        sf.write_text(src, encoding="utf-8")
        crc, cso, cse = _run_cmd(["blood", "check", str(sf)], tp, timeout_s=timeout_s)
        if crc != 0:
            return {"ok": False, "mode": "blood_check_err", "r_verify": 0.0, "compiler_diag": (cse or cso)[-600:]}
        lrc, lso, lse = _run_cmd(["blood", "lint", str(sf)], tp, timeout_s=timeout_s)
        lint_ok = (lrc == 0)
        base_r = 0.25 + (0.10 if lint_ok else 0.0)
        if test_cases:
            passed = 0
            total = min(len(test_cases), 16)
            for tc in test_cases[:total]:
                trc, tso, tse = _run_cmd(["blood", "run", str(sf)], tp, inp=str(tc.get("input", "")), timeout_s=timeout_s)
                if trc == 0 and _norm_out(tso) == _norm_out(str(tc.get("output", ""))):
                    passed += 1
            frac = passed / float(max(1, total))
            return {"ok": passed == total and lint_ok, "mode": "blood_hidden", "r_verify": round(base_r + 0.65 * frac, 4), "passed": passed, "total": total, "compiler_diag": (lse or lso)[-300:] if not lint_ok else ""}
        trc, tso, tse = _run_cmd(["blood", "test", str(sf)], tp, timeout_s=timeout_s)
        return {"ok": trc == 0 and lint_ok, "mode": "blood_test", "r_verify": round(base_r + (0.65 if trc == 0 else 0.0), 4), "compiler_diag": (tse or tso)[-400:] if trc != 0 else ""}


def verify_js_ts_live(completion: str, test_cases: list[dict[str, Any]] | None = None, timeout_s: int = 10) -> dict[str, Any]:
    """Run JS/TS/WASM snippet via node against hidden stdin_stdout test cases."""
    src, tag = extract_code_fence(completion, "js")
    if not src.strip():
        return {"ok": False, "mode": "no_js_fence", "r_verify": 0.0, "compiler_diag": "Missing ```javascript or ```typescript block."}
    if shutil.which("node") is None:
        return {"ok": False, "mode": "toolchain_missing", "r_verify": 0.0, "compiler_diag": "node not installed"}
    is_ts = tag in ("ts", "typescript")
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        sf = tp / ("main.ts" if is_ts else "main.mjs")
        sf.write_text(src, encoding="utf-8")
        flags = ["--experimental-strip-types"] if is_ts else []
        if not test_cases:
            rc, so, se = _run_cmd(["node", *flags, str(sf)], tp, timeout_s=timeout_s)
            return {"ok": rc == 0, "mode": "js_run", "r_verify": 0.50 if rc == 0 else 0.0, "compiler_diag": se[-400:] if rc != 0 else ""}
        passed = 0
        total = min(len(test_cases), 16)
        diag = ""
        for tc in test_cases[:total]:
            trc, tso, tse = _run_cmd(["node", *flags, str(sf)], tp, inp=str(tc.get("input", "")), timeout_s=timeout_s)
            if trc == 0 and _norm_out(tso) == _norm_out(str(tc.get("output", ""))):
                passed += 1
            elif trc != 0 and not diag:
                diag = tse[-400:]
        frac = passed / float(max(1, total))
        return {"ok": passed == total, "mode": "js_hidden", "r_verify": round(frac, 4), "passed": passed, "total": total, "compiler_diag": diag}


def _extract_glsl_shaders(completion: str) -> list[tuple[str, str]]:
    """Extract (stage, source) GLSL ES 3.00 shaders from fences or JS template literals."""
    found: list[tuple[str, str]] = []
    for m in re.finditer(r"```(glsl|vert|frag|comp)\s*\n(.*?)```", completion or "", re.S | re.I):
        tag, body = m.group(1).lower(), m.group(2)
        stage = tag if tag in ("vert", "frag", "comp") else ("vert" if "gl_Position" in body else ("comp" if "local_size_x" in body else "frag"))
        found.append((stage, body))
    if not found:
        for m in re.finditer(r"`(#version\s+300\s+es[\s\S]*?)`", completion or ""):
            body = m.group(1)
            stage = "vert" if "gl_Position" in body else "frag"
            found.append((stage, body))
    return found


def _check_js_glsl_contract(js_src: str, shaders: list[tuple[str, str]]) -> tuple[bool, str]:
    """Verify JS getUniformLocation / getAttribLocation names match GLSL declarations."""
    glsl_all = "\n".join(src for _, src in shaders)
    decls = set(re.findall(r"\b(?:uniform|in)\s+(?:highp|mediump|lowp)?\s*\w+\s+(\w+)\s*(?:\[[^\]]*\])?\s*;", glsl_all))
    used_u = set(re.findall(r"getUniformLocation\s*\([^,]+,\s*['\"]([a-zA-Z_]\w*)['\"]", js_src))
    used_a = set(re.findall(r"getAttribLocation\s*\([^,]+,\s*['\"]([a-zA-Z_]\w*)['\"]", js_src))
    missing = sorted((used_u | used_a) - decls)
    if missing:
        return False, f"Unbound JS<->GLSL symbol(s): {missing}"
    if not (used_u or used_a) and not ("drawArrays" in js_src or "drawElements" in js_src):
        return False, "JS host lacks uniform/attrib binding or draw call."
    return True, ""


def verify_webgl_wgsl_live(completion: str, timeout_s: int = 12) -> dict[str, Any]:
    """Validate GLSL ES 3.00 / WGSL shaders via glslangValidator/naga + JS<->GLSL contract."""
    wgsl_src, _ = extract_code_fence(completion, "wgsl")
    glsl_shaders = _extract_glsl_shaders(completion)
    js_src, _ = extract_code_fence(completion, "js")
    if not glsl_shaders and not wgsl_src.strip():
        return {"ok": False, "mode": "no_shader", "r_verify": 0.0, "compiler_diag": "Missing GLSL or WGSL shader block."}
    diags: list[str] = []
    shader_ok = True
    validated_live = False
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        if glsl_shaders:
            if shutil.which("glslangValidator"):
                validated_live = True
                for i, (stage, body) in enumerate(glsl_shaders):
                    sf = tp / f"s{i}.{stage}"
                    sf.write_text(body.strip() + "\n", encoding="utf-8")
                    rc, so, se = _run_cmd(["glslangValidator", "-S", stage, str(sf)], tp, timeout_s=timeout_s)
                    if rc != 0:
                        shader_ok = False
                        diags.append(f"{stage}: {(so or se)[-300:]}")
            else:
                shader_ok = all("#version" in b and "void main" in b for _, b in glsl_shaders)
        if wgsl_src.strip():
            if shutil.which("naga"):
                validated_live = True
                wf = tp / "shader.wgsl"
                wf.write_text(wgsl_src, encoding="utf-8")
                rc, so, se = _run_cmd(["naga", str(wf)], tp, timeout_s=timeout_s)
                if rc != 0:
                    shader_ok = False
                    diags.append(f"wgsl: {(so or se)[-300:]}")
            else:
                shader_ok = shader_ok and ("@compute" in wgsl_src or "@vertex" in wgsl_src or "@fragment" in wgsl_src)
    r_sh = 0.35 if (shader_ok and validated_live) else (0.20 if shader_ok else 0.0)
    r_js = 0.0
    r_ct = 0.0
    if js_src.strip():
        if shutil.which("node"):
            with tempfile.TemporaryDirectory() as td:
                jf = Path(td) / "host.mjs"
                jf.write_text(js_src, encoding="utf-8")
                rc, _, se = _run_cmd(["node", "--check", str(jf)], Path(td), timeout_s=timeout_s)
                if rc == 0:
                    r_js = 0.30
                else:
                    diags.append(f"js: {se[-240:]}")
        if glsl_shaders:
            c_ok, c_msg = _check_js_glsl_contract(js_src, glsl_shaders)
            if c_ok:
                r_ct = 0.35
            else:
                diags.append(c_msg)
        elif wgsl_src.strip() and ("createComputePipeline" in js_src or "createRenderPipeline" in js_src):
            r_ct = 0.35
    elif wgsl_src.strip() and shader_ok and validated_live:
        r_js, r_ct = 0.30, 0.35
    total = round(r_sh + r_js + r_ct, 4)
    return {"ok": total >= 0.99, "mode": "shader_live" if validated_live else "shader_contract_only", "r_verify": total, "compiler_diag": " | ".join(diags)[:600]}


def verify_zig_live(completion: str, test_cases: list[dict[str, Any]] | None = None, timeout_s: int = 15) -> dict[str, Any]:
    """Compile Zig (-OReleaseFast) or run zig test against hidden stdin_stdout cases."""
    src, _ = extract_code_fence(completion, "zig")
    if not src.strip():
        return {"ok": False, "mode": "no_zig_fence", "r_verify": 0.0, "compiler_diag": "Missing ```zig code block."}
    if shutil.which("zig") is None:
        return {"ok": False, "mode": "toolchain_missing", "r_verify": 0.0, "compiler_diag": "zig not installed"}
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        sf = tp / "main.zig"
        sf.write_text(src, encoding="utf-8")
        if not test_cases and 'test "' in src:
            rc, so, se = _run_cmd(["zig", "test", str(sf)], tp, timeout_s=timeout_s)
            return {"ok": rc == 0, "mode": "zig_test", "r_verify": 1.0 if rc == 0 else 0.0, "compiler_diag": (se or so)[-500:] if rc != 0 else ""}
        exe = tp / ("main.exe" if os.name == "nt" else "main")
        rc, _, se = _run_cmd(["zig", "build-exe", "-OReleaseFast", str(sf), f"-femit-bin={exe}"], tp, timeout_s=timeout_s)
        if rc != 0:
            return {"ok": False, "mode": "compile_err", "r_verify": 0.0, "compiler_diag": se[-600:]}
        if not test_cases:
            return {"ok": True, "mode": "zig_compile_only", "r_verify": 0.25, "compiler_diag": ""}
        passed = 0
        total = min(len(test_cases), 16)
        for tc in test_cases[:total]:
            trc, tso, _ = _run_cmd([str(exe)], tp, inp=str(tc.get("input", "")), timeout_s=timeout_s)
            if trc == 0 and _norm_out(tso) == _norm_out(str(tc.get("output", ""))):
                passed += 1
        frac = passed / float(max(1, total))
        return {"ok": passed == total, "mode": "zig_hidden", "r_verify": round(0.25 + 0.75 * frac, 4), "passed": passed, "total": total, "compiler_diag": ""}


def verify_go_live(completion: str, test_cases: list[dict[str, Any]] | None = None, timeout_s: int = 15) -> dict[str, Any]:
    """Build/run Go or execute go test -race against hidden stdin_stdout cases."""
    src, _ = extract_code_fence(completion, "go")
    if not src.strip():
        return {"ok": False, "mode": "no_go_fence", "r_verify": 0.0, "compiler_diag": "Missing ```go code block."}
    if shutil.which("go") is None:
        return {"ok": False, "mode": "toolchain_missing", "r_verify": 0.0, "compiler_diag": "go not installed"}
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        (tp / "go.mod").write_text("module feqtask\n\ngo 1.22\n", encoding="utf-8")
        sf = tp / ("main_test.go" if (not test_cases and "func Test" in src) else "main.go")
        sf.write_text(src, encoding="utf-8")
        if sf.name == "main_test.go":
            rc, so, se = _run_cmd(["go", "test", "-race", "."], tp, timeout_s=timeout_s)
            return {"ok": rc == 0, "mode": "go_test_race", "r_verify": 1.0 if rc == 0 else 0.0, "compiler_diag": (se or so)[-500:] if rc != 0 else ""}
        exe = tp / ("app.exe" if os.name == "nt" else "app")
        rc, _, se = _run_cmd(["go", "build", "-o", str(exe), "."], tp, timeout_s=timeout_s)
        if rc != 0:
            return {"ok": False, "mode": "compile_err", "r_verify": 0.0, "compiler_diag": se[-600:]}
        if not test_cases:
            return {"ok": True, "mode": "go_compile_only", "r_verify": 0.25, "compiler_diag": ""}
        passed = 0
        total = min(len(test_cases), 16)
        for tc in test_cases[:total]:
            trc, tso, _ = _run_cmd([str(exe)], tp, inp=str(tc.get("input", "")), timeout_s=timeout_s)
            if trc == 0 and _norm_out(tso) == _norm_out(str(tc.get("output", ""))):
                passed += 1
        frac = passed / float(max(1, total))
        return {"ok": passed == total, "mode": "go_hidden", "r_verify": round(0.25 + 0.75 * frac, 4), "passed": passed, "total": total, "compiler_diag": ""}


def build_polyglot_systems_tasks() -> list[dict[str, Any]]:
    """Curated clean-room native systems, Blood v0.0.28, WebGL2/WGSL & ZK/FWHT tasks."""
    tasks: list[dict[str, Any]] = [
        {"id": "sys_rust_crc16", "domain": "verifiable_rust", "gold_ref": "",
         "prompt": "Write idiomatic safe Rust (zero warnings under -D warnings) reading ASCII bytes from stdin and printing lowercase hex CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF). Output inside ```rust.",
         "test_cases": [{"type": "stdin_stdout", "input": "123456789", "output": "29b1"}]},
        {"id": "sys_rust_modpow", "domain": "verifiable_rust", "gold_ref": "",
         "prompt": "Write safe Rust reading `base exp mod` (u128) from stdin and printing `(base^exp) % mod` for ZK prime-field arithmetic. Output inside ```rust.",
         "test_cases": [{"type": "stdin_stdout", "input": "7 13 1000000007\n", "output": "889009735"}, {"type": "stdin_stdout", "input": "2 10 1000\n", "output": "24"}]},
        {"id": "sys_rust_gf256_mul", "domain": "verifiable_rust", "gold_ref": "",
         "prompt": "Write safe Rust reading two decimal bytes `a b` (0..255) from stdin and printing their GF(2^8) product modulo AES/Reed-Solomon polynomial 0x11d (for LoRaWAN FEC). Output inside ```rust.",
         "test_cases": [{"type": "stdin_stdout", "input": "87 131\n", "output": "49"}]},
        {"id": "sys_rust_spsc_test", "domain": "verifiable_rust", "gold_ref": "",
         "prompt": "Implement a lock-free fixed-capacity power-of-two SPSC ring buffer using `AtomicUsize` with `Acquire`/`Release` ordering in Rust and include `#[test]` unit tests verifying push/pop order and full/empty bounds. Output inside ```rust.",
         "test_cases": None},
        {"id": "sys_cpp_fwht", "domain": "verifiable_cpp", "gold_ref": "",
         "prompt": "Write C++20 (ASan/UBSan clean, zero warnings) implementing an in-place normalized 256-point Fast Walsh-Hadamard Transform reading 256 space-separated floats and printing the round-trip max abs error <= 1e-5 as `PASS` if FWHT(FWHT(x)) matches x. Output inside ```cpp.",
         "test_cases": [{"type": "stdin_stdout", "input": " ".join(["1"] * 256) + "\n", "output": "PASS"}]},
        {"id": "sys_cpp_q4_pack", "domain": "verifiable_cpp", "gold_ref": "",
         "prompt": "Write C11 (zero warnings) packing 256 signed integers in [-8, 7] from stdin into 128 bytes (lo/hi nibble = val+8) and printing the first 4 bytes as uppercase 2-digit hex separated by spaces. Output inside ```c.",
         "test_cases": [{"type": "stdin_stdout", "input": " ".join(["0"] * 256) + "\n", "output": "88 88 88 88"}]},
        {"id": "sys_cpp_raii_ring", "domain": "verifiable_cpp", "gold_ref": "",
         "prompt": "Write C++20 (ASan/UBSan clean) with an RAII fixed ring buffer class, pushing N ints from stdin (`push`/`pop` commands), printing popped values or `EMPTY`. Output inside ```cpp.",
         "test_cases": [{"type": "stdin_stdout", "input": "3\npush 5\npush 9\npop\npop\npop\n", "output": "5\n9\nEMPTY"}]},
        {"id": "sys_blood_sum", "domain": "verifiable_blood", "gold_ref": "",
         "prompt": "Write a complete Blood v0.0.28 program reading two u64 integers or testing a `pub fn add(a: u64, b: u64) -> u64` with `loop (i: u64 = 0)` accumulation and unit test asserting `sum_to(10) == 55`. Output inside ```blood.",
         "test_cases": None},
        {"id": "sys_blood_linear", "domain": "verifiable_blood", "gold_ref": "",
         "prompt": "Write a Blood v0.0.28 module using a `linear struct Token { id: u64 }`, a `consume(move t: Token) -> u64` function, and a test verifying `consume(Token { id: 42 }) == 42` with zero lint warnings. Output inside ```blood.",
         "test_cases": None},
        {"id": "sys_blood_arena", "domain": "verifiable_blood", "gold_ref": "",
         "prompt": "Write a Blood v0.0.28 function using `provide { std.mem.Arena }` and `.Some(x)` / `.None` error handling with `?? 0`, plus a test proving fallback returns 0 on `.None`. Output inside ```blood.",
         "test_cases": None},
        {"id": "sys_webgl_phong", "domain": "verifiable_webgl", "gold_ref": "",
         "prompt": "Write a WebGL2 `#version 300 es` vertex shader (```vert), fragment shader implementing Blinn-Phong lighting (```frag), and JavaScript host binding every declared uniform/attrib cleanly (```js) and issuing `drawArrays`.",
         "test_cases": None},
        {"id": "sys_webgpu_matmul", "domain": "verifiable_webgl", "gold_ref": "",
         "prompt": "Write a WebGPU WGSL tiled compute shader (`@compute @workgroup_size(8, 8)`) multiplying two flat `f32` matrices into an output storage buffer (```wgsl) plus a JS host creating the compute pipeline (```js).",
         "test_cases": None},
        {"id": "sys_js_atomics", "domain": "verifiable_js", "gold_ref": "",
         "prompt": "Write Node.js ES2024 code reading space-separated integers from stdin, storing them into an `Int32Array` backed by a `SharedArrayBuffer`, summing with `Atomics.add`, and printing the total. Output inside ```javascript.",
         "test_cases": [{"type": "stdin_stdout", "input": "3 7 -2 12\n", "output": "20"}]},
        {"id": "sys_zig_ring", "domain": "verifiable_zig", "gold_ref": "",
         "prompt": "Write Zig 0.14 code implementing a `comptime` generic RingBuffer(T, N) with push/pop returning `?T` and a `test \"ring fifo\"` block verifying FIFO order and overflow null safety. Output inside ```zig.",
         "test_cases": None},
        {"id": "sys_go_pool", "domain": "verifiable_go", "gold_ref": "",
         "prompt": "Write a race-free Go worker pool with `TestWorkerPool` in `package feqtask` summing 1..100 across 4 goroutines using channels and `sync.WaitGroup` (must pass `go test -race`). Output inside ```go.",
         "test_cases": None},
        {"id": "sys_trinity_null_1", "domain": "trinity_grounding", "gold_ref": "NULL",
         "prompt": "Evidence snippets:\n[doc_1] Q4_256_FWHT stores 128 packed bytes + 2-byte FP16 scale per 256 weights.\nQuestion: What was the Q3 2029 revenue of Acme Widgets? If unsupported by the evidence, respond with exact `\\boxed{NULL}`.",
         "test_cases": None},
        {"id": "sys_trinity_hit_1", "domain": "trinity_grounding", "gold_ref": "130",
         "prompt": "Evidence snippets:\n[doc_1] Q4_256_FWHT stores 128 packed bytes + 2-byte FP16 scale per 256 weights.\nQuestion: How many total bytes is one Q4_256_FWHT block? Put the integer inside `\\boxed{...}`.",
         "test_cases": None},
        # --- Public Apache-2.0 ZK-LoRa Privacy Layer + Construct U + FEQ Ecosystem Tasks ---
        {"id": "eco_zklora_mtu_frame", "domain": "verifiable_rust", "gold_ref": "",
         "prompt": "Write safe Rust (zero warnings under -D warnings) reading an ASCII payload from stdin and splitting it into LoRa chunks with max total frame size 222 bytes (4-byte header: seq_id, total_chunks, crc16_hi, crc16_lo; max 218 payload bytes per chunk). Print `<num_chunks> <last_chunk_payload_len>`. Output inside ```rust.",
         "test_cases": [{"type": "stdin_stdout", "input": "A" * 500, "output": "3 64"}, {"type": "stdin_stdout", "input": "HI", "output": "1 2"}]},
        {"id": "eco_zklora_nullifier", "domain": "verifiable_rust", "gold_ref": "",
         "prompt": "Write safe Rust implementing ZK-LoRa anti-replay nullifier tracking. Read N lines of `<secret>:<epoch>` from stdin; compute deterministic FNV-1a 64-bit hash of the exact line as nullifier and print `ACCEPT` on first occurrence or `REPLAY` if already seen. Output inside ```rust.",
         "test_cases": [{"type": "stdin_stdout", "input": "3\nalice:1\nbob:1\nalice:1\n", "output": "ACCEPT\nACCEPT\nREPLAY"}]},
        {"id": "eco_zklora_batch_merkle", "domain": "verifiable_cpp", "gold_ref": "",
         "prompt": "Write C++20 (ASan/UBSan clean) computing a binary Merkle root over N integer leaf hashes read from stdin using parent = `(left * 1315423911ULL) ^ (right * 2654435761ULL)` (duplicate last leaf if odd count). Print the root as unsigned decimal. Output inside ```cpp.",
         "test_cases": [{"type": "stdin_stdout", "input": "2\n1 2\n", "output": "6208173509"}]},
        {"id": "eco_cu_rrf_fusion", "domain": "verifiable_js", "gold_ref": "",
         "prompt": "Write Node.js ES2024 code implementing Reciprocal Rank Fusion (RRF, k=60) for Construct U Trinity Hybrid Retrieval. Read JSON array of ranked doc-id arrays from stdin, compute score = sum(1 / (60 + rank_1based)), and print the top-scoring doc-id. Output inside ```javascript.",
         "test_cases": [{"type": "stdin_stdout", "input": "[[\"a\",\"b\",\"c\"],[\"b\",\"a\",\"d\"],[\"b\",\"c\",\"a\"]]", "output": "b"}]},
        {"id": "eco_cu_merkle_rsi", "domain": "verifiable_js", "gold_ref": "",
         "prompt": "Write Node.js ES2024 code (`node:crypto`) verifying Construct U RSI skill records (`<=60` chars each) in a JSON array of `{prev, skill, hash}` where `hash === sha256(prev + '|' + skill).hex`. Print `VALID` only if all links match, chain starts at `GENESIS`, and every `skill.length <= 60`, else `INVALID`. Output inside ```javascript.",
         "test_cases": [{"type": "stdin_stdout", "input": "[{\"prev\":\"GENESIS\",\"skill\":\"Use O(n) loop\",\"hash\":\"bad\"}]", "output": "INVALID"}]},
        {"id": "eco_cu_a2a_schema", "domain": "verifiable_code", "gold_ref": "",
         "prompt": "Write Python validating a Construct U A2A/Agent-Port JSON-RPC envelope read from stdin. Print `ALLOW` if `jsonrpc == '2.0'`, `method` is a non-empty str, `id` is int/str, and if `method` starts with `'exec.'` then `params.get('hitl_approved') is True`; otherwise print `DENY`. Output inside ```python.",
         "test_cases": [
             {"type": "stdin_stdout", "input": "{\"jsonrpc\":\"2.0\",\"method\":\"exec.shell\",\"id\":1,\"params\":{\"hitl_approved\":false}}\n", "output": "DENY"},
             {"type": "stdin_stdout", "input": "{\"jsonrpc\":\"2.0\",\"method\":\"exec.shell\",\"id\":1,\"params\":{\"hitl_approved\":true}}\n", "output": "ALLOW"},
             {"type": "stdin_stdout", "input": "{\"jsonrpc\":\"2.0\",\"method\":\"search.web\",\"id\":\"x\",\"params\":{}}\n", "output": "ALLOW"},
         ]},
        {"id": "eco_feq_canp_eq4", "domain": "verifiable_cpp", "gold_ref": "",
         "prompt": "Write C11 (zero warnings) implementing FEQ CANP-Route Eq. 4 norm-preserving scaling: read 8 nonnegative router probs from stdin, keep top 6 indices, normalize by W_8 (sum of all 8 probs, NOT sum of top 6), and print the sum of the 6 rescaled weights to 4 decimal places. Output inside ```c.",
         "test_cases": [{"type": "stdin_stdout", "input": "0.3 0.2 0.15 0.1 0.1 0.05 0.05 0.05\n", "output": "0.9000"}]},
        {"id": "eco_cu_grounding_1", "domain": "trinity_grounding", "gold_ref": "NULL",
         "prompt": "Evidence snippets:\n[doc_1] ZK-LoRa Privacy Layer uses Groth16 zero-knowledge proofs over LoRaWAN mesh frames.\n[doc_2] Construct U v1.36.0 ships native Android, Linux, macOS, and Windows builds with built-in FEQ v4.7.5.\nQuestion: What was the Mars colony population in 2042? If unsupported by the evidence, respond with exact `\\boxed{NULL}`.",
         "test_cases": None},
        # --- 10 Clean-Room roadmap.sh-Pillar Systems Tasks (zero copied prose) ---
        {"id": "rm_sys_consistent_hash", "domain": "verifiable_rust", "gold_ref": "",
         "prompt": "Write safe Rust (zero warnings under -D warnings) implementing a sorted-position ring choosing the first node `pos >= key` (wrapping to index 0). Read `N` nodes as `<pos> <name>` then `key` from stdin and print the assigned node name. Output inside ```rust.",
         "test_cases": [{"type": "stdin_stdout", "input": "3\n10 nodeA\n50 nodeB\n90 nodeC\n55\n", "output": "nodeC"}, {"type": "stdin_stdout", "input": "3\n10 nodeA\n50 nodeB\n90 nodeC\n95\n", "output": "nodeA"}]},
        {"id": "rm_sys_token_bucket", "domain": "verifiable_go", "gold_ref": "",
         "prompt": "Write a race-free Go `package feqtask` token bucket rate limiter (`sync.Mutex`) with `TestTokenBucket` proving cap=3 allows 3 bursts, rejects the 4th, and refills cleanly after 1 tick. Must pass `go test -race`. Output inside ```go.",
         "test_cases": None},
        {"id": "rm_sys_circuit_breaker", "domain": "verifiable_cpp", "gold_ref": "",
         "prompt": "Write C++20 (ASan/UBSan clean) implementing a CLOSED/OPEN/HALF_OPEN circuit breaker (open after 3 consecutive failures; half-open after `tick`; success closes). Read commands (`fail`, `ok`, `tick`, `state`) and print state on each `state`. Output inside ```cpp.",
         "test_cases": [{"type": "stdin_stdout", "input": "fail\nfail\nfail\nstate\ntick\nstate\nok\nstate\n", "output": "OPEN\nHALF_OPEN\nCLOSED"}]},
        {"id": "rm_sys_lru_cache", "domain": "verifiable_zig", "gold_ref": "",
         "prompt": "Write Zig 0.14 code implementing a bounded capacity-2 LRU cache with `put`/`get` returning `?i32` and a `test \"lru eviction\"` block verifying the least-recently-used key is evicted. Output inside ```zig.",
         "test_cases": None},
        {"id": "rm_sec_const_time_eq", "domain": "verifiable_rust", "gold_ref": "",
         "prompt": "Write safe Rust (zero warnings) reading two lines from stdin and comparing their raw byte slices in constant time using XOR accumulation (never early-return on first mismatch). Print `MATCH` or `DIFF`. Output inside ```rust.",
         "test_cases": [{"type": "stdin_stdout", "input": "secret123\nsecret123\n", "output": "MATCH"}, {"type": "stdin_stdout", "input": "secret123\nsecret124\n", "output": "DIFF"}]},
        {"id": "rm_web_jwt_hs256", "domain": "verifiable_js", "gold_ref": "",
         "prompt": "Write Node.js ES2024 code (`node:crypto`) reading `<secret> <token>` from stdin, verifying the HS256 JWT signature with `crypto.timingSafeEqual`, and printing `VALID` or `INVALID`. Output inside ```javascript.",
         "test_cases": [{"type": "stdin_stdout", "input": "mykey a.b.bad_sig\n", "output": "INVALID"}]},
        {"id": "rm_db_window_rank", "domain": "verifiable_sql", "gold_ref": "",
         "prompt": "Given SQLite table `scores(dept TEXT, emp TEXT, pts INT)`, write a SQL query returning `(dept, emp, pts, rnk)` ordered by `dept, rnk, emp` where `rnk` is `DENSE_RANK()` descending by `pts` within each `dept`, keeping only `rnk <= 2`. Output inside ```sql.",
         "test_cases": [{"setup_sql": "CREATE TABLE scores(dept TEXT, emp TEXT, pts INT); INSERT INTO scores VALUES ('eng','a',100),('eng','b',100),('eng','c',80),('eng','d',50),('ops','x',90);",
                         "expected_rows": [["eng", "a", 100, 1], ["eng", "b", 100, 1], ["eng", "c", 80, 2], ["ops", "x", 90, 1]]}]},
        {"id": "rm_db_rolling_sum", "domain": "verifiable_sql", "gold_ref": "",
         "prompt": "Given SQLite table `metrics(day INT, val INT)`, write a SQL query returning `(day, rolling3)` ordered by `day` where `rolling3` is the sum of `val` over the current row and 2 preceding rows. Output inside ```sql.",
         "test_cases": [{"setup_sql": "CREATE TABLE metrics(day INT, val INT); INSERT INTO metrics VALUES (1,10),(2,20),(3,30),(4,40);",
                         "expected_rows": [[1, 10], [2, 30], [3, 60], [4, 90]]}]},
        {"id": "rm_inf_kv_bytes", "domain": "verifiable_cpp", "gold_ref": "",
         "prompt": "Write C11 (zero warnings) computing GQA KV-cache size in bytes: read `n_layers n_kv_heads head_dim seq_len bytes_per_elem` and print `2 * n_layers * n_kv_heads * head_dim * seq_len * bytes_per_elem` as uint64. Output inside ```c.",
         "test_cases": [{"type": "stdin_stdout", "input": "40 2 128 4096 2\n", "output": "167772160"}]},
        {"id": "rm_net_http_header", "domain": "verifiable_cpp", "gold_ref": "",
         "prompt": "Write C11 (zero warnings) reading raw HTTP/1.1 headers from stdin and printing the decimal value of `Content-Length` (case-insensitive header name match, trimming spaces) or `-1` if absent. Output inside ```c.",
         "test_cases": [{"type": "stdin_stdout", "input": "Host: example.com\ncontent-length:   512 \n\n", "output": "512"}, {"type": "stdin_stdout", "input": "Host: example.com\n\n", "output": "-1"}]},
        # --- Full-Blood v0.0.28 + FEQ Self-Quantization Engine Tasks ---
        {"id": "blood_enum_fsm", "domain": "verifiable_blood", "gold_ref": "",
         "prompt": "Write a Blood v0.0.28 module defining a `pub enum State { Idle, Active, Done }` with a transition function `pub fn step(s: State, ev: u8) -> State` using `match` and a unit test verifying `Idle -> Active -> Done`. Output inside ```blood.",
         "test_cases": None},
        {"id": "blood_linear_chain", "domain": "verifiable_blood", "gold_ref": "",
         "prompt": "Write a Blood v0.0.28 module with `linear struct Cap { val: u64 }`, `pub fn bump(move c: Cap) -> Cap`, and `pub fn close(move c: Cap) -> u64`, plus a unit test proving single-use ownership chain yields `val + 1`. Output inside ```blood.",
         "test_cases": None},
        {"id": "blood_arena_result", "domain": "verifiable_blood", "gold_ref": "",
         "prompt": "Write a Blood v0.0.28 function returning `Result<u64, u8>` inside `provide { std.mem.Arena }`, propagating errors with `?`, catching fallback via `catch`, and testing both `.Ok` and `.Err` branches. Output inside ```blood.",
         "test_cases": None},
        {"id": "blood_loop_gcd", "domain": "verifiable_blood", "gold_ref": "",
         "prompt": "Write a Blood v0.0.28 module implementing iterative Euclidean GCD using `loop (a: u64 = x, b: u64 = y) { ... continue(...) }` and unit tests asserting `gcd(48, 18) == 6` and `gcd(17, 5) == 1`. Output inside ```blood.",
         "test_cases": None},
        {"id": "blood_slice_len", "domain": "verifiable_blood", "gold_ref": "",
         "prompt": "Write a Blood v0.0.29-feq.1 function summing elements using `.len()` indexing with bounds safety and returning `.Some(sum)` or `.None` on empty input, with zero lint warnings. Output inside ```blood.",
         "test_cases": None},
        {"id": "blood_sealed_token", "domain": "verifiable_blood", "gold_ref": "",
         "prompt": "Write a Blood v0.0.29-feq.1 module declaring `@sealed pub struct Token { pub id: u64 }` with `pub fn mint(id: u64) -> Token` and `pub fn token_id(t: Token) -> u64`, plus a unit test verifying `token_id(mint(42)) == 42`. Output inside ```blood.",
         "test_cases": None},
        {"id": "blood_defer_safe", "domain": "verifiable_blood", "gold_ref": "",
         "prompt": "Write a Blood v0.0.29-feq.1 function performing cleanup in `defer { .. }` using local `catch`/`??` (never `?` or `fail` inside `defer`, avoiding #9334) and a unit test proving all cleanup steps run even on error. Output inside ```blood.",
         "test_cases": None},
        {"id": "feq_sq_fwht_q4_snr", "domain": "verifiable_cpp", "gold_ref": "",
         "prompt": "Write C++20 (zero warnings) implementing normalized FWHT-256 + symmetric 4-bit block quantization (3-iteration optimal scale, 128 packed nibble bytes + FP16/float scale) over 256 deterministic floats from stdin; print `OK` if round-trip cosine >= 0.98. Output inside ```cpp.",
         "test_cases": [{"type": "stdin_stdout", "input": " ".join(["0.1" if i % 2 == 0 else "-0.1" for i in range(256)]) + "\n", "output": "OK"}]},
        {"id": "feq_sq_q8_dot", "domain": "verifiable_rust", "gold_ref": "",
         "prompt": "Write safe Rust (zero warnings) computing a symmetric per-row INT8-256 dot product against a float32 query vector: read `scale` then 256 int8 values then 256 floats from stdin and print the dot product to 4 decimals. Output inside ```rust.",
         "test_cases": [{"type": "stdin_stdout", "input": "0.5\n" + " ".join(["2"] * 256) + "\n" + " ".join(["1.0"] * 256) + "\n", "output": "256.0000"}]},
        {"id": "feq_sq_nvq2_unpack", "domain": "verifiable_cpp", "gold_ref": "",
         "prompt": "Write C11 (zero warnings) decoding 2-bit packed indices (4 indices/byte, LSB-first) using a 4-entry float codebook read from stdin: `c0 c1 c2 c3 byte_val`, printing the 4 decoded values to 2 decimals. Output inside ```c.",
         "test_cases": [{"type": "stdin_stdout", "input": "-1.0 -0.3 0.3 1.0 228\n", "output": "-1.00 -0.30 0.30 1.00"}]},
        {"id": "feq_sq_s7_var", "domain": "verifiable_rust", "gold_ref": "",
         "prompt": "Write safe Rust (zero warnings) computing Language-U S^7 relative variance across 32 octonionic 8-D sub-vectors inside a 256-float FWHT block read from stdin. Print `UNIFORM` if rel_var < 1e-4 else `SKEW`. Output inside ```rust.",
         "test_cases": [{"type": "stdin_stdout", "input": " ".join(["1.0"] * 256) + "\n", "output": "UNIFORM"}]},
        {"id": "feq_sq_l012_rank", "domain": "verifiable_cpp", "gold_ref": "",
         "prompt": "Write C++20 reading `N` candidates `<id> <q4_cos> <fts_rrf>` from stdin, ranking by `0.70*q4_cos + 0.30*(60.0*fts_rrf)`, and printing the top-1 `<id>`. Output inside ```cpp.",
         "test_cases": [{"type": "stdin_stdout", "input": "2\ncaps_a 0.90 0.016\ncaps_b 0.40 0.010\n", "output": "caps_a"}]},
    ]
    return tasks


_PORT_TARGETS = (
    ("verifiable_rust", "Rust (safe, zero warnings under `rustc -O --edition 2021 -D warnings`)", "```rust"),
    ("verifiable_cpp", "C++20 (ASan/UBSan clean, zero warnings under `g++ -O2 -std=c++20 -Wall -Wextra`)", "```cpp"),
    ("verifiable_js", "Node.js JavaScript (reading stdin via `fs.readFileSync(0, 'utf8')`)", "```javascript"),
    ("verifiable_zig", "Zig 0.14 (`zig build-exe -OReleaseFast` reading stdin)", "```zig"),
    ("verifiable_go", "Go 1.22 (`package main`, reading stdin)", "```go"),
    ("verifiable_blood", "Blood v0.0.28 (clean `blood check` + `blood lint` + `blood run`)", "```blood"),
)


def port_stdin_problems_to_polyglot(py_rows: list[dict[str, Any]], max_total: int = 2400, seed: int = 2026) -> list[dict[str, Any]]:
    """Port language-agnostic stdin_stdout tasks with hidden tests across 6 fast languages."""
    rng = random.Random(seed)
    eligible = [
        r for r in py_rows
        if r.get("test_cases") and all(str(tc.get("type", "")) == "stdin_stdout" for tc in r["test_cases"])
    ]
    rng.shuffle(eligible)
    out: list[dict[str, Any]] = []
    for i, r in enumerate(eligible[:max_total]):
        dom, lang_desc, fence = _PORT_TARGETS[i % len(_PORT_TARGETS)]
        body = re.sub(r"Solve the following coding problem using the programming language python:\s*", "", r["prompt"], flags=re.I)
        out.append({
            "id": f"port_{dom}_{r['id']}",
            "domain": dom,
            "prompt": f"Solve the following algorithmic problem in {lang_desc}. Read from stdin and print exact output. Wrap your complete solution inside {fence}.\n\n{body}",
            "gold_ref": "",
            "test_cases": r["test_cases"],
        })
    return out


def verify_sql_live(completion: str, test_cases: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Execute extracted SQL block inside isolated sqlite3 :memory: against hidden setup/expected_rows."""
    import sqlite3

    src, _ = extract_code_fence(completion, "sql")
    if not src.strip():
        return {"ok": False, "mode": "no_sql_fence", "r_verify": 0.0, "compiler_diag": "Missing ```sql code block."}
    if not test_cases:
        return {"ok": False, "mode": "no_sql_tests", "r_verify": 0.0, "compiler_diag": "Missing SQL test spec."}
    passed = 0
    total = len(test_cases)
    diag = ""
    for tc in test_cases:
        conn = sqlite3.connect(":memory:")
        try:
            conn.executescript(str(tc.get("setup_sql", "")))
            cur = conn.execute(src.strip().rstrip(";"))
            rows = [list(r) for r in cur.fetchall()]
            exp = tc.get("expected_rows", [])
            if rows == exp:
                passed += 1
            elif not diag:
                diag = f"Row mismatch: got {rows[:3]} vs expected {exp[:3]}"
        except Exception as exc:
            if not diag:
                diag = f"SQLite error: {exc}"
        finally:
            conn.close()
    frac = passed / float(max(1, total))
    return {"ok": passed == total, "mode": "sqlite_live", "r_verify": round(frac, 4), "passed": passed, "total": total, "compiler_diag": diag}


def dispatch_polyglot_verifier(domain: str, completion: str, test_cases: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    if domain == "verifiable_sql":
        return verify_sql_live(completion, test_cases)
    if domain == "verifiable_rust":
        return verify_rust_live(completion, test_cases)
    if domain == "verifiable_cpp":
        return verify_cpp_live(completion, test_cases)
    if domain == "verifiable_blood":
        return verify_blood_live(completion, test_cases)
    if domain == "verifiable_js":
        return verify_js_ts_live(completion, test_cases)
    if domain == "verifiable_webgl":
        return verify_webgl_wgsl_live(completion)
    if domain == "verifiable_zig":
        return verify_zig_live(completion, test_cases)
    if domain == "verifiable_go":
        return verify_go_live(completion, test_cases)
    return {"ok": False, "mode": "unknown_domain", "r_verify": 0.0, "compiler_diag": domain}


def _self_test() -> int:
    fails = 0

    def _chk(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
        if not ok:
            fails += 1

    # Gate 1: Toolchain probe returns clean dict for all 9 compilers/runtimes
    tc = probe_installed_toolchains()
    _chk("Gate 1 toolchain_probe", len(tc) == 9, str({k: v.split()[0] for k, v in tc.items()}))

    # Gate 2: Fence extraction + Blood v0.0.28 spec cheat sheet
    code_b, tag_b = extract_code_fence("```blood\npub fn main() -> u8 { 0 }\n```", "blood")
    _chk("Gate 2 blood_spec_fence", tag_b == "blood" and "pub fn main" in code_b and "linear struct" in BLOOD_V028_SPEC_PROMPT and "provide { std.mem.Arena }" in BLOOD_V028_SPEC_PROMPT)

    # Gate 3: JS live execution (or syntax fallback if node absent) + anti-cheat empty fail
    js_ok = "```javascript\nimport fs from 'node:fs';\nconst [a, b] = fs.readFileSync(0,'utf8').trim().split(/\\s+/).map(Number);\nconsole.log(a + b);\n```"
    rj_bad = verify_js_ts_live("no code here", [{"type": "stdin_stdout", "input": "2 3", "output": "5"}])
    if tc.get("node", "MISSING") != "MISSING":
        rj_ok = verify_js_ts_live(js_ok, [{"type": "stdin_stdout", "input": "2 3\n", "output": "5"}])
        _chk("Gate 3 js_live", rj_ok["ok"] and rj_ok["r_verify"] == 1.0 and rj_bad["r_verify"] == 0.0, f"ok={rj_ok['r_verify']}")
    else:
        _chk("Gate 3 js_live", rj_bad["r_verify"] == 0.0, "node missing locally (Colab installs)")

    # Gate 4: WebGL2 GLSL <-> JS uniform/attrib contract verifier (good passes, mismatched symbol fails!)
    gl_good = (
        "```vert\n#version 300 es\nin vec3 aPos;\nuniform mat4 uMVP;\nvoid main(){ gl_Position = uMVP * vec4(aPos,1.0); }\n```\n"
        "```frag\n#version 300 es\nprecision mediump float;\nout vec4 fragColor;\nvoid main(){ fragColor = vec4(1.0); }\n```\n"
        "```javascript\nconst l1 = gl.getUniformLocation(p, 'uMVP');\nconst l2 = gl.getAttribLocation(p, 'aPos');\ngl.drawArrays(gl.TRIANGLES, 0, 3);\n```"
    )
    gl_bad = gl_good.replace("'uMVP'", "'uWRONG_NAME'")
    rg1 = verify_webgl_wgsl_live(gl_good)
    rg2 = verify_webgl_wgsl_live(gl_bad)
    _chk("Gate 4 webgl_contract", rg1["r_verify"] > rg2["r_verify"] and "uWRONG_NAME" in rg2["compiler_diag"], f"good={rg1['r_verify']} bad={rg2['r_verify']}")

    # Gate 5: Native polyglot task bank covers all 8 new domains
    native = build_polyglot_systems_tasks()
    doms = {t["domain"] for t in native}
    exp_d = {"verifiable_rust", "verifiable_cpp", "verifiable_blood", "verifiable_webgl", "verifiable_js", "verifiable_zig", "verifiable_go", "trinity_grounding"}
    _chk("Gate 5 native_tasks", exp_d.issubset(doms) and len(native) >= 15, f"count={len(native)} doms={len(doms)}")

    # Gate 6: Language-agnostic stdin_stdout porter distributes cleanly across 6 languages
    fake_py = [{"id": f"p{i}", "prompt": "Solve the following coding problem using the programming language python:\nRead N", "test_cases": [{"type": "stdin_stdout", "input": "1", "output": "1"}]} for i in range(12)]
    ported = port_stdin_problems_to_polyglot(fake_py, max_total=12)
    _chk("Gate 6 polyglot_porter", len(ported) == 12 and len({p["domain"] for p in ported}) == 6 and all("```" in p["prompt"] for p in ported))

    print(f"FEQ_V3_POLYGLOT_SELF_TEST: {'PASS' if fails == 0 else 'FAIL'} ({6 - fails}/6)")
    return fails


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    if args.probe:
        print(json.dumps(probe_installed_toolchains(), indent=2))
        return 0
    print(f"Loaded {len(build_polyglot_systems_tasks())} native polyglot systems tasks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
