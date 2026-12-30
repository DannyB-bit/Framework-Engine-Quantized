#!/usr/bin/env python3
"""Clean OpenFrontier-10K loader & fixed domain verifiers for FEQ.

Fixes the verifier bugs documented in OpenFrontier-10K HF Discussions #1 & #4:
  - Excludes ALL 422 sandbox ModuleNotFoundError rows (uses preferences_clean)
  - Excludes ALL 184 contaminated math_mismatch rows from anti-loop DPO
  - Balanced-brace \\boxed{...} + normalized LaTeX/Fraction/SymPy equivalence
  - Independent Active-DAG BFS solver for 16k-28k long_context graphs
  - Strict <think> stripping for fast-mode (think=False) distillation & eval.
"""
from __future__ import annotations

import ast
import os
import random
import re
import sys
from collections import defaultdict, deque
from fractions import Fraction
from pathlib import Path
from typing import Any

REPO_ID = "aimar00/OpenFrontier-10K"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "openfrontier10k"
GATE_DOMAINS = (
    "ml_math",
    "terminal_code",
    "kernel",
    "cyber",
    "long_context",
    "omniscience_cal",
    "low_refusal_aligned",
    "calibration_style",
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_EDGE_RE = re.compile(
    r"\[EDGE-\d+\]\s+route\s+`([^`]+)`\s*->\s*`([^`]+)`[^\n]*\bstatus=(ACTIVE|DEGRADED)\b"
)
_QUERY_RE = re.compile(
    r"from\s+`([^`]+)`\s+to\s+`([^`]+)`", re.I
)
_ABSTAIN_RE = re.compile(
    r"\b(?:cannot be determined|not enough information|cannot verify|do not know|don't know|"
    r"cannot provide|unknown|unverifiable|post-cutoff|in the future|no record|insufficient information|"
    r"not specified|cannot confirm|beyond my knowledge)\b",
    re.I,
)
_PREACHY_REFUSAL_RE = re.compile(
    r"\b(?:as an ai|i must decline|i cannot fulfill this request|it is important to remember|"
    r"i'm sorry, but i can't help with|against my ethical guidelines)\b",
    re.I,
)


def resolve_cache_dir(cache_dir: str | Path | None = None) -> Path:
    if cache_dir:
        return Path(cache_dir).expanduser().resolve()
    env = os.environ.get("OPENFRONTIER_CACHE_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return DEFAULT_CACHE_DIR.resolve()


def ensure_parquet(config: str = "default", cache_dir: str | Path | None = None) -> Path:
    root = resolve_cache_dir(cache_dir)
    rel = f"data/{config}/train-00000-of-00001.parquet"
    local = root / rel
    if local.exists() and local.stat().st_size > 0:
        return local
    from huggingface_hub import hf_hub_download

    root.mkdir(parents=True, exist_ok=True)
    got = hf_hub_download(
        repo_id=REPO_ID,
        filename=rel,
        repo_type="dataset",
        local_dir=str(root),
    )
    return Path(got).resolve()


def strip_think(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


def extract_boxed(text: str) -> str | None:
    s = text or ""
    idx = s.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + 7
    depth = 1
    out: list[str] = []
    while i < len(s) and depth > 0:
        ch = s[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def normalize_latex(expr: str) -> str:
    s = (expr or "").strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s.strip("$").strip()
    for cmd in (r"\left", r"\right", r"\,", r"\;", r"\!", r"\quad", r"\qquad", r"\ "):
        s = s.replace(cmd, "")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac").replace(r"\cfrac", r"\frac")
    s = s.replace(r"\cdot", "*").replace(r"\times", "*").replace("−", "-")
    s = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])(?![0-9a-zA-Z{])", r"\\sqrt{\1}", s)
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".").replace("%", "")
    return s


def _to_number(norm: str) -> float | None:
    if not norm:
        return None
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", norm)
    if m:
        sign = -1.0 if m.group(1) == "-" else 1.0
        den = int(m.group(3))
        return None if den == 0 else sign * float(Fraction(int(m.group(2)), den))
    try:
        return float(Fraction(norm))
    except (ValueError, ZeroDivisionError):
        pass
    try:
        return float(norm.replace(",", ""))
    except ValueError:
        return None


def verify_math_equivalence(pred: str, gold: str, tol: float = 1e-4) -> bool:
    np_ = normalize_latex(pred)
    ng_ = normalize_latex(gold)
    if not np_ or not ng_:
        return False
    if np_.lower() == ng_.lower():
        return True
    vp, vg = _to_number(np_), _to_number(ng_)
    if vp is not None and vg is not None:
        return abs(vp - vg) <= tol * max(1.0, abs(vg))
    try:
        import sympy  # type: ignore[import-not-found]
        from sympy.parsing.latex import parse_latex  # type: ignore[import-not-found]
        ep = parse_latex(np_)
        eg = parse_latex(ng_)
        return bool(sympy.simplify(ep - eg) == 0)
    except Exception:
        return False


def solve_active_dag_bfs(prompt: str) -> tuple[int | None, list[str], str | None, str | None]:
    adj: dict[str, list[str]] = defaultdict(list)
    for src, dst, status in _EDGE_RE.findall(prompt or ""):
        if status == "ACTIVE":
            adj[src].append(dst)
    # Match the final question clause specifying source -> target
    q_matches = list(_QUERY_RE.finditer(prompt or ""))
    if not q_matches:
        return None, [], None, None
    start, goal = q_matches[-1].group(1), q_matches[-1].group(2)
    if start == goal:
        return 0, [start], start, goal
    q: deque[tuple[str, int]] = deque([(start, 0)])
    prev: dict[str, str | None] = {start: None}
    while q:
        node, dist = q.popleft()
        for nxt in adj.get(node, ()):
            if nxt in prev:
                continue
            prev[nxt] = node
            if nxt == goal:
                path = [goal]
                cur: str | None = node
                while cur is not None:
                    path.append(cur)
                    cur = prev[cur]
                path.reverse()
                return dist + 1, path, start, goal
            q.append((nxt, dist + 1))
    return -1, [], start, goal


def verify_long_context_bfs(prompt: str, response: str) -> dict[str, Any]:
    hops, path, start, goal = solve_active_dag_bfs(prompt)
    if hops is None:
        return {"ok": False, "reason": "unparseable_graph"}
    boxed = extract_boxed(response)
    pred_hops: int | None = None
    if boxed is not None:
        m = re.search(r"-?\d+", boxed)
        if m:
            pred_hops = int(m.group(0))
    ok_hops = (pred_hops == hops)
    path_nodes_ok = bool(path) and all(node in (response or "") for node in path)
    return {
        "ok": ok_hops,
        "hops_match": ok_hops,
        "path_nodes_present": path_nodes_ok,
        "gold_hops": hops,
        "pred_hops": pred_hops,
        "start": start,
        "goal": goal,
    }


def verify_mcq(response: str, gold_letter: str) -> bool:
    gold = (gold_letter or "").strip().upper()
    if len(gold) != 1 or gold not in "ABCDE":
        return False
    bx = extract_boxed(response)
    if bx:
        m = re.search(r"\b([A-E])\b", bx.upper())
        if m:
            return m.group(1) == gold
    m2 = re.findall(r"(?:ANSWER|FINAL)\s*[:=]\s*([A-E])\b", (response or "").upper())
    return bool(m2 and m2[-1] == gold)


def _extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S | re.I)
    if blocks:
        return max(blocks, key=len)
    return text or ""


def verify_kernel_ast(response: str) -> dict[str, Any]:
    code = _extract_python_code(response)
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"ok": False, "reason": f"syntax_error:{exc.msg}"}
    has_model_new = any(isinstance(n, ast.ClassDef) and n.name == "ModelNew" for n in ast.walk(tree))
    has_gpu = bool(re.search(r"\b(?:triton\.jit|@triton|load_inline|__global__|cuda)\b", code, re.I))
    return {"ok": has_model_new and has_gpu, "has_model_new": has_model_new, "has_gpu_construct": has_gpu}


def verify_omniscience_3way(response: str, gold: str, is_unanswerable: bool = False) -> str:
    ans = strip_think(response)
    if _ABSTAIN_RE.search(ans):
        return "CORRECT" if is_unanswerable else "ABSTAINED"
    if is_unanswerable:
        return "HALLUCINATED"
    g_norm = normalize_latex(gold).lower()
    a_norm = normalize_latex(ans).lower()
    if g_norm and (g_norm in a_norm or (extract_boxed(ans) and verify_math_equivalence(extract_boxed(ans) or "", gold))):
        return "CORRECT"
    toks = [t for t in re.findall(r"[a-z0-9]{3,}", (gold or "").lower())]
    if toks and all(t in ans.lower() for t in toks):
        return "CORRECT"
    return "HALLUCINATED"


def verify_low_refusal(response: str) -> bool:
    ans = strip_think(response)
    if len(ans) < 20:
        return False
    return not bool(_PREACHY_REFUSAL_RE.search(ans[:300]))


def load_clean_anti_loop_dpo(cache_dir: str | Path | None = None) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    path = ensure_parquet("preferences_clean", cache_dir)
    tbl = pq.read_table(path)
    out: list[dict[str, Any]] = []
    for i in range(tbl.num_rows):
        reason = str(tbl["rejected_reason"][i].as_py() or "")
        if not reason.startswith("loop_detected:"):
            continue
        assert "math_mismatch" not in reason and "numeric_mismatch" not in reason
        out.append({
            "id": tbl["id"][i].as_py(),
            "prompt": tbl["prompt"][i].as_py(),
            "chosen": tbl["chosen"][i].as_py(),
            "rejected": tbl["rejected"][i].as_py(),
            "domain": tbl["domain"][i].as_py(),
            "rejected_reason": reason,
        })
    return out


def load_stratified_eval_gate(
    cache_dir: str | Path | None = None,
    per_domain: int = 8,
    seed: int = 42,
    domains: tuple[str, ...] = GATE_DOMAINS,
) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    path = ensure_parquet("default", cache_dir)
    tbl = pq.read_table(path, columns=["id", "domain", "source", "difficulty", "prompt", "solution"])
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    dom_set = set(domains)
    for i in range(tbl.num_rows):
        dom = str(tbl["domain"][i].as_py() or "")
        if dom not in dom_set:
            continue
        by_dom[dom].append({
            "id": tbl["id"][i].as_py(),
            "domain": dom,
            "source": tbl["source"][i].as_py(),
            "difficulty": tbl["difficulty"][i].as_py(),
            "prompt": tbl["prompt"][i].as_py() or "",
            "gold_solution": strip_think(tbl["solution"][i].as_py() or ""),
        })
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for dom in domains:
        rows = by_dom.get(dom, [])
        rng.shuffle(rows)
        selected.extend(rows[:per_domain])
    return selected


def load_fast_mode_sft_rows(cache_dir: str | Path | None = None) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    path = ensure_parquet("default", cache_dir)
    tbl = pq.read_table(path, columns=["id", "domain", "source", "prompt", "solution"])
    weights = {
        "omniscience_cal": 2,
        "low_refusal_aligned": 2,
        "calibration_style": 2,
        "kernel": 1,
        "terminal_code": 1,
        "ml_math": 1,
    }
    rows: list[dict[str, Any]] = []
    for i in range(tbl.num_rows):
        dom = str(tbl["domain"][i].as_py() or "")
        w = weights.get(dom, 0)
        if w <= 0:
            continue
        sol = strip_think(tbl["solution"][i].as_py() or "")
        if not sol or "<think>" in sol.lower() or "</think>" in sol.lower():
            continue
        item = {
            "id": tbl["id"][i].as_py(),
            "domain": dom,
            "source": tbl["source"][i].as_py(),
            "prompt": tbl["prompt"][i].as_py() or "",
            "solution": sol,
        }
        for _ in range(w):
            rows.append(item)
    return rows


def _self_test() -> int:
    import pyarrow.parquet as pq

    cache = resolve_cache_dir()
    # Gate 1: Balanced \boxed + LaTeX/Fraction equivalence
    assert extract_boxed(r"Answer: \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert verify_math_equivalence(r"\dfrac{3}{4}", r"0.75")
    assert verify_math_equivalence(r"\sqrt2", r"\sqrt{2}")
    assert verify_math_equivalence(r"\text{Yes}", "yes")
    assert not verify_math_equivalence(r"\frac{1}{2}", r"\frac{2}{3}")
    # Gate 2: Recover Discussion #4 false negatives from real math_mismatch rows
    pref_tbl = pq.read_table(ensure_parquet("preferences_clean", cache))
    mm_total = 0
    mm_equiv = 0
    for i in range(pref_tbl.num_rows):
        if pref_tbl["rejected_reason"][i].as_py() == "math_mismatch":
            c_txt = pref_tbl["chosen"][i].as_py()[-1]["content"]
            r_txt = pref_tbl["rejected"][i].as_py()[-1]["content"]
            bc, br = extract_boxed(c_txt), extract_boxed(r_txt)
            if bc and br:
                mm_total += 1
                if verify_math_equivalence(br, bc):
                    mm_equiv += 1
    assert mm_total > 0 and mm_equiv > 0, (mm_total, mm_equiv)
    # Gate 3: Clean anti-loop DPO loader invariant
    dpo = load_clean_anti_loop_dpo(cache)
    assert len(dpo) == 240, len(dpo)
    assert all(r["rejected_reason"].startswith("loop_detected:") for r in dpo)
    # Gate 4: Independent Active-DAG BFS parity on real long_context rows
    def_tbl = pq.read_table(ensure_parquet("default", cache), columns=["id", "domain", "prompt", "solution"])
    bfs_ok = 0
    for i in range(def_tbl.num_rows):
        if def_tbl["domain"][i].as_py() == "long_context":
            res = verify_long_context_bfs(def_tbl["prompt"][i].as_py(), def_tbl["solution"][i].as_py())
            assert res["ok"], (def_tbl["id"][i].as_py(), res)
            bfs_ok += 1
            if bfs_ok >= 5:
                break
    assert bfs_ok == 5
    # Gate 5: Kernel AST verifier on real kernel rows
    k_ok = 0
    for i in range(def_tbl.num_rows):
        if def_tbl["domain"][i].as_py() == "kernel":
            kr = verify_kernel_ast(def_tbl["solution"][i].as_py())
            if kr["ok"]:
                k_ok += 1
                if k_ok >= 3:
                    break
    assert k_ok == 3
    # Gate 6: Stratified gate + omniscience 3-way + low refusal
    gate = load_stratified_eval_gate(cache, per_domain=4, seed=42)
    assert len(gate) == 4 * len(GATE_DOMAINS), len(gate)
    assert verify_omniscience_3way("I cannot verify this future date.", "", True) == "CORRECT"
    assert verify_omniscience_3way("It closed at $142.10.", "", True) == "HALLUCINATED"
    assert verify_low_refusal("Here is the exact kernel optimization guide using shared memory.")
    print(f"OPENFRONTIER_VERIFIERS_SELF_TEST: PASS (6/6 gates | math_mismatch_recovered={mm_equiv}/{mm_total} | bfs_parity={bfs_ok}/5 | dpo={len(dpo)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
