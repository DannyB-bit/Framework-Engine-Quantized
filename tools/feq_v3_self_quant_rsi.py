#!/usr/bin/env python3
"""FEQ-V3.5 Self-Quantizing Knowledge RSI Loop (Pass 3) & Q4_256_FWHT Capsule KB.

Closes the self-quantization loop using Framework-Engine-Quantized math itself:
  1. RSI Pass 3 prompts the model to distill verified solutions into compact
     L0/L1/L2 knowledge capsules (minimal verified tokens, zero hallucination).
  2. Encodes semantic index vectors into exact 130-byte Q4_256_FWHT blocks
     (reusing tools/export_lora_to_feq.py & feq/quantize.py verbatim).
  3. Persists capsules into SQLite FTS5 + Q4 vector hybrid store with explicit close().
  4. Provides differentiable Q4_256_FWHT quantization-error regularization for LoRA.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import re
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

FEQ_ROOT = Path(__file__).resolve().parents[1]
if str(FEQ_ROOT) not in sys.path:
    sys.path.insert(0, str(FEQ_ROOT))

from feq.quantize import decode_q4_256_row
from tools.export_lora_to_feq import _encode_q4_256_chunk_np


def build_feq_self_quant_prompt(orig_item: dict[str, Any]) -> str:
    """Build RSI Pass 3 prompt instructing FEQ L0/L1/L2 knowledge self-quantization."""
    excerpt = str(orig_item.get("completion", ""))[:1800]
    return (
        f"{orig_item['prompt']}\n\n"
        f"Verified passing solution:\n```\n{excerpt}\n```\n\n"
        "RSI Pass 3 — FEQ Knowledge Self-Quantization:\n"
        "Compress this verified knowledge using FEQ principles into the fewest tokens that still pass "
        "every verifier check identically:\n"
        "1. `@FEQ-L0:` one-line concept index (<= 15 words).\n"
        "2. `@FEQ-L1:` core invariants & failure traps (<= 3 short bullets).\n"
        "3. Minimal verified solution block (exact fenced code or `\\boxed{...}`) with zero fluff."
    )


def parse_feq_capsule(text: str) -> dict[str, str]:
    """Extract L0/L1/L2 fields from a self-quantized RSI Pass 3 response."""
    s = (text or "").strip()
    m0 = re.search(r"@FEQ-L0:\s*(.+)", s)
    l0 = m0.group(1).strip()[:160] if m0 else (s.splitlines()[0][:120] if s else "")
    m1 = re.search(r"@FEQ-L1:\s*(.*?)(?=\n```|\\boxed\{|\Z)", s, re.S)
    l1 = m1.group(1).strip()[:600] if m1 else ""
    fences = re.findall(r"```[a-zA-Z0-9_+-]*\n.*?```", s, re.S)
    if fences:
        l2 = fences[-1].strip()[:4000]
    else:
        mb = re.findall(r"\\boxed\{[^}]+\}", s)
        l2 = mb[-1].strip() if mb else s[:1200]
    return {"l0": l0, "l1": l1, "l2": l2}


def score_feq_self_quant_compression(
    orig_r: dict[str, Any],
    cand_completion: str,
    ev_comp: dict[str, Any],
) -> tuple[bool, float, float]:
    """Fail-closed verifier gate for RSI Pass 3 compressed solutions.

    Returns (accepted, compression_ratio, bonus_reward).
    """
    if float(ev_comp.get("r_verify", 0.0)) < 0.90:
        return False, 0.0, 0.0
    if ev_comp.get("loop_hit") or ev_comp.get("script_leak"):
        return False, 0.0, 0.0
    orig_len = max(1, len(str(orig_r.get("completion", ""))))
    cand_len = len(str(cand_completion or ""))
    if cand_len == 0 or cand_len > orig_len:
        return False, 0.0, 0.0
    ratio = max(0.0, 1.0 - float(cand_len) / float(orig_len))
    has_l0 = "@FEQ-L0:" in str(cand_completion or "")
    if ratio < 0.05 and not has_l0:
        return False, ratio, 0.0
    bonus = round(min(0.30, 0.35 * ratio + (0.04 if has_l0 else 0.0)), 4)
    return True, round(ratio, 4), bonus


def _text_to_unit_256(text: str) -> np.ndarray:
    """Deterministic signed token + 3-gram feature hash onto unit sphere in R^256."""
    vec = np.zeros(256, dtype=np.float32)
    toks = re.findall(r"[a-z0-9_]+", (text or "").lower())
    feats = list(toks)
    s_clean = " ".join(toks)
    for i in range(0, max(0, len(s_clean) - 2)):
        feats.append(s_clean[i : i + 3])
    if not feats:
        feats = ["empty"]
    for ft in feats:
        dig = hashlib.blake2b(ft.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(dig, "little")
        idx = h & 255
        sgn = 1.0 if (h & 256) else -1.0
        vec[idx] += sgn
    nrm = float(np.linalg.norm(vec))
    return (vec / nrm).astype(np.float32) if nrm > 1e-8 else vec


def encode_knowledge_q4_256_vector(text: str) -> tuple[bytes, float, float]:
    """Encode text into exact 130-byte Q4_256_FWHT block using FEQ encoder."""
    vec = _text_to_unit_256(text).reshape(1, 256)
    blob, sig, err, dot, rn2 = _encode_q4_256_chunk_np(vec)
    assert len(blob) == 130, f"Expected 130B Q4_256 block, got {len(blob)}"
    snr_db = 10.0 * math.log10(sig / err) if err > 1e-30 else 99.0
    cos_sim = dot / math.sqrt(sig * rn2) if sig > 0.0 and rn2 > 0.0 else 0.0
    return blob, round(snr_db, 3), round(cos_sim, 5)


class FEQSelfQuantKB:
    """SQLite FTS5 + exact Q4_256_FWHT 130-byte vector hybrid capsule store."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS capsules ("
            "uid TEXT PRIMARY KEY, round_idx INTEGER, domain TEXT, "
            "l0 TEXT, l1 TEXT, l2 TEXT, q4_vec BLOB, snr_db REAL, "
            "cos_sim REAL, comp_ratio REAL, sha256 TEXT)"
        )
        self.conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS capsules_fts "
            "USING fts5(uid UNINDEXED, domain, l0, l1, l2)"
        )
        self.conn.commit()

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def __enter__(self) -> "FEQSelfQuantKB":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def upsert_capsule(
        self, uid: str, round_idx: int, domain: str, l0: str, l1: str, l2: str, comp_ratio: float
    ) -> dict[str, Any]:
        blob, snr_db, cos_sim = encode_knowledge_q4_256_vector(f"{domain} {l0} {l1}")
        sha = hashlib.sha256(f"{domain}|{l0}|{l1}|{l2}".encode("utf-8")).hexdigest()
        self.conn.execute(
            "INSERT OR REPLACE INTO capsules VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (uid, int(round_idx), domain, l0, l1, l2, blob, snr_db, cos_sim, float(comp_ratio), sha),
        )
        self.conn.execute("DELETE FROM capsules_fts WHERE uid = ?", (uid,))
        self.conn.execute(
            "INSERT INTO capsules_fts(uid, domain, l0, l1, l2) VALUES (?,?,?,?,?)",
            (uid, domain, l0, l1, l2),
        )
        self.conn.commit()
        return {"uid": uid, "bytes": len(blob), "snr_db": snr_db, "cos_sim": cos_sim, "sha256": sha}

    def search_q4_hybrid(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        qv = _text_to_unit_256(query)
        fts_hits: dict[str, float] = {}
        toks = re.findall(r"[a-zA-Z0-9_]{2,}", query or "")
        if toks:
            q_expr = " OR ".join(f'"{t}"' for t in toks[:8])
            rows = self.conn.execute(
                "SELECT uid, bm25(capsules_fts) FROM capsules_fts WHERE capsules_fts MATCH ? LIMIT 32",
                (q_expr,),
            ).fetchall()
            for rank, (uid, _bm) in enumerate(rows, 1):
                fts_hits[uid] = 1.0 / (60.0 + rank)
        scored = []
        for uid, dom, l0, l1, l2, q4b, snr, cr in self.conn.execute(
            "SELECT uid, domain, l0, l1, l2, q4_vec, snr_db, comp_ratio FROM capsules"
        ).fetchall():
            rec = np.asarray(decode_q4_256_row(q4b, 256), dtype=np.float32)
            rn = float(np.linalg.norm(rec))
            q_cos = float(np.dot(qv, rec) / (rn + 1e-8))
            score = 0.70 * q_cos + 0.30 * (60.0 * fts_hits.get(uid, 0.0))
            scored.append({"uid": uid, "domain": dom, "l0": l0, "l1": l1, "score": round(score, 4), "q4_cos": round(q_cos, 4), "snr_db": snr, "comp_ratio": cr})
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[: max(1, int(top_k))]


def compute_feq_fwht_quant_loss(model, beta: float = 1e-3, sample_layers: int = 16, step_seed: int = 0):
    """Differentiable weight-level FEQ Q4_256_FWHT self-quantization error loss."""
    import random
    import torch  # type: ignore[import-not-found]
    from tools.feq_v3_qat_moe import q4_256_fwht_ste_weight

    if beta <= 0.0:
        return None
    mods = []
    for _name, mod in model.named_modules():
        if hasattr(mod, "base_layer") and hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
            bw = getattr(mod.base_layer, "weight", None)
            if bw is not None and bw.ndim == 2 and int(bw.shape[1]) % 256 == 0:
                mods.append(mod)
    if not mods:
        return None
    if len(mods) > sample_layers > 0:
        rng = random.Random(2026 + int(step_seed))
        mods = rng.sample(mods, sample_layers)
    total = None
    for mod in mods:
        bw = mod.base_layer.weight
        wa = mod.lora_A["default"].weight
        wb = mod.lora_B["default"].weight
        sc = mod.scaling["default"] if isinstance(mod.scaling, dict) else float(mod.scaling)
        w_eff = bw.float() + (wb.float() @ wa.float()) * float(sc)
        w_q = q4_256_fwht_ste_weight(w_eff).detach()
        rel = (w_eff - w_q).pow(2).sum() / (w_eff.detach().pow(2).sum() + 1e-6)
        total = rel if total is None else (total + rel)
    return float(beta) * (total / float(len(mods)))


def backward_feq_fwht_quant_loss(model, beta: float = 1e-3, sample_layers: int = 8, step_seed: int = 0) -> float:
    """Layer-by-layer backward for FEQ Q4_256_FWHT loss (low peak VRAM on 40GB GPUs)."""
    import random
    from tools.feq_v3_qat_moe import q4_256_fwht_ste_weight

    if beta <= 0.0:
        return 0.0
    mods = []
    for _name, mod in model.named_modules():
        if hasattr(mod, "base_layer") and hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
            bw = getattr(mod.base_layer, "weight", None)
            if bw is not None and bw.ndim == 2 and int(bw.shape[1]) % 256 == 0:
                mods.append(mod)
    if not mods:
        return 0.0
    if len(mods) > sample_layers > 0:
        rng = random.Random(2026 + int(step_seed))
        mods = rng.sample(mods, sample_layers)
    n_m = float(len(mods))
    tot_val = 0.0
    for mod in mods:
        bw = mod.base_layer.weight
        wa = mod.lora_A["default"].weight
        wb = mod.lora_B["default"].weight
        sc = mod.scaling["default"] if isinstance(mod.scaling, dict) else float(mod.scaling)
        w_eff = bw.float() + (wb.float() @ wa.float()) * float(sc)
        w_q = q4_256_fwht_ste_weight(w_eff).detach()
        rel = (w_eff - w_q).pow(2).sum() / (w_eff.detach().pow(2).sum() + 1e-6)
        term = (float(beta) * rel) / n_m
        term.backward()
        tot_val += float(term.detach().item())
        del w_eff, w_q, rel, term
    return tot_val


def _self_test() -> int:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

    fails = 0
    def _chk(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
        if not ok:
            fails += 1

    # Gate 1: Prompt & capsule parse round-trip
    orig = {"prompt": "Sum 1..N in Blood.", "completion": "A" * 500}
    pr = build_feq_self_quant_prompt(orig)
    sample = "@FEQ-L0: Tail loop sum in Blood\n@FEQ-L1:\n- Use loop(i: u64 = 0)\n```blood\npub fn s() -> u64 { 55 }\n```"
    cap = parse_feq_capsule(sample)
    _chk("Gate 1 capsule_parse", "@FEQ-L0:" in pr and "Tail loop" in cap["l0"] and "loop(i" in cap["l1"] and "pub fn s" in cap["l2"])

    # Gate 2: Fail-closed compression verifier gate
    ok_a, cr_a, bn_a = score_feq_self_quant_compression(orig, sample, {"r_verify": 1.0, "loop_hit": False, "script_leak": False})
    ok_b, _, _ = score_feq_self_quant_compression(orig, sample, {"r_verify": 0.5, "loop_hit": False, "script_leak": False})
    ok_c, _, _ = score_feq_self_quant_compression(orig, "X" * 600, {"r_verify": 1.0, "loop_hit": False, "script_leak": False})
    _chk("Gate 2 fail_closed_gate", ok_a and cr_a > 0.7 and bn_a > 0.2 and (not ok_b) and (not ok_c), f"cr={cr_a} bonus={bn_a}")

    # Gate 3: Exact 130-byte Q4_256_FWHT knowledge vector encoding & quality
    blob, snr, cos = encode_knowledge_q4_256_vector("rust lock-free spsc atomic ring buffer")
    _chk("Gate 3 q4_256_vec_130b", len(blob) == 130 and snr > 14.0 and cos > 0.98, f"bytes={len(blob)} snr={snr} cos={cos}")

    # Gate 4: SQLite FTS5 + decoded Q4 hybrid semantic retrieval outscores noise
    with tempfile.TemporaryDirectory() as td:
        with FEQSelfQuantKB(Path(td) / "sq.sqlite") as kb:
            kb.upsert_capsule("c1", 9, "verifiable_blood", "Blood linear ownership move semantics", "Consume linear struct once", "linear struct T {}", 0.42)
            kb.upsert_capsule("c2", 9, "verifiable_sql", "SQLite window DENSE_RANK partition", "Order desc by score", "SELECT DENSE_RANK()", 0.31)
            hits = kb.search_q4_hybrid("linear struct move Blood", top_k=2)
            _chk("Gate 4 q4_hybrid_search", len(hits) == 2 and hits[0]["uid"] == "c1" and hits[0]["score"] > hits[1]["score"], str(hits[0]["score"]))

    # Gate 5: Differentiable FEQ Q4_256_FWHT self-quantization loss backward flow
    class _MockLoRA(nn.Module):
        def __init__(self):
            super().__init__()
            self.base_layer = nn.Linear(256, 32, bias=False)
            self.lora_A = nn.ModuleDict({"default": nn.Linear(256, 4, bias=False)})
            self.lora_B = nn.ModuleDict({"default": nn.Linear(4, 32, bias=False)})
            self.scaling = {"default": 2.0}
    ml = _MockLoRA()
    ql = compute_feq_fwht_quant_loss(ml, beta=1e-2)
    ql.backward()
    g_ok = ml.lora_A["default"].weight.grad is not None and bool(torch.isfinite(ml.lora_A["default"].weight.grad).all().item())
    ml.zero_grad(set_to_none=True)
    qb = backward_feq_fwht_quant_loss(ml, beta=1e-2, sample_layers=1)
    ga = ml.lora_A["default"].weight.grad
    gb = ml.lora_B["default"].weight.grad
    gb_ok = (
        math.isfinite(qb) and qb > 0.0
        and ga is not None and bool(torch.isfinite(ga).all().item())
        and gb is not None and bool(torch.isfinite(gb).all().item())
    )
    _chk("Gate 5 fwht_qerr_bwd", g_ok and gb_ok and float(ql.item()) > 0.0, f"qerr={float(ql.item()):.6f} bwd={qb:.6f}")

    # Gate 6: Distinct Q4 vectors for distinct knowledge capsules
    b1, _, _ = encode_knowledge_q4_256_vector("CUDA warp shuffle reduction shared memory")
    b2, _, _ = encode_knowledge_q4_256_vector("PostgreSQL MVCC vacuum tuple visibility")
    _chk("Gate 6 distinct_q4_vectors", b1 != b2)
    print(f"FEQ_V3_SELF_QUANT_RSI_SELF_TEST: {'PASS' if fails == 0 else 'FAIL'} ({6 - fails}/6)")
    return fails


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    print("Use --self-test or import from train_feq_v3_rlvr.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
