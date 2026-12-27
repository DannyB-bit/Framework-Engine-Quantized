#!/usr/bin/env python3
"""Zero-dependency byte-level BPE encoder/decoder using official tokenizer.json.

Supports exact Unicode-aware pre-tokenization for BOTH:
  - `qwen4` (Qwen4-35B-A3B): single-digit numbers, Unicode letters/marks, prefix punctuation
  - `muse`  (Muse-Glimmer-1.5-30B / o200k): 1-3 digit numbers, Unicode case classes, `=user`/`=self`

No third-party `regex` or `tokenizers` dependency required.
Copyright (c) 2026 TheAiCollective.art (Autonomous Recycled Tech). Apache-2.0.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
import unicodedata

TOK_PATH = pathlib.Path(__file__).resolve().parent / "tokenizer.json"

_CONTR_RE = re.compile(r"'(?:[sStTmMdD]|[rR][eE]|[vV][eE]|[lL][lL])")


def bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def _is_L(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L")


def _is_U(ch: str) -> bool:
    return unicodedata.category(ch) in ("Lu", "Lt", "Lm", "Lo")


def _is_l(ch: str) -> bool:
    return unicodedata.category(ch) in ("Ll", "Lm", "Lo")


def _is_M(ch: str) -> bool:
    return unicodedata.category(ch).startswith("M")


def _is_N(ch: str) -> bool:
    return unicodedata.category(ch).startswith("N")


def pretokenize_exact(text: str, mode: str) -> list[str]:
    """Exact pure-Python Unicode pre-tokenizer matching official tokenizer.json rules."""
    n = len(text)
    i = 0
    chunks: list[str] = []
    if mode == "muse":
        while i < n:
            ch = text[i]
            # 1-2. o200k word branches:
            #   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|...)?
            #   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|...)?
            p = i
            if p < n and ch not in ("\r", "\n") and not _is_L(ch) and not _is_N(ch):
                if p + 1 < n and (_is_L(text[p + 1]) or _is_M(text[p + 1])):
                    p += 1
                else:
                    p = -1
            if p != -1 and p < n and (_is_L(text[p]) or _is_M(text[p])):
                q = p
                while q < n and (_is_U(text[q]) or _is_M(text[q])):
                    q += 1
                r = q
                while r < n and (_is_l(text[r]) or _is_M(text[r])):
                    r += 1
                if r > p:
                    mc = _CONTR_RE.match(text, r)
                    if mc:
                        r = mc.end()
                    chunks.append(text[i:r])
                    i = r
                    continue
            # 3. \p{N}{1,3}
            if _is_N(ch):
                j = i + 1
                while j < n and j - i < 3 and _is_N(text[j]):
                    j += 1
                chunks.append(text[i:j])
                i = j
                continue
            # 4.  ?[^\s\p{L}\p{N}]+[\r\n/]*
            if (
                ch == " "
                and i + 1 < n
                and not text[i + 1].isspace()
                and not _is_L(text[i + 1])
                and not _is_N(text[i + 1])
            ) or (not ch.isspace() and not _is_L(ch) and not _is_N(ch)):
                j = i + (1 if ch == " " else 0)
                while j < n and not text[j].isspace() and not _is_L(text[j]) and not _is_N(text[j]):
                    j += 1
                while j < n and text[j] in ("\r", "\n", "/"):
                    j += 1
                chunks.append(text[i:j])
                i = j
                continue
            # 5-6. \s*[\r\n]+ | \s+(?!\S) | \s+
            if ch.isspace():
                j = i
                last_nl = -1
                while j < n and text[j].isspace():
                    if text[j] in ("\r", "\n"):
                        last_nl = j
                    j += 1
                if last_nl != -1:
                    chunks.append(text[i : last_nl + 1])
                    i = last_nl + 1
                    continue
                if j < n and j - i > 1:
                    chunks.append(text[i : j - 1])
                    i = j - 1
                    continue
                chunks.append(text[i:j])
                i = j
                continue
            chunks.append(ch)
            i += 1
    else:
        # qwen4
        while i < n:
            ch = text[i]
            # 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
            mc = _CONTR_RE.match(text, i)
            if mc:
                chunks.append(mc.group(0))
                i = mc.end()
                continue
            # 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            if _is_L(ch) or _is_M(ch):
                j = i + 1
                while j < n and (_is_L(text[j]) or _is_M(text[j])):
                    j += 1
                chunks.append(text[i:j])
                i = j
                continue
            if ch not in ("\r", "\n") and not _is_N(ch) and i + 1 < n and (_is_L(text[i + 1]) or _is_M(text[i + 1])):
                j = i + 2
                while j < n and (_is_L(text[j]) or _is_M(text[j])):
                    j += 1
                chunks.append(text[i:j])
                i = j
                continue
            # 3. \p{N}
            if _is_N(ch):
                chunks.append(ch)
                i += 1
                continue
            # 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            if (
                ch == " "
                and i + 1 < n
                and not text[i + 1].isspace()
                and not _is_L(text[i + 1])
                and not _is_M(text[i + 1])
                and not _is_N(text[i + 1])
            ) or (not ch.isspace() and not _is_L(ch) and not _is_M(ch) and not _is_N(ch)):
                j = i + (1 if ch == " " else 0)
                while (
                    j < n
                    and not text[j].isspace()
                    and not _is_L(text[j])
                    and not _is_M(text[j])
                    and not _is_N(text[j])
                ):
                    j += 1
                while j < n and text[j] in ("\r", "\n"):
                    j += 1
                chunks.append(text[i:j])
                i = j
                continue
            # 5-6. \s*[\r\n]+ | \s+(?!\S) | \s+
            if ch.isspace():
                j = i
                last_nl = -1
                while j < n and text[j].isspace():
                    if text[j] in ("\r", "\n"):
                        last_nl = j
                    j += 1
                if last_nl != -1:
                    chunks.append(text[i : last_nl + 1])
                    i = last_nl + 1
                    continue
                if j < n and j - i > 1:
                    chunks.append(text[i : j - 1])
                    i = j - 1
                    continue
                chunks.append(text[i:j])
                i = j
                continue
            chunks.append(ch)
            i += 1
    return chunks


class SimpleBPE:
    def __init__(self, path: str | pathlib.Path = TOK_PATH) -> None:
        p = pathlib.Path(path)
        d = json.loads(p.read_text(encoding="utf-8"))
        self.vocab: dict[str, int] = d["model"]["vocab"]
        self.id_to_tok: dict[int, str] = {v: k for k, v in self.vocab.items()}
        for added in d.get("added_tokens", []):
            self.id_to_tok[added["id"]] = added["content"]
            self.vocab[added["content"]] = added["id"]
        merges = d["model"]["merges"]
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for i, m in enumerate(merges):
            pair = tuple(m.split(" ")) if isinstance(m, str) else tuple(m)
            self.bpe_ranks[pair] = i
        self.b2u = bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}

        # Auto-detect official tokenizer family (o200k / Muse-Glimmer vs Qwen4)
        pre_json = json.dumps(d.get("pre_tokenizer") or {})
        self.mode = (
            "muse"
            if ("\\p{N}{1,3}" in pre_json or ("=user" in self.vocab and len(self.vocab) <= 210000))
            else "qwen4"
        )

        # Precompile special-token matcher once — include ALL official special added_tokens
        # (<tool_call>, </tool_call>, <tool_response>, </tool_response>, <think>, </think>)
        # alongside every <|...|> token so Qwen4 native tool & think tokens are never split!
        special_set = {t for t in self.vocab if t.startswith("<|") and t.endswith("|>")}
        for at in d.get("added_tokens") or []:
            tok_s = at.get("content")
            if isinstance(tok_s, str) and tok_s in self.vocab and (
                at.get("special")
                or tok_s in ("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>")
            ):
                special_set.add(tok_s)
        self._special_set = special_set
        specials = sorted(special_set, key=len, reverse=True)
        self._spec_re = (
            re.compile("(" + "|".join(re.escape(s) for s in specials) + ")")
            if specials
            else None
        )
        self._bpe_cache: dict[str, tuple[str, ...]] = {}

    def _bpe(self, word: str) -> tuple[str, ...]:
        cached = self._bpe_cache.get(word)
        if cached is not None:
            return cached
        chars = tuple(word)
        if len(chars) > 1:
            while True:
                best_rank = 10**12
                best = None
                for i in range(len(chars) - 1):
                    pair = (chars[i], chars[i + 1])
                    r = self.bpe_ranks.get(pair)
                    if r is not None and r < best_rank:
                        best_rank = r
                        best = pair
                if best is None:
                    break
                first, second = best
                new_c: list[str] = []
                i = 0
                while i < len(chars):
                    if i < len(chars) - 1 and chars[i] == first and chars[i + 1] == second:
                        new_c.append(first + second)
                        i += 2
                    else:
                        new_c.append(chars[i])
                        i += 1
                chars = tuple(new_c)
                if len(chars) == 1:
                    break
        if len(self._bpe_cache) < 16384:
            self._bpe_cache[word] = chars
        return chars

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        segments = self._spec_re.split(text) if self._spec_re else [text]
        for seg in segments:
            if not seg:
                continue
            if seg in self._special_set:
                ids.append(self.vocab[seg])
                continue
            for chunk in pretokenize_exact(seg, self.mode):
                w = "".join(self.b2u[b] for b in chunk.encode("utf-8"))
                for tok in self._bpe(w):
                    tid = self.vocab.get(tok)
                    if tid is not None:
                        ids.append(tid)
        return ids

    def decode(self, ids: list[int]) -> str:
        bs = bytearray()
        parts: list[str] = []
        for i in ids:
            t = self.id_to_tok.get(i, "")
            if t in self._special_set:
                if bs:
                    parts.append(bs.decode("utf-8", errors="replace"))
                    bs.clear()
                parts.append(t)
            else:
                for ch in t:
                    if ch in self.u2b:
                        bs.append(self.u2b[ch])
                    else:
                        if bs:
                            parts.append(bs.decode("utf-8", errors="replace"))
                            bs.clear()
                        parts.append(ch)
        if bs:
            parts.append(bs.decode("utf-8", errors="replace"))
        return "".join(parts)


if __name__ == "__main__":
    tok = SimpleBPE()
    cmd = sys.argv[1]
    if cmd == "encode":
        txt = " ".join(sys.argv[2:])
        print(",".join(str(i) for i in tok.encode(txt)))
    elif cmd == "decode":
        ids = [int(x) for x in sys.argv[2].split(",") if x.strip()]
        print(tok.decode(ids))
