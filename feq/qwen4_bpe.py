#!/usr/bin/env python3
"""Zero-dependency Qwen4 byte-level BPE encoder/decoder using official tokenizer.json."""
from __future__ import annotations
import json, sys, pathlib

TOK_PATH = pathlib.Path(__file__).resolve().parent / "tokenizer.json"

def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))

class SimpleBPE:
    def __init__(self, path=TOK_PATH):
        d = json.loads(path.read_text(encoding="utf-8"))
        self.vocab = d["model"]["vocab"]
        self.id_to_tok = {v: k for k, v in self.vocab.items()}
        for added in d.get("added_tokens", []):
            self.id_to_tok[added["id"]] = added["content"]
            self.vocab[added["content"]] = added["id"]
        merges = d["model"]["merges"]
        self.bpe_ranks = {}
        for i, m in enumerate(merges):
            pair = tuple(m.split(" ")) if isinstance(m, str) else tuple(m)
            self.bpe_ranks[pair] = i
        self.b2u = bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}

    def _bpe(self, word):
        chars = tuple(word)
        if len(chars) == 1:
            return chars
        while True:
            pairs = [(chars[i], chars[i + 1]) for i in range(len(chars) - 1)]
            best = min(pairs, key=lambda p: self.bpe_ranks.get(p, 10**12))
            if best not in self.bpe_ranks:
                break
            first, second = best
            new_c = []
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
        return chars

    def encode(self, text: str):
        import re
        # Split out <|...|> special chat tokens first so they encode atomically!
        specials = [t for t in self.vocab if t.startswith("<|") and t.endswith("|>")]
        spec_re = re.compile("(" + "|".join(re.escape(s) for s in sorted(specials, key=len, reverse=True)) + ")") if specials else None
        pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]| ?[^\sA-Za-z0-9]+|\s+""")
        ids = []
        segments = spec_re.split(text) if spec_re else [text]
        for seg in segments:
            if not seg:
                continue
            if seg in self.vocab and seg.startswith("<|") and seg.endswith("|>"):
                ids.append(self.vocab[seg])
                continue
            for chunk in pat.findall(seg):
                w = "".join(self.b2u[b] for b in chunk.encode("utf-8"))
                for tok in self._bpe(w):
                    ids.append(self.vocab[tok])
        return ids

    def decode(self, ids):
        bs = bytearray()
        parts = []
        for i in ids:
            t = self.id_to_tok.get(i, "")
            if t.startswith("<|") and t.endswith("|>"):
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
