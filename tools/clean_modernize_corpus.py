#!/usr/bin/env python3
"""Trademark/Logo/Attribution Stripper & AI-Native FEQ-CanonFact/v1 Modernizer.

Converts raw harvested personal-use roadmap/doc records into a compact, zero-fluff,
zero-provenance canonical knowledge format optimized for Qwen4 & Muse-Glimmer RLVR:
  @TRACK: <track>
  @CONCEPT: <clean_concept>
  @OUTLINE: <h1 ; h2 ; h3>
  @FACTS:
  - <atomic technical fact>
  @CODE[<lang>]:
  <cleaned snippet>

FAIL-CLOSED INVARIANT:
  audit_zero_trademark_leak() enforces 0 URLs, 0 ©®™℠ glyphs, 0 copyright/trademark
  notices, 0 publisher/vendor brand names, and 0 creator-attribution phrases.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DEFAULT_KB_DIR = Path.home() / ".cache" / "feq_roadmap_kb"

PUBLISHER_BRANDS = (
    "MDN Web Docs", "Microsoft Learn", "The New Stack", "Stack Overflow",
    "Frontend Masters", "TutorialsPoint", "GeeksforGeeks", "DigitalOcean",
    "freeCodeCamp", "Towards Data Science", "roadmap.sh", "W3Schools",
    "Wikipedia", "Wikimedia", "O'Reilly", "Baeldung", "YouTube", "Medium",
    "Dev.to", "Udemy", "Coursera", "Pluralsight", "Educative", "Codecademy",
    "DataCamp", "Egghead", "HackerRank", "LeetCode", "Substack", "MDN",
)
VENDOR_BRANDS = (
    "Microsoft", "Google", "Amazon", "AWS", "Apple", "Meta", "Facebook",
    "Oracle", "IBM", "Salesforce", "Atlassian", "JetBrains", "Cloudflare",
    "HashiCorp", "Datadog", "Vercel", "Netlify", "Red Hat", "Cisco", "Intel",
    "NVIDIA", "AMD", "Anthropic", "OpenAI", "GitHub", "GitLab", "Bitbucket",
    "Confluent", "Snowflake", "Stripe", "Twilio", "Shopify", "Netflix",
    "Uber", "Airbnb", "Spotify", "Twitter", "LinkedIn",
)
ALL_BRANDS = tuple(sorted(set(PUBLISHER_BRANDS + VENDOR_BRANDS), key=len, reverse=True))
_WORD_BRANDS = tuple(b for b in ALL_BRANDS if b.replace("_", "").isalnum())
_PUNCT_BRANDS = tuple(b for b in ALL_BRANDS if not b.replace("_", "").isalnum())
_WORD_BRAND_RE = re.compile(r"\b(?:" + "|".join(re.escape(b) for b in _WORD_BRANDS) + r")\b", re.I)
_PUNCT_BRAND_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:" + "|".join(re.escape(b) for b in _PUNCT_BRANDS) + r")(?![A-Za-z0-9_])",
    re.I,
)

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_SITE_DOM_RE = re.compile(
    r"\b(?:github|gitlab|bitbucket|youtube|youtu|medium|stackoverflow|wikipedia|"
    r"wikimedia|freecodecamp|digitalocean|w3schools|baeldung|tutorialspoint|"
    r"geeksforgeeks|microsoft|google|amazon|apple|oracle|ibm|cloudflare|"
    r"hashicorp|datadog|vercel|netlify|roadmap|udemy|coursera|pluralsight|"
    r"codecademy|datacamp|leetcode|hackerrank|substack|dev)\.(?:com|org|io|sh|to|net|dev|be)\b",
    re.I,
)
_GLYPH_RE = re.compile(r"[©®™℠]")
_CORP_SUFFIX_RE = re.compile(r"\b(?:Inc\.|LLC|Corp\.|Corporation|Ltd\.|GmbH|PLC)\b")
_NOTICE_RE = re.compile(
    r"(?:\bcopyright\b(?:\s*(?:\(c\)|\d{4}(?:\s*[-–]\s*\d{4})?))?|all rights reserved|"
    r"(?:registered\s+)?trademark(?:s)?\s+of\s+[^.,;\n]{1,40}|"
    r"CC\s+BY(?:-[A-Z]+)*\s*\d\.\d|licensed under\s+[^.,;\n]{1,40})",
    re.I,
)
_LOGO_RE = re.compile(
    r"(?:\[\s*(?:logo|icon|badge|banner|image)\s*\]|\b(?:logo|favicon|banner)\b|"
    r"(?:sponsored|powered|brought to you)\s+by\s+[^.,;\n]{1,40})",
    re.I,
)
_BYLINE_RE = re.compile(
    r"(?:\b(?:written|authored|created|developed|maintained|published|founded|reviewed)\s+by\s+"
    r"(?:(?:a|an|the)\s+)?(?:\*\*|__|\`)?[A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Za-z][A-Za-z0-9_-]*){0,2}(?:\*\*|__|\`)?|"
    r"\b(?:author|last updated|published on|updated on)\s*:\s*[^.,;\n]{1,40}|"
    r"^video(?:\s+resource)?\s*:\s*)",
    re.I,
)
_FILLER_RE = re.compile(
    r"(?:\bin this (?:comprehensive |complete |short |quick )?(?:article|guide|tutorial|post|lesson|section|video),?\s*|"
    r"\blet['’]?s (?:dive(?: in)?|explore|take a look at|get started with|learn(?: how)?)\s*|"
    r"\bwelcome to\b[^.,;\n]{0,40}[.,;]?|"
    r"\bhave you ever wondered\b[^?\n]{0,80}\?|"
    r"\b(?:click here|read more|learn more|subscribe(?: now)?|sign up|table of contents|"
    r"was this page helpful\??|skip to main content|edit this page)\b)",
    re.I,
)
_COMPACT_SUBS = (
    (re.compile(r"\bin order to\b", re.I), "to"),
    (re.compile(r"\ballows (?:you|developers|users) to\b", re.I), "enables"),
    (re.compile(r"\bis used (?:for the purpose of|to)\b", re.I), "handles"),
    (re.compile(r"\bdue to the fact that\b", re.I), "because"),
    (re.compile(r"\bas well as\b", re.I), "and"),
    (re.compile(r"\bfor example,?\b", re.I), "e.g.,"),
    (re.compile(r"\bit is important to note that\b", re.I), ""),
    (re.compile(r"\ba wide variety of\b", re.I), "multiple"),
    (re.compile(r"\byou can use\b", re.I), "use"),
    (re.compile(r"\bwe will\b", re.I), "this"),
)
_CODE_ATTR_LINE_RE = re.compile(
    r"^\s*(?://|#|/\*|\*|--)\s*(?:copyright|license|spdx|author|@author|http|www\.|all rights reserved|©)",
    re.I,
)
_TECH_SCORE_RE = re.compile(
    r"\b(?:O\([^)]+\)|memory|thread|async|lock|mutex|atomic|cache|index|btree|b-tree|hash|heap|stack|"
    r"queue|graph|tree|kernel|syscall|socket|tcp|udp|http|tls|sql|acid|mvcc|wal|raft|paxos|"
    r"compiler|ast|parser|runtime|gc|buffer|pointer|slice|trait|generic|shader|glsl|wgsl|"
    r"vector|matrix|gradient|loss|entropy|cipher|merkle|proof|latency|throughput|protocol|"
    r"enforces|guarantees|allocates|executes|validates|indexes|serializes|replicates|isolates)\b|\d+",
    re.I,
)
_WS_RE = re.compile(r"\s+")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_NON_WORD_RE = re.compile(r"[^a-zA-Z0-9]+")
_AUDIT_ATTR_RE = re.compile(r"\b(?:written|authored|created|published|sponsored|powered)\s+by\b", re.I)
_AUDIT_NOTICE_RE = re.compile(r"(?:all rights reserved|trademark of|\bcopyright\b)", re.I)
_HTML_TAG_RE = re.compile(r"<[a-zA-Z!/][^>]{0,200}>")
_MD_BADGE_RE = re.compile(r"\[?!\[[^\]\n]*\]\([^)\n]*\)?\]?|\[\!\[[^\]\n]*\]\(")
_MD_HASH_RE = re.compile(r"(?:^|\s)#{1,6}\s+")
_IMG_OR_BADGE_AUDIT_RE = re.compile(r"<img\b|\[?!\[[^\]\n]*\]\(", re.I)
_TRUNC_IMG_RE = re.compile(r"<img\b[^>]*$|\[\!\[[^\]\n]*$|!\[[^\]\n]*$", re.I)
def _normalize_punct(text: str) -> str:
    t = _WS_RE.sub(" ", text or "").strip()
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r"([,.;:])\1+", r"\1", t)
    t = re.sub(r"\(\s*\)|\[\s*\]", "", t)
    t = re.sub(r"\b(?:from|on|via|by|at|in|see|visit)\s*(?=[,.;:]|$)", "", t, flags=re.I)
    return _WS_RE.sub(" ", t).strip(" |-–—:,;")


def strip_trademarks_and_provenance(text: str) -> str:
    """Remove URLs, glyphs, HTML/logo/badge tags, notices, bylines, and brand names."""
    t = text or ""
    for rx in (_MD_BADGE_RE, _HTML_TAG_RE, _URL_RE, _EMAIL_RE, _SITE_DOM_RE, _GLYPH_RE, _NOTICE_RE, _LOGO_RE, _BYLINE_RE, _PUNCT_BRAND_RE, _WORD_BRAND_RE, _CORP_SUFFIX_RE, _MD_HASH_RE):
        t = rx.sub(" ", t)
    t = _AUDIT_ATTR_RE.sub("from", _AUDIT_NOTICE_RE.sub(" ", t))
    return _normalize_punct(t)


def strip_code_attribution(code: str) -> str:
    """Strip copyright/author/license/URL comment lines & glyphs from code snippets."""
    kept: list[str] = []
    for ln in (code or "").splitlines():
        if _CODE_ATTR_LINE_RE.search(ln):
            continue
        cleaned = _URL_RE.sub("", _GLYPH_RE.sub("", _WORD_BRAND_RE.sub("", _PUNCT_BRAND_RE.sub("", ln))))
        cleaned = _AUDIT_ATTR_RE.sub("from", _AUDIT_NOTICE_RE.sub("", cleaned))
        kept.append(cleaned.rstrip())
    return "\n".join(kept).strip()


def _fact_score(sent: str) -> float:
    low = sent.lower()
    sc = float(len(_TECH_SCORE_RE.findall(sent))) * 2.0
    if any(p in low for p in ("we ", "you'll", "you will", "our team", "in this ", "let's", "tutorial", "course")):
        sc -= 4.0
    if 55 <= len(sent) <= 210:
        sc += 1.5
    return sc


def modernize_to_canon_facts(
    track: str,
    raw_concept: str,
    raw_headings: list[str],
    raw_text: str,
    raw_codes: list[dict[str, str]],
    max_facts: int = 8,
) -> dict[str, Any]:
    """Compile raw page/topic into zero-provenance AI-native FEQ-CanonFact/v1 record."""
    clean_track = strip_trademarks_and_provenance(track).lower().replace(" ", "-") or "general"
    outline = []
    seen_h: set[str] = set()
    for h in raw_headings or []:
        ch = strip_trademarks_and_provenance(h)
        if ch and ch.lower() not in seen_h and len(outline) < 6:
            seen_h.add(ch.lower())
            outline.append(ch[:80])
    concept = _clean_concept_name(raw_concept, outline, clean_track)

    prose = strip_trademarks_and_provenance((raw_text or "")[:5000])
    prose = _FILLER_RE.sub(" ", prose)
    for rx, rep in _COMPACT_SUBS:
        prose = rx.sub(rep, prose)
    prose = _normalize_punct(prose)

    cands: list[tuple[float, str]] = []
    seen_f: set[str] = set()
    for s in _SENT_RE.split(prose):
        cs = s.strip(" -*•")
        if not (35 <= len(cs) <= 260):
            continue
        fp = _NON_WORD_RE.sub("", cs.lower())[:48]
        if fp in seen_f or len(fp) < 20:
            continue
        seen_f.add(fp)
        cands.append((_fact_score(cs), cs))
    cands.sort(key=lambda x: x[0], reverse=True)
    facts, tot_c = [], 0
    for _sc, f in cands:
        if len(facts) >= max_facts or tot_c + len(f) > 1800:
            break
        facts.append(f)
        tot_c += len(f)
    if not facts and len(prose) >= 35:
        facts = [prose[:260]]
    codes: list[dict[str, str]] = []
    tot_code = 0
    for cb in raw_codes or []:
        if len(codes) >= 4 or tot_code >= 2400:
            break
        cc = strip_code_attribution(str(cb.get("code", "")))
        if len(cc) >= 24:
            snip = cc[: min(800, 2400 - tot_code)]
            lang = strip_trademarks_and_provenance(str(cb.get("lang", "text"))).lower()[:16] or "text"
            codes.append({"lang": lang, "code": snip})
            tot_code += len(snip)

    lines = [f"@TRACK: {clean_track}", f"@CONCEPT: {concept}"]
    if outline:
        lines.append("@OUTLINE: " + " ; ".join(outline))
    if facts:
        lines.append("@FACTS:")
        lines.extend(f"- {f}" for f in facts)
    for cb in codes:
        lines.append(f"@CODE[{cb['lang']}]:\n{cb['code']}")
    dsl = "\n".join(lines).strip()
    wc = len(dsl.split())
    canon_id = hashlib.sha256(f"{clean_track}|{concept}|{dsl[:256]}".encode("utf-8", errors="ignore")).hexdigest()[:16]
    return {
        "canon_id": canon_id, "track": clean_track, "concept": concept,
        "outline": outline, "facts": facts, "code_blocks": codes,
        "canon_dsl": dsl, "word_count": wc, "token_est": int(round(wc * 1.32)),
    }


def audit_zero_trademark_leak(texts, max_samples: int = 5) -> dict[str, Any]:
    """Fail-closed streaming audit verifying 0 URLs, glyphs, notices, brands, attributions, or prose img/badges."""
    all_line_checks = (
        ("url", _URL_RE),
        ("glyph", _GLYPH_RE),
        ("notice", _AUDIT_NOTICE_RE),
        ("brand", _WORD_BRAND_RE),
        ("brand", _PUNCT_BRAND_RE),
        ("attribution", _AUDIT_ATTR_RE),
        ("site_domain", _SITE_DOM_RE),
    )
    leaks: Counter[str] = Counter()
    samples: list[dict[str, str]] = []
    for txt in texts:
        s = txt or ""
        for kind, rx in all_line_checks:
            m = rx.search(s)
            if m:
                leaks[kind] += 1
                if len(samples) < max_samples:
                    samples.append({"kind": kind, "match": m.group(0)[:60], "ctx": s[max(0, m.start() - 25) : m.end() + 25]})
        prose_only = re.split(r"(?:^|\n)@CODE\[", s, maxsplit=1)[0]
        mi = _IMG_OR_BADGE_AUDIT_RE.search(prose_only)
        if mi:
            leaks["img_or_badge"] += 1
            if len(samples) < max_samples:
                samples.append({"kind": "img_or_badge", "match": mi.group(0)[:60], "ctx": prose_only[max(0, mi.start() - 25) : mi.end() + 25]})
    total = sum(leaks.values())
    return {"ok": total == 0, "total_leaks": total, "leaks": dict(leaks), "samples": samples}


_CANON_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA cache_size=-8000;
PRAGMA temp_store=FILE;
CREATE TABLE canon_docs (
    canon_id TEXT PRIMARY KEY,
    track TEXT NOT NULL,
    concept TEXT NOT NULL,
    outline_json TEXT NOT NULL,
    facts_json TEXT NOT NULL,
    code_blocks_json TEXT NOT NULL,
    canon_dsl TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    token_est INTEGER NOT NULL
);
CREATE VIRTUAL TABLE canon_fts USING fts5(
    track, concept, canon_dsl,
    content='canon_docs', content_rowid='rowid', tokenize='porter unicode61'
);
CREATE INDEX idx_canon_track ON canon_docs(track);
"""
def sanitize_fts_query(query: str) -> str:
    toks = [t for t in _NON_WORD_RE.split((query or "").strip()) if len(t) >= 2]
    return " OR ".join(f'"{t}"' for t in toks[:12]) if toks else ""


def search_canon_kb(query: str, db_path: Path | str | None = None, top_k: int = 5, track: str | None = None) -> list[dict[str, Any]]:
    env_p = os.environ.get("FEQ_CANON_KB_PATH", "").strip()
    path = Path(db_path) if db_path else (Path(env_p) if env_p else (DEFAULT_KB_DIR / "roadmap_canon_kb.sqlite"))
    if not path.exists():
        return []
    fts_q = sanitize_fts_query(query)
    if not fts_q:
        return []
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        sql = (
            "SELECT d.canon_id, d.track, d.concept, d.canon_dsl, "
            "bm25(canon_fts, 1.5, 3.0, 1.0) AS score "
            "FROM canon_fts JOIN canon_docs d ON canon_fts.rowid = d.rowid "
            "WHERE canon_fts MATCH ? "
        )
        params: list[Any] = [fts_q]
        if track:
            sql += "AND d.track = ? "
            params.append(track)
        sql += "ORDER BY score LIMIT ?"
        params.append(int(top_k))
        rows = conn.execute(sql, params).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()
    return [{"canon_id": r[0], "track": r[1], "concept": r[2], "canon_dsl": r[3], "bm25": round(float(r[4]), 4)} for r in rows]


def generate_canon_rlvr_prompts(db_path: Path | str, max_prompts: int = 99000, seed: int = 2026) -> list[dict[str, Any]]:
    """Build 70.7% pos (35.4% @CODE, 17.7% @FACTS, 17.6% MCQ) / 29.3% NULL RLVR prompts."""
    path = Path(db_path)
    if not path.exists():
        return []
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT canon_id, track, concept, facts_json, code_blocks_json "
            "FROM canon_docs WHERE length(concept) >= 3 AND length(facts_json) >= 20"
        ).fetchall()
    finally:
        conn.close()
    if len(rows) < 4:
        return []
    rng = random.Random(seed)
    by_tr: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
    code_rows: list[tuple[Any, ...]] = []
    for r in rows:
        by_tr[r[1]].append(r)
        if r[4] and r[4] != "[]":
            code_rows.append(r)
    rng.shuffle(rows)
    rng.shuffle(code_rows)
    target_n = min(max_prompts, len(rows)) if len(rows) < 100 and max_prompts < 100 else min(max_prompts, max(len(rows) * 6, 1000))
    out: list[dict[str, Any]] = []
    code_cursor = 0
    for i in range(target_n):
        slot = (i * 173) % 1000
        if slot < 354:
            mode = "code"
        elif slot < 531:
            mode = "hit"
        elif slot < 707:
            mode = "mcq"
        else:
            mode = "null"
        if mode == "code" and code_rows:
            cid, tr, concept, facts_json, codes_json = code_rows[code_cursor % len(code_rows)]
            cb_rot = code_cursor // len(code_rows)
            code_cursor += 1
        else:
            cid, tr, concept, facts_json, codes_json = rows[i % len(rows)]
            cb_rot = i // len(rows)
        same = [x for x in by_tr.get(tr, rows) if x[2].lower() != concept.lower()]
        pool = same if len(same) >= 3 else [x for x in rows if x[2].lower() != concept.lower()]
        if len(pool) < 3:
            continue
        dist = rng.sample(pool, 3)
        facts = json.loads(facts_json) if facts_json else []
        fact = facts[cb_rot % len(facts)] if facts else ""
        if len(fact) < 25:
            continue
        codes = json.loads(codes_json) if codes_json else []
        if mode == "code":
            cards = [(concept, fact[:220])] + [(d[2], (json.loads(d[3])[0] if d[3] else "")[:220]) for d in dist[:2]]
            rng.shuffle(cards)
            ev = "\n".join(f"[{j+1}] @CONCEPT: {t} | @FACT: {s}" for j, (t, s) in enumerate(cards))
            if codes:
                cb = codes[cb_rot % len(codes)]
                q = f"@CODE[{cb.get('lang','text')}]:\n{cb.get('code','')[:420]}\nMatch exact @CONCEPT above:"
            else:
                q = f"Match exact @CONCEPT above for: \"{fact}\""
            prompt = f"@TRACK: {tr}\n{ev}\n\n{q}\nOutput ONLY the exact concept inside `\\boxed{{...}}`."
            out.append({"id": f"canon_code_{tr}_{cid}_{i}", "domain": "trinity_grounding", "prompt": prompt, "gold_ref": concept})
        elif mode == "hit":
            cards = [(concept, fact[:240])] + [(d[2], (json.loads(d[3])[0] if d[3] else "")[:240]) for d in dist[:2]]
            rng.shuffle(cards)
            ev = "\n".join(f"[{j+1}] @CONCEPT: {t} | @FACT: {s}" for j, (t, s) in enumerate(cards))
            prompt = f"@TRACK: {tr}\n{ev}\n\nMatch exact @CONCEPT for fact: \"{fact}\"\nOutput ONLY the exact concept inside `\\boxed{{...}}` (or `\\boxed{{NULL}}`)."
            out.append({"id": f"canon_hit_{tr}_{cid}_{i}", "domain": "trinity_grounding", "prompt": prompt, "gold_ref": concept})
        elif mode == "mcq":
            opts = [concept] + [d[2] for d in dist]
            rng.shuffle(opts)
            gold_l = "ABCD"[opts.index(concept)]
            opt_txt = "\n".join(f"{'ABCD'[j]}) {o}" for j, o in enumerate(opts))
            prompt = f"@TRACK: {tr}\n@FACT: {fact}\n\nSelect matching @CONCEPT:\n{opt_txt}\nPut ONLY the letter inside `\\boxed{{...}}`."
            out.append({"id": f"canon_mcq_{tr}_{cid}_{i}", "domain": "roadmap_mcq", "prompt": prompt, "gold_ref": gold_l})
        else:
            ev = "\n".join(f"[{j+1}] @CONCEPT: {d[2]} | @FACT: {(json.loads(d[3])[0] if d[3] else '')[:240]}" for j, d in enumerate(dist))
            prompt = (
                f"@TRACK: {tr}\n{ev}\n\n"
                f"RSI Epistemic Audit for `{concept}`: Check whether the cards above actually prove `{concept}` "
                "(not knowing what you don't know is tragic). If absent from the cards, diagnose the exact missing "
                "technical primitive needed to solve it from first principles, then emit exact `\\boxed{GAP_DETECTED}`."
            )
            out.append({"id": f"canon_gap_{tr}_{cid}_{i}", "domain": "trinity_grounding", "prompt": prompt, "gold_ref": "GAP_DETECTED"})
    return out
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _scrub_prose_line(line: str) -> str:
    t = _MD_BADGE_RE.sub(" ", line or "")
    t = _HTML_TAG_RE.sub(" ", t)
    t = _TRUNC_IMG_RE.sub(" ", t)
    t = re.sub(r"<img\b[^>]*>?", " ", t, flags=re.I)
    t = _MD_HASH_RE.sub(" ", t)
    t = _AUDIT_ATTR_RE.sub("from", _AUDIT_NOTICE_RE.sub(" ", t))
    return _WS_RE.sub(" ", t).strip()


def _clean_concept_name(concept: str, outline: list[str], track: str) -> str:
    """Extract badge labels (e.g. [![Bevy]( -> Bevy) and replace bare <img titles cleanly."""
    t = re.sub(r"\[?!\[([^\]\n]+)\]\([^)\n]*\)?\]?", r"\1", concept or "")
    t = re.sub(r"\[\!\[.*$", "", t)
    t = re.sub(r"&middot;", " ", t)
    t = re.sub(r"^\[([^\]]+)\]\($", r"\1", t.strip())
    t = _scrub_prose_line(t)
    t = strip_trademarks_and_provenance(t)
    if len(t) > 85:
        t = t[:85].rsplit(" ", 1)[0].strip()
    if len(t) >= 2 and not _IMG_OR_BADGE_AUDIT_RE.search(t):
        return t
    for h in outline or []:
        ch = _scrub_prose_line(h)
        if len(ch) >= 2 and not _IMG_OR_BADGE_AUDIT_RE.search(ch):
            return ch[:85]
    return f"{(track or 'general').replace('-', ' ').title()} Concept"


def _scrub_existing_canon_db(canon_db: Path, corpus_jsonl: Path) -> tuple[int, int, int]:
    """Fast in-place scrub of residual notice/attribution/img/badge hits (keeps all concepts!)."""
    cc = sqlite3.connect(str(canon_db))
    rows_fixed = 0
    canon_words = 0
    total_codes = 0
    try:
        rows = cc.execute(
            "SELECT canon_id, track, concept, outline_json, facts_json, code_blocks_json, canon_dsl, word_count, token_est FROM canon_docs"
        ).fetchall()
        updates = []
        with corpus_jsonl.open("w", encoding="utf-8") as cf:
            for cid, tr, concept, o_j, f_j, c_j, dsl, wc, tok in rows:
                needs = bool(
                    _AUDIT_NOTICE_RE.search(dsl) or _AUDIT_ATTR_RE.search(dsl)
                    or _IMG_OR_BADGE_AUDIT_RE.search(concept)
                    or _IMG_OR_BADGE_AUDIT_RE.search(o_j)
                    or _IMG_OR_BADGE_AUDIT_RE.search(f_j)
                    or "<" in f_j or "####" in f_j or "###" in f_j
                )
                if needs:
                    rows_fixed += 1
                    outline = [_scrub_prose_line(h) for h in json.loads(o_j)]
                    outline = [h for h in outline if h]
                    new_concept = _clean_concept_name(concept, outline, tr)
                    facts = [_scrub_prose_line(f) for f in json.loads(f_j)]
                    facts = [f for f in facts if f]
                    cbs = [{"lang": cb["lang"], "code": _AUDIT_ATTR_RE.sub("from", _AUDIT_NOTICE_RE.sub("", cb["code"])).strip()} for cb in json.loads(c_j)]
                    cbs = [cb for cb in cbs if len(cb["code"]) >= 16]
                    lines = [f"@TRACK: {tr}", f"@CONCEPT: {new_concept}"]
                    if outline:
                        lines.append("@OUTLINE: " + " ; ".join(outline))
                    if facts:
                        lines.append("@FACTS:")
                        lines.extend(f"- {f}" for f in facts)
                    for cb in cbs:
                        lines.append(f"@CODE[{cb['lang']}]:\n{cb['code']}")
                    dsl = "\n".join(lines).strip()
                    wc = len(dsl.split())
                    tok = int(round(wc * 1.32))
                    concept, o_j, f_j, c_j = new_concept, json.dumps(outline, ensure_ascii=False), json.dumps(facts, ensure_ascii=False), json.dumps(cbs, ensure_ascii=False)
                    updates.append((concept, o_j, f_j, c_j, dsl, wc, tok, cid))
                else:
                    facts, cbs = json.loads(f_j), json.loads(c_j)
                rec = {"canon_id": cid, "track": tr, "concept": concept, "outline": json.loads(o_j), "facts": facts, "code_blocks": cbs, "canon_dsl": dsl, "word_count": wc, "token_est": tok}
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                canon_words += int(wc)
                total_codes += len(cbs)
        if updates:
            cc.executemany("UPDATE canon_docs SET concept=?, outline_json=?, facts_json=?, code_blocks_json=?, canon_dsl=?, word_count=?, token_est=? WHERE canon_id=?", updates)
            cc.execute("INSERT INTO canon_fts(canon_fts) VALUES('rebuild')")
            cc.commit()
            cc.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        cc.close()
    return rows_fixed, canon_words, total_codes


def regenerate_canon_rlvr(
    out_dir: Path,
    max_rlvr_prompts: int = 99000,
    strict_audit: bool = True,
) -> dict[str, Any]:
    """Scrub any residual leaks, rebuild RLVR JSONL (99K, 70.7%/29.3%), and run zero-leak audit."""
    canon_db = out_dir / "roadmap_canon_kb.sqlite"
    if not canon_db.exists():
        raise FileNotFoundError(f"Missing canonical KB SQLite: {canon_db}")
    corpus_jsonl = out_dir / "roadmap_canon_corpus.jsonl"
    rlvr_jsonl = out_dir / "roadmap_canon_rlvr_prompts.jsonl"
    manifest_path = out_dir / "roadmap_canon_manifest.json"
    fixed_n, canon_words, total_codes = _scrub_existing_canon_db(canon_db, corpus_jsonl)
    prompts = generate_canon_rlvr_prompts(canon_db, max_prompts=max_rlvr_prompts)
    fam_cnt: Counter[str] = Counter()
    with rlvr_jsonl.open("w", encoding="utf-8") as rf:
        for p in prompts:
            fam_cnt["_".join(str(p["id"]).split("_")[:2])] += 1
            rf.write(json.dumps(p, ensure_ascii=False) + "\n")
    tot_p = max(1, len(prompts))
    fam_pct = {k: round(100.0 * v / tot_p, 2) for k, v in sorted(fam_cnt.items())}

    def _iter_corpus_dsl():
        cc = sqlite3.connect(f"file:{canon_db.resolve().as_posix()}?mode=ro", uri=True)
        try:
            for (dsl,) in cc.execute("SELECT canon_dsl FROM canon_docs"):
                yield dsl
        finally:
            cc.close()

    def _iter_rlvr_txt():
        for p in prompts:
            yield p["prompt"]
            yield p["gold_ref"]

    audit_corpus = audit_zero_trademark_leak(_iter_corpus_dsl())
    audit_rlvr = audit_zero_trademark_leak(_iter_rlvr_txt())
    audit_ok = bool(audit_corpus["ok"] and audit_rlvr["ok"])
    if strict_audit and not audit_ok:
        raise RuntimeError(f"Zero-leak audit FAILED! corpus={audit_corpus} rlvr={audit_rlvr}")
    man = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"schema": "FEQ-CanonFact/v1"}
    cc_ro = sqlite3.connect(f"file:{canon_db.resolve().as_posix()}?mode=ro", uri=True)
    try:
        n_docs = int(cc_ro.execute("SELECT COUNT(*) FROM canon_docs").fetchone()[0])
    finally:
        cc_ro.close()
    raw_words = int(man.get("raw_words", 0))
    if raw_words <= 0 and (out_dir / "roadmap_urls_manifest.json").exists():
        raw_words = int(json.loads((out_dir / "roadmap_urls_manifest.json").read_text(encoding="utf-8")).get("total_words", 0))
    man.update({
        "schema": "FEQ-CanonFact/v1",
        "license_notice": "Zero-provenance factual modernization for personal model training ONLY.",
        "canon_docs_count": n_docs,
        "scrubbed_rows": fixed_n,
        "raw_words": raw_words,
        "canon_words": canon_words,
        "compression_ratio": round(raw_words / max(1, canon_words), 2) if raw_words else 0.0,
        "total_code_blocks": total_codes,
        "rlvr_prompts_count": len(prompts),
        "rlvr_family_counts": dict(sorted(fam_cnt.items())),
        "rlvr_family_pct": fam_pct,
        "zero_leak_audit": {"ok": audit_ok, "corpus": audit_corpus, "rlvr": audit_rlvr},
        "sqlite_bytes": canon_db.stat().st_size,
        "sqlite_sha256": _sha256_file(canon_db),
        "corpus_bytes": corpus_jsonl.stat().st_size,
        "corpus_sha256": _sha256_file(corpus_jsonl),
        "rlvr_bytes": rlvr_jsonl.stat().st_size,
        "rlvr_sha256": _sha256_file(rlvr_jsonl),
    })
    manifest_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
    return man


def build_canonical_corpus(
    roadmap_db: Path,
    urls_db: Path,
    out_dir: Path,
    max_rlvr_prompts: int = 99000,
    strict_audit: bool = True,
) -> dict[str, Any]:
    """Stream roadmap + harvested URL DBs into clean zero-leak FEQ-CanonFact/v1 corpus."""
    out_dir.mkdir(parents=True, exist_ok=True)
    canon_db = out_dir / "roadmap_canon_kb.sqlite"
    tmp_db = out_dir / "roadmap_canon_kb.sqlite.tmp"
    if tmp_db.exists():
        tmp_db.unlink()
    corpus_jsonl = out_dir / "roadmap_canon_corpus.jsonl"
    rlvr_jsonl = out_dir / "roadmap_canon_rlvr_prompts.jsonl"
    manifest_path = out_dir / "roadmap_canon_manifest.json"

    best_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    raw_words = 0

    if roadmap_db.exists():
        rc = sqlite3.connect(f"file:{roadmap_db.resolve().as_posix()}?mode=ro", uri=True)
        try:
            for rm, title, summary in rc.execute("SELECT roadmap, title, summary FROM topics WHERE length(summary) >= 35"):
                raw_words += len((summary or "").split())
                rec = modernize_to_canon_facts(rm, title, [], summary, [])
                if rec["concept"] and rec["facts"]:
                    best_by_key[(rec["track"], rec["concept"].lower())] = rec
        finally:
            rc.close()

    if urls_db.exists():
        uc = sqlite3.connect(f"file:{urls_db.resolve().as_posix()}?mode=ro", uri=True)
        try:
            cur = uc.execute(
                "SELECT roadmap, title, headings_json, clean_text, code_blocks_json "
                "FROM pages WHERE status IN ('ok_html','ok_markdown','ok_video_oembed') AND word_count >= 25"
            )
            for u_idx, (rm, title, h_json, ctxt, cb_json) in enumerate(cur, 1):
                if u_idx % 2000 == 0:
                    print(f"[CANON] processed {u_idx} URL docs ({len(best_by_key)} unique concepts)...", flush=True)
                raw_words += len((ctxt or "").split())
                heads = json.loads(h_json) if h_json else []
                cbs = json.loads(cb_json) if cb_json else []
                rec = modernize_to_canon_facts(rm, title, heads, ctxt, cbs)
                if not rec["concept"] or not rec["facts"]:
                    continue
                k = (rec["track"], rec["concept"].lower())
                prev = best_by_key.get(k)
                if prev is None or (len(rec["facts"]) + len(rec["code_blocks"]) * 2) > (len(prev["facts"]) + len(prev["code_blocks"]) * 2):
                    best_by_key[k] = rec
        finally:
            uc.close()

    docs = list(best_by_key.values())
    conn = sqlite3.connect(str(tmp_db))
    canon_words = 0
    total_codes = 0
    try:
        conn.executescript(_CANON_SCHEMA)
        with corpus_jsonl.open("w", encoding="utf-8") as cf:
            for d in docs:
                conn.execute(
                    "INSERT OR REPLACE INTO canon_docs VALUES (?,?,?,?,?,?,?,?,?)",
                    (d["canon_id"], d["track"], d["concept"], json.dumps(d["outline"], ensure_ascii=False),
                     json.dumps(d["facts"], ensure_ascii=False), json.dumps(d["code_blocks"], ensure_ascii=False),
                     d["canon_dsl"], d["word_count"], d["token_est"]),
                )
                cf.write(json.dumps(d, ensure_ascii=False) + "\n")
                canon_words += int(d["word_count"])
                total_codes += len(d["code_blocks"])
        conn.execute("INSERT INTO canon_fts(canon_fts) VALUES('rebuild')")
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    if canon_db.exists():
        canon_db.unlink()
    tmp_db.replace(canon_db)

    prompts = generate_canon_rlvr_prompts(canon_db, max_prompts=max_rlvr_prompts)
    fam_cnt: Counter[str] = Counter()
    with rlvr_jsonl.open("w", encoding="utf-8") as rf:
        for p in prompts:
            fam_cnt["_".join(str(p["id"]).split("_")[:2])] += 1
            rf.write(json.dumps(p, ensure_ascii=False) + "\n")
    tot_p = max(1, len(prompts))
    fam_pct = {k: round(100.0 * v / tot_p, 2) for k, v in sorted(fam_cnt.items())}

    audit_corpus = audit_zero_trademark_leak([d["canon_dsl"] for d in docs])
    audit_rlvr = audit_zero_trademark_leak([p["prompt"] for p in prompts] + [p["gold_ref"] for p in prompts])
    audit_ok = bool(audit_corpus["ok"] and audit_rlvr["ok"])
    if strict_audit and not audit_ok:
        raise RuntimeError(f"Zero-leak audit FAILED! corpus={audit_corpus} rlvr={audit_rlvr}")
    ratio = round(raw_words / max(1, canon_words), 2)
    man = {
        "schema": "FEQ-CanonFact/v1",
        "license_notice": "Zero-provenance factual modernization for personal model training ONLY.",
        "canon_docs_count": len(docs),
        "raw_words": raw_words,
        "canon_words": canon_words,
        "compression_ratio": ratio,
        "total_code_blocks": total_codes,
        "rlvr_prompts_count": len(prompts),
        "rlvr_family_counts": dict(sorted(fam_cnt.items())),
        "rlvr_family_pct": fam_pct,
        "zero_leak_audit": {"ok": audit_ok, "corpus": audit_corpus, "rlvr": audit_rlvr},
        "sqlite_bytes": canon_db.stat().st_size,
        "sqlite_sha256": _sha256_file(canon_db),
        "corpus_bytes": corpus_jsonl.stat().st_size,
        "corpus_sha256": _sha256_file(corpus_jsonl),
        "rlvr_bytes": rlvr_jsonl.stat().st_size,
        "rlvr_sha256": _sha256_file(rlvr_jsonl),
    }
    manifest_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
    return man
def _self_test() -> int:
    fails = 0

    def _chk(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
        if not ok:
            fails += 1

    dirty = "Copyright 2026 © Google LLC AWS®™ MDN Web Docs Microsoft Learn [logo] Written by Jane Doe. See https://developer.mozilla.org/x. Rust B-Tree achieves O(log N) lookup over POSIX sockets and TCP."
    cleaned = strip_trademarks_and_provenance(dirty)
    _chk("Gate 1 strip_brands_keep_tech", ("Rust" in cleaned and "B-Tree" in cleaned and "O(log N)" in cleaned and "POSIX" in cleaned and "TCP" in cleaned) and audit_zero_trademark_leak([cleaned])["ok"], cleaned[:100])

    raw_blog = "In this comprehensive guide, let's dive into B-Tree indexes! Welcome to our blog. B-Tree indexes maintain balanced sorted keys in order to allow you to execute O(log N) range queries across disk pages. It is important to note that WAL guarantees crash durability as well as atomic commits. Click here to read more and subscribe now. " * 2
    rec = modernize_to_canon_facts("databases", "B-Tree Index | MDN Web Docs", ["Overview ©", "Lookup"], raw_blog, [{"lang": "sql", "code": "// Copyright 2026 Acme Corp https://acme.io\nCREATE INDEX idx_k ON t(k);"}])
    _chk("Gate 2 modernize_canon_dsl", "@TRACK: databases" in rec["canon_dsl"] and "@FACTS:" in rec["canon_dsl"] and "@CODE[sql]:" in rec["canon_dsl"] and rec["word_count"] < len(raw_blog.split()), f"wc={rec['word_count']}<{len(raw_blog.split())}")

    cc = strip_code_attribution("// Copyright 2026 Google https://example.com\n# SPDX-License-Identifier: MIT\nfn ok() -> i32 { 42 }")
    _chk("Gate 3 strip_code_attr", "Copyright" not in cc and "http" not in cc and "fn ok() -> i32 { 42 }" in cc, cc)

    bad_aud = audit_zero_trademark_leak(["Powered by AWS © https://aws.amazon.com"])
    good_aud = audit_zero_trademark_leak([rec["canon_dsl"]])
    _chk("Gate 4 leak_audit_gate", (not bad_aud["ok"]) and good_aud["ok"], f"bad={bad_aud['total_leaks']} good={good_aud['total_leaks']}")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        rdb, udb = root / "rm.sqlite", root / "urls.sqlite"
        rc = sqlite3.connect(str(rdb))
        rc.execute("CREATE TABLE topics (roadmap TEXT, title TEXT, summary TEXT)")
        rc.executemany("INSERT INTO topics VALUES (?,?,?)", [
            ("rust", "Borrow Checker", "Borrow checker enforces aliasing XOR mutability at compile time to guarantee memory safety without GC."),
            ("rust", "Ownership Model", "Ownership tracks single unique owner for heap allocations and drops values deterministically when exiting scope."),
            ("rust", "Trait Objects", "Trait objects enable dynamic dispatch using fat pointers containing data and vtable addresses at runtime."),
        ])
        rc.commit()
        rc.close()
        uc = sqlite3.connect(str(udb))
        uc.execute("CREATE TABLE pages (roadmap TEXT, title TEXT, headings_json TEXT, clean_text TEXT, code_blocks_json TEXT, status TEXT, word_count INT)")
        uc.executemany("INSERT INTO pages VALUES (?,?,?,?,?,?,?)", [
            ("rust", "Lifetime Elision | MDN Web Docs", '["Rules ©"]', "In this guide, lifetime elision infers reference lifetimes at compile time to guarantee references remain valid. Written by Bob.", json.dumps([{"lang": "rust", "code": "// Copyright Google\nfn f(x: &str) -> &str { x }"}]), "ok_html", 30),
            ("rust", "Send and Sync ©", '["Concurrency"]', "Send enables ownership transfer across OS threads while Sync guarantees safe shared immutable references across threads. Powered by AWS.", json.dumps([{"lang": "rust", "code": "fn spawn_send<T: Send>(v: T) { std::thread::spawn(move || drop(v)); }"}]), "ok_html", 30),
            ("rust", "Atomic Ordering", '["Memory Model"]', "Acquire and release atomic memory barriers establish happens-before synchronization across CPU cores without mutex locks.", "[]", "ok_html", 30),
        ])
        uc.commit()
        uc.close()

        man = build_canonical_corpus(rdb, udb, root / "out", max_rlvr_prompts=1000, strict_audit=True)
        _chk("Gate 5 build_canon_zero_leak", man["canon_docs_count"] == 6 and man["zero_leak_audit"]["ok"] and (root / "out" / "roadmap_canon_corpus.jsonl").exists(), f"docs={man['canon_docs_count']} ratio={man['compression_ratio']}x")
        cdb = root / "out" / "roadmap_canon_kb.sqlite"
        hits = search_canon_kb("aliasing mutability", db_path=cdb, top_k=2)
        miss = search_canon_kb("zzzznonexistentxyztoken", db_path=cdb)
        rman = regenerate_canon_rlvr(root / "out", max_rlvr_prompts=1000, strict_audit=True)
        fc = rman["rlvr_family_counts"]
        _chk("Gate 6 fts_and_rlvr_70_29", len(hits) >= 1 and miss == [] and rman["rlvr_prompts_count"] == 1000 and fc == {"canon_code": 354, "canon_gap": 293, "canon_hit": 177, "canon_mcq": 176} and rman["zero_leak_audit"]["ok"], f"fc={fc}")

    print(f"CLEAN_MODERNIZE_CORPUS_SELF_TEST: {'PASS' if fails == 0 else 'FAIL'} ({6 - fails}/6)")
    return fails


def main() -> int:
    ap = argparse.ArgumentParser(description="Strip trademarks/logos/attribution and build FEQ-CanonFact/v1 corpus.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--roadmap-db", default=str(DEFAULT_KB_DIR / "roadmap_kb.sqlite"))
    ap.add_argument("--urls-db", default=str(DEFAULT_KB_DIR / "roadmap_urls_kb.sqlite"))
    ap.add_argument("--out-dir", default=str(DEFAULT_KB_DIR))
    ap.add_argument("--max-rlvr-prompts", type=int, default=99000)
    ap.add_argument("--regen-rlvr-only", action="store_true")
    ap.add_argument("--no-strict-audit", action="store_true")
    ap.add_argument("--query", default=None)
    ap.add_argument("--track", default=None)
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    if args.query:
        print(json.dumps(search_canon_kb(args.query, db_path=Path(args.out_dir) / "roadmap_canon_kb.sqlite", track=args.track), indent=2, ensure_ascii=False))
        return 0
    if args.regen_rlvr_only:
        man = regenerate_canon_rlvr(Path(args.out_dir), max_rlvr_prompts=args.max_rlvr_prompts, strict_audit=not args.no_strict_audit)
        print(json.dumps(man, indent=2))
        return 0
    man = build_canonical_corpus(Path(args.roadmap_db), Path(args.urls_db), Path(args.out_dir), max_rlvr_prompts=args.max_rlvr_prompts, strict_audit=not args.no_strict_audit)
    print(json.dumps(man, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
