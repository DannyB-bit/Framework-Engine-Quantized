#!/usr/bin/env python3
"""Personal-Use Full 21,646-URL Technical Docs Harvester & RLVR Corpus Builder.

COPYRIGHT & COMPLIANCE NOTICE:
  Harvested web prose and roadmap.sh metadata are for PERSONAL offline study/training
  ONLY — NEVER commit or redistribute roadmap_urls_kb.sqlite / corpus JSONL in public
  git repos or public Hugging Face datasets. Store strictly in ~/.cache/feq_roadmap_kb/
  or private Google Drive (FEQ_Personal_KB/).

SAFETY & ANTI-BOT INVARIANTS:
  - Fail-closed skip paywalls, login walls, binary streams, HTTP 401/403/429/451,
    and WAF/CAPTCHA challenges — ZERO anti-bot or paywall bypassing.
  - Pure Python stdlib (low RAM for 6 GB local workstation — Rule 13).
  - Bounded streaming reads (256 KiB cap), <= 2 concurrent requests per host,
    and checkpointed SQLite WAL writes every 50 rows for seamless resumption.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.server
import json
import os
import random
import re
import socket
import sqlite3
import ssl
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

DEFAULT_KB_DIR = Path.home() / ".cache" / "feq_roadmap_kb"
USER_AGENT = "FEQ-Personal-Study-Archiver/1.0 (+local-offline-rag; polite-crawl)"
MAX_READ_BYTES = 262_144
MAX_CLEAN_TEXT = 12_000
MAX_CODE_BLOCKS = 8
MAX_CODE_TOTAL = 6_000
MAX_HEADINGS = 24
MAX_KEY_FACTS = 6

VIDEO_HOSTS = frozenset({
    "youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be",
    "vimeo.com", "twitch.tv", "www.twitch.tv", "bilibili.com", "www.bilibili.com",
})
PAYWALL_HOSTS = frozenset({
    "medium.com", "towardsdatascience.com", "udemy.com", "www.udemy.com",
    "coursera.org", "www.coursera.org", "oreilly.com", "www.oreilly.com",
    "linkedin.com", "www.linkedin.com", "x.com", "twitter.com", "mobile.twitter.com",
    "leetcode.com", "pluralsight.com", "www.pluralsight.com", "educative.io",
    "www.educative.io", "frontendmasters.com", "egghead.io", "codecademy.com",
    "www.codecademy.com", "datacamp.com", "www.datacamp.com", "amazon.com",
    "www.amazon.com", "amzn.to",
})
BINARY_EXTS = (
    ".pdf", ".zip", ".tar", ".gz", ".tgz", ".png", ".jpg", ".jpeg", ".gif",
    ".webp", ".svg", ".mp4", ".mp3", ".wav", ".mov", ".exe", ".dmg", ".apk", ".iso",
)
RAW_TEXT_EXTS = (
    ".md", ".txt", ".rst", ".py", ".rs", ".cpp", ".cc", ".c", ".h", ".hpp",
    ".js", ".ts", ".sql", ".go", ".zig",
)
WAF_MARKERS = (
    "cf-browser-verification",
    "just a moment...",
    "attention required! | cloudflare",
    "verify you are human",
    "enable javascript and cookies",
    "g-recaptcha",
    "hcaptcha",
    "perimeterx",
    "datadome",
)
OK_STATUSES = ("ok_html", "ok_markdown", "ok_video_oembed")
_IGNORE_TAGS = frozenset({
    "script", "style", "nav", "header", "footer", "aside",
    "form", "svg", "noscript", "template", "iframe",
})
_BLOCK_TAGS = frozenset({
    "p", "div", "section", "article", "main", "li", "tr", "br",
    "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "dd", "dt",
})
_WS_RE = re.compile(r"\s+")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_NON_WORD_RE = re.compile(r"[^a-zA-Z0-9]+")
_LANG_CLS_RE = re.compile(r"(?:language|lang)-([a-zA-Z0-9_+#-]+)")
_TITLE_SUFFIX_RE = re.compile(
    r"\s*(?:\||—|–|\s-\s)\s*(?:MDN(?: Web Docs)?|Microsoft Learn|Wikipedia|"
    r"AWS Documentation|Google Cloud|GitHub|freeCodeCamp|W3Schools|Baeldung|"
    r"DigitalOcean|GeeksforGeeks|TutorialsPoint|Redis|PostgreSQL|Cloudflare|"
    r"Apple Developer|Android Developers|Kotlin|Angular|Next\.js|Laravel|Django).*$",
    re.I,
)
_MD_HEAD_RE = re.compile(r"^#{1,3}\s+(.+?)\s*$", re.M)
_MD_CODE_RE = re.compile(r"```([a-zA-Z0-9_+#-]*)\n(.*?)```", re.S)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def classify_url(url: str, kind: str = "") -> tuple[str, str]:
    """Classify URL into (host, tier) deterministically without network calls."""
    u = urllib.parse.urlparse((url or "").strip())
    host = (u.netloc or "").lower().split(":")[0]
    path = (u.path or "").lower()
    if u.scheme not in ("http", "https") or not host:
        return host, "invalid"
    if host in VIDEO_HOSTS or (kind or "").lower() == "video":
        return host, "video"
    if host in PAYWALL_HOSTS or host.endswith(".medium.com"):
        return host, "paywall"
    if any(path.endswith(ext) for ext in BINARY_EXTS):
        return host, "binary"
    if (kind or "").lower() == "official":
        return host, "tier1_official"
    if (kind or "").lower() == "opensource" or host == "github.com":
        return host, "tier2_opensource_github"
    return host, "tier3_open_article_doc"


def github_raw_candidate(url: str) -> str | None:
    """Return raw.githubusercontent.com URL for repo root README or text /blob/ files."""
    u = urllib.parse.urlparse((url or "").strip())
    if (u.netloc or "").lower().split(":")[0] != "github.com":
        return None
    parts = [p for p in (u.path or "").strip("/").split("/") if p]
    if len(parts) == 2 and parts[0] not in ("orgs", "topics", "features", "explore"):
        owner, repo = parts[0], parts[1].removesuffix(".git")
        return f"https://raw.githubusercontent.com/{owner}/{repo}/HEAD/README.md"
    if len(parts) >= 5 and parts[2] == "blob":
        rel = "/".join(parts[4:])
        if rel.lower().endswith(RAW_TEXT_EXTS):
            return f"https://raw.githubusercontent.com/{parts[0]}/{parts[1]}/{parts[3]}/{rel}"
    return None
def detect_waf_or_captcha(raw_html: str, title: str = "") -> bool:
    """Detect Cloudflare/CAPTCHA/bot-gate pages in first 16 KB + title (zero bypass)."""
    head = (raw_html or "")[:16_384].lower()
    tlow = (title or "").lower()
    return any(m in head or m in tlow for m in WAF_MARKERS)


def clean_canonical_title(raw_title: str, fallback: str = "") -> str:
    """Trim noisy site suffixes so RLVR \\boxed{...} targets stay clean and canonical."""
    t = _WS_RE.sub(" ", (raw_title or "").strip())
    t = _TITLE_SUFFIX_RE.sub("", t).strip(" |-–—:")
    if len(t) < 2:
        t = _WS_RE.sub(" ", (fallback or "").strip())
    if len(t) > 90:
        t = t[:90].rsplit(" ", 1)[0].strip()
    return t


def extract_key_facts(text: str, limit: int = MAX_KEY_FACTS) -> list[str]:
    """Select up to `limit` clean technical sentences (60..320 chars)."""
    facts: list[str] = []
    seen: set[str] = set()
    for sent in _SENT_RE.split(_WS_RE.sub(" ", text or "")):
        s = sent.strip()
        if not (60 <= len(s) <= 320):
            continue
        low = s.lower()
        if any(bad in low for bad in ("cookie", "privacy policy", "subscribe", "all rights reserved", "sign in")):
            continue
        key = low[:64]
        if key not in seen:
            seen.add(key)
            facts.append(s)
            if len(facts) >= limit:
                break
    return facts


class StdlibHTMLDocExtractor(HTMLParser):
    """Low-RAM stdlib HTML extractor: title, headings, prose, code blocks."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._ignore_depth = 0
        self._in_title = False
        self._heading_tag = ""
        self._pre_depth = 0
        self._code_lang = ""
        self._code_buf: list[str] = []
        self._title_buf: list[str] = []
        self._head_buf: list[str] = []
        self._text_buf: list[str] = []
        self._text_len = 0
        self._code_total = 0
        self.headings: list[str] = []
        self._seen_heads: set[str] = set()
        self.code_blocks: list[dict[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _IGNORE_TAGS:
            self._ignore_depth += 1
            return
        if self._ignore_depth > 0:
            return
        if t == "title":
            self._in_title = True
        elif t in ("h1", "h2", "h3"):
            self._heading_tag = t
            self._head_buf = []
        elif t == "pre":
            self._pre_depth += 1
            self._code_buf = []
            self._code_lang = ""
        elif t == "code" and self._pre_depth > 0:
            for k, v in attrs:
                if k == "class" and v:
                    m = _LANG_CLS_RE.search(v)
                    if m:
                        self._code_lang = m.group(1).lower()
        elif t in _BLOCK_TAGS:
            self._text_buf.append(" ")
    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _IGNORE_TAGS:
            self._ignore_depth = max(0, self._ignore_depth - 1)
            return
        if self._ignore_depth > 0:
            return
        if t == "title":
            self._in_title = False
        elif t in ("h1", "h2", "h3") and self._heading_tag == t:
            ht = _WS_RE.sub(" ", "".join(self._head_buf)).strip()
            if ht and ht.lower() not in self._seen_heads and len(self.headings) < MAX_HEADINGS:
                self._seen_heads.add(ht.lower())
                self.headings.append(ht[:160])
            self._heading_tag = ""
        elif t == "pre" and self._pre_depth > 0:
            self._pre_depth -= 1
            code = "".join(self._code_buf).strip()
            if len(code) >= 24 and len(self.code_blocks) < MAX_CODE_BLOCKS and self._code_total < MAX_CODE_TOTAL:
                snip = code[: min(1200, MAX_CODE_TOTAL - self._code_total)]
                self.code_blocks.append({"lang": self._code_lang or "text", "code": snip})
                self._code_total += len(snip)
            self._code_buf = []
        elif t in _BLOCK_TAGS:
            self._text_buf.append(" ")

    def handle_data(self, data: str) -> None:
        if self._ignore_depth > 0 or not data:
            return
        if self._in_title:
            self._title_buf.append(data)
            return
        if self._pre_depth > 0:
            self._code_buf.append(data)
            return
        if self._heading_tag:
            self._head_buf.append(data)
        if self._text_len < MAX_CLEAN_TEXT + 1024:
            self._text_buf.append(data)
            self._text_len += len(data)

    def finalize(self, fallback_title: str = "") -> dict[str, Any]:
        raw_t = "".join(self._title_buf).strip() or (self.headings[0] if self.headings else "")
        title = clean_canonical_title(raw_t, fallback_title)
        text = _WS_RE.sub(" ", "".join(self._text_buf)).strip()[:MAX_CLEAN_TEXT]
        return {
            "title": title,
            "raw_title": raw_t,
            "headings": self.headings,
            "clean_text": text,
            "code_blocks": self.code_blocks,
            "key_facts": extract_key_facts(text),
        }


def extract_html_doc(raw_html: str, fallback_title: str = "") -> dict[str, Any]:
    parser = StdlibHTMLDocExtractor()
    parser.feed(raw_html or "")
    parser.close()
    return parser.finalize(fallback_title)


def extract_markdown_doc(raw_md: str, fallback_title: str = "") -> dict[str, Any]:
    heads = [m.strip()[:160] for m in _MD_HEAD_RE.findall(raw_md or "")[:MAX_HEADINGS]]
    codes: list[dict[str, str]] = []
    tot_c = 0
    for lang, body in _MD_CODE_RE.findall(raw_md or ""):
        cb = body.strip()
        if len(cb) >= 24 and len(codes) < MAX_CODE_BLOCKS and tot_c < MAX_CODE_TOTAL:
            snip = cb[: min(1200, MAX_CODE_TOTAL - tot_c)]
            codes.append({"lang": (lang or "text").lower(), "code": snip})
            tot_c += len(snip)
    stripped = _MD_CODE_RE.sub(" ", raw_md or "")
    stripped = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", stripped)
    stripped = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", stripped)
    clean = _WS_RE.sub(" ", stripped).strip()[:MAX_CLEAN_TEXT]
    title = clean_canonical_title(heads[0] if heads else "", fallback_title)
    return {
        "title": title, "raw_title": heads[0] if heads else "",
        "headings": heads, "clean_text": clean,
        "code_blocks": codes, "key_facts": extract_key_facts(clean),
    }
class HostLimiter:
    """Thread-safe per-host semaphore (<=2 concurrent) + consecutive-block breaker."""

    def __init__(self, max_per_host: int = 2, block_threshold: int = 5) -> None:
        self._max = max(1, int(max_per_host))
        self._thresh = max(1, int(block_threshold))
        self._lock = threading.Lock()
        self._sems: dict[str, threading.Semaphore] = {}
        self._blocks: Counter[str] = Counter()

    def semaphore(self, host: str) -> threading.Semaphore:
        with self._lock:
            sem = self._sems.get(host)
            if sem is None:
                sem = threading.Semaphore(self._max)
                self._sems[host] = sem
            return sem

    def is_blocked(self, host: str) -> bool:
        with self._lock:
            return self._blocks[host] >= self._thresh

    def record_block(self, host: str) -> None:
        with self._lock:
            self._blocks[host] += 1

    def record_ok(self, host: str) -> None:
        with self._lock:
            if self._blocks[host] > 0:
                self._blocks[host] = 0


def _http_get_bounded(url: str, timeout: float = 7.0, max_bytes: int = MAX_READ_BYTES) -> tuple[int, str, str, bytes]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,text/plain,text/markdown,application/json;q=0.8,*/*;q=0.2",
            "Accept-Language": "en-US,en;q=0.9",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        code = int(getattr(resp, "status", 200) or 200)
        ctype = str(resp.headers.get("Content-Type", "") or "").lower()
        final_url = str(resp.geturl() or url)
        data = resp.read(max_bytes)
        return code, ctype, final_url, data


def _make_row(
    item: tuple[str, str, str, str, str, str],
    host: str,
    tier: str,
    status: str,
    http_code: int = 0,
    final_url: str = "",
    title: str = "",
    headings: list[str] | None = None,
    clean_text: str = "",
    code_blocks: list[dict[str, str]] | None = None,
    key_facts: list[str] | None = None,
) -> tuple[Any, ...]:
    url, kind, roadmap, label, topic_title, _summary = item
    txt = (clean_text or "")[:MAX_CLEAN_TEXT]
    wc = len(txt.split()) if txt else 0
    sha = hashlib.sha256(txt.encode("utf-8", errors="ignore")).hexdigest() if txt else ""
    return (
        url, host, tier, roadmap, topic_title, kind, label, status,
        int(http_code), final_url or url, title or clean_canonical_title(label, topic_title),
        json.dumps(headings or [], ensure_ascii=False), txt,
        json.dumps(code_blocks or [], ensure_ascii=False),
        json.dumps(key_facts or [], ensure_ascii=False),
        wc, sha, round(time.time(), 3),
    )
def fetch_one_url(
    item: tuple[str, str, str, str, str, str],
    limiter: HostLimiter,
    timeout: float = 7.0,
) -> tuple[Any, ...]:
    """Fetch and extract a single URL with strict anti-bot/paywall fail-closed rules."""
    url, kind, roadmap, label, topic_title, summary = item
    host, tier = classify_url(url, kind)
    if tier == "invalid":
        return _make_row(item, host, tier, "invalid_url")
    if tier == "paywall":
        return _make_row(item, host, tier, "skipped_paywall")
    if tier == "binary":
        return _make_row(item, host, tier, "skipped_binary")

    if tier == "video":
        yt_host = host in ("youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be")
        fallback_txt = f"Video resource: {label}. Roadmap topic: {topic_title} ({roadmap}). {summary[:400]}".strip()
        if yt_host and not limiter.is_blocked("youtube_oembed"):
            oembed = f"https://www.youtube.com/oembed?url={urllib.parse.quote(url, safe='')}&format=json"
            with limiter.semaphore("youtube_oembed"):
                try:
                    code, _ct, f_url, raw = _http_get_bounded(oembed, timeout=min(5.0, timeout), max_bytes=32_768)
                    info = json.loads(raw.decode("utf-8", errors="replace"))
                    vt = clean_canonical_title(str(info.get("title", "")), label or topic_title)
                    author = str(info.get("author_name", "")).strip()
                    txt = f"Video: {vt}" + (f" by {author}" if author else "") + f". Roadmap topic: {topic_title}. {summary[:400]}"
                    limiter.record_ok("youtube_oembed")
                    return _make_row(item, host, tier, "ok_video_oembed", code, f_url, vt, [], txt, [], [])
                except urllib.error.HTTPError as exc:
                    if exc.code in (401, 403, 429, 451):
                        limiter.record_block("youtube_oembed")
                except (urllib.error.URLError, TimeoutError, socket.timeout, ssl.SSLError, ValueError, OSError):
                    pass
        return _make_row(item, host, tier, "video_meta_fallback", 0, url, clean_canonical_title(label, topic_title), [], fallback_txt)

    if limiter.is_blocked(host):
        return _make_row(item, host, tier, "host_rate_limited")

    candidates: list[tuple[str, bool]] = []
    raw_cand = github_raw_candidate(url)
    if raw_cand:
        candidates.append((raw_cand, True))
    candidates.append((url, False))

    last_status, last_code = "timeout_or_dns", 0
    with limiter.semaphore(host):
        for cand_url, is_md in candidates:
            try:
                code, ctype, final_url, raw = _http_get_bounded(cand_url, timeout=timeout)
            except urllib.error.HTTPError as exc:
                last_code = int(exc.code)
                if exc.code in (401, 403, 429, 451):
                    limiter.record_block(host)
                    return _make_row(item, host, tier, "blocked_waf_or_captcha", last_code, cand_url)
                last_status = "http_error"
                continue
            except (urllib.error.URLError, TimeoutError, socket.timeout, ssl.SSLError, OSError, ValueError):
                last_status = "timeout_or_dns"
                continue

            if not any(t in ctype for t in ("text/html", "text/plain", "text/markdown", "application/json", "application/xml")):
                if ctype:
                    return _make_row(item, host, tier, "skipped_non_text", code, final_url)
            text = raw.decode("utf-8", errors="replace")
            if is_md and "text/html" not in ctype:
                doc = extract_markdown_doc(text, label or topic_title)
                limiter.record_ok(host)
                return _make_row(item, host, tier, "ok_markdown", code, final_url, doc["title"], doc["headings"], doc["clean_text"], doc["code_blocks"], doc["key_facts"])
            if detect_waf_or_captcha(text, ""):
                limiter.record_block(host)
                return _make_row(item, host, tier, "blocked_waf_or_captcha", code, final_url)
            doc = extract_html_doc(text, label or topic_title)
            if detect_waf_or_captcha(text, doc.get("raw_title", "")):
                limiter.record_block(host)
                return _make_row(item, host, tier, "blocked_waf_or_captcha", code, final_url)
            limiter.record_ok(host)
            return _make_row(item, host, tier, "ok_html", code, final_url, doc["title"], doc["headings"], doc["clean_text"], doc["code_blocks"], doc["key_facts"])
    return _make_row(item, host, tier, last_status, last_code)
_SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA cache_size=-8000;
PRAGMA temp_store=FILE;
CREATE TABLE IF NOT EXISTS pages (
    url TEXT PRIMARY KEY,
    host TEXT NOT NULL,
    tier TEXT NOT NULL,
    roadmap TEXT NOT NULL,
    topic_title TEXT NOT NULL,
    kind TEXT NOT NULL,
    label TEXT NOT NULL,
    status TEXT NOT NULL,
    http_code INTEGER NOT NULL,
    final_url TEXT NOT NULL,
    title TEXT NOT NULL,
    headings_json TEXT NOT NULL,
    clean_text TEXT NOT NULL,
    code_blocks_json TEXT NOT NULL,
    key_facts_json TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    content_sha256 TEXT NOT NULL,
    fetched_at REAL NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS pages_fts USING fts5(
    roadmap, host, topic_title, title, clean_text,
    content='pages', content_rowid='rowid', tokenize='porter unicode61'
);
CREATE INDEX IF NOT EXISTS idx_pages_status ON pages(status);
CREATE INDEX IF NOT EXISTS idx_pages_roadmap ON pages(roadmap);
CREATE INDEX IF NOT EXISTS idx_pages_host ON pages(host);
"""

_TIER_ORDER = (
    "tier1_official",
    "tier2_opensource_github",
    "tier3_open_article_doc",
    "video",
    "paywall",
    "binary",
    "invalid",
)


def _interleave_by_host(items: list[tuple[str, str, str, str, str, str]]) -> list[tuple[str, str, str, str, str, str]]:
    """Order by tier priority and round-robin hosts inside each tier."""
    buckets: dict[str, dict[str, list[tuple[str, str, str, str, str, str]]]] = {t: defaultdict(list) for t in _TIER_ORDER}
    for it in items:
        h, t = classify_url(it[0], it[1])
        buckets.setdefault(t, defaultdict(list))[h].append(it)
    ordered: list[tuple[str, str, str, str, str, str]] = []
    for t in _TIER_ORDER:
        by_h = buckets.get(t, {})
        queues = list(by_h.values())
        idx = 0
        while queues:
            next_q = []
            for q in queues:
                if idx < len(q):
                    ordered.append(q[idx])
                    if idx + 1 < len(q):
                        next_q.append(q)
            queues = next_q
            idx += 1
    return ordered
def harvest_all_urls(
    source_db: Path,
    out_dir: Path,
    workers: int = 16,
    timeout: float = 7.0,
    limit: int | None = None,
    retry_errors: bool = False,
) -> dict[str, Any]:
    """Resumable bounded-RAM crawler turning all unique URLs into SQLite FTS5 + corpus."""
    if not source_db.exists():
        raise FileNotFoundError(f"Missing source roadmap DB: {source_db}")
    out_dir.mkdir(parents=True, exist_ok=True)
    dest_db = out_dir / "roadmap_urls_kb.sqlite"

    sconn = sqlite3.connect(f"file:{source_db.resolve().as_posix()}?mode=ro", uri=True)
    try:
        all_items = sconn.execute(
            "SELECT r.url, MIN(r.kind), MIN(r.roadmap), MIN(r.label), MIN(t.title), MIN(t.summary) "
            "FROM resources r JOIN topics t ON r.topic_id = t.id GROUP BY r.url"
        ).fetchall()
    finally:
        sconn.close()

    ordered = _interleave_by_host(all_items)
    dconn = sqlite3.connect(str(dest_db))
    try:
        dconn.executescript(_SCHEMA_SQL)
        if retry_errors:
            dconn.execute("DELETE FROM pages WHERE status IN ('timeout_or_dns', 'http_error')")
            dconn.commit()
        done_urls = {r[0] for r in dconn.execute("SELECT url FROM pages").fetchall()}
        todo = [it for it in ordered if it[0] not in done_urls]
        if limit is not None:
            todo = todo[: int(limit)]

        total_target = len(all_items)
        print(f"[HARVEST] target={total_target} already_done={len(done_urls)} todo={len(todo)} workers={workers}", flush=True)
        limiter = HostLimiter(max_per_host=2, block_threshold=5)
        counts: Counter[str] = Counter()
        t0 = time.time()
        inserted = 0
        pending_rows: list[tuple[Any, ...]] = []
        insert_sql = (
            "INSERT OR REPLACE INTO pages ("
            "url,host,tier,roadmap,topic_title,kind,label,status,http_code,final_url,"
            "title,headings_json,clean_text,code_blocks_json,key_facts_json,word_count,content_sha256,fetched_at"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
        )

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            for off in range(0, len(todo), 200):
                chunk = todo[off : off + 200]
                futs = [ex.submit(fetch_one_url, it, limiter, timeout) for it in chunk]
                for fut in concurrent.futures.as_completed(futs):
                    row = fut.result()
                    pending_rows.append(row)
                    counts[row[7]] += 1
                    inserted += 1
                    if len(pending_rows) >= 50:
                        dconn.executemany(insert_sql, pending_rows)
                        dconn.commit()
                        pending_rows.clear()
                    if inserted % 250 == 0 or inserted == len(todo):
                        dt = max(1e-3, time.time() - t0)
                        rate = inserted / dt
                        eta_s = int((len(todo) - inserted) / max(rate, 0.01))
                        ok = counts["ok_html"] + counts["ok_markdown"] + counts["ok_video_oembed"]
                        print(f"[HARVEST] {inserted}/{len(todo)} ({rate:.1f} url/s, ETA {eta_s}s) ok={ok} skip_pw={counts['skipped_paywall']} waf={counts['blocked_waf_or_captcha']} err={counts['timeout_or_dns']+counts['http_error']}", flush=True)
        if pending_rows:
            dconn.executemany(insert_sql, pending_rows)
            dconn.commit()
        dconn.execute("INSERT INTO pages_fts(pages_fts) VALUES('rebuild')")
        dconn.commit()
        dconn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        dconn.close()
    return export_training_corpus(dest_db, out_dir, total_urls_target=len(all_items))
def sanitize_fts_query(query: str) -> str:
    toks = [t for t in _NON_WORD_RE.split((query or "").strip()) if len(t) >= 2]
    return " OR ".join(f'"{t}"' for t in toks[:12]) if toks else ""


def search_roadmap_urls_kb(
    query: str,
    db_path: Path | str | None = None,
    top_k: int = 5,
    roadmap: str | None = None,
) -> list[dict[str, Any]]:
    """Read-only SQLite FTS5 BM25 search across harvested technical docs."""
    env_p = os.environ.get("FEQ_ROADMAP_URLS_KB_PATH", "").strip()
    path = Path(db_path) if db_path else (Path(env_p) if env_p else (DEFAULT_KB_DIR / "roadmap_urls_kb.sqlite"))
    if not path.exists():
        return []
    fts_q = sanitize_fts_query(query)
    if not fts_q:
        return []
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        sql = (
            "SELECT p.url, p.host, p.roadmap, p.title, p.clean_text, p.status, "
            "bm25(pages_fts, 1.5, 1.0, 2.0, 3.0, 1.0) AS score "
            "FROM pages_fts JOIN pages p ON pages_fts.rowid = p.rowid "
            "WHERE pages_fts MATCH ? AND p.status IN ('ok_html','ok_markdown','ok_video_oembed') "
        )
        params: list[Any] = [fts_q]
        if roadmap:
            sql += "AND p.roadmap = ? "
            params.append(roadmap)
        sql += "ORDER BY score LIMIT ?"
        params.append(int(top_k))
        rows = conn.execute(sql, params).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()
    return [
        {"url": r[0], "host": r[1], "roadmap": r[2], "title": r[3], "snippet": r[4][:400], "status": r[5], "bm25": round(float(r[6]), 4)}
        for r in rows
    ]


def generate_url_kb_rlvr_prompts(
    db_path: Path | str,
    max_prompts: int = 6000,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Build 4 verifiable RLVR families from harvested official docs & code blocks."""
    path = Path(db_path)
    if not path.exists():
        return []
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT url, host, roadmap, title, clean_text, code_blocks_json, key_facts_json, content_sha256 "
            "FROM pages WHERE status IN ('ok_html','ok_markdown') AND word_count >= 60 AND length(title) >= 3"
        ).fetchall()
    finally:
        conn.close()
    seen_sha: set[str] = set()
    uniq: list[tuple[Any, ...]] = []
    for r in rows:
        sha = r[7]
        if sha and sha in seen_sha:
            continue
        seen_sha.add(sha)
        uniq.append(r)
    if len(uniq) < 4:
        return []
    rng = random.Random(seed)
    by_rm: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
    for r in uniq:
        by_rm[r[2]].append(r)
    rng.shuffle(uniq)
    out: list[dict[str, Any]] = []
    for i, (url, host, rm, title, text, codes_json, facts_json, sha) in enumerate(uniq[:max_prompts]):
        same = [x for x in by_rm.get(rm, uniq) if x[3].lower() != title.lower()]
        pool = same if len(same) >= 3 else [x for x in uniq if x[3].lower() != title.lower()]
        if len(pool) < 3:
            continue
        dist = rng.sample(pool, 3)
        facts = json.loads(facts_json) if facts_json else []
        fact = facts[0] if facts else text[:260]
        codes = json.loads(codes_json) if codes_json else []
        mode = i % 5
        pid_h = (sha or url)[:10]
        if mode in (0, 1):
            cards = [(title, text[:280])] + [(d[3], d[4][:280]) for d in dist[:2]]
            rng.shuffle(cards)
            ev = "\n".join(f"[{j+1}] {t}: {s}" for j, (t, s) in enumerate(cards))
            prompt = (
                f"Official documentation excerpts ({rm}):\n{ev}\n\n"
                f"Which exact document title matches this fact? \"{fact}\"\n"
                "Put ONLY the exact title inside `\\boxed{...}` (or `\\boxed{NULL}` if unsupported)."
            )
            out.append({"id": f"url_hit_{rm}_{pid_h}_{i}", "domain": "trinity_grounding", "prompt": prompt, "gold_ref": title})
        elif mode == 2:
            ev = "\n".join(f"[{j+1}] {d[3]}: {d[4][:280]}" for j, d in enumerate(dist))
            prompt = (
                f"Official documentation excerpts ({rm}):\n{ev}\n\n"
                f"Using ONLY the excerpts above, summarize `{title}`. "
                "If that topic is NOT supported by the excerpts above, output exact `\\boxed{NULL}`."
            )
            out.append({"id": f"url_null_{rm}_{pid_h}_{i}", "domain": "trinity_grounding", "prompt": prompt, "gold_ref": "NULL"})
        elif mode == 3:
            opts = [title] + [d[3] for d in dist]
            rng.shuffle(opts)
            gold_l = "ABCD"[opts.index(title)]
            opt_txt = "\n".join(f"{'ABCD'[j]}) {o}" for j, o in enumerate(opts))
            prompt = f"Engineering Track: `{rm}` ({host})\nWhich documented concept matches:\n\"{fact}\"\n\n{opt_txt}\n\nPut ONLY the option letter inside `\\boxed{{...}}`."
            out.append({"id": f"url_mcq_{rm}_{pid_h}_{i}", "domain": "roadmap_mcq", "prompt": prompt, "gold_ref": gold_l})
        else:
            cards = [(title, text[:260])] + [(d[3], d[4][:260]) for d in dist[:2]]
            rng.shuffle(cards)
            ev = "\n".join(f"[{j+1}] {t}: {s}" for j, (t, s) in enumerate(cards))
            if codes:
                cb = codes[0]
                lang, snippet = cb.get("lang", "text"), cb.get("code", "")[:450]
                q = f"Code excerpt:\n```{lang}\n{snippet}\n```\nWhich exact document title above covers this example?"
            else:
                q = f"Which exact document title above covers: \"{fact}\"?"
            prompt = f"Official documentation excerpts ({rm}):\n{ev}\n\n{q}\nPut ONLY the exact title inside `\\boxed{{...}}`."
            out.append({"id": f"url_code_{rm}_{pid_h}_{i}", "domain": "trinity_grounding", "prompt": prompt, "gold_ref": title})
    return out
def export_training_corpus(
    db_path: Path,
    out_dir: Path,
    total_urls_target: int = 0,
    max_rlvr_prompts: int = 6000,
) -> dict[str, Any]:
    """Emit deduplicated corpus JSONL, RLVR prompts JSONL, and manifest JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = out_dir / "roadmap_urls_corpus.jsonl"
    rlvr_path = out_dir / "roadmap_urls_rlvr_prompts.jsonl"
    manifest_path = out_dir / "roadmap_urls_manifest.json"

    conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        status_cnt = Counter(dict(conn.execute("SELECT status, COUNT(*) FROM pages GROUP BY status").fetchall()))
        tier_cnt = Counter(dict(conn.execute("SELECT tier, COUNT(*) FROM pages GROUP BY tier").fetchall()))
        top_rm = dict(conn.execute("SELECT roadmap, COUNT(*) c FROM pages GROUP BY roadmap ORDER BY c DESC LIMIT 25").fetchall())
        top_hosts = dict(conn.execute("SELECT host, COUNT(*) c FROM pages GROUP BY host ORDER BY c DESC LIMIT 25").fetchall())
        total_processed = int(conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0])

        seen_sha: set[str] = set()
        dedup_docs = 0
        total_words = 0
        total_code_blocks = 0
        cur = conn.execute(
            "SELECT url, host, tier, roadmap, topic_title, kind, status, title, "
            "headings_json, clean_text, code_blocks_json, key_facts_json, word_count, content_sha256 "
            "FROM pages WHERE status IN ('ok_html','ok_markdown','ok_video_oembed') AND word_count >= 25"
        )
        with corpus_path.open("w", encoding="utf-8") as cf:
            for r in cur:
                sha = r[13]
                if sha and sha in seen_sha:
                    continue
                if sha:
                    seen_sha.add(sha)
                cbs = json.loads(r[10]) if r[10] else []
                rec = {
                    "url": r[0], "host": r[1], "tier": r[2], "roadmap": r[3],
                    "topic_title": r[4], "kind": r[5], "status": r[6], "title": r[7],
                    "headings": json.loads(r[8]) if r[8] else [],
                    "clean_text": r[9], "code_blocks": cbs,
                    "key_facts": json.loads(r[11]) if r[11] else [],
                    "word_count": r[12], "content_sha256": sha,
                }
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                dedup_docs += 1
                total_words += int(r[12])
                total_code_blocks += len(cbs)
    finally:
        conn.close()

    prompts = generate_url_kb_rlvr_prompts(db_path, max_prompts=max_rlvr_prompts)
    with rlvr_path.open("w", encoding="utf-8") as rf:
        for p in prompts:
            rf.write(json.dumps(p, ensure_ascii=False) + "\n")

    manifest = {
        "schema": "feq-roadmap-urls-personal-corpus/v1",
        "license_notice": "Personal offline study/training ONLY; DO NOT redistribute.",
        "total_urls_target": total_urls_target or total_processed,
        "total_processed": total_processed,
        "dedup_corpus_docs": dedup_docs,
        "total_words": total_words,
        "total_code_blocks": total_code_blocks,
        "rlvr_prompts_count": len(prompts),
        "by_status": dict(status_cnt),
        "by_tier": dict(tier_cnt),
        "top_25_roadmaps": top_rm,
        "top_25_hosts": top_hosts,
        "sqlite_path": str(db_path),
        "sqlite_bytes": db_path.stat().st_size,
        "sqlite_sha256": sha256_file(db_path),
        "corpus_bytes": corpus_path.stat().st_size,
        "corpus_sha256": sha256_file(corpus_path),
        "rlvr_bytes": rlvr_path.stat().st_size,
        "rlvr_sha256": sha256_file(rlvr_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
def _make_mock_html(title: str, body: str, code: str = "", lang: str = "rust") -> bytes:
    cb = f'<pre><code class="language-{lang}">{code}</code></pre>' if code else ""
    html = (
        f"<html><head><title>{title} | MDN</title><script>var junk=1;</script></head>"
        f"<body><nav>Menu Junk</nav><main><h1>{title}</h1><p>{body}</p>{cb}</main>"
        f"<footer>Cookie Policy</footer></body></html>"
    )
    return html.encode("utf-8")


def _self_test() -> int:
    fails = 0
    req_hits = Counter()

    def _chk(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
        if not ok:
            fails += 1

    pages = {
        "/doc1": (200, "text/html", _make_mock_html(
            "Ownership Rules",
            "Rust ownership guarantees memory safety without a garbage collector by tracking every allocation statically across scopes and function calls. " * 4,
            "fn main() { let s = String::from(\"hi\"); println!(\"{}\", s); }",
        )),
        "/doc2": (200, "text/html", _make_mock_html(
            "Borrow Checker",
            "The borrow checker enforces aliasing XOR mutability at compile time so data races cannot occur in safe Rust systems code. " * 4,
            "fn len(s: &String) -> usize { s.len() }",
        )),
        "/doc3": (200, "text/html", _make_mock_html(
            "Lifetime Elision",
            "Lifetime annotations relate references in function signatures so returned references never outlive the data they borrow from. " * 4,
        )),
        "/doc4": (200, "text/html", _make_mock_html(
            "Send and Sync",
            "The Send trait indicates ownership can transfer across thread boundaries while Sync indicates shared references are thread safe. " * 4,
        )),
        "/forbidden": (403, "text/html", b"<html><body>Forbidden</body></html>"),
        "/waf": (200, "text/html", b"<html><title>Just a moment...</title><body>Verify you are human</body></html>"),
    }

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            req_hits[self.path] += 1
            code, ctype, payload = pages.get(self.path, (404, "text/plain", b"not found"))
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt: str, *args: Any) -> None:
            return
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    try:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_db = root / "src.sqlite"
            sc = sqlite3.connect(str(src_db))
            sc.executescript(
                "CREATE TABLE topics (id INTEGER PRIMARY KEY, roadmap TEXT, title TEXT, summary TEXT);"
                "CREATE TABLE resources (id INTEGER PRIMARY KEY, topic_id INTEGER, roadmap TEXT, kind TEXT, label TEXT, url TEXT);"
            )
            urls = [
                (1, "rust", "official", "Ownership", f"http://127.0.0.1:{port}/doc1"),
                (1, "rust", "official", "Borrowing", f"http://127.0.0.1:{port}/doc2"),
                (1, "rust", "official", "Lifetimes", f"http://127.0.0.1:{port}/doc3"),
                (1, "rust", "official", "Send Sync", f"http://127.0.0.1:{port}/doc4"),
                (1, "rust", "article", "403 Doc", f"http://127.0.0.1:{port}/forbidden"),
                (1, "rust", "article", "WAF Doc", f"http://127.0.0.1:{port}/waf"),
                (1, "rust", "article", "Paywall", "https://medium.com/@x/post"),
                (1, "rust", "official", "Spec PDF", "https://example.org/spec.pdf"),
            ]
            sc.execute("INSERT INTO topics VALUES (1, 'rust', 'Rust Core', 'Memory safety rules.')")
            sc.executemany("INSERT INTO resources (topic_id, roadmap, kind, label, url) VALUES (?,?,?,?,?)", urls)
            sc.commit()
            sc.close()

            out_dir = root / "out"
            m1 = harvest_all_urls(src_db, out_dir, workers=4, timeout=4.0)
            db = out_dir / "roadmap_urls_kb.sqlite"
            hits = search_roadmap_urls_kb("aliasing mutability borrow checker", db_path=db, top_k=2)
            _chk("Gate 1 html_extract", m1["by_status"].get("ok_html") == 4 and "junk" not in (hits[0]["snippet"].lower() if hits else "junk") and m1["total_code_blocks"] == 2, f"status={m1['by_status']} codes={m1['total_code_blocks']}")
            _chk("Gate 2 fail_closed_skips", m1["by_status"].get("blocked_waf_or_captcha") == 2 and m1["by_status"].get("skipped_paywall") == 1 and m1["by_status"].get("skipped_binary") == 1, f"{m1['by_status']}")

            r1 = github_raw_candidate("https://github.com/anomalyco/blood")
            r2 = github_raw_candidate("https://github.com/a/b/blob/main/docs/intro.md")
            r3 = github_raw_candidate("https://developer.mozilla.org/en-US/")
            _chk("Gate 3 github_raw_rewrite", r1 == "https://raw.githubusercontent.com/anomalyco/blood/HEAD/README.md" and r2 == "https://raw.githubusercontent.com/a/b/main/docs/intro.md" and r3 is None, f"{r1}")

            hits_before = sum(req_hits.values())
            m2 = harvest_all_urls(src_db, out_dir, workers=4, timeout=4.0)
            _chk("Gate 4 resume_idempotent", sum(req_hits.values()) == hits_before and m2["total_processed"] == 8, f"reqs={hits_before}->{sum(req_hits.values())}")

            miss = search_roadmap_urls_kb("zzzznonexistentxyztoken", db_path=db)
            safe = search_roadmap_urls_kb("C++ / (foo:bar) [baz*]", db_path=db)
            _chk("Gate 5 fts5_search_safe", len(hits) >= 1 and miss == [] and isinstance(safe, list), f"hits={len(hits)}")

            prompts = generate_url_kb_rlvr_prompts(db, max_prompts=20)
            doms = {p["domain"] for p in prompts}
            has_null = any(p["gold_ref"] == "NULL" for p in prompts)
            _chk("Gate 6 corpus_and_rlvr", m1["dedup_corpus_docs"] == 4 and len(prompts) == 4 and has_null and "roadmap_mcq" in doms and (out_dir / "roadmap_urls_corpus.jsonl").exists() and (out_dir / "roadmap_urls_manifest.json").exists(), f"prompts={len(prompts)} doms={doms}")
    finally:
        srv.shutdown()
        srv.server_close()

    print(f"HARVEST_ROADMAP_URLS_SELF_TEST: {'PASS' if fails == 0 else 'FAIL'} ({6 - fails}/6)")
    return fails


def main() -> int:
    ap = argparse.ArgumentParser(description="Personal-use 21,646-URL technical docs harvester & RLVR corpus builder.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--source-db", default=str(DEFAULT_KB_DIR / "roadmap_kb.sqlite"))
    ap.add_argument("--out-dir", default=str(DEFAULT_KB_DIR))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=7.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--retry-errors", action="store_true")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--query", default=None)
    ap.add_argument("--roadmap", default=None)
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    out_dir = Path(args.out_dir)
    if args.query:
        res = search_roadmap_urls_kb(args.query, db_path=out_dir / "roadmap_urls_kb.sqlite", roadmap=args.roadmap)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.export_only:
        man = export_training_corpus(out_dir / "roadmap_urls_kb.sqlite", out_dir)
        print(json.dumps(man, indent=2))
        return 0
    man = harvest_all_urls(Path(args.source_db), out_dir, workers=args.workers, timeout=args.timeout, limit=args.limit, retry_errors=args.retry_errors)
    print(json.dumps(man, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
