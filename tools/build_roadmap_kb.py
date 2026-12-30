#!/usr/bin/env python3
"""Personal-Use Full roadmap.sh (nilbuild/developer-roadmap) SQLite FTS5 Extractor.

COPYRIGHT NOTICE:
  nilbuild/developer-roadmap allows personal use ONLY — DO NOT commit, upload, or
  redistribute extracted roadmap_kb.sqlite / roadmap_kb.jsonl in any public repo
  or Hugging Face dataset! Store strictly in ~/.cache/feq_roadmap_kb/ or private Drive.

Sparse-clones ONLY `roadmaps/` (~98 roadmaps, ~25 MB markdown), extracts every topic's
title, summary, markdown body, and typed resource links (`@official@`, `@article@`,
`@video@`, etc.), and builds:
  - roadmap_kb.sqlite (SQLite3 FTS5 BM25 index + resources table)
  - roadmap_kb.jsonl (full personal-use JSONL export)
  - roadmap_taxonomy_manifest.json (aggregate counts & SHA-256).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROADMAP_REPO_URL = "https://github.com/nilbuild/developer-roadmap.git"
DEFAULT_OUT_DIR = Path.home() / ".cache" / "feq_roadmap_kb"
_LINK_RE = re.compile(r"-\s*\[(?:@([a-zA-Z0-9_-]+)@)?([^\]]+)\]\((https?://[^)\s]+)\)")
_TITLE_RE = re.compile(r"^#\s+(.+?)\s*$", re.M)
_NON_WORD_RE = re.compile(r"[^a-zA-Z0-9]+")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()


def parse_topic_markdown(md_path: Path, roadmap_slug: str) -> dict[str, Any]:
    """Parse one roadmap.sh content/*.md topic file into structured record."""
    raw = md_path.read_text(encoding="utf-8", errors="replace")
    stem = md_path.stem
    if "@" in stem:
        topic_slug, node_id = stem.split("@", 1)
    else:
        topic_slug, node_id = stem, ""
    m_t = _TITLE_RE.search(raw)
    title = m_t.group(1).strip() if m_t else topic_slug.replace("-", " ").title()
    resources = [
        {"kind": (k or "link").lower(), "label": lbl.strip(), "url": url.strip()}
        for k, lbl, url in _LINK_RE.findall(raw)
    ]
    # Summary: non-heading, non-bullet prose paragraphs before "Visit the following"
    prose_part = re.split(r"Visit the following resources", raw, maxsplit=1, flags=re.I)[0]
    paras = [
        ln.strip() for ln in prose_part.splitlines()
        if ln.strip() and not ln.strip().startswith("#") and not ln.strip().startswith("-")
    ]
    summary = " ".join(paras)[:600]
    return {
        "roadmap": roadmap_slug,
        "topic_slug": topic_slug,
        "node_id": node_id,
        "title": title,
        "summary": summary,
        "body": raw,
        "resources": resources,
    }


def sparse_clone_roadmaps(repo_dir: Path) -> Path:
    """Shallow sparse clone fetching ONLY `roadmaps/` (~25 MB instead of 366 MB)."""
    if (repo_dir / "roadmaps").is_dir():
        subprocess.run(["git", "-C", str(repo_dir), "pull", "--ff-only"], check=False)
        return repo_dir
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", ROADMAP_REPO_URL, str(repo_dir)],
        check=True,
    )
    subprocess.run(["git", "-C", str(repo_dir), "sparse-checkout", "set", "roadmaps"], check=True)
    return repo_dir


def extract_roadmap_repo(repo_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Extract all roadmaps/<slug>/content/**/*.md -> SQLite FTS5 + JSONL + manifest."""
    rm_root = repo_dir / "roadmaps"
    if not rm_root.is_dir():
        raise FileNotFoundError(f"Missing roadmaps/ directory inside {repo_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "roadmap_kb.sqlite"
    tmp_db = out_dir / "roadmap_kb.sqlite.tmp"
    if tmp_db.exists():
        tmp_db.unlink()
    jsonl_path = out_dir / "roadmap_kb.jsonl"

    conn = sqlite3.connect(str(tmp_db))
    try:
        conn.executescript("""
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            CREATE TABLE topics (
                id INTEGER PRIMARY KEY,
                roadmap TEXT NOT NULL,
                topic_slug TEXT NOT NULL,
                node_id TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                body TEXT NOT NULL,
                url_count INTEGER NOT NULL,
                resources_json TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE topics_fts USING fts5(
                roadmap, topic_slug, title, summary, body,
                content='topics', content_rowid='id', tokenize='porter unicode61'
            );
            CREATE TABLE resources (
                id INTEGER PRIMARY KEY,
                topic_id INTEGER NOT NULL,
                roadmap TEXT NOT NULL,
                kind TEXT NOT NULL,
                label TEXT NOT NULL,
                url TEXT NOT NULL
            );
            CREATE INDEX idx_topics_roadmap ON topics(roadmap);
            CREATE INDEX idx_res_topic ON resources(topic_id);
        """)
        per_rm: Counter[str] = Counter()
        uniq_urls: set[str] = set()
        total_links = 0
        tid = 0
        with jsonl_path.open("w", encoding="utf-8") as jfh:
            for rm_dir in sorted(p for p in rm_root.iterdir() if p.is_dir()):
                content_dir = rm_dir / "content"
                scan_dir = content_dir if content_dir.is_dir() else rm_dir
                for md in sorted(scan_dir.rglob("*.md")):
                    rec = parse_topic_markdown(md, rm_dir.name)
                    tid += 1
                    res_list = rec["resources"]
                    res_json = json.dumps(res_list, ensure_ascii=False)
                    conn.execute(
                        "INSERT INTO topics (id, roadmap, topic_slug, node_id, title, summary, body, url_count, resources_json) VALUES (?,?,?,?,?,?,?,?,?)",
                        (tid, rec["roadmap"], rec["topic_slug"], rec["node_id"], rec["title"], rec["summary"], rec["body"], len(res_list), res_json),
                    )
                    conn.execute(
                        "INSERT INTO topics_fts (rowid, roadmap, topic_slug, title, summary, body) VALUES (?,?,?,?,?,?)",
                        (tid, rec["roadmap"], rec["topic_slug"], rec["title"], rec["summary"], rec["body"]),
                    )
                    for r in res_list:
                        conn.execute(
                            "INSERT INTO resources (topic_id, roadmap, kind, label, url) VALUES (?,?,?,?,?)",
                            (tid, rec["roadmap"], r["kind"], r["label"], r["url"]),
                        )
                        uniq_urls.add(r["url"])
                        total_links += 1
                    per_rm[rec["roadmap"]] += 1
                    jfh.write(json.dumps({**rec, "id": tid}, ensure_ascii=False) + "\n")
        conn.commit()
    finally:
        conn.close()
    if db_path.exists():
        db_path.unlink()
    tmp_db.replace(db_path)

    manifest = {
        "schema": "feq-roadmap-personal-kb/v1",
        "license_notice": "Personal use ONLY per nilbuild/developer-roadmap license; DO NOT redistribute extracted text.",
        "source_repo": ROADMAP_REPO_URL,
        "roadmap_count": len(per_rm),
        "total_topics": tid,
        "total_resource_links": total_links,
        "unique_urls": len(uniq_urls),
        "sqlite_path": str(db_path),
        "sqlite_bytes": db_path.stat().st_size,
        "sqlite_sha256": sha256_file(db_path),
        "jsonl_path": str(jsonl_path),
        "jsonl_bytes": jsonl_path.stat().st_size,
        "top_15_roadmaps": dict(per_rm.most_common(15)),
        "per_roadmap_counts": dict(sorted(per_rm.items())),
    }
    (out_dir / "roadmap_taxonomy_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def sanitize_fts_query(query: str) -> str:
    """Convert arbitrary user text into a safe SQLite FTS5 query string."""
    toks = [t for t in _NON_WORD_RE.split((query or "").strip()) if len(t) >= 2]
    if not toks:
        return ""
    return " OR ".join(f'"{t}"' for t in toks[:12])


def search_roadmap_kb(
    query: str,
    db_path: Path | str | None = None,
    top_k: int = 5,
    roadmap: str | None = None,
) -> list[dict[str, Any]]:
    """Sub-5ms read-only SQLite FTS5 BM25 search; returns [] on honest miss."""
    env_p = os.environ.get("FEQ_ROADMAP_KB_PATH", "").strip()
    path = Path(db_path) if db_path else (Path(env_p) if env_p else (DEFAULT_OUT_DIR / "roadmap_kb.sqlite"))
    if not path.exists():
        return []
    fts_q = sanitize_fts_query(query)
    if not fts_q:
        return []
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        sql = (
            "SELECT t.roadmap, t.topic_slug, t.title, t.summary, t.resources_json, "
            "bm25(topics_fts, 1.5, 2.0, 3.0, 1.5, 1.0) AS score "
            "FROM topics_fts JOIN topics t ON topics_fts.rowid = t.id "
            "WHERE topics_fts MATCH ? "
        )
        params: list[Any] = [fts_q]
        if roadmap:
            sql += "AND t.roadmap = ? "
            params.append(roadmap)
        sql += "ORDER BY score LIMIT ?"
        params.append(int(top_k))
        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()
    return [
        {
            "roadmap": r[0],
            "topic_slug": r[1],
            "title": r[2],
            "summary": r[3],
            "resources": json.loads(r[4]),
            "bm25": round(float(r[5]), 4),
        }
        for r in rows
    ]


def generate_roadmap_rlvr_prompts(
    db_path: Path | str,
    max_prompts: int = 2000,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Build 3 verifiable on-policy RLVR families from local/private roadmap_kb.sqlite:
      - 50% trinity_grounding hit -> exact \\boxed{<title>}
      - 25% trinity_grounding null -> exact \\boxed{NULL}
      - 25% roadmap_mcq -> exact 4-option A/B/C/D letter.
    """
    import random

    path = Path(db_path)
    if not path.exists():
        return []
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        rows = conn.execute(
            "SELECT roadmap, topic_slug, title, summary FROM topics WHERE length(summary) >= 40"
        ).fetchall()
    finally:
        conn.close()
    if len(rows) < 4:
        return []
    rng = random.Random(seed)
    by_rm: dict[str, list[tuple[str, str, str, str]]] = {}
    for r in rows:
        by_rm.setdefault(r[0], []).append(r)
    rng.shuffle(rows)
    out: list[dict[str, Any]] = []
    for i, (rm, slug, title, summary) in enumerate(rows[:max_prompts]):
        same_pool = [x for x in by_rm.get(rm, rows) if x[2] != title]
        if len(same_pool) < 3:
            same_pool = [x for x in rows if x[2] != title]
        dist = rng.sample(same_pool, 3)
        mode = i % 4
        if mode in (0, 1):
            cards = [(title, summary[:280])] + [(d[2], d[3][:280]) for d in dist[:2]]
            rng.shuffle(cards)
            ev_txt = "\n".join(f"[{j+1}] {t}: {s}" for j, (t, s) in enumerate(cards))
            prompt = (
                f"Evidence from the `{rm}` engineering track:\n{ev_txt}\n\n"
                f"Which exact topic title matches this description? \"{summary[:200]}\"\n"
                "Put ONLY the exact topic title inside `\\boxed{...}` (or `\\boxed{NULL}` if unsupported)."
            )
            out.append({"id": f"rm_hit_{rm}_{slug}_{i}", "domain": "trinity_grounding", "prompt": prompt, "gold_ref": title})
        elif mode == 2:
            ev_txt = "\n".join(f"[{j+1}] {d[2]}: {d[3][:280]}" for j, d in enumerate(dist))
            prompt = (
                f"Evidence from the `{rm}` engineering track:\n{ev_txt}\n\n"
                f"Based ONLY on the evidence snippets above, explain `{title}`. "
                "If that topic is not supported by the snippets above, output exact `\\boxed{NULL}`."
            )
            out.append({"id": f"rm_null_{rm}_{slug}_{i}", "domain": "trinity_grounding", "prompt": prompt, "gold_ref": "NULL"})
        else:
            opts = [title] + [d[2] for d in dist]
            rng.shuffle(opts)
            gold_letter = "ABCD"[opts.index(title)]
            opt_txt = "\n".join(f"{'ABCD'[j]}) {o}" for j, o in enumerate(opts))
            prompt = (
                f"Engineering Domain: `{rm}`\n"
                f"Which concept matches: {summary[:300]}\n\n{opt_txt}\n\n"
                "Put ONLY the single option letter inside `\\boxed{...}`."
            )
            out.append({"id": f"rm_mcq_{rm}_{slug}_{i}", "domain": "roadmap_mcq", "prompt": prompt, "gold_ref": gold_letter})
    return out


def _self_test() -> int:
    fails = 0

    def _chk(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
        if not ok:
            fails += 1

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r_rust = root / "src" / "roadmaps" / "rust" / "content"
        r_sys = root / "src" / "roadmaps" / "system-design" / "content"
        r_rust.mkdir(parents=True)
        r_sys.mkdir(parents=True)
        (r_rust / "atomic-ops@abc123.md").write_text(
            "# Atomic Operations\n\nMemory barriers enforce happens-before ordering across threads in systems code.\n\n"
            "Visit the following resources to learn more:\n"
            "- [@official@Rust Atomics](https://doc.rust-lang.org/std/sync/atomic/)\n",
            encoding="utf-8",
        )
        (r_sys / "consistent-hash@xyz99.md").write_text(
            "# Consistent Hashing\n\nDistributes cache keys across a virtual hash ring minimizing remapping.\n\n"
            "Visit the following resources to learn more:\n"
            "- [@article@Hashing Ring](https://example.com/hashing)\n",
            encoding="utf-8",
        )
        (r_rust / "borrow-check@def456.md").write_text(
            "# Borrow Checker\n\nStatically enforces aliasing XOR mutability rules at compile time.\n",
            encoding="utf-8",
        )
        (r_sys / "rate-limit@ghi789.md").write_text(
            "# Rate Limiting\n\nControls request throughput using token bucket or leaky bucket algorithms.\n",
            encoding="utf-8",
        )
        man = extract_roadmap_repo(root / "src", root / "out")
        db = root / "out" / "roadmap_kb.sqlite"
        _chk("Gate 1 counts", man["roadmap_count"] == 2 and man["total_topics"] == 4 and man["unique_urls"] == 2, str(man["roadmap_count"]))
        hits = search_roadmap_kb("atomic memory barriers", db_path=db, top_k=2)
        _chk("Gate 2 fts_hit", len(hits) == 1 and hits[0]["roadmap"] == "rust" and hits[0]["topic_slug"] == "atomic-ops")
        _chk("Gate 3 resources", hits[0]["resources"][0]["kind"] == "official" and "rust-lang.org" in hits[0]["resources"][0]["url"])
        miss = search_roadmap_kb("zzzzxyznonexistenttoken", db_path=db)
        _chk("Gate 4 honest_miss", miss == [])
        safe = search_roadmap_kb("C++ / (foo:bar) [baz*]", db_path=db)
        _chk("Gate 5 sanitizer_safe", isinstance(safe, list))
        rlvr = generate_roadmap_rlvr_prompts(db, max_prompts=4)
        doms = {x["domain"] for x in rlvr}
        grefs = {x["gold_ref"] for x in rlvr}
        _chk("Gate 6 rlvr_gen_manifest", len(rlvr) == 4 and doms == {"trinity_grounding", "roadmap_mcq"} and "NULL" in grefs and len(man["sqlite_sha256"]) == 64, str(doms))
    print(f"BUILD_ROADMAP_KB_SELF_TEST: {'PASS' if fails == 0 else 'FAIL'} ({6 - fails}/6)")
    return fails


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--query", default=None)
    ap.add_argument("--roadmap", default=None)
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    out_dir = Path(args.out_dir)
    if args.build:
        t0 = time.time()
        repo_dir = sparse_clone_roadmaps(out_dir / "repo_src")
        man = extract_roadmap_repo(repo_dir, out_dir)
        man["build_wall_s"] = round(time.time() - t0, 2)
        print(json.dumps({k: v for k, v in man.items() if k != "per_roadmap_counts"}, indent=2))
        return 0
    if args.query:
        t0 = time.time()
        res = search_roadmap_kb(args.query, db_path=out_dir / "roadmap_kb.sqlite", roadmap=args.roadmap)
        print(json.dumps({"ms": round((time.time() - t0) * 1000, 2), "hits": res}, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
