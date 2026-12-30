#!/usr/bin/env python3
"""Verify & publish a Colab-built FEQ V2 bundle tarball to a private HF repo.

Zero tokens ever touch Colab: Colab exports a SHA-256-sealed uncompressed `.tar`
to Google Drive, the local control plane downloads it via `gdrive`, verifies
every file hash, duplicates the base HF repo server-side (`private=True`),
uploads the delta weights + receipts, and verifies remote `lfs.sha256`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_and_extract_bundle(bundle_path: Path, expected_sha256: str | None, dst_dir: Path) -> dict:
    """Verify tar SHA-256, safely extract, and verify every file in local_sha256_manifest.json."""
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Bundle not found: {bundle_path}")
    actual_sha = sha256_file(bundle_path)
    if expected_sha256 and actual_sha.lower() != expected_sha256.strip().lower():
        raise RuntimeError(f"Bundle SHA-256 mismatch: got {actual_sha}, expected {expected_sha256}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "r:*") as tf:
        for m in tf.getmembers():
            target = (dst_dir / m.name).resolve()
            if not str(target).startswith(str(dst_dir.resolve())):
                raise RuntimeError(f"Unsafe tar path blocked: {m.name}")
        tf.extractall(dst_dir)
    man_path = dst_dir / "local_sha256_manifest.json"
    if not man_path.is_file():
        raise FileNotFoundError("Missing local_sha256_manifest.json inside bundle")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    files_map: dict[str, str] = man["files"]
    for rel, exp in files_map.items():
        fp = dst_dir / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Manifest file missing after extract: {rel}")
        got = sha256_file(fp)
        if got != exp:
            raise RuntimeError(f"File SHA-256 mismatch on {rel}: got {got}, expected {exp}")
    return {"bundle_sha256": actual_sha, "files_verified": len(files_map), "manifest": man}


def publish_bundle(
    bundle_path: Path, expected_sha256: str | None, base_feq_repo: str, v2_repo: str, arch: str, cleanup: bool = False, private: bool = True
) -> dict:
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    with tempfile.TemporaryDirectory(prefix="feq_v2_pub_") as td:
        work = Path(td)
        res = verify_and_extract_bundle(bundle_path, expected_sha256, work)
        hashes: dict[str, str] = res["manifest"]["files"]
        api = HfApi()
        api.duplicate_repo(from_id=base_feq_repo, to_id=v2_repo, repo_type="model", private=private, exist_ok=True)
        if private and api.model_info(v2_repo).private is not True:
            raise RuntimeError(f"SECURITY FAIL: {v2_repo} is not private!")
        api.upload_folder(
            folder_path=str(work / "weights"), path_in_repo="weights", repo_id=v2_repo,
            commit_message=f"feat(v2): byte-exact Q4_256_FWHT Anti-Loop DPO weights ({arch})",
        )
        api.upload_folder(
            folder_path=str(work / "adapter_v2"), path_in_repo="adapter_v2", repo_id=v2_repo,
            commit_message=f"feat(v2): PEFT LoRA adapter ({arch})",
        )
        api.upload_file(path_or_fileobj=str(work / "eval_v2_receipt.json"), path_in_repo="eval_v2_receipt.json", repo_id=v2_repo)
        api.upload_file(path_or_fileobj=str(work / "c11_token_proof_v2.json"), path_in_repo="c11_token_proof_v2.json", repo_id=v2_repo)
        meta = api.model_info(v2_repo, files_metadata=True)
        remote_sha = {s.rfilename: (s.lfs.sha256 if s.lfs else None) for s in meta.siblings}
        targets = (
            [f"weights/attn_q4_256/layer_{l:02d}.q4_256" for l in range(52)]
            if arch == "muse_glimmer"
            else ["weights/q4_256/dense_q4_256.bin"]
        )
        for fn in targets:
            if remote_sha.get(fn) != hashes[fn]:
                raise RuntimeError(f"Remote LFS SHA mismatch on {fn}: {remote_sha.get(fn)} != {hashes[fn]}")
    if cleanup and bundle_path.exists():
        bundle_path.unlink()
    print(f"PUBLISH_V2_FROM_BUNDLE_PASS: {v2_repo} (private={meta.private}, files_verified={len(targets)})")
    return {"v2_repo": v2_repo, "private": meta.private, "files_verified": len(targets), "bundle_sha256": res["bundle_sha256"]}


def _self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src"
        (src / "weights").mkdir(parents=True)
        (src / "weights" / "dummy.bin").write_bytes(b"FEQ-V2-TEST" * 16)
        dig = sha256_file(src / "weights" / "dummy.bin")
        (src / "local_sha256_manifest.json").write_text(json.dumps({"files": {"weights/dummy.bin": dig}}), encoding="utf-8")
        tar_p = Path(td) / "test.tar"
        with tarfile.open(tar_p, "w") as tf:
            tf.add(src / "weights", arcname="weights")
            tf.add(src / "local_sha256_manifest.json", arcname="local_sha256_manifest.json")
        t_sha = sha256_file(tar_p)
        res = verify_and_extract_bundle(tar_p, t_sha, Path(td) / "out_ok")
        assert res["files_verified"] == 1
        failed = False
        try:
            verify_and_extract_bundle(tar_p, "0" * 64, Path(td) / "out_bad")
        except RuntimeError:
            failed = True
        assert failed, "Expected fail-closed SHA mismatch"
    print("PUBLISH_V2_FROM_BUNDLE_SELFTEST: PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--bundle")
    ap.add_argument("--expected-sha256")
    ap.add_argument("--base-feq-repo")
    ap.add_argument("--v2-repo")
    ap.add_argument("--arch", choices=("muse_glimmer", "qwen4_moe"))
    ap.add_argument("--cleanup", action="store_true")
    ap.add_argument("--public", action="store_true", help="Publish as public instead of default private=True")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    if not (args.bundle and args.base_feq_repo and args.v2_repo and args.arch):
        ap.error("--bundle, --base-feq-repo, --v2-repo, --arch are required")
    publish_bundle(Path(args.bundle), args.expected_sha256, args.base_feq_repo, args.v2_repo, args.arch, args.cleanup, private=not args.public)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
