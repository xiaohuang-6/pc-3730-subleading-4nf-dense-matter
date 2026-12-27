#!/usr/bin/env python3
"""SHA-256 manifest builder and verifier for PC-003730."""

import sys

if not __debug__:
    sys.stderr.write("ERROR: python3 -O is refused; assertions and checks must stay enabled.\n")
    sys.exit(2)

import argparse
import hashlib
import json
import os

EXCLUDE_NAMES = {"manifest.json", "check_output.txt"}
EXCLUDE_DIRS = {".git", "__pycache__"}
FORBIDDEN_EXTS = {".pdf", ".tex", ".pyc", ".pyo", ".h5", ".hdf5"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_files(root="."):
    files = []
    for r, ds, fs in os.walk(root):
        ds[:] = sorted(d for d in ds if d not in EXCLUDE_DIRS)
        for f in sorted(fs):
            if f in EXCLUDE_NAMES:
                continue
            if f == "four_nf_mc" and os.path.basename(r) == "src":
                continue
            ext = os.path.splitext(f)[1].lower()
            if ext in FORBIDDEN_EXTS:
                raise RuntimeError(f"Forbidden file in repository: {os.path.join(r, f)}")
            rel = os.path.relpath(os.path.join(r, f), root).replace(os.sep, "/")
            files.append(rel)
    files.sort()
    return files


def build(out="manifest.json"):
    files = collect_files(".")
    entries = {rel: sha256_file(rel) for rel in files}
    payload = {
        "schema": "pc-manifest/1",
        "problem": "PC-003730",
        "file_count": len(entries),
        "files": entries,
    }
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(f"MANIFEST_BUILT={len(entries)}")


def verify(manifest_path="manifest.json"):
    with open(manifest_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    recorded = payload["files"]
    actual_files = collect_files(".")
    if set(recorded.keys()) != set(actual_files):
        extra = sorted(set(actual_files) - set(recorded.keys()))
        missing = sorted(set(recorded.keys()) - set(actual_files))
        raise RuntimeError(f"Manifest file set mismatch! extra={extra} missing={missing}")
    bad = []
    for rel, expected in sorted(recorded.items()):
        got = sha256_file(rel)
        if got != expected:
            bad.append(rel)
    if bad:
        raise RuntimeError(f"Manifest SHA-256 mismatch: {bad}")
    print(f"MANIFEST_OK={len(recorded)}/{len(recorded)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.verify:
        verify()
    else:
        build()


if __name__ == "__main__":
    main()
