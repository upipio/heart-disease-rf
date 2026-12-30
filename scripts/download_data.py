#!/usr/bin/env python3
"""Download raw heart-disease dataset, verify SHA-256 against metadata/checksums.sha256, and lock read-only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import io
import os
import stat
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "metadata" / "sources.tsv"
CHECKSUMS = ROOT / "metadata" / "checksums.sha256"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_checksums() -> dict[str, str]:
    expected: dict[str, str] = {}
    for line in CHECKSUMS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, relpath = line.split(maxsplit=1)
            expected[relpath.strip().lstrip("*")] = digest
    return expected


def load_sources() -> list[dict[str, str]]:
    with SOURCES.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def set_readonly(path: Path) -> None:
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def set_writable(path: Path) -> None:
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)


def verify_all(expected: dict[str, str]) -> list[tuple[str, str]]:
    bad: list[tuple[str, str]] = []
    for relpath, digest in expected.items():
        p = ROOT / relpath
        if not p.exists():
            bad.append((relpath, "missing"))
        elif sha256_file(p) != digest:
            bad.append((relpath, "checksum mismatch"))
    return bad


def fetch_bytes(url: str, attempts: int = 3) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Unexpected HTTP status: {resp.status}")
                return resp.read()
        except (OSError, http.client.HTTPException) as err:
            if attempt == attempts:
                raise
            wait = 5 * attempt
            print(f"Attempt {attempt} failed ({err}); retrying in {wait}s ...", flush=True)
            time.sleep(wait)
    raise RuntimeError("Download failed after retries")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Only verify files without downloading")
    parser.add_argument("--force", action="store_true", help="Force re-download even if checksum matches")
    args = parser.parse_args()

    expected = load_checksums()
    bad = verify_all(expected)

    if (bad or args.force) and not args.verify_only:
        for src in load_sources():
            dest = ROOT / src["dest"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                set_writable(dest)
            print(f"Downloading {src['name']} from {src['url']} ...", flush=True)
            payload = fetch_bytes(src["url"])
            if src["archive_type"] == "zip":
                with zipfile.ZipFile(io.BytesIO(payload)) as zf:
                    csvs = [m for m in zf.namelist() if m.lower().endswith(".csv")]
                    if not csvs:
                        raise RuntimeError(f"No CSV found in zip: {zf.namelist()}")
                    chosen = next((m for m in csvs if Path(m).name == dest.name), csvs[0])
                    dest.write_bytes(zf.read(chosen))
            else:
                dest.write_bytes(payload)
        bad = verify_all(expected)

    if bad:
        for relpath, reason in bad:
            print(f"FAILED {relpath}: {reason}", file=sys.stderr)
        sys.exit(1)

    for relpath in expected:
        set_readonly(ROOT / relpath)
    print(f"OK: all {len(expected)} raw file(s) present, SHA-256 verified, read-only (0444)")


if __name__ == "__main__":
    main()
