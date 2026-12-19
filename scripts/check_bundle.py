#!/usr/bin/env python3
"""Verify distribution contents without training code. Python standard library."""
from pathlib import Path
import hashlib
import re

BASE = Path(__file__).resolve().parents[1]

def main():
    lines = (BASE / "BUNDLE_SHA256SUMS").read_text(encoding="utf-8").splitlines()
    seen = set()
    if not lines:
        raise SystemExit("Empty manifest")
    for line in lines:
        sha, sep, name = line.partition("  ")
        if not sep or not re.fullmatch(r"[0-9a-f]{64}", sha) or not name:
            raise SystemExit("Invalid manifest entry")
        path = (BASE / name).resolve()
        if name in seen or not path.is_relative_to(BASE) or path.relative_to(BASE).as_posix() != name:
            raise SystemExit("Invalid path in manifest")
        seen.add(name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise SystemExit("Missing or changed file: " + name)
    print(f"PASS. SHA-256 values verified for {len(seen)} archived files. Unlisted files are not read.")

if __name__ == "__main__":
    main()
