#!/usr/bin/env python
"""Create a sealed manifest for a v1 split.

The seal records test IDs, per-fold test-file hashes, the union hash, the
pre-registration hash (if provided), and a genesis ledger entry.  It is a
read-only operation on the split files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

DEFAULT_OUT = Path("C:/Users/HP/WorkBuddy/materials research/sealed")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--prereg", default="")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    split_dir = Path(args.split_dir).expanduser().resolve()
    out_dir = Path(args.out) / args.version
    out_dir.mkdir(parents=True, exist_ok=True)

    fold_files = sorted(split_dir.glob("fold_*_test.csv"))
    if len(fold_files) != 5:
        raise ValueError(f"expected 5 fold_*_test.csv, got {len(fold_files)}")

    union: list[int] = []
    fold_hashes = {}
    for path in fold_files:
        with path.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        ids = [int(row["cif_id"]) for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate ids in {path}")
        union.extend(ids)
        fold_hashes[path.name] = {
            "n": len(ids),
            "sha256": sha256_file(path),
        }

    if len(union) != len(set(union)):
        raise ValueError("test folds overlap")
    if sorted(union) != list(range(636)):
        raise ValueError(f"test union does not cover 0..635: n={len(union)} unique={len(set(union))}")

    prereg = Path(args.prereg).expanduser().resolve() if args.prereg else None
    payload = {
        "version": args.version,
        "created_at": datetime.now().astimezone().isoformat(),
        "split_dir": str(split_dir),
        "n_test": len(union),
        "n_unique": len(set(union)),
        "test_union_sha256": sha256_bytes(
            ",".join(str(cif_id) for cif_id in sorted(union)).encode("ascii")
        ),
        "folds": fold_hashes,
        "prereg": str(prereg) if prereg else None,
        "prereg_sha256": sha256_file(prereg) if prereg and prereg.exists() else None,
        "status": "sealed",
        "rule": "test may be read only once by an approved final evaluator",
    }
    seal_path = out_dir / "seal.json"
    seal_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    ledger = {
        "event": "seal_created",
        "version": args.version,
        "timestamp": payload["created_at"],
        "seal_sha256": sha256_file(seal_path),
        "previous": None,
    }
    (out_dir / "ledger.jsonl").write_text(
        json.dumps(ledger, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"sealed {args.version}: {seal_path}")
    print(f"n_test={payload['n_test']} union_sha256={payload['test_union_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
