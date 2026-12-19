#!/usr/bin/env python
"""Create inner CV folds for each outer fold of a v2 split.

For each outer fold, combine the outer train+val materials and split them into
4 inner folds (75/25 train/val).  The outer test is never read.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

DEFAULT_SPLIT = Path("C:/Users/HP/WorkBuddy/materials research/data/splits_v3_stratified")
DEFAULT_OUT = Path("C:/Users/HP/WorkBuddy/materials research/data/splits_v3_inner")
SEED = 20261210


def read_rows(path: Path) -> list[tuple[int, float]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return [(int(row["cif_id"]), float(row["exfoliation_en"])) for row in csv.DictReader(handle)]


def write_rows(path: Path, rows: list[tuple[int, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("cif_id", "exfoliation_en"))
        writer.writerows(sorted(rows))


def quantile_bins(rows: list[tuple[int, float]], n_bins: int = 5) -> dict[int, int]:
    ordered = sorted(rows, key=lambda row: row[1])
    return {cif_id: min(n_bins - 1, rank * n_bins // len(ordered)) for rank, (cif_id, _) in enumerate(ordered)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", default=str(DEFAULT_SPLIT))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--inner-folds", type=int, default=4)
    args = parser.parse_args()

    split_dir = Path(args.split_dir)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    metadata = {"seed": SEED, "inner_folds": args.inner_folds, "outer": {}}

    for outer in range(5):
        train = read_rows(split_dir / f"fold_{outer}_train.csv")
        val = read_rows(split_dir / f"fold_{outer}_val.csv")
        combined = train + val
        bins = quantile_bins(combined)
        rng = random.Random(SEED + outer)
        by_bin: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for row in combined:
            by_bin[bins[row[0]]].append(row)
        ordered: list[tuple[int, float]] = []
        for bin_id in sorted(by_bin):
            rows = by_bin[bin_id][:]
            rng.shuffle(rows)
            ordered.extend(rows)

        folds: list[list[tuple[int, float]]] = [[] for _ in range(args.inner_folds)]
        for index, row in enumerate(ordered):
            folds[index % args.inner_folds].append(row)

        outer_dir = out_root / f"outer_{outer}"
        metadata["outer"][str(outer)] = []
        for inner, val_rows in enumerate(folds):
            val_ids = {row[0] for row in val_rows}
            train_rows = [row for row in combined if row[0] not in val_ids]
            write_rows(outer_dir / f"fold_{inner}_train.csv", train_rows)
            write_rows(outer_dir / f"fold_{inner}_val.csv", val_rows)
            metadata["outer"][str(outer)].append(
                {"inner": inner, "train": len(train_rows), "val": len(val_rows)}
            )

    (out_root / "inner_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {out_root}")
    for outer, rows in metadata["outer"].items():
        print("outer", outer, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
