#!/usr/bin/env python
"""Build v4 phonons splits.

Schemes:
  stratified: outer 5 folds stratified by target quantile bins, 60/20/20.
  group: outer 5 folds grouped by composition + atom count; val split by group.

Reads phonons data from this code-release package by default; writes split files locally.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ID_PROP = PACKAGE_ROOT / "data" / "phonons" / "id_prop.csv"
DEFAULT_RAW = PACKAGE_ROOT / "data" / "matbench_phonons.json.gz"
DEFAULT_OUT = PACKAGE_ROOT / "splits"
SEED = 20261215
N_FOLDS = 5


def read_labels(path: Path) -> list[tuple[int, float]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            cif_id, value = line.split(",", 1)
            rows.append((int(cif_id), float(value)))
    rows.sort()
    if [row[0] for row in rows] != list(range(len(rows))):
        raise ValueError("id_prop.csv ids are not contiguous 0..N-1")
    return rows


def read_groups(raw_path: Path) -> dict[int, str]:
    with gzip.open(raw_path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    data = payload["data"]
    groups: dict[int, str] = {}
    for index, row in enumerate(data):
        structure = row[0]
        counts = Counter()
        for site in structure.get("sites", []):
            for species in site.get("species", []):
                element = species.get("element")
                if element:
                    counts[element] += 1
        composition = "".join(f"{element}{counts[element]}" for element in sorted(counts))
        natoms = sum(counts.values())
        groups[index] = f"{composition}:{natoms}"
    return groups


def quantile_bins(labels: list[tuple[int, float]], n_bins: int = 5) -> dict[int, int]:
    ordered = sorted(labels, key=lambda row: row[1])
    bins: dict[int, int] = {}
    for rank, (cif_id, _) in enumerate(ordered):
        bins[cif_id] = min(n_bins - 1, rank * n_bins // len(ordered))
    return bins


def shuffled_by_bin(ids: list[int], bins: dict[int, int], rng: random.Random) -> list[int]:
    by_bin: dict[int, list[int]] = defaultdict(list)
    for cif_id in ids:
        by_bin[bins[cif_id]].append(cif_id)
    ordered: list[int] = []
    for bin_id in sorted(by_bin):
        values = by_bin[bin_id][:]
        rng.shuffle(values)
        ordered.extend(values)
    return ordered


def stratified_outer(labels: list[tuple[int, float]], seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    bins = quantile_bins(labels)
    ordered = shuffled_by_bin([row[0] for row in labels], bins, rng)
    folds = [[] for _ in range(N_FOLDS)]
    # Deal each quantile bin into the currently smallest fold.  This keeps the
    # target distribution approximately stratified while balancing fold sizes.
    for bin_id in sorted(set(bins.values())):
        group = [cif_id for cif_id in ordered if bins[cif_id] == bin_id]
        for cif_id in group:
            target = min(range(N_FOLDS), key=lambda index: (len(folds[index]), index))
            folds[target].append(cif_id)
    return folds


def stratified_train_val(remaining: list[int], labels: list[tuple[int, float]], seed: int) -> tuple[list[int], list[int]]:
    rng = random.Random(seed)
    bins = quantile_bins(labels)
    ordered = shuffled_by_bin(remaining, bins, rng)
    val: list[int] = []
    train: list[int] = []
    for bin_id in sorted(set(bins.values())):
        group = [cif_id for cif_id in ordered if bins[cif_id] == bin_id]
        n_val = max(1, round(len(group) * 0.25))
        val.extend(group[:n_val])
        train.extend(group[n_val:])
    return train, val


def group_outer(groups: dict[int, str], labels: list[tuple[int, float]], seed: int) -> list[list[int]]:
    # Assign whole groups greedily to the currently smallest fold.
    by_group: dict[str, list[int]] = defaultdict(list)
    for cif_id, _ in labels:
        by_group[groups[cif_id]].append(cif_id)
    ordered_groups = sorted(by_group.items(), key=lambda item: (-len(item[1]), item[0]))
    folds = [[] for _ in range(N_FOLDS)]
    for _, ids in ordered_groups:
        target = min(range(N_FOLDS), key=lambda index: (len(folds[index]), index))
        folds[target].extend(ids)
    return folds


def group_train_val(remaining: list[int], groups: dict[int, str], seed: int) -> tuple[list[int], list[int]]:
    by_group: dict[str, list[int]] = defaultdict(list)
    for cif_id in remaining:
        by_group[groups[cif_id]].append(cif_id)
    ordered_groups = sorted(by_group.items(), key=lambda item: (-len(item[1]), item[0]))
    val: list[int] = []
    train: list[int] = []
    target_val = round(len(remaining) * 0.25)
    for _, ids in ordered_groups:
        if len(val) + len(ids) <= target_val:
            val.extend(ids)
        else:
            train.extend(ids)
    # If group sizes make val too small, move the smallest training group(s).
    while len(val) < target_val * 0.8:
        candidates = [
            ids for _, ids in ordered_groups if ids and all(cif_id not in val for cif_id in ids)
        ]
        if not candidates:
            break
        smallest = min(candidates, key=len)
        val.extend(smallest)
        train = [cif_id for cif_id in train if cif_id not in set(smallest)]
    return train, val


def write_split(path: Path, ids: list[int], labels: dict[int, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("cif_id", "last_phdos_peak"))
        for cif_id in sorted(ids):
            writer.writerow((cif_id, labels[cif_id]))


def sha256_ids(ids: list[int]) -> str:
    digest = hashlib.sha256()
    digest.update(",".join(str(cif_id) for cif_id in sorted(ids)).encode("ascii"))
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id-prop", default=str(DEFAULT_ID_PROP))
    parser.add_argument("--raw", default=str(DEFAULT_RAW))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--scheme", choices=("stratified", "group", "both"), default="both")
    args = parser.parse_args()

    labels_rows = read_labels(Path(args.id_prop))
    labels = dict(labels_rows)
    all_ids = [cif_id for cif_id, _ in labels_rows]
    if args.scheme in ("group", "both"):
        groups = read_groups(Path(args.raw))
    else:
        groups = {}

    outputs = []
    schemes = ["stratified", "group"] if args.scheme == "both" else [args.scheme]
    for scheme in schemes:
        if scheme == "stratified":
            folds = stratified_outer(labels_rows, SEED)
        else:
            folds = group_outer(groups, labels_rows, SEED)

        out_dir = Path(args.out) / f"splits_v4_phonons_{scheme}" if scheme == "stratified" else Path(args.out) / "splits_v4_phonons_group"
        out_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "scheme": scheme,
            "dataset": "matbench_phonons",
            "target": "last phdos peak",
            "seed": SEED,
            "n_folds": N_FOLDS,
            "n_samples": len(all_ids),
            "fold_sizes": [],
            "folds": [],
        }

        test_union: list[int] = []
        for fold, test_ids in enumerate(folds):
            remaining = [cif_id for cif_id in all_ids if cif_id not in set(test_ids)]
            if scheme == "stratified":
                train_ids, val_ids = stratified_train_val(remaining, labels_rows, SEED + fold)
            else:
                train_ids, val_ids = group_train_val(remaining, groups, SEED + fold)

            assert not (set(train_ids) & set(val_ids))
            assert not (set(train_ids) & set(test_ids))
            assert not (set(val_ids) & set(test_ids))
            assert len(train_ids) + len(val_ids) + len(test_ids) == len(all_ids)

            write_split(out_dir / f"fold_{fold}_train.csv", train_ids, labels)
            write_split(out_dir / f"fold_{fold}_val.csv", val_ids, labels)
            write_split(out_dir / f"fold_{fold}_test.csv", test_ids, labels)
            metadata["fold_sizes"].append(
                {"fold": fold, "train": len(train_ids), "val": len(val_ids), "test": len(test_ids)}
            )
            metadata["folds"].append(
                {
                    "fold": fold,
                    "test_n": len(test_ids),
                    "test_ids_sha256": sha256_ids(test_ids),
                }
            )
            test_union.extend(test_ids)

        assert sorted(test_union) == list(range(len(all_ids)))
        metadata["test_union_n"] = len(set(test_union))
        metadata["test_union_sha256"] = sha256_ids(test_union)
        metadata["test_union_unique"] = len(set(test_union)) == len(test_union)
        (out_dir / "split_metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        outputs.append(out_dir)
        print(f"{scheme}: {out_dir} sizes={metadata['fold_sizes']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())


