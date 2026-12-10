#!/usr/bin/env python
"""Convert a Matbench JSON/JSON.GZ dataset to the CGCNN input layout.

Expected output layout:
  output/
    id_prop.csv          # no header: <id>,<target>
    0.cif, 1.cif, ...
    atom_init.json
    metadata.json
    index_map.csv        # original record index and optional source id
    folds.csv            # only when the source contains a fold field

The script is deliberately tolerant of the Matbench wrappers used by
different dataset releases. It expects each record to contain a pymatgen
``structure`` dictionary and a numeric target field.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
from pathlib import Path
from typing import Any

from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter


TARGET_KEYS = (
    "exfoliation_en",
    "target",
    "y",
    "value",
)


def load_payload(path: Path) -> Any:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def find_records(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        data = payload.get("data")
        columns = payload.get("columns")
        index = payload.get("index")

        # Matbench files are column-oriented:
        # {"columns": ["structure", "target"], "data": [[...], ...]}
        if (
            isinstance(data, list)
            and data
            and isinstance(data[0], (list, tuple))
            and isinstance(columns, list)
        ):
            if len(columns) != len(data[0]):
                raise ValueError(
                    "The number of columns does not match the first data row."
                )
            records: list[dict[str, Any]] = []
            for position, row in enumerate(data):
                if len(row) != len(columns):
                    raise ValueError(
                        f"Data row {position} has {len(row)} values; "
                        f"expected {len(columns)}."
                    )
                record = dict(zip(columns, row))
                if isinstance(index, list) and position < len(index):
                    record["id"] = index[position]
                records.append(record)
            return records

        for key in ("data", "records", "dataset"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
    raise ValueError(
        "Could not find a record list. Expected a top-level list or "
        "one of: data, records, dataset."
    )


def infer_target(record: dict[str, Any], requested: str | None) -> str:
    if requested:
        if requested not in record:
            raise KeyError(f"Requested target field {requested!r} is not in the record.")
        return requested
    for key in TARGET_KEYS:
        if key in record:
            return key
    numeric_keys = [
        key
        for key, value in record.items()
        if key not in {"structure", "id", "fold"} and isinstance(value, (int, float))
    ]
    if len(numeric_keys) == 1:
        return numeric_keys[0]
    raise KeyError(
        "Could not determine the target field. Pass --target explicitly. "
        f"Available keys: {sorted(record.keys())}"
    )


def parse_structure(value: Any) -> Structure:
    if isinstance(value, Structure):
        return value
    if isinstance(value, str):
        return Structure.from_str(value, fmt="cif")
    if isinstance(value, dict):
        # Some exports wrap the pymatgen dictionary once more.
        if "structure" in value and isinstance(value["structure"], dict):
            value = value["structure"]
        return Structure.from_dict(value)
    raise TypeError(f"Unsupported structure value of type {type(value).__name__}")


def find_atom_init(explicit: str | None) -> Path | None:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    here = Path(__file__).resolve().parent
    candidates = (
        here / "cgcnn" / "data" / "sample-regression" / "atom_init.json",
        here.parent / "cgcnn" / "data" / "sample-regression" / "atom_init.json",
        Path.home() / "matbench-wsp" / "src" / "cgcnn" / "data" / "sample-regression" / "atom_init.json",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Matbench .json or .json.gz file")
    parser.add_argument("--output", required=True, help="Output directory for CIF files")
    parser.add_argument("--target", default=None, help="Target field, e.g. exfoliation_en")
    parser.add_argument("--atom-init", default=None, help="Path to CGCNN atom_init.json")
    parser.add_argument(
        "--keep-all",
        action="store_true",
        help="Keep records with a missing/non-numeric target in index_map.csv only.",
    )
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    records = find_records(load_payload(input_path))
    if not records:
        raise ValueError("No records found in the input file.")

    target_key = infer_target(records[0], args.target)
    atom_init = find_atom_init(args.atom_init)
    if atom_init is None:
        raise FileNotFoundError(
            "atom_init.json was not found. Pass --atom-init or copy it from "
            "cgcnn/data/sample-regression/atom_init.json."
        )
    shutil.copy2(atom_init, output_dir / "atom_init.json")

    labels: list[tuple[str, float]] = []
    index_rows: list[tuple[str, str, str]] = []
    fold_rows: list[tuple[str, str]] = []
    skipped: list[tuple[int, str]] = []
    fold_key = "fold" if "fold" in records[0] else None

    for source_index, record in enumerate(records):
        if not isinstance(record, dict):
            skipped.append((source_index, "record is not an object"))
            continue
        try:
            structure = parse_structure(record["structure"])
            target = float(record[target_key])
            if target != target:  # NaN
                raise ValueError("target is NaN")
        except Exception as exc:  # keep converting the rest of the dataset
            skipped.append((source_index, str(exc)))
            if not args.keep_all:
                continue
            target = float("nan")
            structure = None

        output_id = str(len(labels))
        if structure is not None:
            CifWriter(structure, symprec=None).write_file(str(output_dir / f"{output_id}.cif"))
        labels.append((output_id, target))
        source_id = str(record.get("id", source_index))
        index_rows.append((output_id, str(source_index), source_id))
        if fold_key is not None and record.get(fold_key) is not None:
            fold_rows.append((output_id, str(record[fold_key])))

    with (output_dir / "id_prop.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerows(labels)

    with (output_dir / "index_map.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("cgcnn_id", "source_index", "source_id"))
        writer.writerows(index_rows)

    if fold_rows:
        with (output_dir / "folds.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("cgcnn_id", "fold"))
            writer.writerows(fold_rows)

    metadata = {
        "source": str(input_path),
        "target": target_key,
        "n_input_records": len(records),
        "n_written": len(labels),
        "n_skipped": len(skipped),
        "has_fold_field": fold_key is not None,
        "atom_init_source": str(atom_init),
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(f"Target field: {target_key}")
    print(f"Wrote {len(labels)} CIF files to {output_dir}")
    print(f"Skipped {len(skipped)} records")
    if fold_rows:
        print(f"Wrote folds.csv with {len(fold_rows)} rows")
    else:
        print("No fold field found; folds.csv was not written")
    if skipped:
        print("First skipped records:")
        for source_index, reason in skipped[:5]:
            print(f"  record {source_index}: {reason}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
