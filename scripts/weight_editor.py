#!/usr/bin/env python
"""Inspect a CGCNN checkpoint and apply a restricted weight edit.

The first version only permits edits to the final regression head:
    fc_out.weight
    fc_out.bias

Edit plan format (JSON, either one object or a list):
[
  {
    "tensor": "fc_out.weight",
    "operation": "scale",
    "indices": [0, 1, 2],
    "value": 1.02
  },
  {
    "tensor": "fc_out.bias",
    "operation": "shift",
    "indices": [0],
    "value": -0.01
  }
]

Indices are flattened indices. If indices is omitted, the operation applies to
all elements of that tensor. Supported operations are scale, shift, and set.

The script never overwrites the input checkpoint. It verifies that no
non-allowed tensor changed, records hashes and edit statistics, and writes the
modified checkpoint plus a JSON audit record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch


DEFAULT_ALLOWED = ("fc_out.weight", "fc_out.bias")
SAFE_RANGES = {
    "scale": (0.95, 1.05),
    "shift": (-0.05, 0.05),
    "set": (-0.10, 0.10),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint(path: Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict):
        state = checkpoint
        checkpoint = {"state_dict": state}
    else:
        raise TypeError("Checkpoint must contain a state_dict or be a state_dict.")
    return checkpoint, state


def tensor_summary(tensor: torch.Tensor) -> dict[str, Any]:
    data = tensor.detach().float().cpu()
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "numel": int(tensor.numel()),
        "mean": float(data.mean()),
        "std": float(data.std()) if data.numel() > 1 else 0.0,
        "min": float(data.min()),
        "max": float(data.max()),
    }


def inspect(checkpoint_path: Path, allowed: set[str]) -> None:
    checkpoint, state = load_checkpoint(checkpoint_path)
    print(f"checkpoint: {checkpoint_path}")
    print(f"sha256: {sha256_file(checkpoint_path)}")
    print(f"top-level keys: {list(checkpoint.keys())}")
    if "args" in checkpoint:
        print(f"args: {checkpoint['args']}")
    for key in ("epoch", "best_val_mae", "target_mean", "target_std"):
        if key in checkpoint:
            print(f"{key}: {checkpoint[key]}")
    print()
    for name, tensor in state.items():
        marker = "EDITABLE" if name in allowed else "frozen"
        if tensor.is_floating_point():
            summary = tensor_summary(tensor)
            print(
                f"{marker:8s} {name:35s} "
                f"shape={summary['shape']} "
                f"mean={summary['mean']:.6g} "
                f"std={summary['std']:.6g} "
                f"min={summary['min']:.6g} "
                f"max={summary['max']:.6g}"
            )
        else:
            print(f"{marker:8s} {name:35s} shape={list(tensor.shape)} dtype={tensor.dtype}")


def load_plan(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        plan = json.load(handle)
    if isinstance(plan, dict):
        plan = [plan]
    if not isinstance(plan, list) or not plan:
        raise ValueError("Edit plan must be a non-empty object or list of objects.")
    return plan


def apply_plan(
    state: dict[str, torch.Tensor],
    plan: list[dict[str, Any]],
    allowed: set[str],
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    edited = {name: tensor.detach().clone() for name, tensor in state.items()}
    records: list[dict[str, Any]] = []
    bias_edits = 0

    for number, operation in enumerate(plan, start=1):
        if not isinstance(operation, dict):
            raise TypeError(f"Edit {number} is not an object.")
        name = operation.get("tensor")
        op = operation.get("operation")
        value = operation.get("value")
        indices = operation.get("indices")
        if name not in allowed:
            raise PermissionError(
                f"Edit {number} targets {name!r}; allowed tensors are {sorted(allowed)}."
            )
        if name not in edited:
            raise KeyError(f"Tensor {name!r} is not in the checkpoint.")
        if op not in {"scale", "shift", "set"}:
            raise ValueError(f"Unsupported operation {op!r}.")
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"Edit {number} has a non-numeric value.") from exc
        if not torch.isfinite(torch.tensor(value)):
            raise ValueError(f"Edit {number} has a non-finite value.")
        low, high = SAFE_RANGES[op]
        if not low <= value <= high:
            raise ValueError(
                f"Edit {number}: {op} value {value} is outside [{low}, {high}]."
            )
        if name == "fc_out.bias":
            bias_edits += 1
            if bias_edits > 1:
                raise ValueError("At most one bias edit is allowed.")

        tensor = edited[name]
        flat = tensor.reshape(-1)
        if indices is None:
            selected = torch.ones_like(flat, dtype=torch.bool)
            selected_indices = list(range(flat.numel()))
        else:
            if not isinstance(indices, list) or not all(isinstance(i, int) for i in indices):
                raise TypeError(f"Edit {number} indices must be a list of integers.")
            if not indices:
                raise ValueError(f"Edit {number} has an empty indices list.")
            if min(indices) < 0 or max(indices) >= flat.numel():
                raise IndexError(
                    f"Edit {number} index outside tensor size {flat.numel()}."
                )
            selected = torch.zeros_like(flat, dtype=torch.bool)
            selected[torch.tensor(indices, dtype=torch.long)] = True
            selected_indices = indices

        old_values = flat[selected].clone()
        if op == "scale":
            flat[selected] = flat[selected] * value
        elif op == "shift":
            flat[selected] = flat[selected] + value
        else:
            flat[selected] = value
        if not torch.isfinite(flat).all():
            raise ValueError(f"Edit {number} produced non-finite values.")
        edited[name] = flat.reshape_as(tensor)

        records.append(
            {
                "edit": number,
                "tensor": name,
                "operation": op,
                "indices": selected_indices,
                "value": value,
                "old_mean": float(old_values.mean()),
                "new_mean": float(edited[name].reshape(-1)[selected].mean()),
                "changed_elements": len(selected_indices),
            }
        )

    for name, original in state.items():
        if name in allowed:
            continue
        if name not in edited:
            raise AssertionError(f"Frozen tensor {name!r} disappeared.")
        if not torch.equal(original, edited[name]):
            raise AssertionError(f"Frozen tensor {name!r} changed unexpectedly.")
    return edited, records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    inspect_parser = sub.add_parser("inspect")
    inspect_parser.add_argument("--checkpoint", required=True)
    inspect_parser.add_argument("--allowed", default=",".join(DEFAULT_ALLOWED))

    apply_parser = sub.add_parser("apply")
    apply_parser.add_argument("--checkpoint", required=True)
    apply_parser.add_argument("--edit-json", required=True)
    apply_parser.add_argument("--output", required=True)
    apply_parser.add_argument("--record", default=None)
    apply_parser.add_argument("--allowed", default=",".join(DEFAULT_ALLOWED))

    args = parser.parse_args()
    allowed = {item.strip() for item in args.allowed.split(",") if item.strip()}
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()

    if args.command == "inspect":
        inspect(checkpoint_path, allowed)
        return 0

    output_path = Path(args.output).expanduser().resolve()
    if output_path == checkpoint_path:
        raise ValueError("Output must be different from the input checkpoint.")
    checkpoint, state = load_checkpoint(checkpoint_path)
    plan = load_plan(Path(args.edit_json).expanduser().resolve())
    edited_state, records = apply_plan(state, plan, allowed)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_checkpoint = dict(checkpoint)
    output_checkpoint["state_dict"] = edited_state
    output_checkpoint["weight_edit"] = {
        "source": str(checkpoint_path),
        "source_sha256": sha256_file(checkpoint_path),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "allowed_tensors": sorted(allowed),
        "operations": records,
    }
    torch.save(output_checkpoint, output_path)

    record_path = (
        Path(args.record).expanduser().resolve()
        if args.record
        else output_path.with_name(output_path.name + ".edit.json")
    )
    with record_path.open("w", encoding="utf-8") as handle:
        json.dump(output_checkpoint["weight_edit"], handle, indent=2)
        handle.write("\n")

    print(f"source: {checkpoint_path}")
    print(f"output: {output_path}")
    print(f"record: {record_path}")
    print(f"sha256 before: {output_checkpoint['weight_edit']['source_sha256']}")
    print(f"sha256 after:  {sha256_file(output_path)}")
    print("edits:")
    for record in records:
        print(json.dumps(record, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
