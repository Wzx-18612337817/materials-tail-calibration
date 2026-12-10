#!/usr/bin/env python
"""Evaluate a CGCNN checkpoint on a fixed fold split.

The default is validation-only.  Test evaluation is available only when
--split test or --split both is explicitly requested, so the test set cannot be
opened accidentally during iterative editing.

Run this from the CGCNN repository root, with train_cgcnn_fixed.py next to it.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cgcnn.data import collate_pool
from cgcnn.model import CrystalGraphConvNet
from train_cgcnn_fixed import build_dataset, predict


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_loader(subset, batch_size: int, cpu: bool):
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_pool,
        pin_memory=not cpu,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--data-root", default="~/matbench-wsp/data/jdft2d")
    parser.add_argument("--split-dir", default="~/matbench-wsp/data/splits")
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument(
        "--split",
        choices=("val", "test", "both"),
        default="val",
        help="Validation is the default; test must be requested explicitly.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    saved_args = checkpoint.get("args", {})
    if not isinstance(saved_args, dict):
        saved_args = {}

    fold = args.fold if args.fold is not None else saved_args.get("fold", 0)
    data_root = Path(args.data_root).expanduser().resolve()
    split_dir = Path(args.split_dir).expanduser().resolve()
    train_set, val_set, test_set, split_stats, _ = build_dataset(
        data_root, split_dir, int(fold)
    )

    mean = float(checkpoint.get("target_mean", split_stats["mean"]))
    std = float(checkpoint.get("target_std", split_stats["std"]))
    if std == 0:
        raise ValueError("target_std is zero.")

    atom_fea_len = int(saved_args.get("atom_fea_len", 64))
    h_fea_len = int(saved_args.get("h_fea_len", 128))
    n_conv = int(saved_args.get("n_conv", 3))
    n_h = int(saved_args.get("n_h", 1))
    sample_structures, _, _ = train_set.dataset[train_set.indices[0]]
    model = CrystalGraphConvNet(
        orig_atom_fea_len=sample_structures[0].shape[-1],
        nbr_fea_len=sample_structures[1].shape[-1],
        atom_fea_len=atom_fea_len,
        n_conv=n_conv,
        h_fea_len=h_fea_len,
        n_h=n_h,
        classification=False,
    )
    model.load_state_dict(state)
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    model.to(device)
    model.eval()

    splits = {}
    if args.split in ("val", "both"):
        splits["val"] = val_set
    if args.split in ("test", "both"):
        splits["test"] = test_set

    target_stats = {"mean": mean, "std": std}
    metrics = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "fold": int(fold),
        "saved_epoch": checkpoint.get("epoch"),
        "target_mean": mean,
        "target_std": std,
        "n_train": len(train_set),
        "n_val": len(val_set),
        "n_test": len(test_set),
        "splits": {},
    }

    for split_name, subset in splits.items():
        loader = make_loader(subset, args.batch_size, args.cpu)
        mae, rmse, rows = predict(model, loader, device, mean, std)
        predictions_path = output_dir / f"{split_name}_predictions.csv"
        with predictions_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("cif_id", "target", "prediction"))
            writer.writerows(rows)
        metrics["splits"][split_name] = {
            "n": len(rows),
            "mae": mae,
            "rmse": rmse,
            "predictions": str(predictions_path),
        }
        print(f"{split_name}: n={len(rows)} MAE={mae:.6f} RMSE={rmse:.6f}")

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(f"Outputs: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
