#!/usr/bin/env python
"""Train one CGCNN fold from explicit fixed split manifests.

This script intentionally does not use main.py's random train/val/test
sampling.  It reads the manifests produced by make_folds.py and trains only on
the specified fold.  The outer test split is evaluated once after training.

Run from a copy of the CGCNN repository so that ``import cgcnn`` resolves to
the local package.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader, Subset

from cgcnn.data import CIFData, collate_pool
from cgcnn.model import CrystalGraphConvNet


def read_rows(path: Path, has_header: bool = False) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        for i, row in enumerate(reader):
            if not row:
                continue
            if has_header and i == 0:
                continue
            if len(row) < 2:
                raise ValueError(f"{path}: expected at least two columns")
            rows.append((row[0].strip(), row[1].strip()))
    return rows


def build_dataset(
    data_root: Path,
    split_dir: Path,
    fold: int,
    include_test: bool = True,
) -> tuple[Subset, Subset, Subset | None, dict[str, float], list[tuple[str, str]]]:
    # CIFData shuffles id_prop internally.  Restore the source order so that
    # the ids in the split manifests map to deterministic dataset indices.
    dataset = CIFData(str(data_root), random_seed=123)
    ordered_rows = read_rows(data_root / "id_prop.csv", has_header=False)
    dataset.id_prop_data = ordered_rows
    id_to_index = {cif_id: index for index, (cif_id, _) in enumerate(ordered_rows)}

    split_names = ("train", "val", "test") if include_test else ("train", "val")
    split_rows: dict[str, list[tuple[str, str]]] = {}
    for split in split_names:
        path = split_dir / f"fold_{fold}_{split}.csv"
        split_rows[split] = read_rows(path, has_header=True)

    subsets: dict[str, Subset] = {}
    for split, rows in split_rows.items():
        missing = [cif_id for cif_id, _ in rows if cif_id not in id_to_index]
        if missing:
            raise KeyError(f"{split} contains unknown CIF ids: {missing[:5]}")
        indices = [id_to_index[cif_id] for cif_id, _ in rows]
        subsets[split] = Subset(dataset, indices)

    train_targets = np.asarray([float(target) for _, target in split_rows["train"]])
    target_stats = {
        "mean": float(train_targets.mean()),
        "std": float(train_targets.std()),
    }
    if target_stats["std"] == 0:
        raise ValueError("Training target has zero standard deviation.")
    return (
        subsets["train"],
        subsets["val"],
        subsets.get("test"),
        target_stats,
        split_rows.get("test", []),
    )


def move_to_device(value, device: torch.device):
    """Recursively move tensors in tuples/lists/dicts to the target device.

    collate_pool returns crystal_atom_idx as a list of tensors, so moving only
    the top-level tuple is not sufficient.
    """
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    return value


def to_device(batch: tuple, device: torch.device):
    inputs, target, cif_ids = batch
    inputs = move_to_device(inputs, device)
    target = target.to(device)
    return inputs, target, cif_ids


def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    mean: float,
    std: float,
) -> tuple[float, float, list[tuple[str, float, float]]]:
    model.eval()
    all_targets: list[float] = []
    all_predictions: list[float] = []
    rows: list[tuple[str, float, float]] = []
    with torch.no_grad():
        for batch in loader:
            inputs, target, cif_ids = to_device(batch, device)
            output = model(*inputs)
            pred = output.detach().cpu().numpy().reshape(-1) * std + mean
            true = target.detach().cpu().numpy().reshape(-1)
            all_targets.extend(true.tolist())
            all_predictions.extend(pred.tolist())
            rows.extend(
                (str(cif_id), float(y), float(p))
                for cif_id, y, p in zip(cif_ids, true, pred)
            )
    mae = mean_absolute_error(all_targets, all_predictions)
    rmse = float(np.sqrt(mean_squared_error(all_targets, all_predictions)))
    return float(mae), rmse, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="~/matbench-wsp/data/jdft2d")
    parser.add_argument("--split-dir", default="~/matbench-wsp/data/splits")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--atom-fea-len", type=int, default=64)
    parser.add_argument("--h-fea-len", type=int, default=128)
    parser.add_argument("--n-conv", type=int, default=3)
    parser.add_argument("--n-h", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir",
        default="~/matbench-wsp/runs/jdft2d/cgcnn/fold_{fold}/seed_{seed}",
    )
    parser.add_argument("--no-test", action="store_true",
        help="Do not read or evaluate the test split (for v1 sealed training)."
    )
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    data_root = Path(args.data_root).expanduser().resolve()
    split_dir = Path(args.split_dir).expanduser().resolve()
    output_dir = Path(
        args.output_dir.format(fold=args.fold, seed=args.seed)
    ).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_set, val_set, test_set, target_stats, test_manifest = build_dataset(
        data_root, split_dir, args.fold, include_test=not args.no_test
    )
    mean, std = target_stats["mean"], target_stats["std"]

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_pool,
        pin_memory=not args.cpu,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_pool,
        pin_memory=not args.cpu,
    )
    test_loader = None
    if test_set is not None:
        test_loader = DataLoader(
            test_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_pool,
            pin_memory=not args.cpu,
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    sample_structures, _, _ = train_set.dataset[train_set.indices[0]]
    model = CrystalGraphConvNet(
        orig_atom_fea_len=sample_structures[0].shape[-1],
        nbr_fea_len=sample_structures[1].shape[-1],
        atom_fea_len=args.atom_fea_len,
        n_conv=args.n_conv,
        h_fea_len=args.h_fea_len,
        n_h=args.n_h,
        classification=False,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=args.weight_decay,
    )
    scheduler = MultiStepLR(
        optimizer,
        milestones=[max(1, args.epochs // 2)],
        gamma=0.1,
    )

    config = {
        "data_root": str(data_root),
        "split_dir": str(split_dir),
        "fold": args.fold,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "atom_fea_len": args.atom_fea_len,
        "h_fea_len": args.h_fea_len,
        "n_conv": args.n_conv,
        "n_h": args.n_h,
        "target_mean": mean,
        "target_std": std,
        "n_train": len(train_set),
        "n_val": len(val_set),
        "n_test": len(test_set) if test_set is not None else 0,
        "test_evaluated": test_set is not None,
    }
    with (output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    best_val_mae = float("inf")
    best_state = None
    best_epoch = -1
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            inputs, target, _ = to_device(batch, device)
            normalized_target = (target - mean) / std
            optimizer.zero_grad()
            output = model(*inputs)
            loss = criterion(output, normalized_target)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu())
            n_batches += 1
        scheduler.step()

        val_mae, val_rmse, _ = predict(model, val_loader, device, mean, std)
        train_loss = total_loss / max(n_batches, 1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_mae": val_mae,
                "val_rmse": val_rmse,
            }
        )
        print(
            f"epoch {epoch:03d} train_loss={train_loss:.6f} "
            f"val_mae={val_mae:.6f} val_rmse={val_rmse:.6f}"
        )

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            torch.save(
                {
                    "epoch": epoch,
                    "state_dict": best_state,
                    "best_val_mae": best_val_mae,
                    "target_mean": mean,
                    "target_std": std,
                    "args": config,
                },
                output_dir / "model_best.pth.tar",
            )

        torch.save(
            {
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "best_val_mae": best_val_mae,
                "target_mean": mean,
                "target_std": std,
                "args": config,
            },
            output_dir / "checkpoint.pth.tar",
        )

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint.")
    model.load_state_dict(best_state)

    # Always save validation predictions.  This is the only evaluation needed
    # during nested CV / model selection; test remains sealed when --no-test.
    val_mae_final, val_rmse_final, val_rows = predict(
        model, val_loader, device, mean, std
    )
    with (output_dir / "val_predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(("cif_id", "target", "prediction"))
        writer.writerows(val_rows)

    test_mae = None
    test_rmse = None
    if test_loader is not None:
        test_mae, test_rmse, test_rows = predict(
            model, test_loader, device, mean, std
        )
        with (output_dir / "test_predictions.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(("cif_id", "target", "prediction"))
            writer.writerows(test_rows)

    with (output_dir / "history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)

    metrics = {
        "fold": args.fold,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_val_mae": best_val_mae,
        "val_mae": val_mae_final,
        "val_rmse": val_rmse_final,
        "test_mae": test_mae,
        "test_rmse": test_rmse,
        "n_test": len(test_manifest) if test_manifest else 0,
        "test_evaluated": test_loader is not None,
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(f"Best epoch: {best_epoch}, val MAE: {best_val_mae:.6f}")
    if test_loader is not None:
        print(f"Test MAE: {test_mae:.6f}, test RMSE: {test_rmse:.6f}")
    else:
        print("Test split not evaluated (--no-test).")
    print(f"Outputs: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
