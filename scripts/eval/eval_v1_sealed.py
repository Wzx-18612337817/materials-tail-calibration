#!/usr/bin/env python
"""Evaluate frozen v1 methods on the sealed test split exactly once.

This is the only script intended to read `splits_v1_stratified` test files.
It verifies the seal hashes before constructing test data, evaluates baseline,
Huber and tail-aware checkpoints, writes one long prediction CSV, and appends a
single final-evaluation record to the seal ledger.

Run in the cgcnn environment from the CGCNN repository root.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

# Ensure the workspace copy wins over an older train_cgcnn_fixed.py that may
# also exist in the CGCNN repository checkout.
_WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_WORKSPACE))

from calibration_controls import load_model, make_model, loader_for
from train_cgcnn_fixed import build_dataset, predict

DEFAULT_SPLIT = Path("/mnt/c/Users/HP/WorkBuddy/materials research/data/splits_v1_stratified")
DEFAULT_SEAL = Path("/mnt/c/Users/HP/WorkBuddy/materials research/sealed/v1_stratified/seal.json")
DEFAULT_RUNS = Path("/home/Wzx/matbench-wsp/runs/jdft2d/cgcnn_v1")
DEFAULT_OUT = Path("/home/Wzx/matbench-wsp/runs/jdft2d/cgcnn_v1_test")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", default=str(DEFAULT_SPLIT))
    parser.add_argument("--seal", default=str(DEFAULT_SEAL))
    parser.add_argument("--runs", default=str(DEFAULT_RUNS))
    parser.add_argument("--output", default=str(DEFAULT_OUT))
    parser.add_argument("--data-root", default="~/matbench-wsp/data/jdft2d")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--methods", nargs="+", default=["baseline", "huber", "tail_aware"])
    args = parser.parse_args()

    split_dir = Path(args.split_dir)
    seal_path = Path(args.seal)
    runs = Path(args.runs)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    with seal_path.open("r", encoding="utf-8") as handle:
        seal = json.load(handle)
    ledger_path = seal_path.parent / "ledger.jsonl"
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("event") == "final_evaluation":
                raise RuntimeError(
                    "This seal already has a final_evaluation record; "
                    "create a new prereg/version instead of reopening it."
                )
            if event.get("event") == "evaluation_started":
                raise RuntimeError(
                    "This seal has an incomplete evaluation_started record; "
                    "do not reopen it. Create a new prereg/version."
                )
    for filename, expected in seal["folds"].items():
        path = split_dir / filename
        actual = sha256_file(path)
        if actual != expected["sha256"]:
            raise ValueError(f"seal mismatch: {filename} expected {expected['sha256']} got {actual}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_rows = []
    metric_rows = []
    method_paths = {
        "baseline": runs / "fold_{fold}" / "seed_{seed}" / "model_best.pth.tar",
        "huber": runs / "fold_{fold}" / "seed_{seed}" / "v1_controls" / "huber" / "model_best.pth.tar",
        "tail_aware": runs / "fold_{fold}" / "seed_{seed}" / "v1_tail_aware" / "selected" / "model_best.pth.tar",
    }
    # Preflight all checkpoints before opening the test set, so a typo cannot
    # consume the one-time seal.
    for fold in range(5):
        for seed in range(3):
            for method in args.methods:
                checkpoint_path = Path(str(method_paths[method]).format(fold=fold, seed=seed))
                if not checkpoint_path.exists():
                    raise FileNotFoundError(checkpoint_path)

    started = {
        "event": "evaluation_started",
        "timestamp": datetime.now().astimezone().isoformat(),
        "seal_version": seal.get("version"),
        "seal_sha256": sha256_file(seal_path),
        "methods": args.methods,
    }
    with ledger_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(started, ensure_ascii=False) + "\n")

    for fold in range(5):
        # Build the fold data once, then reuse the test loader for all methods.
        train_set, val_set, test_set, _, _ = build_dataset(
            Path(args.data_root).expanduser().resolve(), split_dir, fold, include_test=True
        )
        test_loader = loader_for(test_set, args.batch_size, False)
        sample_structures, _, _ = train_set.dataset[train_set.indices[0]]

        for seed in range(3):
            for method in args.methods:
                checkpoint_path = Path(str(method_paths[method]).format(fold=fold, seed=seed))
                if not checkpoint_path.exists():
                    raise FileNotFoundError(checkpoint_path)
                checkpoint, state, saved_args, mean, std, _ = load_model(checkpoint_path)
                model = make_model(sample_structures, saved_args, device)
                model.load_state_dict(state)
                mae, rmse, rows = predict(model, test_loader, device, mean, std)
                for cif_id, target, prediction in rows:
                    all_rows.append(
                        {
                            "method": method,
                            "fold": fold,
                            "seed": seed,
                            "cif_id": cif_id,
                            "target": target,
                            "prediction": prediction,
                        }
                    )
                metric_rows.append(
                    {
                        "method": method,
                        "fold": fold,
                        "seed": seed,
                        "n": len(rows),
                        "mae": mae,
                        "rmse": rmse,
                    }
                )
                print(f"{method} fold={fold} seed={seed} n={len(rows)} mae={mae:.6f} rmse={rmse:.6f}")

    predictions_path = output / "v1_test_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    metrics_path = output / "v1_test_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metric_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metric_rows)

    manifest = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "seal_version": seal.get("version"),
        "seal_sha256": sha256_file(seal_path),
        "methods": args.methods,
        "n_prediction_rows": len(all_rows),
        "predictions_sha256": sha256_file(predictions_path),
        "metrics_sha256": sha256_file(metrics_path),
    }
    (output / "eval_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    ledger_path = seal_path.parent / "ledger.jsonl"
    ledger = {
        "event": "final_evaluation",
        **manifest,
        "previous": None,
    }
    if ledger_path.exists():
        lines = [line for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if lines:
            ledger["previous"] = hashlib.sha256(lines[-1].encode("utf-8")).hexdigest()
    with ledger_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(ledger, ensure_ascii=False) + "\n")

    print(f"Saved {predictions_path}")
    print(f"Saved {metrics_path}")
    print(f"Ledger: {ledger_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
