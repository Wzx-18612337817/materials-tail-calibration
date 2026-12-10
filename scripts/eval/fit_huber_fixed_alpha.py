#!/usr/bin/env python
"""Fit a Huber last-layer head with a fixed alpha selected by inner CV.

Reads train/val only.  Saves a fixed-alpha Huber checkpoint and validation
predictions for v2 outer folds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler

from calibration_controls import (
    collect_features,
    evaluate_state,
    load_model,
    make_model,
    save_control,
    save_predictions,
    loader_for,
)
from train_cgcnn_fixed import build_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split-dir", required=True)
    parser.add_argument("--data-root", default="~/matbench-wsp/data/jdft2d")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    data_root = Path(args.data_root).expanduser().resolve()
    split_dir = Path(args.split_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint, state, saved_args, mean, std, saved_fold = load_model(checkpoint_path)
    if saved_fold != args.fold:
        raise ValueError(f"checkpoint fold {saved_fold} != requested {args.fold}")

    train_set, val_set, _test_set, _, _ = build_dataset(
        data_root, split_dir, args.fold, include_test=False
    )
    train_loader = loader_for(train_set, args.batch_size, False)
    val_loader = loader_for(val_set, args.batch_size, False)
    sample_structures, _, _ = train_set.dataset[train_set.indices[0]]
    model = make_model(sample_structures, saved_args, device)

    base_val_mae, base_val_rmse, _ = evaluate_state(
        model, state, val_loader, device, mean, std
    )
    train_features, train_targets, _ = collect_features(model, state, train_loader, device)
    val_features, val_targets, _ = collect_features(model, state, val_loader, device)
    train_y = (train_targets - mean) / std
    scaler = StandardScaler().fit(train_features)
    estimator = HuberRegressor(
        alpha=args.alpha, epsilon=1.35, max_iter=5000, tol=1e-6
    )
    estimator.fit(scaler.transform(train_features), train_y)
    coef = np.asarray(estimator.coef_, dtype=float)
    intercept = float(estimator.intercept_)
    weight = (coef / scaler.scale_).reshape(1, -1)
    bias = intercept - float(np.dot(scaler.mean_ / scaler.scale_, coef))
    new_state = {name: value.clone() for name, value in state.items()}
    new_state["fc_out.weight"] = torch.tensor(
        weight, dtype=state["fc_out.weight"].dtype
    ).to(state["fc_out.weight"].device)
    new_state["fc_out.bias"] = torch.tensor(
        [bias], dtype=state["fc_out.bias"].dtype
    ).to(state["fc_out.bias"].device)

    val_mae, val_rmse, val_rows = evaluate_state(
        model, new_state, val_loader, device, mean, std
    )
    save_predictions(output_dir / "huber_fixed" / "val_predictions.csv", val_rows)
    save_control(
        checkpoint,
        new_state,
        output_dir,
        "huber_fixed",
        {
            "split": "val",
            "n": len(val_set),
            "mae": val_mae,
            "rmse": val_rmse,
        },
        {"alpha": args.alpha, "epsilon": 1.35},
    )
    metrics = {
        "fold": args.fold,
        "method": "huber_fixed",
        "alpha": args.alpha,
        "baseline_val": {"mae": base_val_mae, "rmse": base_val_rmse},
        "huber_val": {"mae": val_mae, "rmse": val_rmse},
        "test_evaluated": False,
    }
    (output_dir / "huber_fixed" / "summary.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"fold={args.fold} alpha={args.alpha} "
        f"baseline={base_val_mae:.6f} huber={val_mae:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
