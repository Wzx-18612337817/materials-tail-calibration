#!/usr/bin/env python
"""Fit Huber and Ridge heads on frozen final-outer CGCNN features.

The checkpoint must be the final-epoch `checkpoint.pth.tar`, not `model_best`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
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
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--alpha-huber", type=float, required=True)
    parser.add_argument("--alpha-ridge", type=float, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    data_root = Path(args.data_root).expanduser().resolve()
    split_dir = Path(args.split_dir).expanduser().resolve()
    out = Path(args.output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint, state, saved_args, mean, std, saved_fold = load_model(checkpoint_path)
    if saved_fold != args.fold:
        raise ValueError(f"checkpoint fold {saved_fold} != {args.fold}")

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
    train_scaled = scaler.transform(train_features)
    val_scaled = scaler.transform(val_features)

    summary = {
        "fold": args.fold,
        "seed": args.seed,
        "checkpoint": str(checkpoint_path),
        "baseline_val": {"mae": base_val_mae, "rmse": base_val_rmse},
        "heads": {},
    }

    for name, estimator in (
        ("huber", HuberRegressor(alpha=args.alpha_huber, epsilon=1.35, max_iter=5000, tol=1e-6)),
        ("ridge", Ridge(alpha=args.alpha_ridge)),
    ):
        estimator.fit(train_scaled, train_y)
        pred = estimator.predict(val_scaled) * std + mean
        mae = float(mean_absolute_error(val_targets, pred))
        rmse = float(np.sqrt(mean_squared_error(val_targets, pred)))
        coef = np.asarray(estimator.coef_, dtype=float)
        intercept = float(estimator.intercept_)
        weight = (coef / scaler.scale_).reshape(1, -1)
        bias = intercept - float(np.dot(scaler.mean_ / scaler.scale_, coef))
        new_state = {k: v.clone() for k, v in state.items()}
        new_state["fc_out.weight"] = torch.tensor(
            weight, dtype=state["fc_out.weight"].dtype
        ).to(state["fc_out.weight"].device)
        new_state["fc_out.bias"] = torch.tensor(
            [bias], dtype=state["fc_out.bias"].dtype
        ).to(state["fc_out.bias"].device)
        # Recreate rows through evaluate_state for consistent ordering.
        val_mae, val_rmse, rows = evaluate_state(
            model, new_state, val_loader, device, mean, std
        )
        save_predictions(out / name / "val_predictions.csv", rows)
        save_control(
            checkpoint,
            new_state,
            out,
            name,
            {"split": "val", "n": len(val_set), "mae": val_mae, "rmse": val_rmse},
            {"alpha": args.alpha_huber if name == "huber" else args.alpha_ridge,
             "estimator": name},
        )
        summary["heads"][name] = {
            "alpha": args.alpha_huber if name == "huber" else args.alpha_ridge,
            "val_mae": val_mae,
            "val_rmse": val_rmse,
        }
        print(f"fold={args.fold} seed={args.seed} {name} alpha={summary['heads'][name]['alpha']} val_mae={val_mae:.6f}")

    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
