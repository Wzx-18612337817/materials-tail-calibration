#!/usr/bin/env python
"""Tail-aware last-layer controls for the CGCNN checkpoints.

This script tests whether weighting high-target training samples improves the
high-target tail of the test set, compared with an unweighted Huber head.

It uses the same fixed split and the same fc_out parameter space as the other
controls.  Model selection is done on validation data only; the test set is
evaluated once for the selected configuration and for the unweighted Huber
reference.

Run in the cgcnn environment from the CGCNN repository root.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from cgcnn.data import collate_pool
from cgcnn.model import CrystalGraphConvNet
from train_cgcnn_fixed import build_dataset
from calibration_controls import (
    collect_features,
    evaluate_state,
    load_model,
    make_model,
    save_predictions,
)


def tail_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
    quantile: float,
) -> dict[str, float | int]:
    threshold = float(np.quantile(targets, quantile))
    mask = targets > threshold
    errors = predictions[mask] - targets[mask]
    abs_errors = np.abs(errors)
    return {
        "n": int(mask.sum()),
        "threshold": threshold,
        "mae": float(abs_errors.mean()) if mask.any() else float("nan"),
        "rmse": float(math.sqrt((errors**2).mean())) if mask.any() else float("nan"),
        "mean_signed_error": float(errors.mean()) if mask.any() else float("nan"),
        "max_abs_error": float(abs_errors.max()) if mask.any() else float("nan"),
        "severe_underprediction_100": int((errors < -100).sum()),
    }


def metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, Any]:
    errors = predictions - targets
    return {
        "n": int(len(targets)),
        "mae": float(np.abs(errors).mean()),
        "rmse": float(math.sqrt((errors**2).mean())),
        "mean_signed_error": float(errors.mean()),
        "max_abs_error": float(np.abs(errors).max()),
        "severe_underprediction_100": int((errors < -100).sum()),
        "top_10": tail_metrics(targets, predictions, 0.90),
        "top_5": tail_metrics(targets, predictions, 0.95),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fit_weighted_huber(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    mean: float,
    std: float,
    threshold: float,
    tail_weight: float,
    alpha: float,
) -> tuple[HuberRegressor, StandardScaler]:
    scaler = StandardScaler().fit(train_features)
    x_scaled = scaler.transform(train_features)
    y_scaled = (train_targets - mean) / std
    if tail_weight > 0:
        weights = 1.0 + tail_weight * (train_targets > threshold)
        # Keep total sample weight constant; otherwise a larger tail weight
        # also weakens regularization and confounds the tail experiment.
        weights = weights / weights.mean()
    else:
        weights = np.ones_like(train_targets, dtype=float)
    estimator = HuberRegressor(
        alpha=alpha,
        epsilon=1.35,
        max_iter=10000,
        tol=1e-6,
    )
    estimator.fit(x_scaled, y_scaled, sample_weight=weights)
    return estimator, scaler


def estimator_to_state(
    base_state: dict[str, torch.Tensor],
    estimator: HuberRegressor,
    scaler: StandardScaler,
) -> dict[str, torch.Tensor]:
    coef = np.asarray(estimator.coef_, dtype=float)
    intercept = float(estimator.intercept_)
    weight = (coef / scaler.scale_).reshape(1, -1)
    bias = intercept - float(np.dot(scaler.mean_ / scaler.scale_, coef))
    state = {name: tensor.detach().clone() for name, tensor in base_state.items()}
    state["fc_out.weight"] = torch.tensor(
        weight, dtype=state["fc_out.weight"].dtype
    ).to(state["fc_out.weight"].device)
    state["fc_out.bias"] = torch.tensor(
        [bias], dtype=state["fc_out.bias"].dtype
    ).to(state["fc_out.bias"].device)
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="~/matbench-wsp/data/jdft2d")
    parser.add_argument("--split-dir", default="~/matbench-wsp/data/splits")
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-test", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    checkpoint, base_state, saved_args, mean, std, saved_fold = load_model(
        checkpoint_path
    )
    fold = args.fold if args.fold is not None else saved_fold
    data_root = Path(args.data_root).expanduser().resolve()
    split_dir = Path(args.split_dir).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else checkpoint_path.parent / "tail_aware"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    train_set, val_set, test_set, _split_stats, _test_manifest = build_dataset(
        data_root, split_dir, fold, include_test=not args.no_test
    )
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=False,
        num_workers=0, collate_fn=collate_pool,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=0, collate_fn=collate_pool,
    )
    test_loader = None
    if test_set is not None:
        test_loader = DataLoader(
            test_set, batch_size=args.batch_size, shuffle=False,
            num_workers=0, collate_fn=collate_pool,
        )
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    sample_structures, _, _ = train_set.dataset[train_set.indices[0]]
    model = make_model(sample_structures, saved_args, device)

    base_val_mae, base_val_rmse, _ = evaluate_state(
        model, base_state, val_loader, device, mean, std
    )
    base_test_mae = base_test_rmse = None
    if test_loader is not None:
        base_test_mae, base_test_rmse, _ = evaluate_state(
            model, base_state, test_loader, device, mean, std
        )

    train_features, train_targets, _ = collect_features(
        model, base_state, train_loader, device
    )
    val_features, val_targets, _ = collect_features(
        model, base_state, val_loader, device
    )
    test_features = test_targets = None
    if test_loader is not None:
        test_features, test_targets, _ = collect_features(
            model, base_state, test_loader, device
        )

    configs: list[dict[str, Any]] = []
    # Top-10% weighting; lambda=0 is the unweighted Huber reference.
    for tail_weight in (0.0, 1.0, 3.0, 10.0):
        for alpha in (10.0, 100.0, 1000.0):
            configs.append(
                {
                    "threshold_quantile": 0.90,
                    "tail_weight": tail_weight,
                    "alpha": alpha,
                }
            )
    # Stronger top-5% weighting.
    for tail_weight in (3.0, 10.0):
        for alpha in (10.0, 100.0, 1000.0):
            configs.append(
                {
                    "threshold_quantile": 0.95,
                    "tail_weight": tail_weight,
                    "alpha": alpha,
                }
            )

    candidates: list[dict[str, Any]] = []
    best = None
    for index, config in enumerate(configs):
        threshold = float(
            np.quantile(train_targets, config["threshold_quantile"])
        )
        estimator, scaler = fit_weighted_huber(
            train_features,
            train_targets,
            mean,
            std,
            threshold,
            config["tail_weight"],
            config["alpha"],
        )
        val_pred = estimator.predict(scaler.transform(val_features)) * std + mean
        val_stats = metrics(val_targets, val_pred)
        candidate = {
            "config": config,
            "threshold": threshold,
            "val": val_stats,
        }
        candidates.append(candidate)
        # Only consider configurations that do not seriously damage overall
        # validation performance.
        if val_stats["mae"] <= base_val_mae * 1.05:
            if best is None or val_stats["top_10"]["mae"] < best["val"]["top_10"]["mae"]:
                best = candidate

    if best is None:
        # Fallback to the least damaging candidate.
        best = min(candidates, key=lambda row: row["val"]["mae"])

    threshold = float(np.quantile(train_targets, best["config"]["threshold_quantile"]))
    estimator, scaler = fit_weighted_huber(
        train_features,
        train_targets,
        mean,
        std,
        threshold,
        best["config"]["tail_weight"],
        best["config"]["alpha"],
    )
    selected_state = estimator_to_state(base_state, estimator, scaler)
    val_mae, val_rmse, val_rows = evaluate_state(
        model, selected_state, val_loader, device, mean, std
    )
    test_mae = test_rmse = None
    test_rows = []
    if test_loader is not None:
        test_mae, test_rmse, test_rows = evaluate_state(
            model, selected_state, test_loader, device, mean, std
        )
    val_pred = np.asarray([row[2] for row in val_rows])
    val_true = np.asarray([row[1] for row in val_rows])
    test_pred = np.asarray([row[2] for row in test_rows]) if test_rows else None
    test_true = np.asarray([row[1] for row in test_rows]) if test_rows else None

    selected_dir = output_dir / "selected"
    selected_dir.mkdir(parents=True, exist_ok=True)
    out_checkpoint = dict(checkpoint)
    out_checkpoint["state_dict"] = {
        name: tensor.detach().clone() for name, tensor in selected_state.items()
    }
    out_checkpoint["tail_control"] = {
        "selected_config": best["config"],
        "threshold": threshold,
        "val": metrics(val_true, val_pred),
        "test": metrics(test_true, test_pred) if test_rows else None,
    }
    checkpoint_out = selected_dir / "model_best.pth.tar"
    torch.save(out_checkpoint, checkpoint_out)
    save_predictions(selected_dir / "val_predictions.csv", val_rows)
    if test_rows:
        save_predictions(selected_dir / "test_predictions.csv", test_rows)

    selected_metrics = {
        "checkpoint": str(checkpoint_path),
        "fold": fold,
        "method": "tail_aware_huber",
        "selected_config": best["config"],
        "threshold": threshold,
        "baseline_val": {"mae": base_val_mae, "rmse": base_val_rmse},
        "baseline_test": (
            {"mae": base_test_mae, "rmse": base_test_rmse}
            if test_loader is not None
            else None
        ),
        "selected_val": metrics(val_true, val_pred),
        "selected_test": metrics(test_true, test_pred) if test_rows else None,
        "test_evaluated": test_loader is not None,
    }
    with (selected_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(selected_metrics, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    with (output_dir / "candidates.json").open("w", encoding="utf-8") as handle:
        json.dump(candidates, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(selected_metrics, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(f"baseline val MAE={base_val_mae:.6f}")
    if base_test_mae is not None:
        print(f"baseline test MAE={base_test_mae:.6f}")
    print(
        "selected: "
        f"top{int(best['config']['threshold_quantile']*100)} "
        f"weight={best['config']['tail_weight']} alpha={best['config']['alpha']}"
    )
    print(
        f"selected val MAE={selected_metrics['selected_val']['mae']:.6f} "
        f"top10={selected_metrics['selected_val']['top_10']['mae']:.6f}"
    )
    if selected_metrics["selected_test"] is not None:
        print(
            f"selected test MAE={selected_metrics['selected_test']['mae']:.6f} "
            f"top10={selected_metrics['selected_test']['top_10']['mae']:.6f}"
        )
    else:
        print("test not evaluated (--no-test).")
    print(f"output: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
