#!/usr/bin/env python
"""Run algorithmic calibration controls on one fixed CGCNN checkpoint.

Controls:
  baseline       no edit
  bias_only      search one constant output-bias shift on validation
  scale_only     search one global fc_out.weight scale on validation
  random_best    sample N random constrained edit plans, select best on validation
  ridge          fit a Ridge last-layer head on training hidden features
  huber          fit a Huber last-layer head on training hidden features

The test split is not read.  Run from the CGCNN repository root in the cgcnn env.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

# The script lives in the CGCNN repo root; weight_editor.py lives one level up.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from cgcnn.data import collate_pool
from cgcnn.model import CrystalGraphConvNet
from train_cgcnn_fixed import build_dataset, to_device
from weight_editor import SAFE_RANGES, apply_plan


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(
    checkpoint_path: Path,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], CrystalGraphConvNet, float, float, int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    saved_args = checkpoint.get("args", {})
    if not isinstance(saved_args, dict):
        saved_args = {}
    mean = float(checkpoint["target_mean"])
    std = float(checkpoint["target_std"])
    fold = int(saved_args.get("fold", 0))
    return checkpoint, state, saved_args, mean, std, fold


def make_model(
    sample_structures: tuple[torch.Tensor, ...],
    saved_args: dict[str, Any],
    device: torch.device,
) -> CrystalGraphConvNet:
    model = CrystalGraphConvNet(
        orig_atom_fea_len=sample_structures[0].shape[-1],
        nbr_fea_len=sample_structures[1].shape[-1],
        atom_fea_len=int(saved_args.get("atom_fea_len", 64)),
        n_conv=int(saved_args.get("n_conv", 3)),
        h_fea_len=int(saved_args.get("h_fea_len", 128)),
        n_h=int(saved_args.get("n_h", 1)),
        classification=False,
    )
    return model.to(device)


def loader_for(subset, batch_size: int, cpu: bool) -> DataLoader:
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_pool,
        pin_memory=not cpu,
    )


def evaluate_state(
    model: CrystalGraphConvNet,
    state: dict[str, torch.Tensor],
    loader: DataLoader,
    device: torch.device,
    mean: float,
    std: float,
) -> tuple[float, float, list[tuple[str, float, float]]]:
    model.load_state_dict(state)
    model.eval()
    targets: list[float] = []
    predictions: list[float] = []
    rows: list[tuple[str, float, float]] = []
    with torch.no_grad():
        for batch in loader:
            inputs, target, cif_ids = to_device(batch, device)
            output = model(*inputs)
            pred = output.detach().cpu().numpy().reshape(-1) * std + mean
            true = target.detach().cpu().numpy().reshape(-1)
            targets.extend(true.tolist())
            predictions.extend(pred.tolist())
            rows.extend(
                (str(cif_id), float(y), float(p))
                for cif_id, y, p in zip(cif_ids, true, pred)
            )
    mae = float(mean_absolute_error(targets, predictions))
    rmse = float(np.sqrt(mean_squared_error(targets, predictions)))
    return mae, rmse, rows


def collect_features(
    model: CrystalGraphConvNet,
    state: dict[str, torch.Tensor],
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model.load_state_dict(state)
    model.eval()
    captured: dict[str, torch.Tensor] = {}

    def hook(_module, inputs):
        captured["h"] = inputs[0].detach()

    handle = model.fc_out.register_forward_pre_hook(hook)
    features: list[np.ndarray] = []
    targets: list[float] = []
    ids: list[str] = []
    try:
        with torch.no_grad():
            for batch in loader:
                inputs, target, cif_ids = to_device(batch, device)
                model(*inputs)
                if "h" not in captured:
                    raise RuntimeError("fc_out hook did not capture hidden features.")
                features.append(captured["h"].cpu().numpy())
                targets.extend(target.detach().cpu().numpy().reshape(-1).tolist())
                ids.extend(str(cif_id) for cif_id in cif_ids)
    finally:
        handle.remove()
    return np.vstack(features), np.asarray(targets, dtype=float), ids


def save_control(
    checkpoint: dict[str, Any],
    state: dict[str, torch.Tensor],
    output_dir: Path,
    control: str,
    metrics: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> None:
    control_dir = output_dir / control
    control_dir.mkdir(parents=True, exist_ok=True)
    output_checkpoint = dict(checkpoint)
    output_checkpoint["state_dict"] = {
        name: tensor.detach().clone() for name, tensor in state.items()
    }
    output_checkpoint["control"] = control
    if extra:
        output_checkpoint["control_details"] = extra
    checkpoint_path = control_dir / "model_best.pth.tar"
    torch.save(output_checkpoint, checkpoint_path)
    metrics = dict(metrics)
    metrics["checkpoint"] = str(checkpoint_path)
    metrics["checkpoint_sha256"] = sha256_file(checkpoint_path)
    with (control_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def save_predictions(path: Path, rows: list[tuple[str, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("cif_id", "target", "prediction"))
        writer.writerows(rows)


def make_random_plan(rng: random.Random) -> list[dict[str, Any]]:
    n_edits = rng.randint(1, 3)
    plan: list[dict[str, Any]] = []
    used_bias = False
    for _ in range(n_edits):
        tensor = "fc_out.bias" if (not used_bias and rng.random() < 0.25) else "fc_out.weight"
        if tensor == "fc_out.bias":
            used_bias = True
            indices = [0]
        else:
            count = rng.randint(1, 16)
            indices = sorted(rng.sample(range(128), count))
        operation = rng.choice(["scale", "shift", "set"])
        low, high = SAFE_RANGES[operation]
        value = rng.uniform(low, high)
        plan.append(
            {
                "tensor": tensor,
                "operation": operation,
                "indices": indices,
                "value": float(value),
            }
        )
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="~/matbench-wsp/data/jdft2d")
    parser.add_argument("--split-dir", default="~/matbench-wsp/data/splits")
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--random-candidates", type=int, default=3)
    parser.add_argument("--random-seed", type=int, default=0)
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
        else checkpoint_path.parent / "controls"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    train_set, val_set, _test_set, _split_stats, _test_manifest = build_dataset(
        data_root, split_dir, fold, include_test=False
    )
    train_loader = loader_for(train_set, args.batch_size, args.cpu)
    val_loader = loader_for(val_set, args.batch_size, args.cpu)
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    sample_structures, _, _ = train_set.dataset[train_set.indices[0]]
    model = make_model(sample_structures, saved_args, device)

    summary: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "fold": fold,
        "n_train": len(train_set),
        "n_val": len(val_set),
        "target_mean": mean,
        "target_std": std,
    }

    baseline_mae, baseline_rmse, baseline_rows = evaluate_state(
        model, base_state, val_loader, device, mean, std
    )
    save_predictions(output_dir / "baseline" / "val_predictions.csv", baseline_rows)
    save_control(
        checkpoint,
        base_state,
        output_dir,
        "baseline",
        {"split": "val", "n": len(val_set), "mae": baseline_mae, "rmse": baseline_rmse},
    )
    summary["baseline"] = {"mae": baseline_mae, "rmse": baseline_rmse}
    print(f"baseline: MAE={baseline_mae:.6f} RMSE={baseline_rmse:.6f}")

    # Bias-only: shift output in normalized space.
    deltas = np.linspace(-0.05, 0.05, 101)
    bias_scores = []
    baseline_true = np.asarray([row[1] for row in baseline_rows])
    baseline_pred = np.asarray([row[2] for row in baseline_rows])
    for delta in deltas:
        shifted = baseline_pred + float(delta) * std
        mae = float(np.mean(np.abs(shifted - baseline_true)))
        bias_scores.append((mae, float(delta)))
    best_bias_mae, best_delta = min(bias_scores, key=lambda item: item[0])
    bias_state = {name: value.clone() for name, value in base_state.items()}
    bias_state["fc_out.bias"] = bias_state["fc_out.bias"] + best_delta
    bias_mae, bias_rmse, bias_rows = evaluate_state(
        model, bias_state, val_loader, device, mean, std
    )
    save_predictions(output_dir / "bias_only" / "val_predictions.csv", bias_rows)
    save_control(
        checkpoint,
        bias_state,
        output_dir,
        "bias_only",
        {"split": "val", "n": len(val_set), "mae": bias_mae, "rmse": bias_rmse},
        {"delta_normalized": best_delta, "grid": 101},
    )
    summary["bias_only"] = {
        "mae": bias_mae,
        "rmse": bias_rmse,
        "delta_normalized": best_delta,
    }
    print(f"bias_only: MAE={bias_mae:.6f} RMSE={bias_rmse:.6f} delta={best_delta:.6f}")

    # Scale-only: global fc_out.weight scaling.  Scaling weights does not
    # scale the existing bias, so convert the search to the exact formula.
    scales = np.linspace(0.95, 1.05, 101)
    base_bias = float(base_state["fc_out.bias"].detach().cpu().reshape(-1)[0])
    scale_scores = []
    for scale in scales:
        scaled = (
            float(scale) * (baseline_pred - mean)
            + (1.0 - float(scale)) * base_bias * std
            + mean
        )
        mae = float(np.mean(np.abs(scaled - baseline_true)))
        scale_scores.append((mae, float(scale)))
    best_scale_mae, best_scale = min(scale_scores, key=lambda item: item[0])
    scale_state = {name: value.clone() for name, value in base_state.items()}
    scale_state["fc_out.weight"] = scale_state["fc_out.weight"] * best_scale
    scale_mae, scale_rmse, scale_rows = evaluate_state(
        model, scale_state, val_loader, device, mean, std
    )
    save_predictions(output_dir / "scale_only" / "val_predictions.csv", scale_rows)
    save_control(
        checkpoint,
        scale_state,
        output_dir,
        "scale_only",
        {"split": "val", "n": len(val_set), "mae": scale_mae, "rmse": scale_rmse},
        {"scale": best_scale, "grid": 101},
    )
    summary["scale_only"] = {
        "mae": scale_mae,
        "rmse": scale_rmse,
        "scale": best_scale,
    }
    print(f"scale_only: MAE={scale_mae:.6f} RMSE={scale_rmse:.6f} scale={best_scale:.6f}")

    # Random constrained plans: select best validation MAE.
    rng = random.Random(args.random_seed)
    random_candidates = []
    random_best = None
    for candidate_index in range(args.random_candidates):
        plan = make_random_plan(rng)
        try:
            candidate_state, records = apply_plan(
                base_state, plan, {"fc_out.weight", "fc_out.bias"}
            )
            mae, rmse, rows = evaluate_state(
                model, candidate_state, val_loader, device, mean, std
            )
        except Exception as exc:
            random_candidates.append(
                {"candidate": candidate_index, "valid": False, "error": str(exc)}
            )
            continue
        random_candidates.append(
            {
                "candidate": candidate_index,
                "valid": True,
                "mae": mae,
                "rmse": rmse,
                "plan": plan,
                "records": records,
            }
        )
        if random_best is None or mae < random_best["mae"]:
            random_best = {
                "candidate": candidate_index,
                "mae": mae,
                "rmse": rmse,
                "plan": plan,
                "state": candidate_state,
                "records": records,
            }
    if random_best is None:
        raise RuntimeError("All random controls were invalid.")
    random_candidate_dir = output_dir / "random_best"
    random_candidate_dir.mkdir(parents=True, exist_ok=True)
    with (random_candidate_dir / "candidates.json").open("w", encoding="utf-8") as handle:
        json.dump(random_candidates, handle, indent=2, ensure_ascii=False)
    save_predictions(
        random_candidate_dir / "val_predictions.csv",
        evaluate_state(
            model, random_best["state"], val_loader, device, mean, std
        )[2],
    )
    save_control(
        checkpoint,
        random_best["state"],
        output_dir,
        "random_best",
        {
            "split": "val",
            "n": len(val_set),
            "mae": random_best["mae"],
            "rmse": random_best["rmse"],
        },
        {
            "candidate_index": random_best["candidate"],
            "plan": random_best["plan"],
            "records": random_best["records"],
            "candidates": len(random_candidates),
        },
    )
    summary["random_best"] = {
        "mae": random_best["mae"],
        "rmse": random_best["rmse"],
        "candidate_index": random_best["candidate"],
    }
    print(
        f"random_best: MAE={random_best['mae']:.6f} "
        f"RMSE={random_best['rmse']:.6f} candidate={random_best['candidate']}"
    )

    # Ridge / Huber last-layer fits on train features.
    train_features, train_targets, _ = collect_features(
        model, base_state, train_loader, device
    )
    val_features, val_targets, _ = collect_features(
        model, base_state, val_loader, device
    )
    train_y = (train_targets - mean) / std
    val_y = (val_targets - mean) / std
    scaler = StandardScaler().fit(train_features)
    train_scaled = scaler.transform(train_features)
    val_scaled = scaler.transform(val_features)

    alpha_grid = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
    for control, estimator_cls in (
        ("ridge", Ridge),
        ("huber", HuberRegressor),
    ):
        best = None
        for alpha in alpha_grid:
            if control == "ridge":
                estimator = estimator_cls(alpha=alpha)
            else:
                estimator = estimator_cls(
                    alpha=alpha,
                    epsilon=1.35,
                    max_iter=5000,
                    tol=1e-6,
                )
            estimator.fit(train_scaled, train_y)
            prediction = estimator.predict(val_scaled) * std + mean
            mae = float(mean_absolute_error(val_targets, prediction))
            rmse = float(np.sqrt(mean_squared_error(val_targets, prediction)))
            if best is None or mae < best["mae"]:
                best = {
                    "alpha": alpha,
                    "mae": mae,
                    "rmse": rmse,
                    "estimator": estimator,
                }
        estimator = best["estimator"]
        coef = np.asarray(estimator.coef_, dtype=float)
        intercept = float(estimator.intercept_)
        weight = (coef / scaler.scale_).reshape(1, -1)
        bias = intercept - float(np.dot(scaler.mean_ / scaler.scale_, coef))
        state = {name: value.clone() for name, value in base_state.items()}
        state["fc_out.weight"] = torch.tensor(
            weight, dtype=state["fc_out.weight"].dtype
        ).to(state["fc_out.weight"].device)
        state["fc_out.bias"] = torch.tensor(
            [bias], dtype=state["fc_out.bias"].dtype
        ).to(state["fc_out.bias"].device)
        mae, rmse, rows = evaluate_state(
            model, state, val_loader, device, mean, std
        )
        save_predictions(output_dir / control / "val_predictions.csv", rows)
        save_control(
            checkpoint,
            state,
            output_dir,
            control,
            {
                "split": "val",
                "n": len(val_set),
                "mae": mae,
                "rmse": rmse,
            },
            {
                "alpha": best["alpha"],
                "epsilon": 1.35 if control == "huber" else None,
                "coef": coef.tolist(),
                "intercept": intercept,
                "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist(),
            },
        )
        summary[control] = {"mae": mae, "rmse": rmse, "alpha": best["alpha"]}
        print(f"{control}: MAE={mae:.6f} RMSE={rmse:.6f} alpha={best['alpha']}")

    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(f"summary: {output_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
