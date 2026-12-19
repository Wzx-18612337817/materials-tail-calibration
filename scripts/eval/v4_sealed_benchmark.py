#!/usr/bin/env python
"""Sealed benchmark evaluation for a v4 dataset (baseline / Huber / tail).

Reads the test split once, after seal verification.  No gate, no tuning.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from calibration_controls import evaluate_state, load_model, loader_for, make_model
from train_cgcnn_fixed import build_dataset


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", required=True)
    parser.add_argument("--seal", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    split_dir = Path(args.split_dir)
    seal_path = Path(args.seal)
    runs = Path(args.runs)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    ledger_path = seal_path.parent / "ledger.jsonl"
    ledger = [json.loads(x) for x in ledger_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if any(x.get("event") == "final_evaluation" for x in ledger):
        raise RuntimeError("seal already has a final_evaluation")
    for filename, expected in seal["folds"].items():
        if sha(split_dir / filename) != expected["sha256"]:
            raise ValueError(f"seal mismatch: {filename}")

    for fold in range(5):
        base = runs / f"fold_{fold}" / "seed_0"
        for p in (base / "model_best.pth.tar",
                  base / "heads" / "huber" / "model_best.pth.tar",
                  base / "heads" / "ridge" / "model_best.pth.tar"):
            if not p.exists():
                raise FileNotFoundError(p)

    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "event": "evaluation_started",
            "timestamp": datetime.now().astimezone().isoformat(),
            "seal_version": seal.get("version"),
            "seal_sha256": sha(seal_path),
            "methods": ["baseline", "huber", "tail"],
        }, ensure_ascii=False) + "\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows, metrics = [], []
    for fold in range(5):
        train_set, _val_set, test_set, _, _ = build_dataset(
            Path(args.data_root).expanduser().resolve(), split_dir, fold, include_test=True
        )
        test_loader = loader_for(test_set, args.batch_size, False)
        sample_structures, _, _ = train_set.dataset[train_set.indices[0]]
        _ckpt, _state, saved_args, _mean, _std, _ = load_model(
            runs / f"fold_{fold}" / "seed_0" / "model_best.pth.tar"
        )
        model = make_model(sample_structures, saved_args, device)
        for method in ("baseline", "huber", "tail"):
            if method == "baseline":
                ckpt = runs / f"fold_{fold}" / "seed_0" / "model_best.pth.tar"
            else:
                head_dir = "ridge" if method == "tail" else method
                ckpt = runs / f"fold_{fold}" / "seed_0" / "heads" / head_dir / "model_best.pth.tar"
            _, state, _, mean, std, _ = load_model(ckpt)
            mae, rmse, pred_rows = evaluate_state(model, state, test_loader, device, mean, std)
            ids = [x[0] for x in pred_rows]
            y = np.array([x[1] for x in pred_rows])
            p = np.array([x[2] for x in pred_rows])
            err = p - y
            q90, q95 = float(np.quantile(y, 0.90)), float(np.quantile(y, 0.95))
            metrics.append({
                "method": method, "fold": fold, "n": len(ids),
                "mae": float(mae), "rmse": float(rmse),
                "top10_mae": float(np.mean(np.abs(err[y > q90]))),
                "top5_mae": float(np.mean(np.abs(err[y > q95]))),
                "severe": int(np.sum(err < -100)),
            })
            for cid, yy, pp in zip(ids, y, p):
                rows.append({"method": method, "fold": fold, "cif_id": cid,
                             "target": float(yy), "prediction": float(pp)})
        print(f"fold={fold} done")

    pred_path = out / "v4_test_predictions.csv"
    with pred_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    metrics_path = out / "v4_test_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
        w.writeheader(); w.writerows(metrics)

    manifest = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "seal_version": seal.get("version"),
        "seal_sha256": sha(seal_path),
        "predictions_sha256": sha(pred_path),
        "metrics_sha256": sha(metrics_path),
        "n_rows": len(rows),
    }
    (out / "eval_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    raw = [x for x in ledger_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "final_evaluation", **manifest,
                            "previous": hashlib.sha256(raw[-1].encode("utf-8")).hexdigest()},
                           ensure_ascii=False) + "\n")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
