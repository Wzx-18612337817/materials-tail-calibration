#!/usr/bin/env python
"""One-time sealed evaluation for v3 TailGate.

Reads v3 test only after seal verification.  Baseline, Huber, global tail, and
TailGate are evaluated; the gate threshold comes from the inner-fit selection
JSON, never from the test distribution.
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

DEFAULT_SPLIT = Path("/mnt/c/Users/HP/WorkBuddy/materials research/data/splits_v3_stratified")
DEFAULT_SEAL = Path("/mnt/c/Users/HP/WorkBuddy/materials research/sealed/v3_stratified/seal.json")
DEFAULT_RUNS = Path("/home/Wzx/matbench-wsp/runs/jdft2d/cgcnn_v3")
DEFAULT_GATE = Path("/mnt/c/Users/HP/WorkBuddy/materials research/artifacts/v3_gate/selection.json")
DEFAULT_OUT = Path("/home/Wzx/matbench-wsp/runs/jdft2d/cgcnn_v3_test")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", default=str(DEFAULT_SPLIT))
    parser.add_argument("--seal", default=str(DEFAULT_SEAL))
    parser.add_argument("--runs", default=str(DEFAULT_RUNS))
    parser.add_argument("--gate", default=str(DEFAULT_GATE))
    parser.add_argument("--output", default=str(DEFAULT_OUT))
    parser.add_argument("--data-root", default="~/matbench-wsp/data/jdft2d")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    split_dir = Path(args.split_dir)
    seal_path = Path(args.seal)
    runs = Path(args.runs)
    gate_path = Path(args.gate)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    ledger_path = seal_path.parent / "ledger.jsonl"
    ledger = [json.loads(x) for x in ledger_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if any(x.get("event") == "final_evaluation" for x in ledger):
        raise RuntimeError("v3 seal already has a final_evaluation")
    for filename, expected in seal["folds"].items():
        if sha(split_dir / filename) != expected["sha256"]:
            raise ValueError(f"seal mismatch: {filename}")

    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    for fold in range(5):
        for seed in range(3):
            base = runs / f"fold_{fold}" / f"seed_{seed}"
            for p in (base / "checkpoint.pth.tar", base / "heads" / "huber" / "model_best.pth.tar",
                      base / "heads" / "ridge" / "model_best.pth.tar"):
                if not p.exists():
                    raise FileNotFoundError(p)

    started = {
        "event": "evaluation_started",
        "timestamp": datetime.now().astimezone().isoformat(),
        "seal_version": seal.get("version"),
        "seal_sha256": sha(seal_path),
        "methods": ["baseline", "huber", "tail_global", "tailgate"],
    }
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(started, ensure_ascii=False) + "\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_rows = []
    metric_rows = []

    for fold in range(5):
        train_set, _val_set, test_set, _, _ = build_dataset(
            Path(args.data_root).expanduser().resolve(), split_dir, fold, include_test=True
        )
        test_loader = loader_for(test_set, args.batch_size, False)
        sample_structures, _, _ = train_set.dataset[train_set.indices[0]]
        # Load final outer checkpoint once to get architecture args.
        _ckpt0, _state0, saved_args, _, _, _ = load_model(
            runs / f"fold_{fold}" / "seed_0" / "checkpoint.pth.tar"
        )
        model = make_model(sample_structures, saved_args, device)

        per_seed = {s: {} for s in range(3)}
        for seed in range(3):
            base = runs / f"fold_{fold}" / f"seed_{seed}"
            ckpt, state, _, mean, std, _ = load_model(base / "checkpoint.pth.tar")
            _, _, baseline_rows = evaluate_state(model, state, test_loader, device, mean, std)
            _, _, huber_rows = evaluate_state(
                model, load_model(base / "heads" / "huber" / "model_best.pth.tar")[1],
                test_loader, device, mean, std,
            )
            _, _, tail_rows = evaluate_state(
                model, load_model(base / "heads" / "ridge" / "model_best.pth.tar")[1],
                test_loader, device, mean, std,
            )
            for (cid, y, p), (_, _, ph), (_, _, pt) in zip(baseline_rows, huber_rows, tail_rows):
                per_seed[seed][cid] = (float(y), float(p), float(ph), float(pt))

        ids = sorted(per_seed[0], key=lambda x: int(x))
        y = np.array([per_seed[0][c][0] for c in ids])
        base = np.array([np.mean([per_seed[s][c][1] for s in range(3)]) for c in ids])
        huber = np.array([np.mean([per_seed[s][c][2] for s in range(3)]) for c in ids])
        tail = np.array([np.mean([per_seed[s][c][3] for s in range(3)]) for c in ids])
        unc = np.array([np.std([per_seed[s][c][2] for s in range(3)], ddof=0) for c in ids])

        config = gate[str(fold)]
        chosen = config["chosen"]
        z = config["z"]
        score = (huber - z["huber_mean"]) / z["huber_std"] + chosen["beta"] * (
            (unc - z["uncertainty_mean"]) / z["uncertainty_std"]
        )
        threshold = config.get("score_threshold")
        gate_mask = score >= threshold if threshold is not None else np.zeros(len(ids), dtype=bool)
        corr = np.clip(tail - huber, -chosen["clip"], chosen["clip"]) if np.isfinite(chosen["clip"]) else (tail - huber)
        tailgate = huber + gate_mask * corr

        for method, pred in (("baseline", base), ("huber", huber), ("tail_global", tail), ("tailgate", tailgate)):
            err = pred - y
            all_rows.extend(
                {"method": method, "fold": fold, "cif_id": c, "target": float(yy), "prediction": float(pp)}
                for c, yy, pp in zip(ids, y, pred)
            )
            metric_rows.append({
                "method": method, "fold": fold, "n": len(ids),
                "mae": float(np.mean(np.abs(err))),
                "rmse": float(np.sqrt(np.mean(err * err))),
                "top10_mae": float(np.mean(np.abs(err[y > 199.9854]))),
                "top5_mae": float(np.mean(np.abs(err[y > 322.635]))),
                "severe_under_100": int(np.sum(err < -100)),
                "n_gate": int(gate_mask.sum()) if method == "tailgate" else 0,
            })
        print(f"fold={fold} baseline={metric_rows[-4]['mae']:.3f} huber={metric_rows[-3]['mae']:.3f} tailgate={metric_rows[-1]['mae']:.3f}")

    pred_path = out / "v3_test_predictions.csv"
    with pred_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    metrics_path = out / "v3_test_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metric_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metric_rows)

    manifest = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "seal_version": seal.get("version"),
        "seal_sha256": sha(seal_path),
        "predictions_sha256": sha(pred_path),
        "metrics_sha256": sha(metrics_path),
        "n_rows": len(all_rows),
    }
    (out / "eval_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    raw_lines = [x for x in ledger_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    final = {"event": "final_evaluation", **manifest,
             "previous": hashlib.sha256(raw_lines[-1].encode("utf-8")).hexdigest()}
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(final, ensure_ascii=False) + "\n")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
