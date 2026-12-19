#!/usr/bin/env python
"""Select TailGate (f, clip, beta) on inner OOF and apply to outer-val.

Reads inner controls' val predictions and final outer-head val predictions.
Does not read any test split.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

DEFAULT_ROOT = Path("//wsl$/Ubuntu/home/Wzx/matbench-wsp/runs/jdft2d")
DEFAULT_SPLIT = Path("C:/Users/HP/WorkBuddy/materials research/data/splits_v3_stratified")
DEFAULT_OUT = Path("C:/Users/HP/WorkBuddy/materials research/artifacts/v3_gate")
Q90 = 199.98543548583984


def read_pred(path: Path) -> dict[str, tuple[float, float]]:
    out = {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            out[str(row["cif_id"])] = (float(row["target"]), float(row["prediction"]))
    return out


def read_split(path: Path) -> dict[str, float]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return {str(row["cif_id"]): float(row["exfoliation_en"]) for row in csv.DictReader(handle)}


def score_arrays(h: np.ndarray, r: np.ndarray, y: np.ndarray, u: np.ndarray, f: float, c: float, beta: float, zmean: float, zstd: float, umean: float, ustd: float):
    score = (h - zmean) / zstd + beta * (u - umean) / ustd
    thresh = np.quantile(score, 1.0 - f)
    gate = score >= thresh
    correction = np.clip(r - h, -c, c) if math.isfinite(c) else (r - h)
    pred = h + gate * correction
    ae = np.abs(pred - y)
    top = y > Q90
    return {
        "overall_mae": float(np.mean(ae)),
        "top10_mae": float(np.mean(ae[top])) if top.any() else float("nan"),
        "top5_mae": float(np.mean(ae[y > 322.635])) if (y > 322.635).any() else float("nan"),
        "n_gate": int(gate.sum()),
        "gate_high": int((gate & top).sum()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default=str(DEFAULT_ROOT))
    parser.add_argument("--split-dir", default=str(DEFAULT_SPLIT))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    runs = Path(args.runs)
    split_dir = Path(args.split_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fs = (0.15, 0.20, 0.25)
    cs = (25.0, 50.0, 100.0, float("inf"))
    betas = (0.5, 1.0)
    selections = {}

    for outer in range(5):
        inner_ids = {}
        for inner in range(4):
            for seed in range(3):
                base = runs / "cgcnn_v3_inner" / f"outer_{outer}" / f"inner_{inner}"
                if seed == 0:
                    hpath = base / "controls" / "huber" / "val_predictions.csv"
                    rpath = base / "controls" / "ridge" / "val_predictions.csv"
                else:
                    hpath = base / f"seed_{seed}" / "controls" / "huber" / "val_predictions.csv"
                    rpath = base / f"seed_{seed}" / "controls" / "ridge" / "val_predictions.csv"
                hp, rp = read_pred(hpath), read_pred(rpath)
                for cid in hp:
                    if cid not in rp:
                        raise ValueError(f"missing ridge prediction {cid}")
                    inner_ids.setdefault(cid, {"y": hp[cid][0], "h": [], "r": []})
                    inner_ids[cid]["h"].append(hp[cid][1])
                    inner_ids[cid]["r"].append(rp[cid][1])

        ids = sorted(inner_ids, key=lambda x: int(x))
        y = np.array([inner_ids[c]["y"] for c in ids])
        h = np.array([np.mean(inner_ids[c]["h"]) for c in ids])
        r = np.array([np.mean(inner_ids[c]["r"]) for c in ids])
        u = np.array([np.std(inner_ids[c]["h"], ddof=0) for c in ids])
        zmean, zstd = float(np.mean(h)), float(np.std(h, ddof=0))
        umean, ustd = float(np.mean(u)), float(np.std(u, ddof=0))
        base_mae = float(np.mean(np.abs(h - y)))
        allowed = 1.01 * base_mae

        candidates = []
        for f in fs:
            for c in cs:
                for beta in betas:
                    m = score_arrays(h, r, y, u, f, c, beta, zmean, zstd, umean, ustd)
                    candidates.append({"f": f, "clip": c, "beta": beta, **m})
        valid = [x for x in candidates if x["overall_mae"] <= allowed]
        if valid:
            chosen = min(valid, key=lambda x: x["top10_mae"])
            fallback = False
        else:
            chosen = {"f": 0.0, "clip": 50.0, "beta": 0.5, "overall_mae": base_mae,
                      "top10_mae": float(np.mean(np.abs(h[y > Q90] - y[y > Q90]))),
                      "top5_mae": float(np.mean(np.abs(h[y > 322.635] - y[y > 322.635]))),
                      "n_gate": 0, "gate_high": 0}
            fallback = True

        # Apply chosen config to final outer-val, using 3 final seeds.
        val_by_seed = []
        for seed in range(3):
            p = runs / "cgcnn_v3" / f"fold_{outer}" / f"seed_{seed}" / "heads"
            val_by_seed.append((read_pred(p / "huber" / "val_predictions.csv"),
                                read_pred(p / "ridge" / "val_predictions.csv")))
        val_ids = sorted(val_by_seed[0][0], key=lambda x: int(x))
        vy = np.array([val_by_seed[0][0][c][0] for c in val_ids])
        vh = np.array([np.mean([s[0][c][1] for s in val_by_seed]) for c in val_ids])
        vr = np.array([np.mean([s[1][c][1] for s in val_by_seed]) for c in val_ids])
        vu = np.array([np.std([s[0][c][1] for s in val_by_seed], ddof=0) for c in val_ids])
        val_metrics = score_arrays(vh, vr, vy, vu, chosen["f"], chosen["clip"], chosen["beta"],
                                   zmean, zstd, umean, ustd)
        with (out / f"fold_{outer}_gate_val_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("cif_id", "target", "huber", "tail", "tailgate"))
            score = (vh - zmean) / zstd + chosen["beta"] * (vu - umean) / ustd
            gate = score >= np.quantile(score, 1.0 - chosen["f"]) if chosen["f"] > 0 else np.zeros(len(vh), dtype=bool)
            pred = vh + gate * (np.clip(vr - vh, -chosen["clip"], chosen["clip"]) if math.isfinite(chosen["clip"]) else (vr - vh))
            for c, yy, hh, rr, pp in zip(val_ids, vy, vh, vr, pred):
                writer.writerow((c, yy, hh, rr, pp))
        score_all = (h - zmean) / zstd + chosen["beta"] * (u - umean) / ustd
        score_threshold = float(np.quantile(score_all, 1.0 - chosen["f"])) if chosen["f"] > 0 else None
        selections[str(outer)] = {
            "fallback_no_gate": fallback,
            "chosen": chosen,
            "score_threshold": score_threshold,
            "z": {
                "huber_mean": zmean,
                "huber_std": zstd,
                "uncertainty_mean": umean,
                "uncertainty_std": ustd,
            },
            "inner_huber_mae": base_mae,
            "inner_n": len(ids),
            "outer_val": val_metrics,
        }
        print(f"outer={outer} fallback={fallback} chosen={chosen} val={val_metrics}")

    (out / "selection.json").write_text(
        json.dumps(selections, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("wrote", out / "selection.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
