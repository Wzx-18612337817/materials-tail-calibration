#!/usr/bin/env python
"""Material-level statistics for the v2 sealed test (one seed)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

PRED = Path("//wsl$/Ubuntu/home/Wzx/matbench-wsp/runs/jdft2d/cgcnn_v2_test/v2_test_predictions.csv")
SEAL = Path("C:/Users/HP/WorkBuddy/materials research/sealed/v2_stratified/seal.json")
OUT = Path("C:/Users/HP/WorkBuddy/materials research/frozen/v2_test")
METHODS = ("baseline", "huber")
B = 10000
SEED = 20261201


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", default=str(PRED))
    parser.add_argument("--seal", default=str(SEAL))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    pred_path = Path(args.pred)
    seal_path = Path(args.seal)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "tables").mkdir()

    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    ledger_path = seal_path.parent / "ledger.jsonl"
    ledger = [json.loads(x) for x in ledger_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    finals = [x for x in ledger if x.get("event") == "final_evaluation"]
    if len(finals) != 1:
        raise ValueError("expected one final_evaluation")
    final = finals[0]
    if sha(pred_path) != final["predictions_sha256"]:
        raise ValueError("predictions hash mismatch")
    if sha(seal_path) != final["seal_sha256"]:
        raise ValueError("seal hash mismatch")

    values = {m: {} for m in METHODS}
    targets: dict[str, float] = {}
    folds: dict[str, int] = {}
    with pred_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            cid, m = row["cif_id"], row["method"]
            if cid in targets and abs(targets[cid] - float(row["target"])) > 1e-9:
                raise ValueError("target mismatch")
            if cid in folds and folds[cid] != int(row["fold"]):
                raise ValueError("fold mismatch")
            targets[cid] = float(row["target"])
            folds[cid] = int(row["fold"])
            values[m][cid] = float(row["prediction"])
    if set(values["baseline"]) != set(values["huber"]):
        raise ValueError("method id mismatch")
    ids = sorted(targets, key=lambda x: int(x))
    if len(ids) != 636:
        raise ValueError(f"expected 636 materials, got {len(ids)}")

    y = np.array([targets[i] for i in ids])
    p = {m: np.array([values[m][i] for i in ids]) for m in METHODS}
    e = {m: p[m] - y for m in METHODS}
    ae = {m: np.abs(e[m]) for m in METHODS}

    def summary(mask=None):
        idx = np.arange(len(ids)) if mask is None else np.where(mask)[0]
        out_ = {}
        for m in METHODS:
            err = e[m][idx]
            a = np.abs(err)
            out_[m] = {
                "n": int(len(idx)),
                "mae": float(np.mean(a)),
                "rmse": float(np.sqrt(np.mean(err * err))),
                "median_ae": float(np.median(a)),
                "mean_signed_error": float(np.mean(err)),
                "max_abs_error": float(np.max(a)),
                "severe_under_100": int(np.sum(err < -100)),
            }
        return out_

    order = sorted(range(len(ids)), key=lambda i: (-y[i], int(ids[i])))
    k10, k5 = 64, 32
    mask10 = np.zeros(len(ids), dtype=bool); mask10[order[:k10]] = True
    mask5 = np.zeros(len(ids), dtype=bool); mask5[order[:k5]] = True
    overall, top10, top5 = summary(), summary(mask10), summary(mask5)

    rng = np.random.default_rng(SEED)
    boots = {"overall": [], "top10": [], "top5": []}
    for _ in range(B):
        idx = rng.integers(0, len(ids), len(ids))
        boots["overall"].append(float(np.mean(ae["huber"][idx] - ae["baseline"][idx])))
        for label, mask in (("top10", mask10), ("top5", mask5)):
            sub = np.where(mask)[0]
            sample = sub[rng.integers(0, len(sub), len(sub))]
            boots[label].append(float(np.mean(ae["huber"][sample] - ae["baseline"][sample])))

    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    comparisons = {}
    for label, h_mask, b_mask in (
        ("overall", np.ones(len(ids), dtype=bool), np.ones(len(ids), dtype=bool)),
        ("top10", mask10, mask10),
        ("top5", mask5, mask5),
    ):
        diff = ae["huber"][h_mask] - ae["baseline"][b_mask]
        comparisons[label] = {
            "delta": float(np.mean(diff)),
            "ci95": ci(boots[label]),
            "n": int(h_mask.sum()),
            "improved_materials": int(np.sum(diff < 0)),
        }

    # Severe 2x2.
    hb, bb = e["huber"] < -100, e["baseline"] < -100
    severe = {
        "both": int(np.sum(hb & bb)),
        "only_huber": int(np.sum(hb & ~bb)),
        "only_baseline": int(np.sum(~hb & bb)),
        "neither": int(np.sum(~hb & ~bb)),
    }
    n = severe["only_huber"] + severe["only_baseline"]
    severe["mcnemar_p"] = 1.0 if n == 0 else min(
        1.0, 2.0 * sum(math.comb(n, i) for i in range(min(severe["only_huber"], severe["only_baseline"]) + 1)) / 2 ** n
    )

    results = {
        "version": "v2_test",
        "inputs": {"predictions": str(pred_path), "predictions_sha256": sha(pred_path),
                   "seal": str(seal_path), "seal_sha256": sha(seal_path)},
        "protocol": {"B": B, "seed": SEED, "unit": "material", "k10": k10, "k5": k5,
                     "severe_threshold": -100},
        "overall": overall,
        "top10": top10,
        "top5": top5,
        "comparisons": comparisons,
        "severe_2x2": severe,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (out / "material_level.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cif_id", "fold", "target", "pred_baseline", "pred_huber",
                         "ae_baseline", "ae_huber", "error_baseline", "error_huber"])
        for j, cid in enumerate(ids):
            writer.writerow([cid, folds[cid], y[j], p["baseline"][j], p["huber"][j],
                             ae["baseline"][j], ae["huber"][j], e["baseline"][j], e["huber"][j]])
    for label, data in (("overall", overall), ("top10", top10), ("top5", top5)):
        with (out / "tables" / f"{label}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["method", "n", "mae", "rmse", "median_ae", "mean_signed_error",
                             "max_abs_error", "severe_under_100"])
            for m in METHODS:
                row = data[m]
                writer.writerow([m] + [row[k] for k in ("n", "mae", "rmse", "median_ae",
                                                       "mean_signed_error", "max_abs_error",
                                                       "severe_under_100")])
    print("wrote", out)
    print("overall", {m: round(overall[m]["mae"], 6) for m in METHODS})
    print("top10", {m: round(top10[m]["mae"], 6) for m in METHODS})
    print("top5", {m: round(top5[m]["mae"], 6) for m in METHODS})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
