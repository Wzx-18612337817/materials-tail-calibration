#!/usr/bin/env python
"""Frozen material-level statistics for the v1.1 sealed test.

Read-only on the prediction/seal/ledger files.  Writes only under
`frozen/v1_test_v1.1/`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

DEFAULT_PRED = Path(
    "//wsl$/Ubuntu/home/Wzx/matbench-wsp/runs/jdft2d/cgcnn_v1_test_v1.1/v1_test_predictions.csv"
)
DEFAULT_SEAL = Path(
    "C:/Users/HP/WorkBuddy/materials research/sealed/v1_stratified_v1.1/seal.json"
)
DEFAULT_OUT = Path("C:/Users/HP/WorkBuddy/materials research/frozen/v1_test_v1.1")
METHODS = ("baseline", "huber", "tail_aware")
B = 10000
SEED = 20261129


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (center - half, center + half)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return min(1.0, 2.0 * tail / (2 ** n))


def load_long(path: Path) -> tuple[dict[str, dict[str, dict]], dict[str, float], dict[str, int]]:
    values: dict[str, dict[str, list[float]]] = {}
    targets: dict[str, float] = {}
    folds: dict[str, int] = {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            method = row["method"]
            cif_id = row["cif_id"]
            fold = int(row["fold"])
            y = float(row["target"])
            p = float(row["prediction"])
            if cif_id in targets and abs(targets[cif_id] - y) > 1e-9:
                raise ValueError(f"inconsistent target for {cif_id}")
            if cif_id in folds and folds[cif_id] != fold:
                raise ValueError(f"inconsistent fold for {cif_id}")
            targets[cif_id] = y
            folds[cif_id] = fold
            values.setdefault(method, {}).setdefault(cif_id, []).append(p)
    if set(values) != set(METHODS):
        raise ValueError(f"methods mismatch: {set(values)}")
    if len(targets) != 636:
        raise ValueError(f"expected 636 materials, got {len(targets)}")
    for method in METHODS:
        if set(values[method]) != set(targets):
            raise ValueError(f"{method} material set mismatch")
        for cif_id, preds in values[method].items():
            if len(preds) != 3:
                raise ValueError(f"{method}/{cif_id} has {len(preds)} seeds")
    return values, targets, folds


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", default=str(DEFAULT_PRED))
    parser.add_argument("--seal", default=str(DEFAULT_SEAL))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--bootstrap", type=int, default=B)
    args = parser.parse_args()

    pred_path = Path(args.pred)
    seal_path = Path(args.seal)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "tables").mkdir()

    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    ledger_path = seal_path.parent / "ledger.jsonl"
    ledger_lines = [line for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ledger = [json.loads(line) for line in ledger_lines]
    finals = [event for event in ledger if event.get("event") == "final_evaluation"]
    if len(finals) != 1:
        raise ValueError(f"expected exactly one final_evaluation, got {len(finals)}")
    final = finals[0]
    pred_hash = sha256_file(pred_path)
    if pred_hash != final["predictions_sha256"]:
        raise ValueError("prediction hash does not match final ledger")
    if sha256_file(seal_path) != final["seal_sha256"]:
        raise ValueError("seal hash does not match final ledger")

    values, targets, folds = load_long(pred_path)
    ids = sorted(targets, key=lambda cid: int(cid))
    n = len(ids)
    y = np.array([targets[cid] for cid in ids], dtype=float)
    pred = {
        method: np.array(
            [np.mean(values[method][cid]) for cid in ids], dtype=float
        )
        for method in METHODS
    }
    seed_sd = {
        method: np.array(
            [np.std(values[method][cid], ddof=0) for cid in ids], dtype=float
        )
        for method in METHODS
    }
    ae = {method: np.abs(pred[method] - y) for method in METHODS}
    error = {method: pred[method] - y for method in METHODS}

    # Fixed global top-k membership, tie broken by cif_id (ids are sorted).
    order = sorted(range(n), key=lambda i: (-y[i], int(ids[i])))
    k10 = 64
    k5 = 32
    top10_idx = np.array(order[:k10], dtype=int)
    top5_idx = np.array(order[:k5], dtype=int)
    if len(top10_idx) != 64 or len(top5_idx) != 32:
        raise ValueError("top-k size mismatch")

    def tail_mask(idx: np.ndarray) -> np.ndarray:
        mask = np.zeros(n, dtype=bool)
        mask[idx] = True
        return mask

    top10_mask = tail_mask(top10_idx)
    top5_mask = tail_mask(top5_idx)

    def metrics_for(mask: np.ndarray | None = None) -> dict:
        if mask is None:
            idx = np.arange(n)
        else:
            idx = np.where(mask)[0]
        out_metrics = {}
        for method in METHODS:
            e = error[method][idx]
            a = np.abs(e)
            severe_count = int(np.sum(e < -100))
            out_metrics[method] = {
                "n": int(len(idx)),
                "mae": float(np.mean(a)),
                "rmse": float(np.sqrt(np.mean(e * e))),
                "median_ae": float(np.median(a)),
                "mean_signed_error": float(np.mean(e)),
                "max_abs_error": float(np.max(a)),
                "severe_under_100": severe_count,
                "severe_under_100_rate": severe_count / len(idx),
                "severe_under_100_wilson": wilson(severe_count, len(idx)),
                "severe_under_200": int(np.sum(e < -200)),
            }
        return out_metrics

    overall = metrics_for()
    top10 = metrics_for(top10_mask)
    top5 = metrics_for(top5_mask)

    rng = np.random.default_rng(SEED)
    boot_all = {m: [] for m in METHODS}
    boot_delta = {pair: [] for pair in (("huber", "baseline"), ("tail_aware", "baseline"), ("tail_aware", "huber"))}
    boot_tail = {f"top{int(frac*100)}_{pair[0]}_minus_{pair[1]}": [] for frac in (0.90, 0.95) for pair in (("huber", "baseline"), ("tail_aware", "baseline"), ("tail_aware", "huber"))}
    boot_severe = {pair: [] for pair in (("huber", "baseline"), ("tail_aware", "baseline"), ("tail_aware", "huber"))}
    boot_pr = {m: {"p32": [], "r32": [], "e32": [], "p64": [], "r64": [], "e64": []} for m in METHODS}

    for _ in range(args.bootstrap):
        idx = rng.integers(0, n, n)
        for method in METHODS:
            boot_all[method].append(float(np.mean(ae[method][idx])))
        for pair in boot_delta:
            boot_delta[pair].append(float(np.mean(ae[pair[0]][idx] - ae[pair[1]][idx])))
        for frac, mask, label in ((0.90, top10_mask, "top90"), (0.95, top5_mask, "top95")):
            tail_ids = np.where(mask)[0]
            sample = tail_ids[rng.integers(0, len(tail_ids), len(tail_ids))]
            for pair in (("huber", "baseline"), ("tail_aware", "baseline"), ("tail_aware", "huber")):
                boot_tail[f"{label}_{pair[0]}_minus_{pair[1]}"].append(
                    float(np.mean(ae[pair[0]][sample] - ae[pair[1]][sample]))
                )
        for pair in boot_severe:
            boot_severe[pair].append(
                float(
                    np.mean(
                        (error[pair[0]][idx] < -100).astype(float)
                        - (error[pair[1]][idx] < -100).astype(float)
                    )
                )
            )
        # Unconditional P/R/E bootstrap: recompute H and F_k on the resample.
        sample_y = y[idx]
        ref_n = int(round(0.10 * len(sample_y)))
        ref_idx = np.argsort(-sample_y, kind="stable")[:ref_n]
        ref = set(ref_idx.tolist())
        for method in METHODS:
            rank = np.argsort(-pred[method][idx], kind="stable")
            for k in (32, 64):
                chosen = set(rank[:k].tolist())
                tp = len(chosen & ref)
                precision = tp / k
                recall = tp / ref_n
                enrichment = precision / (ref_n / len(sample_y))
                boot_pr[method][f"p{k}"].append(precision)
                boot_pr[method][f"r{k}"].append(recall)
                boot_pr[method][f"e{k}"].append(enrichment)

    def ci(values_: list[float]) -> list[float]:
        return [float(np.percentile(values_, 2.5)), float(np.percentile(values_, 97.5))]

    comparisons = {}
    for pair in (("huber", "baseline"), ("tail_aware", "baseline"), ("tail_aware", "huber")):
        a, b = pair
        diff = ae[a] - ae[b]
        comparisons[f"{a}_minus_{b}"] = {
            "delta_mae": float(np.mean(diff)),
            "ci95": ci(boot_delta[pair]),
            "improved_materials": int(np.sum(diff < 0)),
            "n_materials": n,
            "tail10_delta": float(np.mean(ae[a][top10_mask] - ae[b][top10_mask])),
            "tail10_ci95": ci(boot_tail[f"top90_{a}_minus_{b}"]),
            "tail5_delta": float(np.mean(ae[a][top5_mask] - ae[b][top5_mask])),
            "tail5_ci95": ci(boot_tail[f"top95_{a}_minus_{b}"]),
            "severe_delta": int(np.sum(error[a] < -100) - np.sum(error[b] < -100)),
            "severe_delta_ci95": ci(boot_severe[pair]),
        }

    # 2x2 severe tables.
    severe_tables = {}
    for a, b in (("huber", "baseline"), ("tail_aware", "baseline"), ("tail_aware", "huber")):
        a_bad = error[a] < -100
        b_bad = error[b] < -100
        both = int(np.sum(a_bad & b_bad))
        only_a = int(np.sum(a_bad & ~b_bad))
        only_b = int(np.sum(~a_bad & b_bad))
        neither = int(np.sum(~a_bad & ~b_bad))
        severe_tables[f"{a}_vs_{b}"] = {
            "both": both,
            "only_a": only_a,
            "only_b": only_b,
            "neither": neither,
            "mcnemar_p": mcnemar_exact(only_a, only_b),
            "a_rate": float(np.mean(a_bad)),
            "b_rate": float(np.mean(b_bad)),
            "a_rate_wilson": wilson(int(np.sum(a_bad)), n),
            "b_rate_wilson": wilson(int(np.sum(b_bad)), n),
        }

    # Tail-specific severe 2x2 tables, using the same fixed membership.
    severe_tail_tables = {}
    for region, mask in (("top10", top10_mask), ("top5", top5_mask)):
        severe_tail_tables[region] = {}
        for a, b in (("huber", "baseline"), ("tail_aware", "baseline"), ("tail_aware", "huber")):
            a_bad = error[a][mask] < -100
            b_bad = error[b][mask] < -100
            both = int(np.sum(a_bad & b_bad))
            only_a = int(np.sum(a_bad & ~b_bad))
            only_b = int(np.sum(~a_bad & b_bad))
            neither = int(np.sum(~a_bad & ~b_bad))
            severe_tail_tables[region][f"{a}_vs_{b}"] = {
                "both": both,
                "only_a": only_a,
                "only_b": only_b,
                "neither": neither,
                "mcnemar_p": mcnemar_exact(only_a, only_b),
                "a_rate": float(np.mean(a_bad)),
                "b_rate": float(np.mean(b_bad)),
                "a_rate_wilson": wilson(int(np.sum(a_bad)), int(np.sum(mask))),
                "b_rate_wilson": wilson(int(np.sum(b_bad)), int(np.sum(mask))),
            }

    # Precision/Recall/Enrichment point estimates on the full 636.
    ref_n = int(round(0.10 * n))
    ref = set(np.argsort(-y, kind="stable")[:ref_n].tolist())
    pr = {}
    for method in METHODS:
        rank = np.argsort(-pred[method], kind="stable")
        pr[method] = {}
        for k in (32, 64):
            chosen = set(rank[:k].tolist())
            tp = len(chosen & ref)
            precision = tp / k
            recall = tp / ref_n
            pr[method][f"k{k}"] = {
                "precision": precision,
                "recall": recall,
                "enrichment": precision / (ref_n / n),
                "precision_ci95": ci(boot_pr[method][f"p{k}"]),
                "recall_ci95": ci(boot_pr[method][f"r{k}"]),
                "enrichment_ci95": ci(boot_pr[method][f"e{k}"]),
            }

    result = {
        "version": "v1_test_v1.1",
        "created_at": __import__("datetime").datetime.now().astimezone().isoformat(),
        "inputs": {
            "predictions": str(pred_path),
            "predictions_sha256": pred_hash,
            "seal": str(seal_path),
            "seal_sha256": sha256_file(seal_path),
            "ledger": str(ledger_path),
            "ledger_final_sha256": final.get("predictions_sha256"),
        },
        "protocol": {
            "bootstrap_B": args.bootstrap,
            "bootstrap_seed": SEED,
            "unit": "material",
            "tail_k10": k10,
            "tail_k5": k5,
            "q90": float(np.quantile(y, 0.90)),
            "q95": float(np.quantile(y, 0.95)),
            "severe_threshold": -100,
        },
        "overall": overall,
        "top10": top10,
        "top5": top5,
        "comparisons": comparisons,
        "severe_2x2": severe_tables,
        "severe_tail_2x2": severe_tail_tables,
        "precision_recall_enrichment": pr,
        "material_seed_sd_mean": {
            method: float(np.mean(seed_sd[method])) for method in METHODS
        },
        "n_materials": n,
    }

    (out / "results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Material-level CSV.
    with (out / "material_level.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "cif_id",
                "fold",
                "target",
                "pred_baseline",
                "pred_huber",
                "pred_tail_aware",
                "ae_baseline",
                "ae_huber",
                "ae_tail_aware",
                "error_baseline",
                "error_huber",
                "error_tail_aware",
                "seed_sd_baseline",
                "seed_sd_huber",
                "seed_sd_tail_aware",
                "top10",
                "top5",
                "severe_baseline",
                "severe_huber",
                "severe_tail_aware",
            ]
        )
        for i, cid in enumerate(ids):
            writer.writerow(
                [
                    cid,
                    folds[cid],
                    y[i],
                    pred["baseline"][i],
                    pred["huber"][i],
                    pred["tail_aware"][i],
                    ae["baseline"][i],
                    ae["huber"][i],
                    ae["tail_aware"][i],
                    error["baseline"][i],
                    error["huber"][i],
                    error["tail_aware"][i],
                    seed_sd["baseline"][i],
                    seed_sd["huber"][i],
                    seed_sd["tail_aware"][i],
                    bool(top10_mask[i]),
                    bool(top5_mask[i]),
                    bool(error["baseline"][i] < -100),
                    bool(error["huber"][i] < -100),
                    bool(error["tail_aware"][i] < -100),
                ]
            )

    # Flat tables.
    def write_csv(path: Path, rows: list[dict]) -> None:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(
        out / "tables" / "main_overall.csv",
        [{"method": m, **overall[m]} for m in METHODS],
    )
    write_csv(
        out / "tables" / "main_tail.csv",
        [
            {"region": region, "method": m, **metrics[m]}
            for region, metrics in (("top10", top10), ("top5", top5))
            for m in METHODS
        ],
    )
    write_csv(
        out / "tables" / "direct_comparisons.csv",
        [{"comparison": key, **value} for key, value in comparisons.items()],
    )
    write_csv(
        out / "tables" / "severe_2x2.csv",
        [{"comparison": key, **value} for key, value in severe_tables.items()],
    )
    write_csv(
        out / "tables" / "severe_tail_2x2.csv",
        [
            {"region": region, "comparison": key, **value}
            for region, table in severe_tail_tables.items()
            for key, value in table.items()
        ],
    )
    write_csv(
        out / "tables" / "precision_recall_enrichment.csv",
        [
            {"method": m, "k": k, **v}
            for m in METHODS
            for k, v in pr[m].items()
        ],
    )

    print("wrote", out)
    print("overall", {m: round(overall[m]["mae"], 6) for m in METHODS})
    print("top10", {m: round(top10[m]["mae"], 6) for m in METHODS})
    print("top5", {m: round(top5[m]["mae"], 6) for m in METHODS})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
