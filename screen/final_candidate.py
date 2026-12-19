#!/usr/bin/env python
"""Final candidate evaluation for the TailGate screen.

Evaluates the shortlisted configurations with the same out-of-fold protocol as
screen_cv.py, adds bootstrap CIs, per-block/per-outer tables, gate statistics and
contribution concentration, and writes the OOF predictions used in the report.

Outputs
  screen/artifacts/final_candidate.json
  screen/artifacts/final_oof_v1.csv
  screen/artifacts/final_oof_v2.csv
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parent.parent
ART = W / "screen" / "artifacts"
sys.path.insert(0, str(W / "screen"))
import screen_cv as SC  # noqa: E402

OUT = ART / "final_candidate.json"

CANDIDATES = {
    # conservative: passes the +1% overall cap in every dev setting
    "C1_conservative": {"head": "ridge", "signal": "pred+0.5unc", "fraction": 0.15, "action": "clip50"},
    # recommended default
    "C2_default": {"head": "ridge", "signal": "pred+0.5unc", "fraction": 0.20, "action": "clip50"},
    # aggressive hard switch (shows the frontier)
    "C3_aggressive": {"head": "ridge", "signal": "pred+0.5unc", "fraction": 0.20, "action": "switch"},
    # v1-only alternative tail head
    "C4_tailaware_head": {"head": "tail_aware", "signal": "pred+0.5unc", "fraction": 0.40, "action": "clip50"},
}


def read_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def gate_stats(score: np.ndarray, fraction: float, target: np.ndarray, pred: np.ndarray,
               q90: float) -> dict:
    threshold = float(np.quantile(score, 1.0 - fraction))
    gated = score >= threshold
    high = target > q90
    severe = (pred - target) < -100
    return {
        "fraction": fraction,
        "n_gated": int(gated.sum()),
        "high90_capture": int((gated & high).sum()),
        "high90_total": int(high.sum()),
        "high90_precision": float(high[gated].mean()) if gated.any() else None,
        "high90_recall": float((gated & high).sum() / high.sum()) if high.any() else None,
        "severe_capture": int((gated & severe).sum()),
        "severe_total": int(severe.sum()),
    }


def run_v1(q90: float, q95: float) -> dict:
    rows = read_rows(ART / "panel_v1strat_val_material.csv")
    long_rows = read_rows(ART / "panel_v1strat_val_long.csv")
    first_fold: dict[str, int] = {}
    for row in long_rows:
        cid = row["cif_id"]
        first_fold[cid] = min(first_fold.get(cid, 99), int(row["fold"]))
    blocks = np.array([first_fold[row["cif_id"]] for row in rows])
    target = np.array([float(row["target"]) for row in rows])
    splits = [(np.where(blocks != b)[0], np.where(blocks == b)[0]) for b in np.unique(blocks)]

    result: dict = {"n": int(len(target)), "n_high90": int((target > q90).sum()), "candidates": {},
                    "per_seed": {}, "block_sizes": {str(int(b)): int((blocks == b).sum()) for b in np.unique(blocks)}}
    oof_columns = {"cif_id": np.array([r["cif_id"] for r in rows])}

    for suffix, label in (("", "seed_mean"), ("_s0", "seed0"), ("_s1", "seed1"), ("_s2", "seed2")):
        h = np.array([float(row[f"pred_huber{suffix}"]) for row in rows])
        u = np.array([float(row["seed_sd_huber"]) for row in rows])
        heads = {name: np.array([float(row[f"pred_{name}{suffix}"]) for row in rows])
                 for name in ("tail_aware", "ridge")}
        ref = SC.metrics(h, target, q90, q95)
        entry = {"huber": ref, "candidates": {}}
        if suffix == "":
            oof_columns["pred_huber"] = h
            oof_columns["seed_sd_huber"] = u
        for name, config in CANDIDATES.items():
            if config["head"] not in heads:
                continue
            pred = np.full(len(target), np.nan)
            for fit_index, eval_index in splits:
                stats = SC.fit_stats(h[fit_index], u[fit_index])
                score = SC.score_of(config["signal"], h[fit_index], u[fit_index], stats)
                threshold = float(np.quantile(score, 1.0 - config["fraction"]))
                pred[eval_index] = SC.gate_pred(config, h[eval_index], u[eval_index], heads[config["head"]][eval_index],
                                                stats, threshold)
            met = SC.metrics(pred, target, q90, q95)
            boot = SC.bootstrap_pair(pred, h, target, q90, q95)
            entry["candidates"][name] = {"metrics": met, "bootstrap": boot, "config": config}
            if suffix == "":
                oof_columns[f"pred__{name}"] = pred
                entry["candidates"][name]["gate"] = gate_stats(
                    SC.score_of(config["signal"], h, u, SC.fit_stats(h, u)), config["fraction"], target, h, q90)
                per_block = {}
                for b in np.unique(blocks):
                    mask = blocks == b
                    y = target[mask]
                    per_block[str(int(b))] = {
                        "n": int(mask.sum()), "n_high90": int((y > q90).sum()),
                        "huber": SC.metrics(h[mask], y, q90, q95),
                        "gated": SC.metrics(pred[mask], y, q90, q95),
                    }
                entry["candidates"][name]["per_block"] = per_block
                new_ae = np.abs(pred - target)
                ref_ae = np.abs(h - target)
                delta = new_ae - ref_ae
                saved = np.maximum(-delta, 0)
                order = np.argsort(-saved)
                high = target > q90
                entry["candidates"][name]["concentration"] = {
                    "total_ae_saved": float(saved.sum()),
                    "high90_share": float(saved[high].sum() / saved.sum()) if saved.sum() else None,
                    "largest5_share": float(saved[order[:5]].sum() / saved.sum()) if saved.sum() else None,
                    "n_improved": int((delta < 0).sum()),
                    "n_worsened": int((delta > 0).sum()),
                    "n_high90_improved": int((delta[high] < 0).sum()),
                    "drop_top5_top10_rel": float(
                        new_ae[[i for i in np.where(high)[0] if i not in set(order[:5].tolist())]].mean()
                        / ref_ae[[i for i in np.where(high)[0] if i not in set(order[:5].tolist())]].mean() - 1.0),
                }
        if suffix == "":
            result["candidates"] = entry["candidates"]
            result["huber"] = ref
        else:
            result["per_seed"][label] = entry

    with (ART / "final_oof_v1.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        keys = list(oof_columns)
        writer.writerow(keys + ["target", "block"])
        for i in range(len(target)):
            writer.writerow([f"{oof_columns[k][i]:.10g}" if k != "cif_id" else oof_columns[k][i] for k in keys]
                            + [f"{target[i]:.10g}", int(blocks[i])])
    return result


def run_v2(q90: float, q95: float) -> dict:
    long_rows = read_rows(ART / "panel_v2strat_oof_long.csv")
    material_rows = read_rows(ART / "panel_v2strat_oof_material.csv")
    target_long = np.array([float(r["target"]) for r in long_rows])
    outer = np.array([int(r["outer"]) for r in long_rows])
    inner = np.array([int(r["inner"]) for r in long_rows])
    cid_long = np.array([r["cif_id"] for r in long_rows])
    h_long = np.array([float(r["pred_huber"]) for r in long_rows])
    ridge_long = np.array([float(r["pred_ridge"]) for r in long_rows])
    sd_map = {r["cif_id"]: float(r["panel_sd_huber"]) for r in material_rows}
    u_long = np.array([sd_map[c] for c in cid_long])
    cids_m = np.array([r["cif_id"] for r in material_rows])
    target_m = np.array([float(r["target"]) for r in material_rows])
    base_outer = np.array([int(r["base_outer"]) for r in material_rows])
    base_inner = np.array([int(r["base_inner"]) for r in material_rows])
    pos = {cid: k for k, cid in enumerate(cids_m)}
    canonical = {}
    for i, (cid, o, j) in enumerate(zip(cid_long, outer, inner)):
        k = pos[cid]
        if (o, j) == (int(base_outer[k]), int(base_inner[k])):
            canonical[cid] = i
    splits = [(np.where((outer == o) & (inner != j))[0], np.where((outer == o) & (inner == j))[0])
              for o in range(5) for j in range(4)]
    h_m = np.array([float(r["pred_huber"]) for r in material_rows])
    result: dict = {"n": len(cids_m), "n_high90": int((target_m > q90).sum()),
                    "huber": SC.metrics(h_m, target_m, q90, q95), "candidates": {}}
    oof_columns = {"cif_id": cids_m, "pred_huber": h_m}

    for name, config in CANDIDATES.items():
        if config["head"] not in ("ridge",):
            continue
        pred_long = np.full(len(long_rows), np.nan)
        for fit_index, eval_index in splits:
            stats = SC.fit_stats(h_long[fit_index], u_long[fit_index])
            score = SC.score_of(config["signal"], h_long[fit_index], u_long[fit_index], stats)
            threshold = float(np.quantile(score, 1.0 - config["fraction"]))
            pred_long[eval_index] = SC.gate_pred(config, h_long[eval_index], u_long[eval_index],
                                                 ridge_long[eval_index], stats, threshold)
        pred_m = np.array([pred_long[canonical[c]] for c in cids_m])
        met = SC.metrics(pred_m, target_m, q90, q95)
        boot = SC.bootstrap_pair(pred_m, h_m, target_m, q90, q95)
        oof_columns[f"pred__{name}"] = pred_m
        u_m = np.array([sd_map[c] for c in cids_m])
        entry = {"metrics": met, "bootstrap": boot, "config": config,
                 "gate": gate_stats(SC.score_of(config["signal"], h_m, u_m, SC.fit_stats(h_m, u_m)),
                                    config["fraction"], target_m, h_m, q90)}
        per_outer = {}
        for o in range(5):
            mask = base_outer == o
            y = target_m[mask]
            per_outer[str(o)] = {"n": int(mask.sum()), "n_high90": int((y > q90).sum()),
                                 "huber": SC.metrics(h_m[mask], y, q90, q95),
                                 "gated": SC.metrics(pred_m[mask], y, q90, q95)}
        entry["per_outer"] = per_outer
        new_ae = np.abs(pred_m - target_m)
        ref_ae = np.abs(h_m - target_m)
        delta = new_ae - ref_ae
        saved = np.maximum(-delta, 0)
        order = np.argsort(-saved)
        high = target_m > q90
        entry["concentration"] = {
            "total_ae_saved": float(saved.sum()),
            "high90_share": float(saved[high].sum() / saved.sum()) if saved.sum() else None,
            "largest5_share": float(saved[order[:5]].sum() / saved.sum()) if saved.sum() else None,
            "n_improved": int((delta < 0).sum()),
            "n_worsened": int((delta > 0).sum()),
            "n_high90_improved": int((delta[high] < 0).sum()),
        }
        result["candidates"][name] = entry

    with (ART / "final_oof_v2.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        keys = list(oof_columns)
        writer.writerow(keys + ["target", "base_outer", "base_inner"])
        for i in range(len(cids_m)):
            writer.writerow([f"{oof_columns[k][i]:.10g}" if k != "cif_id" else oof_columns[k][i] for k in keys]
                            + [f"{target_m[i]:.10g}", int(base_outer[i]), int(base_inner[i])])
    return result


def main() -> int:
    summary = json.loads((ART / "panel_summary.json").read_text(encoding="utf-8"))
    q90, q95 = float(summary["q90"]), float(summary["q95"])
    print("final candidate: v1 ...")
    v1 = run_v1(q90, q95)
    print("final candidate: v2 ...")
    v2 = run_v2(q90, q95)
    out = {"q90": q90, "q95": q95, "candidates": CANDIDATES, "v1": v1, "v2": v2}
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def show(block: dict, huber: dict, label: str) -> None:
        print(f"-- {label}  huber mae={huber['mae']:.2f} top10={huber['top10_mae']:.2f} top5={huber['top5_mae']:.2f}")
        for name, entry in block.items():
            met = entry["metrics"]
            boot = entry["bootstrap"]["point"]
            ci = entry["bootstrap"]["ci95"]
            print(f"   {name:22s} mae={met['mae']:7.2f} ({boot['delta_mae_rel']*100:+5.2f}% "
                  f"[{ci['delta_mae_rel'][0]*100:+5.2f},{ci['delta_mae_rel'][1]*100:+5.2f}]) "
                  f"top10={met['top10_mae']:7.2f} ({boot['delta_top10_rel']*100:+6.2f}% "
                  f"[{ci['delta_top10_rel'][0]*100:+6.2f},{ci['delta_top10_rel'][1]*100:+6.2f}]) "
                  f"top5={met['top5_mae']:7.2f} ({boot['delta_top5_rel']*100:+6.2f}%) severe={met['severe100']}")

    show(v1["candidates"], v1["huber"], "v1 seed_mean")
    for seed, entry in v1["per_seed"].items():
        show(entry["candidates"], entry["huber"], f"v1 {seed}")
    show(v2["candidates"], v2["huber"], "v2 strat OOF")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
