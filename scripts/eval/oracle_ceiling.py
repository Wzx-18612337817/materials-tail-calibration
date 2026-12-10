#!/usr/bin/env python
"""Material-level oracle ceiling and Tail global vs baseline CIs.

Uses the existing v2 inner-OOF panel.  Labels are used only for an oracle
upper-bound analysis, not for a deployable selector.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

DEFAULT_PANEL = Path("C:/Users/HP/WorkBuddy/materials research/screen/artifacts/panel_v2strat_oof_material.csv")
DEFAULT_OUT = Path("C:/Users/HP/WorkBuddy/materials research/artifacts/oracle_v2")
Q90 = 199.98543548583984
Q95 = 322.635
B = 10000
SEED = 20261210
EXPERTS = ("baseline", "huber", "tail")


def read_panel(path: Path):
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ids = [str(r["cif_id"]) for r in rows]
    y = np.array([float(r["target"]) for r in rows])
    pred = {
        "baseline": np.array([float(r["pred_baseline"]) for r in rows]),
        "huber": np.array([float(r["pred_huber"]) for r in rows]),
        "tail": np.array([float(r["pred_ridge"]) for r in rows]),
    }
    return ids, y, pred


def metrics(pred: np.ndarray, y: np.ndarray):
    err = pred - y
    ae = np.abs(err)
    return {
        "mae": float(np.mean(ae)),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "top10_mae": float(np.mean(ae[y > Q90])),
        "top5_mae": float(np.mean(ae[y > Q95])),
        "severe": int(np.sum(err < -100)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", default=str(DEFAULT_PANEL))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    ids, y, pred = read_panel(Path(args.panel))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n = len(y)
    if n != 636:
        raise ValueError(f"expected 636, got {n}")
    ae = {k: np.abs(v - y) for k, v in pred.items()}
    result = {"n": n, "methods": {}, "pairwise": {}}
    for k in EXPERTS:
        result["methods"][k] = metrics(pred[k], y)

    rng = np.random.default_rng(SEED)
    boots = {key: [] for key in ("tail_minus_baseline", "tail_minus_huber", "baseline_minus_huber")}
    top_masks = {"all": np.ones(n, dtype=bool), "top10": y > Q90, "top5": y > Q95}
    for _ in range(B):
        idx = rng.integers(0, n, n)
        for key, a, b in (
            ("tail_minus_baseline", ae["tail"], ae["baseline"]),
            ("tail_minus_huber", ae["tail"], ae["huber"]),
            ("baseline_minus_huber", ae["baseline"], ae["huber"]),
        ):
            boots[key].append(float(np.mean(a[idx] - b[idx])))

    def ci(values):
        return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]

    for key, a, b in (
        ("tail_minus_baseline", "tail", "baseline"),
        ("tail_minus_huber", "tail", "huber"),
        ("baseline_minus_huber", "baseline", "huber"),
    ):
        row = {"delta": float(np.mean(ae[a] - ae[b])), "ci95": ci(boots[key])}
        for label, mask in top_masks.items():
            row[f"{label}_delta"] = float(np.mean((ae[a] - ae[b])[mask]))
        result["pairwise"][key] = row

    # Unconstrained oracle: per material min AE.
    stack = np.vstack([ae[k] for k in EXPERTS])
    choice = np.argmin(stack, axis=0)
    oracle_pred = np.array([pred[EXPERTS[c]][i] for i, c in enumerate(choice)])
    result["oracle_unconstrained"] = metrics(oracle_pred, y)
    result["oracle_unconstrained"]["choice_counts"] = {
        k: int(np.sum(choice == i)) for i, k in enumerate(EXPERTS)
    }

    # Constrained oracle: Lagrangian sweep of multiple-choice knapsack.
    # score = top10 contribution + lambda * overall AE
    budget = 1.01 * float(np.sum(ae["huber"]))
    best = None
    frontier = []
    for lam in np.concatenate(([0.0], np.logspace(-3, 2, 80))):
        # Per-expert score: top-10 AE if high-value, plus lambda * overall AE.
        scores = []
        for k in EXPERTS:
            scores.append(np.where(y > Q90, ae[k], 0.0) + lam * ae[k])
        scores = np.vstack(scores)
        choice_lam = np.argmin(scores, axis=0)
        chosen_pred = np.array([pred[EXPERTS[c]][i] for i, c in enumerate(choice_lam)])
        m = metrics(chosen_pred, y)
        total_ae = float(np.sum(np.abs(chosen_pred - y)))
        frontier.append({"lambda": float(lam), "overall_ae": total_ae, **m,
                         "counts": {k: int(np.sum(choice_lam == i)) for i, k in enumerate(EXPERTS)}})
        if total_ae <= budget:
            if best is None or m["top10_mae"] < best["metrics"]["top10_mae"]:
                best = {"lambda": float(lam), "metrics": m, "counts": {k: int(np.sum(choice_lam == i)) for i, k in enumerate(EXPERTS)}}
    result["oracle_constrained"] = {
        "budget": budget,
        "budget_ratio": 1.01,
        "best": best,
        "frontier": frontier,
    }

    # Material-level table.
    with (out / "oracle_material_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cif_id", "target", "ae_baseline", "ae_huber", "ae_tail", "oracle_choice", "top10"])
        for i, cid in enumerate(ids):
            chosen = EXPERTS[choice[i]]
            w.writerow([cid, y[i], ae["baseline"][i], ae["huber"][i], ae["tail"][i], chosen, bool(y[i] > Q90)])
    (out / "oracle_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "methods": result["methods"],
        "pairwise": result["pairwise"],
        "oracle_unconstrained": result["oracle_unconstrained"],
        "oracle_constrained_best": result["oracle_constrained"]["best"],
    }, indent=2, ensure_ascii=False))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
