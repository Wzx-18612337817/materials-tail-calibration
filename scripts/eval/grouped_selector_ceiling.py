#!/usr/bin/env python
"""Material-grouped selector ceiling validation on the v2 inner-OOF panel.

Features are deployable expert outputs only (no labels, no seed variance).
The selector predicts each expert's AE and picks the smallest predicted AE.
Groups are material IDs, so the same material cannot appear in both train and
validation.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

DEFAULT_PANEL = Path("C:/Users/HP/WorkBuddy/materials research/screen/artifacts/panel_v2strat_oof_material.csv")
DEFAULT_OUT = Path("C:/Users/HP/WorkBuddy/materials research/artifacts/grouped_selector")
Q90 = 199.98543548583984
Q95 = 322.635


def read_panel(path: Path):
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ids = np.array([str(r["cif_id"]) for r in rows])
    y = np.array([float(r["target"]) for r in rows])
    pred = {
        "baseline": np.array([float(r["pred_baseline"]) for r in rows]),
        "huber": np.array([float(r["pred_huber"]) for r in rows]),
        "tail": np.array([float(r["pred_ridge"]) for r in rows]),
    }
    return ids, y, pred


def features(pred):
    b, h, t = pred["baseline"], pred["huber"], pred["tail"]
    stack = np.vstack([b, h, t])
    mean = stack.mean(axis=0)
    std = stack.std(axis=0)
    # Deployable features only: expert outputs, disagreements, ranks.
    feats = np.vstack([
        b, h, t,
        t - h, b - h, t - b,
        np.abs(t - h), np.abs(b - h),
        mean, std,
        (h - b) / (np.abs(b) + 1.0),
        (t - h) / (np.abs(h) + 1.0),
        np.argsort(np.argsort(h)) / len(h),
        np.argsort(np.argsort(t)) / len(t),
    ]).T
    return feats


def metrics(pred, y):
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
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    ids, y, pred = read_panel(Path(args.panel))
    if len(ids) != 636:
        raise ValueError(f"expected 636, got {len(ids)}")
    X = features(pred)
    ae = {k: np.abs(pred[k] - y) for k in pred}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    gkf = GroupKFold(n_splits=args.folds)
    selector_pred = np.zeros(len(y))
    fold_rows = []
    for fold, (tr, va) in enumerate(gkf.split(X, y, groups=ids)):
        # Multi-output RF: predict AE for baseline/huber/tail.
        model = RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=5,
            max_features=0.6,
            random_state=20261210 + fold,
            n_jobs=-1,
        )
        target = np.vstack([ae["baseline"], ae["huber"], ae["tail"]]).T
        model.fit(X[tr], target[tr])
        pred_ae = model.predict(X[va])
        choice = np.argmin(pred_ae, axis=1)
        exp_names = ("baseline", "huber", "tail")
        for j, c in zip(va, choice):
            selector_pred[j] = pred[exp_names[c]][j]
        fold_rows.append({
            "fold": fold,
            "n_train": int(len(tr)),
            "n_val": int(len(va)),
            "counts": {k: int(np.sum(choice == i)) for i, k in enumerate(exp_names)},
        })
        print(f"fold={fold} n_train={len(tr)} n_val={len(va)} counts={fold_rows[-1]['counts']}")

    result = {
        "setting": "material-grouped GroupKFold; selector predicts AE and picks min",
        "folds": args.folds,
        "methods": {k: metrics(pred[k], y) for k in pred},
        "selector": metrics(selector_pred, y),
        "fold_details": fold_rows,
        "oracle_reference": {
            "constrained_top10": 216.58775386359375,
            "constrained_overall": 46.35477035200835,
            "note": "label-based upper bound from oracle_ceiling.py, not deployable",
        },
    }
    with (out / "grouped_selector_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cif_id", "target", "pred_selector", "ae_selector"])
        for i, cid in enumerate(ids):
            w.writerow([cid, y[i], selector_pred[i], abs(selector_pred[i] - y[i])])
    (out / "grouped_selector.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
