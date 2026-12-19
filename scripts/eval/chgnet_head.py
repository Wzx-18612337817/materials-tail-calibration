#!/usr/bin/env python
"""Fit Ridge/Huber heads on frozen CHGNet features for v2 outer folds.

Default: train/val only.  Test evaluation is intentionally opt-in.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

DEFAULT_FEATURES = Path("C:/Users/HP/WorkBuddy/materials research/artifacts/chgnet_v2_features.npz")
DEFAULT_SPLIT = Path("C:/Users/HP/WorkBuddy/materials research/data/splits_v2_stratified")
DEFAULT_OUT = Path("C:/Users/HP/WorkBuddy/materials research/artifacts/chgnet_v2_heads")
GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)


def read_split(path: Path) -> list[tuple[str, float]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return [(row["cif_id"], float(row["exfoliation_en"])) for row in csv.DictReader(handle)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default=str(DEFAULT_FEATURES))
    parser.add_argument("--split-dir", default=str(DEFAULT_SPLIT))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args()

    data = np.load(args.features, allow_pickle=True)
    features = data["features"]
    ids = [str(x) for x in data["ids"]]
    targets = data["targets"]
    index = {cid: i for i, cid in enumerate(ids)}
    split_dir = Path(args.split_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    all_results = {}
    for fold in range(5):
        train_rows = read_split(split_dir / f"fold_{fold}_train.csv")
        val_rows = read_split(split_dir / f"fold_{fold}_val.csv")
        train_idx = np.array([index[cid] for cid, _ in train_rows])
        val_idx = np.array([index[cid] for cid, _ in val_rows])
        x_train, y_train = features[train_idx], targets[train_idx]
        x_val, y_val = features[val_idx], targets[val_idx]
        scaler = StandardScaler().fit(x_train)
        x_train_s = scaler.transform(x_train)
        x_val_s = scaler.transform(x_val)

        fold_result = {"fold": fold, "methods": {}}
        for name, cls in (("ridge", Ridge), ("huber", HuberRegressor)):
            best = None
            for alpha in GRID:
                if name == "ridge":
                    est = cls(alpha=alpha)
                else:
                    est = cls(alpha=alpha, epsilon=1.35, max_iter=5000, tol=1e-6)
                est.fit(x_train_s, y_train)
                pred = est.predict(x_val_s)
                mae = float(mean_absolute_error(y_val, pred))
                rmse = float(np.sqrt(mean_squared_error(y_val, pred)))
                if best is None or mae < best["mae"]:
                    best = {"alpha": alpha, "mae": mae, "rmse": rmse, "est": est}
            pred = best["est"].predict(x_val_s)
            path = out / f"fold_{fold}" / name
            path.mkdir(parents=True, exist_ok=True)
            with (path / "val_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(("cif_id", "target", "prediction"))
                for (cid, _), y, p in zip(val_rows, y_val, pred):
                    writer.writerow((cid, y, p))
            fold_result["methods"][name] = {
                "alpha": best["alpha"],
                "val_mae": best["mae"],
                "val_rmse": best["rmse"],
            }
            if args.evaluate_test:
                test_rows = read_split(split_dir / f"fold_{fold}_test.csv")
                test_idx = np.array([index[cid] for cid, _ in test_rows])
                x_test, y_test = features[test_idx], targets[test_idx]
                x_test_s = scaler.transform(x_test)
                test_pred = best["est"].predict(x_test_s)
                with (path / "test_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(("cif_id", "target", "prediction"))
                    for (cid, _), y, p in zip(test_rows, y_test, test_pred):
                        writer.writerow((cid, y, p))
                fold_result["methods"][name]["test_mae"] = float(mean_absolute_error(y_test, test_pred))
                fold_result["methods"][name]["test_rmse"] = float(np.sqrt(mean_squared_error(y_test, test_pred)))
                fold_result["methods"][name]["test_evaluated"] = True
            print(f"fold={fold} {name} alpha={best['alpha']} val_mae={best['mae']:.6f}")
        all_results[str(fold)] = fold_result

    (out / "summary.json").write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
