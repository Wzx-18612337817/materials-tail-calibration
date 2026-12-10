#!/usr/bin/env python
"""Select Huber/Ridge alpha per outer fold from 4 inner folds x 3 seeds."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

DEFAULT_ROOT = Path("//wsl$/Ubuntu/home/Wzx/matbench-wsp/runs/jdft2d/cgcnn_v3_inner")
DEFAULT_OUT = Path("C:/Users/HP/WorkBuddy/materials research/artifacts/v3_inner_selected_alpha_3seed.json")
GRID = (0.1, 1.0, 10.0, 100.0, 1000.0)


def nearest_grid(value: float) -> float:
    return min(GRID, key=lambda x: (abs(math.log10(x) - math.log10(value)), x))


def summary_path(root: Path, outer: int, inner: int, seed: int) -> Path:
    base = root / f"outer_{outer}" / f"inner_{inner}"
    if seed == 0:
        return base / "controls" / "summary.json"
    return base / f"seed_{seed}" / "controls" / "summary.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    root = Path(args.root)
    result = {"rule": "median log10 alpha across 4 inner x 3 seeds; nearest grid", "outer": {}}
    for outer in range(5):
        rows = []
        for inner in range(4):
            for seed in (0, 1, 2):
                summary = json.loads(summary_path(root, outer, inner, seed).read_text(encoding="utf-8"))
                rows.append({
                    "inner": inner,
                    "seed": seed,
                    "huber_alpha": float(summary["huber"]["alpha"]),
                    "ridge_alpha": float(summary["ridge"]["alpha"]),
                    "huber_mae": float(summary["huber"]["mae"]),
                    "ridge_mae": float(summary["ridge"]["mae"]),
                })
        hlog = statistics.median(math.log10(r["huber_alpha"]) for r in rows)
        rlog = statistics.median(math.log10(r["ridge_alpha"]) for r in rows)
        result["outer"][str(outer)] = {
            "n_configs": len(rows),
            "selected_huber_alpha": nearest_grid(10 ** hlog),
            "selected_ridge_alpha": nearest_grid(10 ** rlog),
            "huber_alphas": [r["huber_alpha"] for r in rows],
            "ridge_alphas": [r["ridge_alpha"] for r in rows],
        }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for outer, row in result["outer"].items():
        print(outer, "huber", row["selected_huber_alpha"], "ridge", row["selected_ridge_alpha"])
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
