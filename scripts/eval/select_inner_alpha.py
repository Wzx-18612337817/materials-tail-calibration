#!/usr/bin/env python
"""Select Huber alpha per outer fold from the four inner controls.

Rule: median of log10(alpha), then nearest grid point; ties go to the smaller
alpha.  This rule is fixed before final outer Huber fitting.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PACKAGE_ROOT / "recomputed" / "cgcnn_v2_inner"
DEFAULT_OUT = PACKAGE_ROOT / "recomputed" / "v2_inner_selected_alpha.json"
GRID = (0.1, 1.0, 10.0, 100.0, 1000.0)


def nearest_grid(value: float) -> float:
    return min(GRID, key=lambda x: (abs(math.log10(x) - math.log10(value)), x))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="Directory with outer_N/inner_N/controls/summary.json files")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="New output path. Existing files are never overwritten.")
    args = parser.parse_args()
    root = args.root
    out = args.out
    if out.exists() or out.is_symlink():
        parser.error(f"Refusing to overwrite an existing path: {out}")
    if not root.is_dir():
        parser.error(f"Missing inner controls directory: {root}. Supply --root.")
    result = {"rule": "median log10 alpha, nearest grid; ties to smaller", "grid": GRID, "outer": {}}
    for outer in range(5):
        rows = []
        for inner in range(4):
            summary = json.loads(
                (root / f"outer_{outer}" / f"inner_{inner}" / "controls" / "summary.json").read_text(
                    encoding="utf-8"
                )
            )
            rows.append(
                {
                    "inner": inner,
                    "huber_alpha": float(summary["huber"]["alpha"]),
                    "ridge_alpha": float(summary["ridge"]["alpha"]),
                    "baseline_mae": float(summary["baseline"]["mae"]),
                    "huber_mae": float(summary["huber"]["mae"]),
                    "ridge_mae": float(summary["ridge"]["mae"]),
                }
            )
        huber_logs = [math.log10(row["huber_alpha"]) for row in rows]
        ridge_logs = [math.log10(row["ridge_alpha"]) for row in rows]
        huber_median_log = statistics.median(huber_logs)
        ridge_median_log = statistics.median(ridge_logs)
        selected_huber = nearest_grid(10 ** huber_median_log)
        result["outer"][str(outer)] = {
            "inner": rows,
            "huber_median_log10": huber_median_log,
            "ridge_median_log10": ridge_median_log,
            # The frozen v2 file uses the short name for the Huber value.
            "selected_alpha": selected_huber,
            "selected_huber_alpha": selected_huber,
            "selected_ridge_alpha": nearest_grid(10 ** ridge_median_log),
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    with out.open("x", encoding="utf-8", newline="\n") as output:
        output.write(payload + "\n")
    for outer, row in result["outer"].items():
        print(outer, "huber", [x["huber_alpha"] for x in row["inner"]], "->", row["selected_huber_alpha"], "ridge", [x["ridge_alpha"] for x in row["inner"]], "->", row["selected_ridge_alpha"])
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
