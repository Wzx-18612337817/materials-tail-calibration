#!/usr/bin/env python
"""Select an outer-train epoch budget from the four inner runs.

The rule is fixed before final outer training: take the median of the four
inner best epochs, rounded to the nearest integer.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

DEFAULT_ROOT = Path("//wsl$/Ubuntu/home/Wzx/matbench-wsp/runs/jdft2d/cgcnn_v2_inner")
DEFAULT_OUT = Path("C:/Users/HP/WorkBuddy/materials research/artifacts/v2_inner_selected_epochs.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    root = Path(args.root)
    result = {"rule": "median of four inner best_epoch values, rounded", "outer": {}}
    for outer in range(5):
        rows = []
        for inner in range(4):
            metrics = json.loads(
                (root / f"outer_{outer}" / f"inner_{inner}" / "metrics.json").read_text(
                    encoding="utf-8"
                )
            )
            rows.append(
                {
                    "inner": inner,
                    "best_epoch": int(metrics["best_epoch"]),
                    "val_mae": float(metrics["val_mae"]),
                }
            )
        epochs = [row["best_epoch"] for row in rows]
        selected = int(round(statistics.median(epochs)))
        result["outer"][str(outer)] = {
            "inner": rows,
            "median_best_epoch": statistics.median(epochs),
            "selected_epochs": selected,
        }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for outer, row in result["outer"].items():
        print(outer, "inner", [x["best_epoch"] for x in row["inner"]], "->", row["selected_epochs"])
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
