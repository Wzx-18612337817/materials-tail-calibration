#!/usr/bin/env python
"""Create the v1.1 freeze metadata and checksums.

The statistical results are produced by `v1_test_stats.py`.  This script only
adds governance metadata; it does not recompute or modify predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

DEFAULT_FROZEN = Path("C:/Users/HP/WorkBuddy/materials research/frozen/v1_test_v1.1")
DEFAULT_PRED = Path(
    "//wsl$/Ubuntu/home/Wzx/matbench-wsp/runs/jdft2d/cgcnn_v1_test_v1.1/v1_test_predictions.csv"
)
DEFAULT_SEAL = Path(
    "C:/Users/HP/WorkBuddy/materials research/sealed/v1_stratified_v1.1/seal.json"
)
DEFAULT_LEDGER = DEFAULT_SEAL.parent / "ledger.jsonl"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", default=str(DEFAULT_FROZEN))
    parser.add_argument("--pred", default=str(DEFAULT_PRED))
    parser.add_argument("--seal", default=str(DEFAULT_SEAL))
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    args = parser.parse_args()

    frozen = Path(args.frozen)
    pred = Path(args.pred)
    seal = Path(args.seal)
    ledger = Path(args.ledger)
    if not (frozen / "results.json").exists():
        raise FileNotFoundError("run v1_test_stats.py first")

    decision = {
        "version": "v1_test_v1.1",
        "frozen_at": datetime.now().astimezone().isoformat(),
        "primary_method": "huber",
        "primary_scope": "overall",
        "tail_status": "not_confirmed",
        "tail_aware_status": "exploratory_signal",
        "tail_aware_reason": "added after preregistration; selected on outer-val, not inner CV",
        "tuning_locked": True,
        "next_version": "v2",
        "allowed_use": "descriptive re-analysis of the frozen predictions",
        "forbidden_use": [
            "selecting or changing methods/alpha/tail weights on v1 test",
            "calling Tail-aware confirmatory",
            "claiming tail problem is solved",
        ],
    }
    (frozen / "decision.json").write_text(
        json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    manifest = {
        "version": "v1_test_v1.1",
        "created_at": decision["frozen_at"],
        "inputs": {
            "predictions": str(pred),
            "predictions_sha256": sha256_file(pred),
            "seal": str(seal),
            "seal_sha256": sha256_file(seal),
            "ledger": str(ledger),
            "ledger_sha256": sha256_file(ledger),
        },
        "scripts": {
            "stats": str(Path(__file__).parent / "v1_test_stats.py"),
            "stats_sha256": sha256_file(Path(__file__).parent / "v1_test_stats.py"),
        },
        "analysis": {
            "bootstrap_B": 10000,
            "bootstrap_seed": 20261129,
            "unit": "material",
            "tail_k10": 64,
            "tail_k5": 32,
            "severe_threshold": -100,
        },
    }
    (frozen / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    readme = """# v1_test_v1.1 冻结记录

本目录冻结 v1.1 seal 的一次性 test 评估结果。

## 结论

- Huber 是确认性主结果（整体 MAE）。
- Huber 未改善 top-10% 尾部。
- Tail-aware 是探索性尾部信号，不能写成已确认方法。
- v1 test 不再用于选择、调参或规则修改。

## 允许

- 对同一预测文件做描述性再分析；
- 补充 CI、比例、McNemar、P/R/E；
- 修正文档措辞。

## 禁止

- 在 v1 test 上重选方法/alpha/tail weight；
- 把 Tail-aware 写成确认性结论；
- 修改 predictions、seal、ledger。

## 文件

- `results.json`：权威统计结果
- `material_level.csv`：636 个材料级记录
- `tables/`：论文/报告表
- `manifest.json`：输入与脚本哈希
- `decision.json`：冻结决策
"""
    (frozen / "README.md").write_text(readme, encoding="utf-8")

    # Checksums for frozen files only; reports are added after docs are final.
    entries = []
    for path in sorted(frozen.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            entries.append(f"{sha256_file(path)}  {path.relative_to(frozen)}")
    (frozen / "SHA256SUMS").write_text("\n".join(entries) + "\n", encoding="utf-8")
    print(f"frozen metadata written to {frozen}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
