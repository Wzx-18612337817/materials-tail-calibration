#!/usr/bin/env python
"""Verify the v1 freeze: key numbers, ledger, decision and checksums."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

DEFAULT_FROZEN = Path("C:/Users/HP/WorkBuddy/materials research/frozen/v1_test_v1.1")
DEFAULT_SEAL = Path("C:/Users/HP/WorkBuddy/materials research/sealed/v1_stratified_v1.1/seal.json")
DEFAULT_REPORTS = Path("C:/Users/HP/WorkBuddy/materials research/reports")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def close(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) <= tol


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", default=str(DEFAULT_FROZEN))
    parser.add_argument("--seal", default=str(DEFAULT_SEAL))
    parser.add_argument("--reports", default=str(DEFAULT_REPORTS))
    args = parser.parse_args()

    frozen = Path(args.frozen)
    seal_path = Path(args.seal)
    reports = Path(args.reports)
    results = json.loads((frozen / "results.json").read_text(encoding="utf-8"))
    decision = json.loads((frozen / "decision.json").read_text(encoding="utf-8"))

    expected = {
        "baseline": 50.37195578702791,
        "huber": 44.966793243657115,
        "tail_aware": 48.39049310645917,
    }
    for method, value in expected.items():
        if not close(results["overall"][method]["mae"], value):
            raise AssertionError(f"overall MAE mismatch for {method}")
    if results["top10"]["baseline"]["mae"] < results["top10"]["tail_aware"]["mae"]:
        raise AssertionError("tail-aware should beat baseline on top-10 MAE")
    if decision["primary_method"] != "huber":
        raise AssertionError("primary_method must be huber")
    if decision["tail_status"] != "not_confirmed":
        raise AssertionError("tail_status must be not_confirmed")
    if decision["tail_aware_status"] != "exploratory_signal":
        raise AssertionError("tail_aware_status must be exploratory_signal")

    ledger_path = seal_path.parent / "ledger.jsonl"
    ledger = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    finals = [event for event in ledger if event.get("event") == "final_evaluation"]
    if len(finals) != 1:
        raise AssertionError("expected exactly one final_evaluation")
    manifest = json.loads((frozen / "manifest.json").read_text(encoding="utf-8"))
    pred_path = Path(manifest["inputs"]["predictions"])
    if sha256(pred_path) != manifest["inputs"]["predictions_sha256"]:
        raise AssertionError("predictions hash mismatch")
    if sha256(seal_path) != manifest["inputs"]["seal_sha256"]:
        raise AssertionError("seal hash mismatch")
    if sha256(ledger_path) != manifest["inputs"]["ledger_sha256"]:
        raise AssertionError("ledger hash mismatch")

    required = [
        reports / "v1_test_results.md",
        reports / "research_claims.md",
        reports / "audit_report.md",
        reports / "eval_protocol.md",
        reports / "summary_for_docx.md",
        reports / "LLM权重编辑研究_阶段总结_v1.docx",
    ]
    for path in required:
        if not path.exists() or path.stat().st_size == 0:
            raise AssertionError(f"missing report: {path}")

    # Refresh SHA256SUMS to cover the frozen directory and final reports.
    files = [p for p in frozen.rglob("*") if p.is_file() and p.name != "SHA256SUMS"]
    files.extend(required)
    lines = []
    for path in sorted(files):
        try:
            rel = path.relative_to(frozen)
        except ValueError:
            rel = Path("reports") / path.name
        lines.append(f"{sha256(path)}  {rel.as_posix()}")
    (frozen / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("verification passed")
    print(f"frozen={frozen}")
    print(f"n_sha256={len(lines)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
