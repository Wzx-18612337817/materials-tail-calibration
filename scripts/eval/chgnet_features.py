#!/usr/bin/env python
"""Extract frozen CHGNet crystal features for all JDFT2D materials.

Runs on CUDA when available.  No target fitting and no test-set evaluation.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from chgnet.graph import CrystalGraphConverter
from chgnet.model import CHGNet
from pymatgen.core import Structure


def read_labels(path: Path) -> list[tuple[int, float]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            cif_id, value = line.split(",", 1)
            rows.append((int(cif_id), float(value)))
    return sorted(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="/home/Wzx/matbench-wsp/data/jdft2d")
    parser.add_argument("--out", default="C:/Users/HP/WorkBuddy/materials research/artifacts/chgnet_v2_features.npz")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    data_root = Path(args.data_root).expanduser().resolve()
    labels = read_labels(data_root / "id_prop.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    model = CHGNet.load()
    model = model.to(device)
    model.eval()
    converter = CrystalGraphConverter(atom_graph_cutoff=6, bond_graph_cutoff=3)

    all_features = []
    all_ids = []
    all_targets = []
    graphs = []
    ids = []
    targets = []

    def flush() -> None:
        nonlocal graphs, ids, targets
        if not graphs:
            return
        graphs = [g.to(device) for g in graphs]
        with torch.no_grad():
            out = model.forward(graphs, task="e", return_crystal_feas=True)
        features = out["crystal_fea"].detach().cpu().numpy()
        if features.shape[0] != len(graphs):
            raise RuntimeError(f"feature batch mismatch: {features.shape[0]} vs {len(graphs)}")
        all_features.append(features)
        all_ids.extend(ids)
        all_targets.extend(targets)
        graphs = []
        ids = []
        targets = []

    for index, (cif_id, target) in enumerate(labels, start=1):
        structure = Structure.from_file(data_root / f"{cif_id}.cif")
        graphs.append(converter(structure))
        ids.append(str(cif_id))
        targets.append(target)
        if len(graphs) >= args.batch_size:
            flush()
            print(f"extracted {index}/{len(labels)}")
    flush()

    features = np.vstack(all_features)
    ids_arr = np.asarray(all_ids, dtype=str)
    target_arr = np.asarray(all_targets, dtype=float)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        features=features,
        ids=ids_arr,
        targets=target_arr,
    )
    print("saved", out_path)
    print("features", features.shape, "ids", len(ids_arr))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
