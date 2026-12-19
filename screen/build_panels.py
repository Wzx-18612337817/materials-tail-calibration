#!/usr/bin/env python
"""Build material-level development panels for the conditional tail-correction screen.

This phase must NOT touch any sealed / opened test prediction.  Every prediction
read below comes from outer-validation or inner-CV out-of-fold runs:

  wsl_archive/runs/jdft2d/cgcnn_v1/...       v1 stratified outer-val predictions
  wsl_archive/runs/jdft2d/cgcnn_v2/...       v2 stratified outer-val predictions
  wsl_archive/runs/jdft2d/cgcnn_v2_group/... v2 group outer-val predictions
  wsl_archive/runs/jdft2d/cgcnn_v2_inner/... v2 stratified inner-CV OOF predictions
  data/splits_*                              split membership (labels only)
  artifacts/chgnet_v2_features.npz           frozen CHGNet features + targets

Outputs (screen/artifacts/):
  panel_v1strat_val_material.csv   v1 stratified val, one row per unique material (440)
  panel_v1strat_val_long.csv       v1 stratified val rows: material x fold x seed
  panel_v2strat_oof_long.csv       v2 stratified inner-CV OOF: outer x inner x material
  panel_v2strat_oof_material.csv   v2 stratified OOF, one row per material (636, balanced)
  panel_v2strat_val_material.csv   v2 stratified outer-val, one row per material (441)
  panel_v2group_val_material.csv   v2 group outer-val, one row per material (159)
  panel_summary.json               counts, quantiles, leakage/provenance notes
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parent.parent
RUNS = W / "wsl_archive" / "runs" / "jdft2d"
DATA = W / "data"
ART = W / "artifacts"
OUT = W / "screen" / "artifacts"

Q90 = 0.90
Q95 = 0.95
KNN_K = 5
HUBER_EPS = 1.35

V1_METHODS = ("baseline", "bias_only", "scale_only", "ridge", "random_best", "huber", "tail_aware")
V2_METHODS = ("baseline", "bias_only", "scale_only", "ridge", "random_best", "huber")


# --------------------------------------------------------------------------
# io helpers
# --------------------------------------------------------------------------
def read_pred_csv(path: Path) -> dict[str, tuple[float, float]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return {
            str(row["cif_id"]): (float(row["target"]), float(row["prediction"]))
            for row in csv.DictReader(handle)
        }


def read_split_ids(path: Path) -> list[str]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return [str(row["cif_id"]) for row in csv.DictReader(handle)]


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (f"{row[key]:.10g}" if isinstance(row[key], float) else row[key]) for key in fields})


# --------------------------------------------------------------------------
# tiny numpy models (no sklearn available in this runtime)
# --------------------------------------------------------------------------
def _ridge_solve(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    d = x.shape[1]
    return np.linalg.solve(x.T @ x + alpha * np.eye(d), x.T @ y)


def _huber_irls(x: np.ndarray, y: np.ndarray, alpha: float, eps: float = HUBER_EPS) -> np.ndarray:
    """IRLS for sum_i huber_eps(r_i / s) + alpha ||w||^2 (scale from MAD)."""
    d = x.shape[1]
    w = _ridge_solve(x, y, alpha)
    for _ in range(200):
        residual = y - x @ w
        mad = 1.4826 * np.median(np.abs(residual - np.median(residual)))
        scale = max(mad, 1e-6)
        u = np.abs(residual) / scale
        weight = np.where(u <= eps, 1.0, eps / np.maximum(u, 1e-12))
        xtw = x.T * weight
        w_new = np.linalg.solve(xtw @ x + alpha * np.eye(d), xtw @ y)
        if np.max(np.abs(w_new - w)) < 1e-9:
            w = w_new
            break
        w = w_new
    return w


def _kfold_indices(n: int, k: int = 3, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    return [order[i::k] for i in range(k)]


class LinearHeads:
    """Ridge / Huber heads on frozen features, alpha chosen by internal CV."""

    ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None
        self.ymu = 0.0
        self.ysd = 1.0
        self.ridge_w: np.ndarray | None = None
        self.huber_w: np.ndarray | None = None
        self.ridge_alpha = None
        self.huber_alpha = None

    def _standardize(self, x_train: np.ndarray, x_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.mu = x_train.mean(axis=0)
        self.sd = x_train.std(axis=0) + 1e-9
        return (x_train - self.mu) / self.sd, (x_eval - self.mu) / self.sd

    @staticmethod
    def _cv_score(x: np.ndarray, y: np.ndarray, alpha: float, huber: bool, seed: int) -> float:
        errs = []
        for fold in _kfold_indices(len(y), 3, seed):
            mask = np.ones(len(y), dtype=bool)
            mask[fold] = False
            w = _huber_irls(x[mask], y[mask], alpha) if huber else _ridge_solve(x[mask], y[mask], alpha)
            errs.append(np.abs(x[fold] @ w - y[fold]).mean())
        return float(np.mean(errs))

    def fit(self, x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray):
        xs_train, xs_eval = self._standardize(x_train, x_eval)
        self.ymu = float(y_train.mean())
        self.ysd = float(y_train.std()) + 1e-9
        ys_train = (y_train - self.ymu) / self.ysd
        best = {False: (np.inf, None), True: (np.inf, None)}
        for alpha in self.ALPHAS:
            for huber in (False, True):
                score = self._cv_score(xs_train, ys_train, alpha, huber, self.seed)
                if score < best[huber][0]:
                    best[huber] = (score, alpha)
        self.ridge_alpha = best[False][1]
        self.huber_alpha = best[True][1]
        self.ridge_w = _ridge_solve(xs_train, ys_train, self.ridge_alpha)
        self.huber_w = _huber_irls(xs_train, ys_train, self.huber_alpha)
        ridge_pred = xs_eval @ self.ridge_w * self.ysd + self.ymu
        huber_pred = xs_eval @ self.huber_w * self.ysd + self.ymu
        return ridge_pred, huber_pred


def knn_distance(x_train: np.ndarray, x_eval: np.ndarray, k: int = KNN_K) -> np.ndarray:
    """Mean Euclidean distance to the k nearest training materials (standardized)."""
    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0) + 1e-9
    xt = (x_train - mu) / sd
    xe = (x_eval - mu) / sd
    dist = np.sqrt(np.maximum(
        (xe**2).sum(1)[:, None] + (xt**2).sum(1)[None, :] - 2.0 * xe @ xt.T, 0.0
    ))
    k = min(k, dist.shape[1])
    return np.sort(dist, axis=1)[:, :k].mean(axis=1)


# --------------------------------------------------------------------------
# panel builders
# --------------------------------------------------------------------------
def build_v1_panel(chg_features: dict[str, np.ndarray], targets: dict[str, float]) -> tuple[list[dict], list[dict]]:
    """v1 stratified: outer-val predictions x 5 folds x 3 seeds."""
    long_rows: list[dict] = []
    method_paths = {
        "baseline": "cgcnn_v1/fold_{f}/seed_{s}/val_predictions.csv",
        "bias_only": "cgcnn_v1/fold_{f}/seed_{s}/v1_controls/bias_only/val_predictions.csv",
        "scale_only": "cgcnn_v1/fold_{f}/seed_{s}/v1_controls/scale_only/val_predictions.csv",
        "ridge": "cgcnn_v1/fold_{f}/seed_{s}/v1_controls/ridge/val_predictions.csv",
        "random_best": "cgcnn_v1/fold_{f}/seed_{s}/v1_controls/random_best/val_predictions.csv",
        "huber": "cgcnn_v1/fold_{f}/seed_{s}/v1_controls/huber/val_predictions.csv",
        "tail_aware": "cgcnn_v1/fold_{f}/seed_{s}/v1_tail_aware/selected/val_predictions.csv",
    }
    # CHGNet heads: fit once per fold on that fold's train materials, predict its val.
    chg_ridge: dict[tuple[int, str], float] = {}
    chg_huber: dict[tuple[int, str], float] = {}
    knn: dict[tuple[int, str], float] = {}
    feat_ids = list(chg_features)
    for fold in range(5):
        train_ids = read_split_ids(DATA / "splits_v1_stratified" / f"fold_{fold}_train.csv")
        val_ids = read_split_ids(DATA / "splits_v1_stratified" / f"fold_{fold}_val.csv")
        x_train = np.stack([chg_features[i] for i in train_ids])
        y_train = np.array([targets[i] for i in train_ids])
        x_val = np.stack([chg_features[i] for i in val_ids])
        heads = LinearHeads(seed=fold)
        ridge_pred, huber_pred = heads.fit(x_train, y_train, x_val)
        dist = knn_distance(x_train, x_val)
        for cid, rp, hp, dd in zip(val_ids, ridge_pred, huber_pred, dist):
            chg_ridge[(fold, cid)] = float(rp)
            chg_huber[(fold, cid)] = float(hp)
            knn[(fold, cid)] = float(dd)

    for fold in range(5):
        for seed in range(3):
            preds = {m: read_pred_csv(RUNS / Path(p.format(f=fold, s=seed))) for m, p in method_paths.items()}
            base_ids = list(preds["baseline"])
            for cid in base_ids:
                row = {
                    "cif_id": cid,
                    "fold": fold,
                    "seed": seed,
                    "target": preds["baseline"][cid][0],
                }
                for method in V1_METHODS:
                    row[f"pred_{method}"] = preds[method][cid][1]
                row["chgnet_ridge"] = chg_ridge[(fold, cid)]
                row["chgnet_huber"] = chg_huber[(fold, cid)]
                row["knn_dist"] = knn[(fold, cid)]
                long_rows.append(row)

    # material-level panel: mean over all available (fold, seed) rows
    by_material: dict[str, list[dict]] = defaultdict(list)
    for row in long_rows:
        by_material[row["cif_id"]].append(row)
    material_rows: list[dict] = []
    for cid, rows in by_material.items():
        out = {"cif_id": cid, "target": rows[0]["target"], "n_val_rows": len(rows),
               "n_folds": len({r["fold"] for r in rows})}
        for method in V1_METHODS:
            values = np.array([r[f"pred_{method}"] for r in rows])
            out[f"pred_{method}"] = float(values.mean())
            per_seed = [float(np.mean([r[f"pred_{method}"] for r in rows if r["seed"] == s])) for s in range(3)]
            for s in range(3):
                out[f"pred_{method}_s{s}"] = per_seed[s]
            # seed spread: within-fold sd across seeds, averaged over folds
            sds = []
            for fold in {r["fold"] for r in rows}:
                vals = [r[f"pred_{method}"] for r in rows if r["fold"] == fold]
                sds.append(float(np.std(vals, ddof=1)))
            out[f"seed_sd_{method}"] = float(np.mean(sds))
            out[f"fold_sd_{method}"] = float(np.std(per_seed, ddof=1)) if len(per_seed) == 3 else 0.0
        # fold spread of the seed-averaged prediction
        folds = sorted({r["fold"] for r in rows})
        for method in V1_METHODS:
            fold_means = [float(np.mean([r[f"pred_{method}"] for r in rows if r["fold"] == fold])) for fold in folds]
            out[f"fold_spread_{method}"] = float(np.std(fold_means, ddof=1)) if len(fold_means) > 1 else 0.0
        out["chgnet_ridge"] = float(np.mean([r["chgnet_ridge"] for r in rows]))
        out["chgnet_huber"] = float(np.mean([r["chgnet_huber"] for r in rows]))
        out["knn_dist"] = float(np.mean([r["knn_dist"] for r in rows]))
        material_rows.append(out)
    material_rows.sort(key=lambda row: int(row["cif_id"]))
    return long_rows, material_rows


def build_v2_inner_panel(chg_features: dict[str, np.ndarray], targets: dict[str, float]) -> tuple[list[dict], list[dict]]:
    """v2 stratified inner-CV OOF: outer_0..4 x inner_0..3 controls."""
    long_rows: list[dict] = []
    for outer in range(5):
        for inner in range(4):
            header = {
                "outer": outer,
                "inner": inner,
            }
            preds = {
                method: read_pred_csv(
                    RUNS / f"cgcnn_v2_inner/outer_{outer}/inner_{inner}/controls/{method}/val_predictions.csv"
                )
                for method in V2_METHODS
            }
            base_ids = list(preds["baseline"])
            train_ids = read_split_ids(DATA / "splits_v2_inner" / f"outer_{outer}" / f"fold_{inner}_train.csv")
            val_ids = read_split_ids(DATA / "splits_v2_inner" / f"outer_{outer}" / f"fold_{inner}_val.csv")
            assert set(cid for cid in base_ids) == set(val_ids), (outer, inner)
            x_train = np.stack([chg_features[i] for i in train_ids])
            y_train = np.array([targets[i] for i in train_ids])
            x_val = np.stack([chg_features[i] for i in val_ids])
            heads = LinearHeads(seed=outer * 10 + inner)
            ridge_pred, huber_pred = heads.fit(x_train, y_train, x_val)
            dist = knn_distance(x_train, x_val)
            chg_ridge = dict(zip(val_ids, map(float, ridge_pred)))
            chg_huber = dict(zip(val_ids, map(float, huber_pred)))
            knn = dict(zip(val_ids, map(float, dist)))
            for cid in base_ids:
                row = {
                    **header,
                    "cif_id": cid,
                    "target": preds["baseline"][cid][0],
                }
                for method in V2_METHODS:
                    row[f"pred_{method}"] = preds[method][cid][1]
                row["chgnet_ridge"] = chg_ridge[cid]
                row["chgnet_huber"] = chg_huber[cid]
                row["knn_dist"] = knn[cid]
                long_rows.append(row)

    # Balanced material panel: every material appears in 4 of the 5 outer dev
    # sets; take the outer fold = (its test fold + 1) % 5 so each panel
    # contributes a similar number of materials.
    test_fold: dict[str, int] = {}
    for fold in range(5):
        for cid in read_split_ids(DATA / "splits_v2_stratified" / f"fold_{fold}_test.csv"):
            test_fold[cid] = fold
    by_key = {(row["outer"], row["cif_id"]): row for row in long_rows}
    by_material: dict[str, list[dict]] = defaultdict(list)
    for row in long_rows:
        by_material[row["cif_id"]].append(row)
    material_rows: list[dict] = []
    for cid, rows in by_material.items():
        base_outer = (test_fold[cid] + 1) % 5
        candidates = [row for row in rows if row["outer"] == base_outer]
        assert len(candidates) == 1, (cid, base_outer, len(candidates))
        base = candidates[0]
        out = {
            "cif_id": cid,
            "target": base["target"],
            "test_fold": test_fold[cid],
            "base_outer": base_outer,
            "base_inner": base["inner"],
            "n_panels": len(rows),
        }
        for method in V2_METHODS:
            out[f"pred_{method}"] = base[f"pred_{method}"]
            values = np.array([row[f"pred_{method}"] for row in rows])
            out[f"panel_sd_{method}"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            out[f"panel_mean_{method}"] = float(values.mean())
        out["chgnet_ridge"] = base["chgnet_ridge"]
        out["chgnet_huber"] = base["chgnet_huber"]
        out["knn_dist"] = base["knn_dist"]
        material_rows.append(out)
    material_rows.sort(key=lambda row: int(row["cif_id"]))
    return long_rows, material_rows


def build_outer_val_panel(root_name: str, split_name: str, methods: tuple[str, ...],
                          chg_features: dict[str, np.ndarray], targets: dict[str, float]) -> tuple[list[dict], list[dict]]:
    """Outer-val predictions for one split family (v2 stratified or v2 group)."""
    long_rows: list[dict] = []
    chg_ridge: dict[tuple[int, str], float] = {}
    chg_huber: dict[tuple[int, str], float] = {}
    knn: dict[tuple[int, str], float] = {}
    for fold in range(5):
        train_ids = read_split_ids(DATA / split_name / f"fold_{fold}_train.csv")
        val_ids = read_split_ids(DATA / split_name / f"fold_{fold}_val.csv")
        x_train = np.stack([chg_features[i] for i in train_ids])
        y_train = np.array([targets[i] for i in train_ids])
        x_val = np.stack([chg_features[i] for i in val_ids])
        heads = LinearHeads(seed=100 + fold)
        ridge_pred, huber_pred = heads.fit(x_train, y_train, x_val)
        dist = knn_distance(x_train, x_val)
        for cid, rp, hp, dd in zip(val_ids, ridge_pred, huber_pred, dist):
            chg_ridge[(fold, cid)] = float(rp)
            chg_huber[(fold, cid)] = float(hp)
            knn[(fold, cid)] = float(dd)

    method_paths = {
        "baseline": f"{root_name}/fold_{{f}}/seed_0/val_predictions.csv",
        "huber": f"{root_name}/fold_{{f}}/seed_0/huber_fixed/val_predictions.csv",
    }
    for fold in range(5):
        preds = {m: read_pred_csv(RUNS / Path(p.format(f=fold))) for m, p in method_paths.items()}
        for cid, (target, base_pred) in preds["baseline"].items():
            row = {
                "cif_id": cid,
                "fold": fold,
                "target": target,
                "pred_baseline": base_pred,
                "pred_huber": preds["huber"][cid][1],
                "chgnet_ridge": chg_ridge[(fold, cid)],
                "chgnet_huber": chg_huber[(fold, cid)],
                "knn_dist": knn[(fold, cid)],
            }
            long_rows.append(row)

    by_material: dict[str, list[dict]] = defaultdict(list)
    for row in long_rows:
        by_material[row["cif_id"]].append(row)
    material_rows: list[dict] = []
    for cid, rows in by_material.items():
        out = {"cif_id": cid, "target": rows[0]["target"], "n_val_folds": len(rows),
               "folds": "|".join(str(r["fold"]) for r in rows)}
        for method in V2_METHODS:
            key = f"pred_{method}"
            if key not in rows[0]:
                continue
            values = np.array([r[key] for r in rows])
            out[key] = float(values.mean())
            out[f"fold_spread_{method}"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            out[f"n_models_{method}"] = len(values)
        out["chgnet_ridge"] = float(np.mean([r["chgnet_ridge"] for r in rows]))
        out["chgnet_huber"] = float(np.mean([r["chgnet_huber"] for r in rows]))
        out["knn_dist"] = float(np.mean([r["knn_dist"] for r in rows]))
        material_rows.append(out)
    material_rows.sort(key=lambda row: int(row["cif_id"]))
    return long_rows, material_rows


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    payload = np.load(ART / "chgnet_v2_features.npz", allow_pickle=True)
    ids = [str(x) for x in payload["ids"]]
    values = payload["targets"]
    targets = {cid: float(v) for cid, v in zip(ids, values)}
    chg_features = {cid: payload["features"][i] for i, cid in enumerate(ids)}
    assert len(targets) == 636

    q90 = float(np.quantile(np.array(list(targets.values())), Q90))
    q95 = float(np.quantile(np.array(list(targets.values())), Q95))

    print("building v1 stratified val panel ...")
    v1_long, v1_mat = build_v1_panel(chg_features, targets)
    write_csv(OUT / "panel_v1strat_val_long.csv", v1_long)
    write_csv(OUT / "panel_v1strat_val_material.csv", v1_mat)
    print(f"  long={len(v1_long)} material={len(v1_mat)}")

    print("building v2 stratified inner-OOF panel ...")
    v2_long, v2_mat = build_v2_inner_panel(chg_features, targets)
    write_csv(OUT / "panel_v2strat_oof_long.csv", v2_long)
    write_csv(OUT / "panel_v2strat_oof_material.csv", v2_mat)
    print(f"  long={len(v2_long)} material={len(v2_mat)}")

    print("building v2 stratified outer-val panel ...")
    vs_long, vs_mat = build_outer_val_panel("cgcnn_v2", "splits_v2_stratified", V2_METHODS, chg_features, targets)
    write_csv(OUT / "panel_v2strat_val_long.csv", vs_long)
    write_csv(OUT / "panel_v2strat_val_material.csv", vs_mat)
    print(f"  long={len(vs_long)} material={len(vs_mat)}")

    print("building v2 group outer-val panel ...")
    vg_long, vg_mat = build_outer_val_panel("cgcnn_v2_group", "splits_v2_group", V2_METHODS, chg_features, targets)
    write_csv(OUT / "panel_v2group_val_long.csv", vg_long)
    write_csv(OUT / "panel_v2group_val_material.csv", vg_mat)
    print(f"  long={len(vg_long)} material={len(vg_mat)}")

    summary = {
        "q90": q90,
        "q95": q95,
        "n_high90": int(sum(1 for v in targets.values() if v > q90)),
        "n_high95": int(sum(1 for v in targets.values() if v > q95)),
        "panels": {
            "v1strat_val_material": {
                "n": len(v1_mat),
                "n_high90": sum(1 for r in v1_mat if r["target"] > q90),
                "n_high95": sum(1 for r in v1_mat if r["target"] > q95),
                "provenance": "v1 stratified outer-val predictions (3 seeds x 5 folds); outer-val was used for epoch/alpha selection in the original runs",
            },
            "v2strat_oof_material": {
                "n": len(v2_mat),
                "n_high90": sum(1 for r in v2_mat if r["target"] > q90),
                "n_high95": sum(1 for r in v2_mat if r["target"] > q95),
                "provenance": "v2 stratified inner-CV OOF; balanced base_outer=(test_fold+1)%5; each material predicted by a model that never trained on it",
            },
            "v2strat_val_material": {
                "n": len(vs_mat),
                "n_high90": sum(1 for r in vs_mat if r["target"] > q90),
                "n_high95": sum(1 for r in vs_mat if r["target"] > q95),
                "provenance": "v2 stratified outer-val predictions (1 seed); outer-val used for epoch selection",
            },
            "v2group_val_material": {
                "n": len(vg_mat),
                "n_high90": sum(1 for r in vg_mat if r["target"] > q90),
                "n_high95": sum(1 for r in vg_mat if r["target"] > q95),
                "provenance": "v2 group outer-val predictions (1 seed); group val material sets overlap heavily across folds",
            },
        },
        "forbidden_inputs_not_read": [
            "sealed/*/seal.json test ids",
            "frozen/v1_test_v1.1 predictions",
            "frozen/v2_test predictions",
            "frozen/v2_group_test predictions",
            "wsl_archive/runs/jdft2d/cgcnn_v2_test/*",
            "wsl_archive/runs/jdft2d/cgcnn_v2_group_test/*",
        ],
    }
    (OUT / "panel_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: (v if k != "panels" else {p: q["n"] for p, q in v.items()}) for k, v in summary.items()}, indent=2, ensure_ascii=False))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
