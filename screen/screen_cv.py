#!/usr/bin/env python
"""Honest cross-validated screen for the conditional (gated) tail correction.

Method family under test
------------------------
Two last-layer heads are available on the development panels:
  robust head : Huber head (chosen for overall MAE)
  tail head   : a less-shrunk / tail-weighted head
                v1 strat val : tail_aware (tail-weighted Huber) or ridge
                v2 strat OOF : ridge

TailGate:
  score = z(pred_robust) + beta * z(uncertainty)
  gate  = score >= quantile(score over fit set, 1 - fraction)
  pred  = tail head on gated materials, robust head elsewhere
          (switch; also tested 0.5/0.75 blend and a linear ramp)

All label-dependent choices (threshold, fraction, blend action, config) are made
on the fit portion only; evaluation is out of fold:

  v1strat_val : 5-fold CV over materials (blocks = primary val fold)
  v2strat_oof : nested CV inside each outer fold (fit = 3 inner folds, eval = 4th)

No sealed / opened test prediction is read.
Output: screen/artifacts/screen_cv.json
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parent.parent
ART = W / "screen" / "artifacts"
OUT = ART / "screen_cv.json"
BOOT = 4000
BOOT_SEED = 20261203
OVERALL_CAP = 0.01
ACTIONS = ("switch", "clip25", "clip50", "clip100", "blend50", "blend75", "ramp")
SIGNALS = ("pred", "pred+unc", "pred+0.5unc", "unc")
FRACTIONS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8)


# --------------------------------------------------------------------------
# metrics / bootstrap
# --------------------------------------------------------------------------
def metrics(pred: np.ndarray, target: np.ndarray, q90: float, q95: float) -> dict:
    err = pred - target
    abs_err = np.abs(err)
    high90 = target > q90
    high95 = target > q95
    return {
        "n": int(len(target)),
        "mae": float(abs_err.mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "top10_n": int(high90.sum()),
        "top10_mae": float(abs_err[high90].mean()) if high90.any() else float("nan"),
        "top5_n": int(high95.sum()),
        "top5_mae": float(abs_err[high95].mean()) if high95.any() else float("nan"),
        "severe100": int((err < -100).sum()),
    }


def bootstrap_pair(pred_new: np.ndarray, pred_ref: np.ndarray, target: np.ndarray,
                   q90: float, q95: float, n_boot: int = BOOT, seed: int = BOOT_SEED) -> dict:
    rng = np.random.default_rng(seed)
    n = len(target)
    high90 = target > q90
    high95 = target > q95
    new_ae = np.abs(pred_new - target)
    ref_ae = np.abs(pred_ref - target)
    point = {
        "delta_mae": float(new_ae.mean() - ref_ae.mean()),
        "delta_mae_rel": float(new_ae.mean() / ref_ae.mean() - 1.0),
        "delta_top10": float(new_ae[high90].mean() - ref_ae[high90].mean()),
        "delta_top10_rel": float(new_ae[high90].mean() / ref_ae[high90].mean() - 1.0),
        "delta_top5": float(new_ae[high95].mean() - ref_ae[high95].mean()),
        "delta_top5_rel": float(new_ae[high95].mean() / ref_ae[high95].mean() - 1.0),
    }
    draws = {key: np.empty(n_boot) for key in point}
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        new_s, ref_s = new_ae[idx], ref_ae[idx]
        y_s = target[idx]
        h90 = y_s > q90
        h95 = y_s > q95
        draws["delta_mae"][b] = new_s.mean() - ref_s.mean()
        draws["delta_mae_rel"][b] = new_s.mean() / ref_s.mean() - 1.0
        draws["delta_top10"][b] = new_s[h90].mean() - ref_s[h90].mean()
        draws["delta_top10_rel"][b] = new_s[h90].mean() / ref_s[h90].mean() - 1.0
        draws["delta_top5"][b] = new_s[h95].mean() - ref_s[h95].mean()
        draws["delta_top5_rel"][b] = new_s[h95].mean() / ref_s[h95].mean() - 1.0
    ci = {key: [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]
          for key, values in draws.items()}
    return {"point": point, "ci95": ci}


# --------------------------------------------------------------------------
# gate engine
# --------------------------------------------------------------------------
def make_configs(heads: tuple[str, ...], actions: tuple[str, ...] = ACTIONS) -> list[dict]:
    return [
        {"head": head, "signal": signal, "fraction": fraction, "action": action}
        for head in heads for signal in SIGNALS for fraction in FRACTIONS for action in actions
    ]


def config_id(config: dict) -> str:
    return f"{config['head']}|{config['signal']}|f={config['fraction']}|{config['action']}"


def fit_stats(h_fit: np.ndarray, u_fit: np.ndarray) -> dict:
    return {"h_mean": float(h_fit.mean()), "h_sd": float(h_fit.std()),
            "u_mean": float(u_fit.mean()), "u_sd": float(u_fit.std())}


def score_of(signal: str, h: np.ndarray, u: np.ndarray, stats: dict) -> np.ndarray:
    zh = (h - stats["h_mean"]) / (stats["h_sd"] + 1e-12)
    zu = (u - stats["u_mean"]) / (stats["u_sd"] + 1e-12)
    if signal == "pred":
        return zh
    if signal == "pred+unc":
        return zh + zu
    if signal == "pred+0.5unc":
        return zh + 0.5 * zu
    if signal == "unc":
        return zu
    raise ValueError(signal)


def gate_pred(config: dict, h: np.ndarray, u: np.ndarray, tail: np.ndarray,
              stats: dict, threshold: float) -> np.ndarray:
    score = score_of(config["signal"], h, u, stats)
    gated = score >= threshold
    if config["action"] == "switch":
        return np.where(gated, tail, h)
    if config["action"].startswith("clip"):
        cap = float(config["action"].replace("clip", ""))
        return np.where(gated, h + np.clip(tail - h, -cap, cap), h)
    if config["action"] == "blend50":
        return np.where(gated, h + 0.5 * (tail - h), h)
    if config["action"] == "blend75":
        return np.where(gated, h + 0.75 * (tail - h), h)
    if config["action"] == "ramp":
        high = float(np.quantile(score, 0.99))
        weight = np.clip((score - threshold) / max(high - threshold, 1e-9), 0.0, 1.0)
        return h + weight * (tail - h)
    raise ValueError(config["action"])


def select_config(configs: list[dict], h: np.ndarray, u: np.ndarray,
                  heads: dict[str, np.ndarray], target: np.ndarray,
                  q90: float, q95: float, cap: float = OVERALL_CAP) -> dict | None:
    huber_mae = float(np.abs(h - target).mean())
    stats = fit_stats(h, u)
    best = None
    for config in configs:
        score = score_of(config["signal"], h, u, stats)
        threshold = float(np.quantile(score, 1.0 - config["fraction"]))
        pred = gate_pred(config, h, u, heads[config["head"]], stats, threshold)
        met = metrics(pred, target, q90, q95)
        if not np.isfinite(met["top10_mae"]):
            continue
        if met["mae"] > huber_mae * (1.0 + cap) + 1e-12:
            continue
        key = (met["top10_mae"], met["mae"], config["fraction"],
               ACTIONS.index(config["action"]), SIGNALS.index(config["signal"]), config["head"])
        if best is None or key < best["key"]:
            best = {"key": key, "config": config, "threshold": threshold, "stats": stats,
                    "fit_metrics": met}
    return best


def run_oof(h: np.ndarray, u: np.ndarray, heads: dict[str, np.ndarray], target: np.ndarray,
            splits: list[tuple[np.ndarray, np.ndarray]], q90: float, q95: float,
            variants: dict[str, dict]) -> dict:
    """Run every variant over the OOF splits; returns OOF predictions per variant."""
    n = len(target)
    preds = {name: np.full(n, np.nan) for name in variants}
    log: dict[str, list] = {name: [] for name in variants}
    for fit_index, eval_index in splits:
        h_fit, u_fit, y_fit = h[fit_index], u[fit_index], target[fit_index]
        h_eval, u_eval = h[eval_index], u[eval_index]
        stats = fit_stats(h_fit, u_fit)
        for name, variant in variants.items():
            if variant["kind"] == "select":
                best = select_config(variant["configs"], h_fit, u_fit,
                                     {k: v[fit_index] for k, v in heads.items()},
                                     y_fit, q90, q95, variant.get("cap", OVERALL_CAP))
                if best is None:
                    log[name].append({"n_fit": int(len(fit_index)), "n_eval": int(len(eval_index)),
                                      "selected": None, "reason": "no config within cap"})
                    continue
                pred = gate_pred(best["config"], h_eval, u_eval, heads[best["config"]["head"]][eval_index],
                                 best["stats"], best["threshold"])
                preds[name][eval_index] = pred
                log[name].append({"n_fit": int(len(fit_index)), "n_eval": int(len(eval_index)),
                                  "selected": config_id(best["config"]),
                                  "fit_metrics": best["fit_metrics"]})
            elif variant["kind"] == "fixed":
                config = variant["config"]
                score = score_of(config["signal"], h_fit, u_fit, stats)
                threshold = float(np.quantile(score, 1.0 - config["fraction"]))
                pred = gate_pred(config, h_eval, u_eval, heads[config["head"]][eval_index], stats, threshold)
                preds[name][eval_index] = pred
                log[name].append({"n_fit": int(len(fit_index)), "n_eval": int(len(eval_index)),
                                  "selected": config_id(config)})
            else:
                raise ValueError(variant["kind"])
    return {"preds": preds, "log": log}


def default_variants(heads: tuple[str, ...], fixed: list[dict]) -> dict[str, dict]:
    variants: dict[str, dict] = {}
    variants["selected_full"] = {"kind": "select", "configs": make_configs(heads)}
    variants["selected_switch"] = {
        "kind": "select",
        "configs": make_configs(heads, actions=("switch",)),
    }
    variants["selected_parsimonious"] = {
        "kind": "select",
        "configs": [
            {"head": head, "signal": signal, "fraction": fraction, "action": "switch"}
            for head in heads
            for signal in ("pred", "pred+0.5unc")
            for fraction in (0.2, 0.3, 0.4)
        ],
    }
    for config in fixed:
        variants[config_id(config)] = {"kind": "fixed", "config": config}
    return variants


# --------------------------------------------------------------------------
# v1 stratified val panel
# --------------------------------------------------------------------------
def run_v1(q90: float, q95: float) -> dict:
    with (ART / "panel_v1strat_val_material.csv").open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    long_rows = list(csv.DictReader((ART / "panel_v1strat_val_long.csv").open(encoding="utf-8")))
    first_fold: dict[str, int] = {}
    for row in long_rows:
        cid = row["cif_id"]
        first_fold[cid] = min(first_fold.get(cid, 99), int(row["fold"]))
    blocks = np.array([first_fold[row["cif_id"]] for row in rows])
    target = np.array([float(row["target"]) for row in rows])
    heads = {
        "tail_aware": np.array([float(row["pred_tail_aware"]) for row in rows]),
        "ridge": np.array([float(row["pred_ridge"]) for row in rows]),
    }
    splits = [(np.where(blocks != block)[0], np.where(blocks == block)[0]) for block in np.unique(blocks)]

    fixed = [
        {"head": "tail_aware", "signal": "pred", "fraction": 0.3, "action": "switch"},
        {"head": "tail_aware", "signal": "pred+0.5unc", "fraction": 0.4, "action": "switch"},
        {"head": "tail_aware", "signal": "unc", "fraction": 0.7, "action": "blend50"},
        {"head": "ridge", "signal": "pred", "fraction": 0.3, "action": "switch"},
        {"head": "ridge", "signal": "pred+0.5unc", "fraction": 0.2, "action": "switch"},
        {"head": "tail_aware", "signal": "pred+unc", "fraction": 0.2, "action": "switch"},
        {"head": "tail_aware", "signal": "pred+0.5unc", "fraction": 0.4, "action": "clip50"},
        {"head": "tail_aware", "signal": "pred+0.5unc", "fraction": 0.4, "action": "blend50"},
        {"head": "ridge", "signal": "pred+0.5unc", "fraction": 0.2, "action": "clip50"},
        {"head": "ridge", "signal": "pred+0.5unc", "fraction": 0.2, "action": "blend50"},
    ]

    result: dict = {"n": int(len(target)), "n_high90": int((target > q90).sum()),
                    "block_sizes": {str(int(b)): int((blocks == b).sum()) for b in np.unique(blocks)}}

    def evaluate_seed(h_col: str, head_cols: dict[str, str], suffix: str) -> dict:
        h = np.array([float(row[h_col]) for row in rows])
        u = np.array([float(row["seed_sd_huber"]) for row in rows])
        seed_heads = {name: np.array([float(row[col]) for row in rows]) for name, col in head_cols.items()}
        variants = default_variants(tuple(head_cols), fixed)
        oof = run_oof(h, u, seed_heads, target, splits, q90, q95, variants)
        references = {
            "huber": metrics(h, target, q90, q95),
            "baseline": metrics(np.array([float(row[f"pred_baseline{suffix}"]) for row in rows]), target, q90, q95),
            "tail_aware_global": metrics(seed_heads["tail_aware"], target, q90, q95),
            "ridge_global": metrics(seed_heads["ridge"], target, q90, q95),
            "oracle_switch": metrics(np.where(
                np.abs(seed_heads["tail_aware"] - target) < np.abs(h - target),
                seed_heads["tail_aware"], h), target, q90, q95),
        }
        boot = {}
        for name, pred in oof["preds"].items():
            if np.isfinite(pred).all():
                boot[name] = bootstrap_pair(pred, h, target, q90, q95)
        reference_preds = {
            "tail_aware_global": seed_heads["tail_aware"],
            "ridge_global": seed_heads["ridge"],
            "oracle_switch": np.where(
                np.abs(seed_heads["tail_aware"] - target) < np.abs(h - target),
                seed_heads["tail_aware"], h),
        }
        for name, pred in reference_preds.items():
            boot[name] = bootstrap_pair(pred, h, target, q90, q95)
        return {
            "n": int(len(target)),
            "references": references,
            "oof_metrics": {name: metrics(pred, target, q90, q95)
                            for name, pred in oof["preds"].items() if np.isfinite(pred).all()},
            "bootstrap_vs_huber": boot,
            "log": oof["log"],
        }

    seed_mean = evaluate_seed("pred_huber", {"tail_aware": "pred_tail_aware", "ridge": "pred_ridge"}, "")
    _save_v1_oof(rows, blocks, target, seed_mean, q90, q95)
    result["seed_mean"] = seed_mean
    result["per_seed"] = {
        str(seed): evaluate_seed(f"pred_huber_s{seed}",
                                 {"tail_aware": f"pred_tail_aware_s{seed}", "ridge": f"pred_ridge_s{seed}"},
                                 f"_s{seed}")
        for seed in range(3)
    }
    return result


# --------------------------------------------------------------------------
# v2 stratified inner-OOF panel
# --------------------------------------------------------------------------
def run_v2_oof(q90: float, q95: float) -> dict:
    long_rows = list(csv.DictReader((ART / "panel_v2strat_oof_long.csv").open(encoding="utf-8")))
    material_rows = list(csv.DictReader((ART / "panel_v2strat_oof_material.csv").open(encoding="utf-8")))
    n = len(material_rows)
    target_m = np.array([float(row["target"]) for row in material_rows])
    cids = np.array([row["cif_id"] for row in material_rows])
    base_outer = np.array([int(row["base_outer"]) for row in material_rows])
    base_inner = np.array([int(row["base_inner"]) for row in material_rows])
    h_m = np.array([float(row["pred_huber"]) for row in material_rows])
    ridge_m = np.array([float(row["pred_ridge"]) for row in material_rows])
    baseline_m = np.array([float(row["pred_baseline"]) for row in material_rows])

    long_target = np.array([float(row["target"]) for row in long_rows])
    long_outer = np.array([int(row["outer"]) for row in long_rows])
    long_inner = np.array([int(row["inner"]) for row in long_rows])
    long_cid = np.array([row["cif_id"] for row in long_rows])
    long_h = np.array([float(row["pred_huber"]) for row in long_rows])
    long_ridge = np.array([float(row["pred_ridge"]) for row in long_rows])
    sd_map = {row["cif_id"]: float(row["panel_sd_huber"]) for row in material_rows}
    long_unc = np.array([sd_map[cid] for cid in long_cid])  # material-level uncertainty signal

    heads = {"ridge": long_ridge}
    splits = []
    for outer in range(5):
        for inner in range(4):
            fit = np.where((long_outer == outer) & (long_inner != inner))[0]
            ev = np.where((long_outer == outer) & (long_inner == inner))[0]
            splits.append((fit, ev))

    fixed = [
        {"head": "ridge", "signal": "pred", "fraction": 0.3, "action": "switch"},
        {"head": "ridge", "signal": "pred+0.5unc", "fraction": 0.2, "action": "switch"},
        {"head": "ridge", "signal": "pred+0.5unc", "fraction": 0.4, "action": "switch"},
        {"head": "ridge", "signal": "pred+unc", "fraction": 0.2, "action": "switch"},
        {"head": "ridge", "signal": "pred", "fraction": 0.1, "action": "switch"},
        {"head": "ridge", "signal": "unc", "fraction": 0.7, "action": "blend50"},
        {"head": "ridge", "signal": "pred+0.5unc", "fraction": 0.2, "action": "clip50"},
        {"head": "ridge", "signal": "pred+0.5unc", "fraction": 0.2, "action": "blend50"},
    ]
    variants = default_variants(("ridge",), fixed)
    oof = run_oof(long_h, long_unc, heads, long_target, splits, q90, q95, variants)

    # map long rows -> material panel canonical row (base_outer, base_inner)
    base_map = {cid: (int(bo), int(bi)) for cid, bo, bi in zip(cids, base_outer, base_inner)}
    canonical_index = {}
    for i, (cid, outer, inner) in enumerate(zip(long_cid, long_outer, long_inner)):
        if base_map[cid] == (outer, inner):
            canonical_index[cid] = i

    result: dict = {"n": n, "n_high90": int((target_m > q90).sum())}
    refs = {
        "huber": metrics(h_m, target_m, q90, q95),
        "baseline": metrics(baseline_m, target_m, q90, q95),
        "ridge_global": metrics(ridge_m, target_m, q90, q95),
        "oracle_switch": metrics(np.where(np.abs(ridge_m - target_m) < np.abs(h_m - target_m), ridge_m, h_m),
                                 target_m, q90, q95),
    }
    result["references"] = refs
    result["variants"] = {}
    result["bootstrap_vs_huber"] = {}
    for name, long_pred in oof["preds"].items():
        material_pred = np.array([long_pred[canonical_index[cid]] for cid in cids])
        if not np.isfinite(material_pred).all():
            continue
        result["variants"][name] = metrics(material_pred, target_m, q90, q95)
        result["bootstrap_vs_huber"][name] = bootstrap_pair(material_pred, h_m, target_m, q90, q95)
        # per-outer consistency
        per_outer = {}
        for outer in range(5):
            mask = base_outer == outer
            per_outer[str(outer)] = {
                "n": int(mask.sum()),
                "n_high90": int((target_m[mask] > q90).sum()),
                "huber": metrics(h_m[mask], target_m[mask], q90, q95),
                "gated": metrics(material_pred[mask], target_m[mask], q90, q95),
                "ridge_global": metrics(ridge_m[mask], target_m[mask], q90, q95),
            }
        result.setdefault("per_outer", {})[name] = per_outer
    for name in ("ridge_global", "oracle_switch"):
        pred = {"ridge_global": ridge_m,
                "oracle_switch": np.where(np.abs(ridge_m - target_m) < np.abs(h_m - target_m), ridge_m, h_m)}[name]
        result["bootstrap_vs_huber"][name] = bootstrap_pair(pred, h_m, target_m, q90, q95)
    result["selection_frequency"] = {
        name: dict(Counter(entry["selected"] for entry in oof["log"][name] if entry.get("selected")))
        for name in oof["log"]
    }
    result["log"] = oof["log"]
    _save_v2_oof(material_rows, cids, target_m, base_outer, base_inner, h_m, ridge_m,
                 baseline_m, result["variants"], oof, base_map, canonical_index)
    return result


# --------------------------------------------------------------------------
# oof prediction writers (for follow-up robustness analyses)
# --------------------------------------------------------------------------
def _safe(name: str) -> str:
    return name.replace("|", "__").replace("=", "").replace(".", "p")


def _save_v1_oof(rows: list[dict], blocks: np.ndarray, target: np.ndarray, seed_mean: dict,
                 q90: float, q95: float) -> None:
    # re-run the seed-mean variants to get per-material OOF predictions
    heads = {"tail_aware": np.array([float(r["pred_tail_aware"]) for r in rows]),
             "ridge": np.array([float(r["pred_ridge"]) for r in rows])}
    h = np.array([float(r["pred_huber"]) for r in rows])
    u = np.array([float(r["seed_sd_huber"]) for r in rows])
    fixed = [{"head": "tail_aware", "signal": "pred", "fraction": 0.3, "action": "switch"},
             {"head": "tail_aware", "signal": "pred+0.5unc", "fraction": 0.4, "action": "clip50"},
             {"head": "ridge", "signal": "pred+0.5unc", "fraction": 0.2, "action": "clip50"}]
    splits = [(np.where(blocks != b)[0], np.where(blocks == b)[0]) for b in np.unique(blocks)]
    variants = default_variants(("tail_aware", "ridge"), fixed)
    oof = run_oof(h, u, heads, target, splits, q90, q95, variants)
    header = ["cif_id", "target", "block", "pred_huber", "pred_tail_aware", "pred_ridge", "seed_sd_huber",
              "pred_baseline"]
    variant_names = [name for name, pred in oof["preds"].items() if np.isfinite(pred).all()]
    with (ART / "oof_v1strat_val.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header + [f"pred__{_safe(name)}" for name in variant_names])
        for i, row in enumerate(rows):
            writer.writerow([row["cif_id"], f"{target[i]:.10g}", int(blocks[i]), f"{h[i]:.10g}",
                             f"{heads['tail_aware'][i]:.10g}", f"{heads['ridge'][i]:.10g}",
                             f"{u[i]:.10g}", row["pred_baseline"]]
                            + [f"{oof['preds'][name][i]:.10g}" for name in variant_names])


def _save_v2_oof(material_rows: list[dict], cids: np.ndarray, target: np.ndarray,
                 base_outer: np.ndarray, base_inner: np.ndarray, h: np.ndarray,
                 ridge: np.ndarray, baseline: np.ndarray, variant_metrics: dict,
                 oof: dict, base_map: dict, canonical_index: dict) -> None:
    header = ["cif_id", "target", "base_outer", "base_inner", "pred_huber", "pred_ridge", "pred_baseline",
              "panel_sd_huber"]
    names = []
    material_preds = {}
    for name, long_pred in oof["preds"].items():
        material_pred = np.array([long_pred[canonical_index[cid]] for cid in cids])
        if np.isfinite(material_pred).all():
            names.append(name)
            material_preds[name] = material_pred
    with (ART / "oof_v2strat_oof.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header + [f"pred__{_safe(name)}" for name in names])
        for i, cid in enumerate(cids):
            writer.writerow([cid, f"{target[i]:.10g}", int(base_outer[i]), int(base_inner[i]),
                             f"{h[i]:.10g}", f"{ridge[i]:.10g}", f"{baseline[i]:.10g}",
                             material_rows[i]["panel_sd_huber"]]
                            + [f"{material_preds[name][i]:.10g}" for name in names])


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main() -> int:
    summary = json.loads((ART / "panel_summary.json").read_text(encoding="utf-8"))
    q90, q95 = float(summary["q90"]), float(summary["q95"])
    results = {"q90": q90, "q95": q95, "overall_cap": OVERALL_CAP, "bootstrap": BOOT}
    print("running v1 stratified CV screen ...")
    results["v1strat_val"] = run_v1(q90, q95)
    print("running v2 stratified OOF nested CV screen ...")
    results["v2strat_oof"] = run_v2_oof(q90, q95)
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")

    for panel_name in ("v1strat_val", "v2strat_oof"):
        r = results[panel_name]
        print("=" * 110)
        print(panel_name, "n=", r["n"], "high90=", r["n_high90"])
        if panel_name == "v1strat_val":
            blocks = {"seed_mean": r["seed_mean"], **{f"seed{s}": v for s, v in r["per_seed"].items()}}
        else:
            blocks = {"seed_mean": {"references": r["references"], "oof_metrics": r["variants"],
                                    "bootstrap_vs_huber": r["bootstrap_vs_huber"]}}
        for block_name, block in blocks.items():
            print(f"-- {block_name}")
            for name, met in block["references"].items():
                print(f"   ref {name:20s} mae={met['mae']:8.2f} top10={met['top10_mae']:8.2f} top5={met['top5_mae']:8.2f}")
            for name, met in block["oof_metrics"].items():
                boot = block["bootstrap_vs_huber"].get(name)
                rel = f"dMAE={boot['point']['delta_mae_rel']*100:+5.2f}% dTop10={boot['point']['delta_top10_rel']*100:+6.2f}%" if boot else ""
                ci = f" [{boot['ci95']['delta_top10_rel'][0]*100:+5.2f},{boot['ci95']['delta_top10_rel'][1]*100:+5.2f}]" if boot else ""
                print(f"   cfg {name:48s} mae={met['mae']:8.2f} top10={met['top10_mae']:8.2f} top5={met['top5_mae']:8.2f} {rel}{ci}")
        if panel_name == "v2strat_oof":
            print("   selection frequency:", r["selection_frequency"])
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
