#!/usr/bin/env python3
"""Run an independent threshold calibration sweep for selective and interval LSF."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hoi_compliance.fusion.learned_state_fusion import (  # noqa: E402
    detector_only_predictions, evaluate_cache_predictions, load_candidate_cache,
    load_fusion_artifact, predict_lsf,
)
from hoi_compliance.utils.io import load_json, save_json  # noqa: E402


def _load_gt(path: Path, image_paths) -> list[list[dict]]:
    raw = load_json(path)
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        return [raw.get(Path(str(p)).name, raw.get(str(p), [])) for p in image_paths]
    raise ValueError("ground truth JSON must be a list or dict")


def run_sweep(
    cache: dict,
    gt: list[list[dict]],
    artifact: dict,
    taus: list[float],
    threshold: float = 0.25,
) -> dict:
    n_total = int(len(cache["group"]))
    det_pred = detector_only_predictions(cache)
    det_m = evaluate_cache_predictions(cache, gt, det_pred["rel_idx"], det_pred["scores"], threshold=threshold)
    full_pred = predict_lsf(cache, artifact, selective_threshold=None)
    full_m = evaluate_cache_predictions(cache, gt, full_pred["rel_idx"], full_pred["scores"], threshold=threshold)

    selective_rows = []
    interval_rows = []
    for tau in taus:
        if tau <= threshold:
            continue
        sel = predict_lsf(cache, artifact, selective_threshold=tau, min_verify_confidence=None)
        sel_m = evaluate_cache_predictions(cache, gt, sel["rel_idx"], sel["scores"], threshold=threshold)
        selective_rows.append({
            "tau": float(tau),
            "encoded_crops": int(sel["selected_mask"].sum()),
            "encoded_fraction": float(sel["selected_mask"].mean()) if n_total else 0.0,
            "macro_f1": float(sel_m["macro_f1"]),
            "micro_f1": float(sel_m["micro_f1"]),
            "nwh_f1": float(sel_m["per_class"]["not_wear_helmet"]["f1"]),
        })

        iv = predict_lsf(cache, artifact, selective_threshold=tau, min_verify_confidence=threshold)
        iv_m = evaluate_cache_predictions(cache, gt, iv["rel_idx"], iv["scores"], threshold=threshold)
        interval_rows.append({
            "tau": float(tau),
            "lower_bound": float(threshold),
            "encoded_crops": int(iv["selected_mask"].sum()),
            "pruned_candidates": int(iv["discard_mask"].sum()),
            "encoded_fraction": float(iv["selected_mask"].mean()) if n_total else 0.0,
            "macro_f1": float(iv_m["macro_f1"]),
            "micro_f1": float(iv_m["micro_f1"]),
            "nwh_f1": float(iv_m["per_class"]["not_wear_helmet"]["f1"]),
        })

    return {
        "n_candidates": n_total,
        "threshold": float(threshold),
        "detector": {
            "macro_f1": float(det_m["macro_f1"]),
            "micro_f1": float(det_m["micro_f1"]),
            "nwh_f1": float(det_m["per_class"]["not_wear_helmet"]["f1"]),
        },
        "full_lsf": {
            "encoded_crops": n_total,
            "macro_f1": float(full_m["macro_f1"]),
            "micro_f1": float(full_m["micro_f1"]),
            "nwh_f1": float(full_m["per_class"]["not_wear_helmet"]["f1"]),
        },
        "selective_sweep": selective_rows,
        "interval_sweep": interval_rows,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", required=True, type=Path)
    p.add_argument("--ground-truth", required=True, type=Path)
    p.add_argument("--fusion-model", required=True, type=Path)
    p.add_argument("--threshold", type=float, default=0.25)
    p.add_argument("--taus", type=float, nargs="+", default=[0.30, 0.40, 0.50, 0.60, 0.70, 0.80])
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()

    cache = load_candidate_cache(args.candidates)
    gt = _load_gt(args.ground_truth, cache.get("image_paths", []))
    artifact = load_fusion_artifact(args.fusion_model)
    summary = run_sweep(cache, gt, artifact, taus=args.taus, threshold=args.threshold)
    save_json(summary, args.output)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
