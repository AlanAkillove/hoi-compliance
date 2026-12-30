#!/usr/bin/env python3
"""Evaluate compliance-relation predictions from a candidate cache.

Modes:
  detector       - detector relations and confidence scores only
  full-lsf       - every candidate is verified by CLIP and Learned State Fusion
  selective-lsf  - only candidates with detector confidence < --selective-threshold
                   are verified; others keep detector predictions
  interval-selective-lsf
                 - discard candidates whose detector confidence is below the score
                   threshold (they can never pass the relation threshold), verify
                   only [--min-verify-confidence, --selective-threshold), and keep
                   confident detector predictions
"""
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
from hoi_compliance.fusion.selective import DEFAULT_CONFIDENCE_THRESHOLD, selection_summary  # noqa: E402
from hoi_compliance.utils.io import load_json, save_json  # noqa: E402


def load_ground_truth(path: Path, image_paths) -> list[list[dict]]:
    raw = load_json(path)
    if isinstance(raw, list):
        if len(raw) != len(image_paths):
            raise ValueError("list ground truth must align with candidate cache image_paths")
        return raw
    if isinstance(raw, dict):
        out = []
        for p in image_paths:
            key = Path(str(p)).name
            val = raw.get(key)
            if val is None:
                val = raw.get(str(p))
            if not isinstance(val, list):
                raise ValueError(f"Missing or invalid ground truth for {p}. Use [] for empty images.")
            out.append(val)
        return out
    raise ValueError("ground truth JSON must be a list (aligned to images) or dict")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True,
                   choices=["detector", "full-lsf", "selective-lsf", "interval-selective-lsf"])
    p.add_argument("--candidates", required=True, type=Path, help="candidate cache .npz")
    p.add_argument("--fusion-model", type=Path, default=None,
                   help="JSON fusion artifact from scripts/train/fit_fusion_model.py (required for LSF modes)")
    p.add_argument("--ground-truth", type=Path, default=None,
                   help="GT relation pairs JSON aligned to cache image_paths or keyed by image filename")
    p.add_argument("--threshold", type=float, default=0.25, help="relation score threshold")
    p.add_argument("--selective-threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    p.add_argument("--min-verify-confidence", type=float, default=None,
                   help="lower bound for interval-selective-lsf (default: --threshold)")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--prediction-output", type=Path, default=None,
                   help="optional .npz with per-candidate relation index and score")
    args = p.parse_args()

    if args.mode == "interval-selective-lsf":
        lower = args.threshold if args.min_verify_confidence is None else args.min_verify_confidence
        if not (0 <= lower <= args.threshold <= 1 and lower < args.selective_threshold <= 1):
            p.error("require 0 <= verification lower bound <= threshold <= 1 and lower < selective threshold <= 1")
    cache = load_candidate_cache(args.candidates)
    if args.mode == "detector":
        pred = detector_only_predictions(cache)
        calls_info = {"mode": args.mode, "clip_calls": 0, "total_candidates": len(cache["group"]),
                      "call_fraction": 0.0, "saved_fraction": 1.0}
    else:
        if args.fusion_model is None:
            p.error("--fusion-model is required for LSF modes")
        artifact = load_fusion_artifact(args.fusion_model)
        tau = None if args.mode == "full-lsf" else args.selective_threshold
        lower = None
        if args.mode == "interval-selective-lsf":
            lower = args.threshold if args.min_verify_confidence is None else args.min_verify_confidence
        pred = predict_lsf(cache, artifact, selective_threshold=tau, min_verify_confidence=lower)
        calls_info = selection_summary(pred["selected_mask"])
        discard_mask = pred.get("discard_mask", pred["selected_mask"] & False)
        calls_info["discarded_candidates"] = int(discard_mask.sum())
        calls_info["discard_fraction"] = float(discard_mask.mean()) if len(discard_mask) else 0.0
        calls_info["mode"] = args.mode
        calls_info["selective_threshold"] = tau
        calls_info["min_verify_confidence"] = lower
    result = {
        "mode": args.mode,
        "candidates": str(args.candidates),
        "n_candidates": int(len(cache["group"])),
        "clip_usage": calls_info,
    }
    if args.ground_truth is not None:
        gt = load_ground_truth(args.ground_truth, cache.get("image_paths", []))
        result["metrics"] = evaluate_cache_predictions(
            cache, gt, pred["rel_idx"], pred["scores"], threshold=args.threshold
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.output:
        save_json(result, args.output)
    if args.prediction_output:
        import numpy as np
        args.prediction_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.prediction_output,
            rel_idx=pred["rel_idx"], scores=pred["scores"],
            selected_mask=pred["selected_mask"],
            discard_mask=pred.get("discard_mask", pred["selected_mask"] & False),
        )


if __name__ == "__main__":
    main()
