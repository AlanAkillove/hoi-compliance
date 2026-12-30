#!/usr/bin/env python3
"""Fit cross-fitted dual-probe Learned State Fusion (LSF) models and save JSON."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hoi_compliance.fusion.cross_fitting import load_duplicate_pairs  # noqa: E402
from hoi_compliance.fusion.learned_state_fusion import (  # noqa: E402
    fit_lsf_pipeline, load_candidate_cache, load_gt_probe_cache, save_fusion_artifact,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate-cache", required=True, type=Path,
                   help="training candidate cache .npz from build_candidate_cache.py")
    p.add_argument("--gt-probe-cache", required=True, type=Path,
                   help="CLIP features_*.npz from extract_clip_features.py for GT crops")
    p.add_argument("--duplicate-pairs", type=Path, required=True,
                   help="JSON with strong near-duplicate image pairs for group-aware folds (required)")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--fold-seed", type=int, default=0)
    p.add_argument("--probe-c", type=float, default=0.03)
    p.add_argument("--fusion-c", type=float, default=0.5)
    p.add_argument("--feature-mode", default="dual", choices=["dual", "gt", "det", "none"])
    args = p.parse_args()

    cache = load_candidate_cache(args.candidate_cache)
    gt_cache = load_gt_probe_cache(args.gt_probe_cache)
    dups = load_duplicate_pairs(args.duplicate_pairs)
    artifact = fit_lsf_pipeline(
        cache, gt_cache, duplicate_pairs=dups, n_folds=args.n_folds,
        fold_seed=args.fold_seed, probe_C=args.probe_c, fusion_C=args.fusion_c,
        feature_mode=args.feature_mode,
    )
    save_fusion_artifact(artifact, args.output)
    meta = dict(artifact["metadata"])
    meta["output"] = str(args.output)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
