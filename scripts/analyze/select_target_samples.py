#!/usr/bin/env python3
"""Select target-domain images for annotation under an image budget.

Input is an ``.npz`` feature table with arrays:
  uncertainty, relation_anomaly, disagreement, embeddings (N, D),
  optional file_name, boxes, persons, pairs, nwh_pairs, duplicate_group.
Selection uses only unlabeled-image features and source-model predictions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hoi_compliance.selection.target_selection import (  # noqa: E402
    select_greedy_diversity, select_k_center, select_random, select_topk,
)
from hoi_compliance.utils.io import save_json  # noqa: E402


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", required=True, type=Path)
    p.add_argument("--strategy", required=True,
                   choices=["random", "uncertainty", "kcenter", "disagreement",
                            "relation_anomaly", "uncertainty_diversity",
                            "uncertainty_diversity_anomaly"])
    p.add_argument("--budget-fraction", type=float, default=0.10)
    p.add_argument("--budget-count", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()

    z = dict(np.load(args.features, allow_pickle=False))
    n = len(z["uncertainty"])
    k = int(args.budget_count) if args.budget_count is not None else int(round(args.budget_fraction * n))
    k = max(1, min(k, n))
    u = np.asarray(z["uncertainty"], dtype=np.float64)
    r = np.asarray(z["relation_anomaly"], dtype=np.float64)
    d = np.asarray(z["disagreement"], dtype=np.float64)
    emb = np.asarray(z["embeddings"], dtype=np.float32)
    strategy = args.strategy
    if strategy == "random":
        selected = select_random(n, k, seed=args.seed)
    elif strategy == "uncertainty":
        selected = select_topk(u, k)
    elif strategy == "kcenter":
        selected = select_k_center(emb, k)
    elif strategy == "disagreement":
        selected = select_topk(d, k)
    elif strategy == "relation_anomaly":
        selected = select_topk(r, k)
    elif strategy == "uncertainty_diversity":
        selected = select_greedy_diversity(_normalize(u), emb, k)
    elif strategy == "uncertainty_diversity_anomaly":
        selected = select_greedy_diversity(_normalize(u) + _normalize(r), emb, k)
    else:
        raise ValueError(strategy)

    names = z.get("file_name")
    result = {
        "strategy": strategy,
        "n_images": int(n),
        "budget": int(k),
        "seed": int(args.seed),
        "selected_indices": [int(i) for i in selected],
        "selected_images": [str(names[i]) for i in selected] if names is not None else [],
        "feature_means": {
            "uncertainty": float(u[selected].mean()),
            "relation_anomaly": float(r[selected].mean()),
            "disagreement": float(d[selected].mean()),
        },
    }
    for key in ["boxes", "persons", "pairs", "nwh_pairs"]:
        if key in z:
            result.setdefault("cost", {})[key] = int(np.asarray(z[key])[selected].sum())
    if "duplicate_group" in z:
        result["distinct_groups"] = int(len(set(np.asarray(z["duplicate_group"])[selected].tolist())))
    sub = emb[np.asarray(selected)]
    sub = sub / np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-9)
    sim = sub @ sub.T
    if k > 1:
        off = sim[~np.eye(k, dtype=bool)]
        result["mean_pairwise_similarity"] = float(off.mean())
    save_json(result, args.output)
    print(json.dumps({k2: v for k2, v in result.items() if k2 != "selected_images"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
