#!/usr/bin/env python3
"""Fit a linear compliance-relation probe on cached CLIP crop features."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hoi_compliance.relations.probes import (  # noqa: E402
    fit_multiclass_probe, few_shot_indices, probe_feature_matrix,
)
from hoi_compliance.utils.io import save_json  # noqa: E402


def _metrics(y_true, y_pred) -> dict:
    classes = sorted(set(np.asarray(y_true).tolist()) | set(np.asarray(y_pred).tolist()))
    per_class = {}
    for c in classes:
        tp = int(sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c))
        fp = int(sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c))
        fn = int(sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[str(c)] = {"precision": prec, "recall": rec, "f1": f1}
    return {
        "accuracy": float(np.mean([t == p for t, p in zip(y_true, y_pred)])) if len(y_true) else 0.0,
        "macro_f1": float(np.mean([v["f1"] for v in per_class.values()])) if per_class else 0.0,
        "per_class": per_class,
        "n": int(len(y_true)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", required=True, type=Path,
                   help=".npz from extract_clip_features.py (gear_emb/person_emb/geom/relation/split)")
    p.add_argument("--output", required=True, type=Path, help="output JSON probe")
    p.add_argument("--metrics-output", type=Path, default=None)
    p.add_argument("--cohort", default="unary", choices=["unary", "pair", "pair_geometry"])
    p.add_argument("--train-split", default="train")
    p.add_argument("--test-split", default="test")
    p.add_argument("--regularization-c", type=float, default=1.0)
    p.add_argument("--few-shot-k", type=int, default=None,
                   help="optional k labeled samples per class from train split")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    z = dict(np.load(args.features, allow_pickle=False))
    X = probe_feature_matrix(z, args.cohort)
    labels = np.asarray([str(x) for x in z["relation"]])
    splits = np.asarray([str(x) for x in z["split"]])
    train_idx = np.where(splits == args.train_split)[0]
    if args.few_shot_k is not None:
        sub = few_shot_indices(labels[train_idx], args.few_shot_k, seed=args.seed)
        train_idx = train_idx[sub]
    probe = fit_multiclass_probe(X[train_idx], labels[train_idx], C=args.regularization_c)
    save_json(probe.to_dict(), args.output)
    train_pred = probe.predict(X[train_idx])
    metrics = {
        "cohort": args.cohort, "n_train": int(len(train_idx)),
        "train": _metrics(labels[train_idx].tolist(), train_pred.tolist()),
    }
    test_idx = np.where(splits == args.test_split)[0]
    if len(test_idx) > 0:
        test_pred = probe.predict(X[test_idx])
        metrics["test"] = _metrics(labels[test_idx].tolist(), test_pred.tolist())
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    if args.metrics_output:
        save_json(metrics, args.metrics_output)


if __name__ == "__main__":
    main()
