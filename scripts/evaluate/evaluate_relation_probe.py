#!/usr/bin/env python3
"""Evaluate a saved linear relation probe on cached CLIP crop features."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hoi_compliance.relations.probes import MultiClassLinearProbe, probe_feature_matrix  # noqa: E402
from hoi_compliance.utils.io import load_json, save_json  # noqa: E402


def classification_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    classes = sorted(set(y_true) | set(y_pred))
    per_class = {}
    for c in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[c] = {"precision": float(prec), "recall": float(rec), "f1": float(f1), "support": int(tp + fn)}
    return {
        "n": len(y_true),
        "accuracy": float(np.mean([t == p for t, p in zip(y_true, y_pred)])) if y_true else 0.0,
        "macro_f1": float(np.mean([v["f1"] for v in per_class.values()])) if per_class else 0.0,
        "per_class": per_class,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", required=True, type=Path)
    p.add_argument("--probe", required=True, type=Path, help="JSON probe from train_relation_probe.py")
    p.add_argument("--cohort", default="unary", choices=["unary", "pair", "pair_geometry"])
    p.add_argument("--split", default="test")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()
    z = dict(np.load(args.features, allow_pickle=False))
    X = probe_feature_matrix(z, args.cohort)
    labels = np.asarray([str(x) for x in z["relation"]])
    splits = np.asarray([str(x) for x in z["split"]])
    idx = np.where(splits == args.split)[0]
    probe = MultiClassLinearProbe.from_dict(load_json(args.probe))
    pred = probe.predict(X[idx])
    metrics = {"split": args.split, "cohort": args.cohort, **classification_metrics(labels[idx].tolist(), pred.tolist())}
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    if args.output:
        save_json(metrics, args.output)


if __name__ == "__main__":
    main()
