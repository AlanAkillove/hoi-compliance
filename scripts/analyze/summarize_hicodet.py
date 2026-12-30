#!/usr/bin/env python3
"""Summarize a detailed HICO-DET evaluation JSON from evaluate_upt.py / evaluate_pvic.py."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from hoi_compliance.utils.io import load_json, save_json  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--detailed-results", required=True, type=Path)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()
    d = load_json(args.detailed_results)
    aps = np.asarray([c["ap"] for c in d["per_class"]], dtype=float)
    b = d.get("breakdown", {})
    fp = int(b.get("fp", 0))
    summary = {
        "default_mAP": float(d["default_mAP"]),
        "rare_mAP": float(d["rare_mAP"]),
        "nonrare_mAP": float(d["nonrare_mAP"]),
        "num_rare": int(d.get("num_rare", 0)),
        "median_ap": float(np.median(aps)),
        "ap_q25": float(np.percentile(aps, 25)),
        "ap_q75": float(np.percentile(aps, 75)),
        "classes_ap_lt_0.1": int((aps < 0.1).sum()),
        "classes_ap_zero": int((aps == 0).sum()),
        "breakdown": b,
        "fp_class_confusion_ratio": float(b.get("fp_box_match_wrong_class", 0) / fp) if fp else 0.0,
        "fp_localization_or_pairing_ratio": float(b.get("fp_localization_or_pairing", 0) / fp) if fp else 0.0,
        "worst_verbs": d.get("per_verb", [])[:5],
        "worst_objects": d.get("per_object", [])[:5],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.output:
        save_json(summary, args.output)


if __name__ == "__main__":
    main()
