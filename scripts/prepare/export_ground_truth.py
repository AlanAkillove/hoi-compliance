#!/usr/bin/env python3
"""Export relation ground-truth JSON aligned with processed image order for evaluation."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hoi_compliance.datasets.construction import load_pair_ground_truth  # noqa: E402
from hoi_compliance.datasets.schema import relation_group  # noqa: E402
from hoi_compliance.utils.io import save_json  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed-dir", required=True, type=Path,
                   help="processed dataset directory with pairs_<split>.jsonl and stats.json")
    p.add_argument("--split", default="test")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    paths, gt_by_image = load_pair_ground_truth(args.processed_dir, args.split)
    aligned = []
    for gts in gt_by_image:
        aligned.append([
            {
                "person_box": g["person_box"],
                "gear_box": g["gear_box"],
                "relation": g["relation"],
                "group": relation_group(g["relation"]),
            }
            for g in gts
        ])
    save_json(aligned, args.output)
    print(f"wrote {args.output}: {len(aligned)} images, {sum(len(g) for g in aligned)} pairs")


if __name__ == "__main__":
    main()
