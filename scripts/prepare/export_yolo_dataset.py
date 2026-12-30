#!/usr/bin/env python3
"""Export processed construction annotations to YOLO five-class or three-region format."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hoi_compliance.datasets.construction import export_yolo_dataset  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed-dir", required=True, type=Path,
                   help="directory containing instances_*.json, pairs_*.jsonl, stats.json")
    p.add_argument("--variant", required=True, choices=["five_class", "three_region"])
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--copy-images", action="store_true",
                   help="copy images instead of creating symlinks")
    args = p.parse_args()
    yaml_path = export_yolo_dataset(args.processed_dir, args.variant, args.out_dir, args.copy_images)
    print(f"wrote {yaml_path}")


if __name__ == "__main__":
    main()
