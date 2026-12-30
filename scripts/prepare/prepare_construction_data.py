#!/usr/bin/env python3
"""Prepare canonical annotations and person-equipment relation pairs for a public PPE dataset."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hoi_compliance.datasets.construction import prepare_construction_dataset  # noqa: E402


def parse_split_dirs(items: list[str] | None) -> dict[str, str] | None:
    if not items:
        return None
    out = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"expected split=dir, got: {item}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, choices=["francesco", "vincent", "hiennguyen", "yolo"])
    p.add_argument("--raw-dir", required=True, type=Path, help="source dataset root directory")
    p.add_argument("--output-dir", required=True, type=Path, help="processed construction dataset root")
    p.add_argument("--split-dirs", nargs="*", default=None,
                   help="optional split=directory mappings for YOLO sources, e.g. train=train valid=valid test=test")
    p.add_argument("--class-names", nargs="*", default=None,
                   help="ordered YOLO class names for YOLO sources (defaults to the five-class PPE schema)")
    args = p.parse_args()
    stats = prepare_construction_dataset(
        source=args.source,
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        split_dirs=parse_split_dirs(args.split_dirs),
        class_names=args.class_names,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
