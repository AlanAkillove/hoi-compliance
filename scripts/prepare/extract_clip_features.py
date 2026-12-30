#!/usr/bin/env python3
"""Extract frozen CLIP crop embeddings and geometry features for relation probing.

Input is the processed dataset directory written by ``prepare_construction_data.py``
(``instances_*.json``, ``pairs_*.jsonl``, ``stats.json``). The output ``.npz``
stores gear/person crop embeddings, 12-d geometry features, relation labels,
split tags and file names for unary / pair-context / few-shot probe experiments.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hoi_compliance.relations.clip_encoder import ClipEncoder, clip_crop, open_image  # noqa: E402
from hoi_compliance.relations.probes import geometry_features_12  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed-dir", required=True, type=Path)
    p.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    p.add_argument("--device", default=None)
    p.add_argument("--allow-download", action="store_true",
                   help="allow Hugging Face download if the model is not cached locally")
    args = p.parse_args()

    import json

    stats = json.loads((args.processed_dir / "stats.json").read_text(encoding="utf-8"))
    root = Path(stats[args.splits[0]]["root_dir"])
    records = []
    for split in args.splits:
        for line in (args.processed_dir / f"pairs_{split}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                r["split"] = split
                records.append(r)
    by_file = defaultdict(list)
    for i, r in enumerate(records):
        by_file[r["file_name"]].append(i)

    n = len(records)
    gear_emb = np.zeros((n, 512), dtype=np.float32)
    person_emb = np.zeros((n, 512), dtype=np.float32)
    geom = np.zeros((n, 12), dtype=np.float32)
    small = np.zeros(n, dtype=bool)
    encoder = ClipEncoder(args.clip_model, device=args.device, local_files_only=not args.allow_download)
    with encoder.torch.no_grad():
        for fname, idxs in by_file.items():
            img = open_image(root / fname)
            w, h = img.size
            crops, owners = [], []
            for i in idxs:
                r = records[i]
                gc = clip_crop(img, r["gear_box"])
                pc = clip_crop(img, r["person_box"])
                if gc is None or pc is None:
                    continue
                crops += [gc, pc]
                owners.append(i)
                geom[i] = geometry_features_12(r["person_box"], r["gear_box"], w, h)
                gb = r["gear_box"]
                small[i] = (gb[2] - gb[0]) * (gb[3] - gb[1]) < 32 * 32
            feats = encoder.encode(crops, batch_size=64) if crops else np.zeros((0, 512), dtype=np.float32)
            for j, i in enumerate(owners):
                gear_emb[i] = feats[2 * j]
                person_emb[i] = feats[2 * j + 1]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        gear_emb=gear_emb, person_emb=person_emb, geom=geom, small=small,
        relation=np.asarray([r["relation"] for r in records]),
        split=np.asarray([r["split"] for r in records]),
        file_name=np.asarray([r["file_name"] for r in records]),
    )
    print(f"saved {args.output}: {n} pairs from {len(by_file)} images")


if __name__ == "__main__":
    main()
