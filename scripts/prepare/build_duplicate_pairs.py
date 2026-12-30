#!/usr/bin/env python3
"""Build a strong near-duplicate image pair list for group-aware cross-fitting.

Uses perceptual dHash (64-bit) with Hamming distance <= threshold and Pearson
correlation of 64x64 grayscale thumbnails above threshold. Output JSON matches
the format consumed by ``load_duplicate_pairs`` / ``fit_fusion_model.py``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from hoi_compliance.utils.io import save_json  # noqa: E402


def collect_images(dirs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for d in dirs:
        d = Path(d)
        if d.is_file():
            files.append(d)
        elif d.is_dir():
            for ext in ("*.jpg", "*.jpeg", "*.png"):
                files.extend(sorted(d.rglob(ext)))
        else:
            raise FileNotFoundError(d)
    return sorted(set(files))


def image_fingerprint(path: Path, thumb_size: int = 64):
    with Image.open(path) as im:
        gray = im.convert("L")
        arr = np.asarray(gray.resize((9, 8)), dtype=np.int16)
        bits = (arr[:, 1:] > arr[:, :-1]).flatten()
        h = 0
        for b in bits:
            h = (h << 1) | int(b)
        thumb = np.asarray(gray.resize((thumb_size, thumb_size)), dtype=np.float32)
    thumb = thumb - thumb.mean()
    norm = float(np.linalg.norm(thumb))
    thumb = thumb / max(norm, 1e-9)
    with open(path, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    return np.uint64(h), thumb.reshape(-1), md5


def find_near_duplicate_pairs(
    paths: list[Path],
    hamming_threshold: int = 4,
    corr_threshold: float = 0.9,
    thumb_size: int = 64,
) -> tuple[list[dict], int, int]:
    hashes = np.zeros(len(paths), dtype=np.uint64)
    thumbs = np.zeros((len(paths), thumb_size * thumb_size), dtype=np.float32)
    md5s = []
    for i, p in enumerate(paths):
        hashes[i], thumbs[i], md5 = image_fingerprint(p, thumb_size=thumb_size)
        md5s.append(md5)
    bit_count = getattr(np, "bitwise_count", None)
    pairs: list[dict] = []
    candidates = 0
    for i in range(1, len(paths)):
        if bit_count is not None:
            d = bit_count(hashes[:i] ^ hashes[i]).astype(np.int32)
        else:
            xor = (hashes[:i] ^ hashes[i]).astype(np.uint64)
            # Count all eight bytes on NumPy versions without bitwise_count.
            d = np.unpackbits(xor.view(np.uint8).reshape(i, 8), axis=1).sum(axis=1)
        idx = np.where(d <= hamming_threshold)[0]
        for j in idx:
            candidates += 1
            corr = float(thumbs[i] @ thumbs[j])
            if corr >= corr_threshold or md5s[i] == md5s[j]:
                pairs.append({
                    "a": str(paths[j]),
                    "b": str(paths[i]),
                    "hamming": int(d[j]),
                    "corr": round(corr, 4),
                    "exact_md5": bool(md5s[i] == md5s[j]),
                })
    return pairs, len(paths), candidates


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image-dirs", nargs="+", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--hamming-threshold", type=int, default=4)
    p.add_argument("--corr-threshold", type=float, default=0.9)
    p.add_argument("--thumb-size", type=int, default=64)
    args = p.parse_args()
    paths = collect_images(args.image_dirs)
    if not paths:
        raise SystemExit("no images found")
    pairs, n_images, n_candidates = find_near_duplicate_pairs(
        paths, args.hamming_threshold, args.corr_threshold, args.thumb_size
    )
    out = {
        "protocol": {
            "descriptor": "64-bit horizontal-gradient dHash",
            "thumbnail_size": args.thumb_size,
            "hamming_threshold": args.hamming_threshold,
            "corr_threshold": args.corr_threshold,
        },
        "n_images": n_images,
        "candidate_pairs": n_candidates,
        "n_strong_pairs": len(pairs),
        "strong_pairs": pairs,
    }
    save_json(out, args.output)
    print(f"images={n_images} candidate_pairs={n_candidates} strong_pairs={len(pairs)} -> {args.output}")


if __name__ == "__main__":
    main()
