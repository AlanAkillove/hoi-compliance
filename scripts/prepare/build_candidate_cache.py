#!/usr/bin/env python3
"""Build the unified equipment-candidate cache used by LSF training/evaluation.

Images are read in chunks so memory use stays bounded for large splits.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hoi_compliance.datasets.construction import load_pair_ground_truth  # noqa: E402
from hoi_compliance.datasets.schema import HEAD_RELATIONS, RELATIONS, iou  # noqa: E402
from hoi_compliance.detection.yolo import predict_detection_candidates  # noqa: E402
from hoi_compliance.relations.clip_encoder import ClipEncoder, clip_crop  # noqa: E402
from hoi_compliance.relations.probes import geometry_features_7  # noqa: E402

REL_IDX = {r: i for i, r in enumerate(RELATIONS)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed-dir", required=True, type=Path)
    p.add_argument("--split", default="test")
    p.add_argument("--yolo-model", required=True, type=Path,
                   help="YOLOv8n weights trained on the five-class PPE schema")
    p.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--conf-min", type=float, default=0.05)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--image-chunk-size", type=int, default=32)
    p.add_argument("--allow-download", action="store_true")
    args = p.parse_args()

    from ultralytics import YOLO

    paths, gt_by_img = load_pair_ground_truth(args.processed_dir, args.split)
    model = YOLO(str(args.yolo_model))
    cands_by_img = predict_detection_candidates(
        model, paths, conf_min=args.conf_min, imgsz=args.imgsz, device=args.device
    )
    encoder = ClipEncoder(
        args.clip_model,
        device=None if str(args.device) in ("0", "cuda") else args.device,
        local_files_only=not args.allow_download,
    )

    accum = {k: [] for k in [
        "clip_emb", "valid_crop", "image_idx", "cand_idx", "group", "direct_rel",
        "det_conf", "person_box", "gear_box", "img_wh", "geom", "gt_rel", "match_iou", "file_name",
    ]}
    chunk = max(1, args.image_chunk_size)
    for start in range(0, len(paths), chunk):
        end = min(start + chunk, len(paths))
        images = [Image.open(paths[ii]).convert("RGB") for ii in range(start, end)]
        records = []
        crops = []
        for offset, ii in enumerate(range(start, end)):
            img = images[offset]
            for ci, c in enumerate(cands_by_img[ii]):
                cr = clip_crop(img, c["gear_box"], pad=0.05)
                records.append((ii, ci, cr, img.width, img.height))
                if cr is not None:
                    crops.append(cr)
        feats = encoder.encode(crops) if crops else np.zeros((0, 512), dtype=np.float32)
        feat_iter = iter(feats)
        for ii, ci, cr, width, height in records:
            c = cands_by_img[ii][ci]
            emb = next(feat_iter) if cr is not None else np.zeros(512, dtype=np.float32)
            pb = np.asarray(c["person_box"], np.float32)
            gb = np.asarray(c["gear_box"], np.float32)
            direct_rel = int(REL_IDX[c["relation"]])
            gt_rel, match_iou = -1, 0.0
            best_iou = -1.0
            for g in gt_by_img[ii]:
                gg = "head" if g["relation"] in HEAD_RELATIONS else "torso"
                if gg != c["group"]:
                    continue
                iv = iou(gb, g["gear_box"])
                if iv >= 0.5 and iv > best_iou:
                    best_iou = iv
                    gt_rel = int(REL_IDX[g["relation"]])
                    match_iou = float(iv)
            accum["clip_emb"].append(np.asarray(emb, dtype=np.float32))
            accum["valid_crop"].append(cr is not None)
            accum["image_idx"].append(ii)
            accum["cand_idx"].append(ci)
            accum["group"].append(0 if c["group"] == "head" else 1)
            accum["direct_rel"].append(direct_rel)
            accum["det_conf"].append(float(c["det_conf"]))
            accum["person_box"].append(pb)
            accum["gear_box"].append(gb)
            accum["img_wh"].append([width, height])
            accum["geom"].append(geometry_features_7(pb, gb))
            accum["gt_rel"].append(gt_rel)
            accum["match_iou"].append(match_iou)
            accum["file_name"].append(Path(paths[ii]).name)
        del images

    n = len(accum["group"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        clip_emb=np.stack(accum["clip_emb"]).astype(np.float32) if n else np.zeros((0, 512), np.float32),
        valid_crop=np.asarray(accum["valid_crop"], dtype=bool),
        image_idx=np.asarray(accum["image_idx"], dtype=np.int32),
        cand_idx=np.asarray(accum["cand_idx"], dtype=np.int32),
        group=np.asarray(accum["group"], dtype=np.int8),
        direct_rel=np.asarray(accum["direct_rel"], dtype=np.int8),
        det_conf=np.asarray(accum["det_conf"], dtype=np.float32),
        person_box=np.asarray(accum["person_box"], dtype=np.float32).reshape(n, 4),
        gear_box=np.asarray(accum["gear_box"], dtype=np.float32).reshape(n, 4),
        img_wh=np.asarray(accum["img_wh"], dtype=np.float32).reshape(n, 2),
        geom=np.asarray(accum["geom"], dtype=np.float32).reshape(n, 7),
        gt_rel=np.asarray(accum["gt_rel"], dtype=np.int8),
        match_iou=np.asarray(accum["match_iou"], dtype=np.float32),
        file_name=np.asarray(accum["file_name"]),
        image_paths=np.asarray(paths),
        relations=np.asarray(RELATIONS),
    )
    print(f"saved {args.output}: candidates={n} matched={int((np.asarray(accum['gt_rel']) >= 0).sum())} images={len(paths)}")


if __name__ == "__main__":
    main()
