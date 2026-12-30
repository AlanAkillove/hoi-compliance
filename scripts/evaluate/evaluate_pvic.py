#!/usr/bin/env python3
"""Evaluate upstream PViC-R50 on HICO-DET test2015 and save per-class AP/diagnostics.

Requires a local clone of https://github.com/fredzzhang/pvic, the PViC checkpoint,
and HICO-DET data prepared for the upstream code. Upstream code is not redistributed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def build_args(checkpoint: str, device: str, base_detector_args):
    a = base_detector_args().parse_args([])
    a.kv_src = "C5"
    a.repr_dim = 384
    a.triplet_enc_layers = 1
    a.triplet_dec_layers = 2
    a.alpha = 0.5
    a.gamma = 0.1
    a.box_score_thresh = 0.05
    a.min_instances = 3
    a.max_instances = 15
    a.resume = str(checkpoint)
    a.detector = "base"
    a.raw_lambda = 2.8
    a.pretrained = ""
    a.device = device
    a.num_verbs = 117
    a.num_triplets = 600
    return a


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream-repo", type=Path, required=True)
    p.add_argument("--pocket-repo", type=Path, default=None,
                   help="optional Pocket repository (defaults to <upstream-repo>/pocket if present)")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--score-thresh", type=float, default=0.5)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    upstream = args.upstream_repo.resolve()
    pocket_path = args.pocket_repo.resolve() if args.pocket_repo else upstream / "pocket"
    sys.path.insert(0, str(pocket_path))
    sys.path.insert(0, str(upstream))
    os.chdir(upstream)
    import pocket
    from pocket.utils import BoxPairAssociation, DetectionAPMeter
    from configs import base_detector_args
    from ops import recover_boxes
    from pvic import build_detector
    from utils import DataFactory, custom_collate

    testset = DataFactory(name="hicodet", partition="test2015", data_root=str(args.data_root))
    trainset = DataFactory(name="hicodet", partition="train2015", data_root=str(args.data_root))
    loader = DataLoader(testset, collate_fn=custom_collate, batch_size=1,
                        num_workers=args.num_workers, pin_memory=True, shuffle=False)
    model = build_detector(build_args(str(args.checkpoint), args.device, base_detector_args),
                           trainset.dataset.object_to_verb)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.to(args.device).eval()

    dataset = testset.dataset
    associate = BoxPairAssociation(min_iou=0.5)
    conversion = torch.from_numpy(np.asarray(dataset.object_n_verb_to_interaction, dtype=float))
    meter = DetectionAPMeter(600, nproc=1, num_gt=dataset.anno_interaction, algorithm="11P")
    breakdown = {"images": 0, "pred_total": 0, "tp": 0, "fp": 0,
                 "fp_box_match_wrong_class": 0, "fp_localization_or_pairing": 0}
    offsets = [0]
    chunks = {k: [] for k in ["scores", "hoi", "verb", "obj", "boxes_h", "boxes_o"]}
    t0 = time.time()
    with torch.no_grad():
        for batch in loader:
            inputs = pocket.ops.relocate_to_cuda(batch[:-1])
            targets = batch[-1]
            outputs = pocket.ops.relocate_to_cpu(model(*inputs), ignore=True)
            for output, target in zip(outputs, targets):
                breakdown["images"] += 1
                boxes = output["boxes"]
                boxes_h, boxes_o = boxes[output["pairing"]].unbind(1)
                scores = output["scores"].float()
                verbs, objects = output["labels"], output["objects"]
                breakdown["pred_total"] += int(len(scores))
                interactions = conversion[objects, verbs].long()
                gt_h = recover_boxes(target["boxes_h"], target["size"])
                gt_o = recover_boxes(target["boxes_o"], target["size"])
                labels = torch.zeros_like(scores)
                for hoi_idx in interactions.unique():
                    gt_idx = torch.nonzero(target["hoi"] == hoi_idx).squeeze(1)
                    det_idx = torch.nonzero(interactions == hoi_idx).squeeze(1)
                    if len(gt_idx) and len(det_idx):
                        labels[det_idx] = associate(
                            (gt_h[gt_idx].view(-1, 4), gt_o[gt_idx].view(-1, 4)),
                            (boxes_h[det_idx].view(-1, 4), boxes_o[det_idx].view(-1, 4)),
                            scores[det_idx],
                        )
                meter.append(scores, interactions, labels)
                offsets.append(offsets[-1] + int(len(scores)))
                chunks["scores"].append(scores.cpu().numpy().astype(np.float32))
                chunks["hoi"].append(interactions.cpu().numpy().astype(np.int32))
                chunks["verb"].append(verbs.cpu().numpy().astype(np.int16))
                chunks["obj"].append(objects.cpu().numpy().astype(np.int16))
                chunks["boxes_h"].append(boxes_h.float().cpu().numpy())
                chunks["boxes_o"].append(boxes_o.float().cpu().numpy())
                keep = scores >= args.score_thresh
                if keep.any():
                    idx = torch.nonzero(keep).squeeze(1)
                    own_tp = labels[idx] > 0.5
                    fp_idx = idx[~own_tp]
                    breakdown["tp"] += int(own_tp.sum())
                    breakdown["fp"] += int((~own_tp).sum())
                    wrong_cls = torch.zeros(len(fp_idx), dtype=torch.bool)
                    if len(fp_idx) and len(target["hoi"]):
                        all_lbl = associate(
                            (gt_h.view(-1, 4), gt_o.view(-1, 4)),
                            (boxes_h[fp_idx].view(-1, 4), boxes_o[fp_idx].view(-1, 4)),
                            scores[fp_idx],
                        )
                        wrong_cls = all_lbl > 0.5
                    breakdown["fp_box_match_wrong_class"] += int(wrong_cls.sum())
                    breakdown["fp_localization_or_pairing"] += int((~wrong_cls).sum())
            if args.limit and breakdown["images"] >= args.limit:
                break
    if args.limit:
        print("partial run (limit set), not saving results")
        return
    ap = np.asarray(meter.eval(), dtype=float)
    num_anno = np.asarray(trainset.dataset.anno_interaction)
    rare_mask = num_anno < 10
    corr = np.asarray(dataset.class_corr)
    verb_ap, obj_ap = np.zeros(117), np.zeros(80)
    for v in range(117):
        verb_ap[v] = ap[corr[:, 2] == v].mean()
    for o in range(80):
        obj_ap[o] = ap[corr[:, 1] == o].mean()
    out = {
        "default_mAP": float(ap.mean()),
        "rare_mAP": float(ap[rare_mask].mean()),
        "nonrare_mAP": float(ap[~rare_mask].mean()),
        "num_rare": int(rare_mask.sum()),
        "breakdown": breakdown,
        "per_class": [
            {"hoi_id": i, "name": dataset.interactions[i], "ap": float(ap[i]),
             "num_train_anno": int(num_anno[i]), "rare": bool(rare_mask[i])}
            for i in range(600)
        ],
        "per_verb": sorted(
            [{"verb": dataset.verbs[i], "ap": float(verb_ap[i])} for i in range(117)],
            key=lambda x: x["ap"],
        ),
        "per_object": sorted(
            [{"object": dataset.objects[i], "ap": float(obj_ap[i])} for i in range(80)],
            key=lambda x: x["ap"],
        ),
        "runtime_seconds": time.time() - t0,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "detailed_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    np.savez_compressed(
        args.output_dir / "predictions_test2015.npz",
        offsets=np.asarray(offsets, dtype=np.int64),
        **{k: np.concatenate(v) if v else np.zeros((0,), dtype=np.float32) for k, v in chunks.items()},
    )
    print(json.dumps({k: out[k] for k in ["default_mAP", "rare_mAP", "nonrare_mAP", "num_rare", "breakdown", "runtime_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
