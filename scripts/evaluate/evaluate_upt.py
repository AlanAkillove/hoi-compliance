#!/usr/bin/env python3
"""Evaluate upstream UPT-R50 on HICO-DET test2015 and save per-class AP/diagnostics.

Requires a local clone of https://github.com/fredzzhang/upt and Pocket, the UPT
checkpoint, and HICO-DET data prepared for the upstream code. Upstream code is
not redistributed in this repository.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace


def build_args(checkpoint: str, device: str):
    return SimpleNamespace(
        backbone="resnet50", dilation=False, position_embedding="sine",
        repr_dim=512, hidden_dim=256, enc_layers=6, dec_layers=6,
        dim_feedforward=2048, dropout=0.1, nheads=8, num_queries=100,
        pre_norm=False, aux_loss=True, set_cost_class=1, set_cost_bbox=5,
        set_cost_giou=2, bbox_loss_coef=5, giou_loss_coef=2, eos_coef=0.1,
        alpha=0.5, gamma=0.2, human_idx=0, num_classes=117,
        box_score_thresh=0.2, fg_iou_thresh=0.5, min_instances=3,
        max_instances=15, pretrained="", resume=str(checkpoint), device=device,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream-repo", type=Path, required=True, help="path to cloned UPT repository")
    p.add_argument("--pocket-repo", type=Path, required=True, help="path to cloned Pocket repository")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True, help="HICO-DET root understood by upstream UPT")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--score-thresh", type=float, default=0.5)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from torch.utils.data.sampler import SequentialSampler
    from tqdm import tqdm

    upstream = args.upstream_repo.resolve()
    sys.path.insert(0, str(args.pocket_repo.resolve()))
    sys.path.insert(0, str(upstream))
    sys.path.insert(0, str(upstream / "detr"))
    os.chdir(upstream)
    try:
        import pocket
        from pocket.utils import BoxPairAssociation, DetectionAPMeter
        from upt import build_detector
        from utils import DataFactory, custom_collate
    finally:
        pass

    trainset = DataFactory(name="hicodet", partition="train2015", data_root=str(args.data_root))
    testset = DataFactory(name="hicodet", partition="test2015", data_root=str(args.data_root))
    loader = DataLoader(testset, collate_fn=custom_collate, batch_size=1,
                        num_workers=args.num_workers, pin_memory=True,
                        sampler=SequentialSampler(testset))
    net = build_detector(build_args(str(args.checkpoint), args.device), trainset.dataset.object_to_verb)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    net.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    net.to(args.device).eval()

    dataset = testset.dataset
    associate = BoxPairAssociation(min_iou=0.5)
    conversion = torch.from_numpy(np.asarray(dataset.object_n_verb_to_interaction, dtype=float))
    meter = DetectionAPMeter(600, nproc=1, num_gt=dataset.anno_interaction, algorithm="11P")
    breakdown = {"images": 0, "pred_total": 0, "tp": 0, "fp": 0,
                 "fp_box_match_wrong_class": 0, "fp_localization_or_pairing": 0}
    verb_tp: dict[str, int] = {}
    verb_fp: dict[str, int] = {}
    offsets = [0]
    chunks = {k: [] for k in ["scores", "hoi", "verb", "obj", "boxes_h", "boxes_o"]}

    with torch.no_grad():
        for batch in tqdm(loader):
            breakdown["images"] += 1
            inputs = pocket.ops.relocate_to_cuda(batch[0])
            output = net(inputs)
            if output is None or len(output) == 0:
                if args.limit and breakdown["images"] >= args.limit:
                    break
                continue
            output = pocket.ops.relocate_to_cpu(output[0], ignore=True)
            target = batch[-1][0]
            boxes = output["boxes"]
            boxes_h, boxes_o = boxes[output["pairing"]].unbind(0)
            objects, scores, verbs = output["objects"], output["scores"], output["labels"]
            breakdown["pred_total"] += int(len(scores))
            interactions = conversion[objects, verbs]
            gt_bx_h = net.recover_boxes(target["boxes_h"], target["size"])
            gt_bx_o = net.recover_boxes(target["boxes_o"], target["size"])
            labels = torch.zeros_like(scores)
            for hoi_idx in interactions.unique():
                gt_idx = torch.nonzero(target["hoi"] == hoi_idx).squeeze(1)
                det_idx = torch.nonzero(interactions == hoi_idx).squeeze(1)
                if len(gt_idx) and len(det_idx):
                    labels[det_idx] = associate(
                        (gt_bx_h[gt_idx].view(-1, 4), gt_bx_o[gt_idx].view(-1, 4)),
                        (boxes_h[det_idx].view(-1, 4), boxes_o[det_idx].view(-1, 4)),
                        scores[det_idx],
                    )
            meter.append(scores, interactions, labels)
            offsets.append(offsets[-1] + int(len(scores)))
            chunks["scores"].append(scores.float().cpu().numpy())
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
                        (gt_bx_h.view(-1, 4), gt_bx_o.view(-1, 4)),
                        (boxes_h[fp_idx].view(-1, 4), boxes_o[fp_idx].view(-1, 4)),
                        scores[fp_idx],
                    )
                    wrong_cls = all_lbl > 0.5
                breakdown["fp_box_match_wrong_class"] += int(wrong_cls.sum())
                breakdown["fp_localization_or_pairing"] += int((~wrong_cls).sum())
                for j in idx.tolist():
                    v = dataset.verbs[int(verbs[j])]
                    if labels[j] > 0.5:
                        verb_tp[v] = verb_tp.get(v, 0) + 1
                    else:
                        verb_fp[v] = verb_fp.get(v, 0) + 1
            if args.limit and breakdown["images"] >= args.limit:
                break

    ap = np.asarray(meter.eval(), dtype=float)
    num_anno = np.asarray(trainset.dataset.anno_interaction)
    rare_mask = num_anno < 10
    corr = np.asarray(dataset.class_corr)
    verb_ap = np.zeros(117)
    obj_ap = np.zeros(80)
    for v in range(117):
        verb_ap[v] = ap[corr[:, 2] == v].mean()
    for o in range(80):
        obj_ap[o] = ap[corr[:, 1] == o].mean()
    try:
        names = dataset.interactions
    except Exception:
        names = [f"hoi_{i}" for i in range(600)]
    out = {
        "default_mAP": float(ap.mean()),
        "rare_mAP": float(ap[rare_mask].mean()),
        "nonrare_mAP": float(ap[~rare_mask].mean()),
        "num_rare": int(rare_mask.sum()),
        "score_threshold_for_breakdown": args.score_thresh,
        "breakdown": breakdown,
        "per_class": [
            {"hoi_id": i, "name": names[i], "ap": float(ap[i]),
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
        "high_score_verb_counts": {
            "tp": dict(sorted(verb_tp.items(), key=lambda x: -x[1])),
            "fp": dict(sorted(verb_fp.items(), key=lambda x: -x[1])),
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "detailed_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    np.savez_compressed(
        args.output_dir / "predictions_test2015.npz",
        offsets=np.asarray(offsets, dtype=np.int64),
        **{k: np.concatenate(v) if v else np.zeros((0,), dtype=np.float32) for k, v in chunks.items()},
    )
    print(json.dumps({k: out[k] for k in ["default_mAP", "rare_mAP", "nonrare_mAP", "num_rare", "breakdown"]}, indent=2))


if __name__ == "__main__":
    main()
