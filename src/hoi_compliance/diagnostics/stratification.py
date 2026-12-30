"""Stratified compliance-relation diagnostics by scale and crowd level."""
from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np

from ..datasets.schema import box_area, iou


def _subset_recall(
    candidates_by_image: Sequence[Sequence[dict]],
    gt_by_image: Sequence[Sequence[dict]],
    threshold: float = 0.25,
    predicate=None,
) -> dict:
    gt_total = covered = correct = 0
    for gts, preds_all in zip(gt_by_image, candidates_by_image):
        preds = [p for p in preds_all if float(p["score"]) >= threshold]
        for g in gts:
            if predicate is not None and not predicate(g, gts):
                continue
            gt_total += 1
            best = None
            best_iou = -1.0
            for p in preds:
                if p.get("group") != g.get("group"):
                    continue
                ir = iou(p["gear_box"], g["gear_box"])
                ip = iou(p["person_box"], g["person_box"])
                if ir >= 0.5 and ip >= 0.5 and min(ir, ip) > best_iou:
                    best, best_iou = p, min(ir, ip)
            if best is not None:
                covered += 1
                if best["relation"] == g["relation"]:
                    correct += 1
    return {
        "gt_pairs": int(gt_total),
        "covered": int(covered),
        "correct": int(correct),
        "coverage": float(covered / gt_total) if gt_total else 0.0,
        "correct_recall": float(correct / gt_total) if gt_total else 0.0,
        "matched_relation_accuracy": float(correct / covered) if covered else 0.0,
    }


def stratify_relation_metrics(
    candidates_by_image: Sequence[Sequence[dict]],
    gt_by_image: Sequence[Sequence[dict]],
    threshold: float = 0.25,
    small_gear_area: float = 32.0 ** 2,
    small_person_area: float = 64.0 ** 2,
) -> dict:
    """Report relation coverage/correctness by equipment/person scale and crowd level.

    The group label is inferred from the relation for GT records and from the
    candidate ``group`` field for predictions.
    """
    head = {"wear_helmet", "not_wear_helmet"}
    torso = {"wear_vest", "not_wear_vest"}

    def group_of(record: dict) -> str:
        if record.get("group"):
            return str(record["group"])
        return "head" if record["relation"] in head else "torso"

    def normalize_gts(gts):
        return [{**g, "group": group_of(g)} for g in gts]

    norm_gt = [normalize_gts(gts) for gts in gt_by_image]
    out = {"all": _subset_recall(candidates_by_image, norm_gt, threshold)}
    out["gear_small"] = _subset_recall(
        candidates_by_image, norm_gt, threshold,
        lambda g, gts: box_area(g["gear_box"]) < small_gear_area,
    )
    out["gear_large"] = _subset_recall(
        candidates_by_image, norm_gt, threshold,
        lambda g, gts: box_area(g["gear_box"]) >= small_gear_area,
    )
    out["person_small"] = _subset_recall(
        candidates_by_image, norm_gt, threshold,
        lambda g, gts: box_area(g["person_box"]) < small_person_area,
    )
    out["person_large"] = _subset_recall(
        candidates_by_image, norm_gt, threshold,
        lambda g, gts: box_area(g["person_box"]) >= small_person_area,
    )
    out["crowd_images"] = _subset_recall(
        candidates_by_image, norm_gt, threshold,
        lambda g, gts: len(gts) >= 3,
    )
    return out


def summarize_relation_counts(gt_by_image: Sequence[Sequence[dict]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for gts in gt_by_image:
        for g in gts:
            counts[g["relation"]] += 1
    return dict(counts)
