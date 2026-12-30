"""Compliance relation matching and F1 metrics.

Protocol: for each image and each state group (head/torso), predictions are
matched greedily by score to ground-truth pairs requiring person IoU >= 0.5 and
equipment IoU >= 0.5. Unmatched predictions are false positives and unmatched
GT pairs are false negatives. A matched pair with the wrong state contributes
one FP and one FN. Macro F1 averages the four relations.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Sequence

import numpy as np

from ..datasets.schema import HEAD_RELATIONS, RELATIONS, TORSO_RELATIONS, iou

RELATIONS_ORDER = RELATIONS


def _group_records(gts: Sequence[dict], preds_all: Sequence[dict], threshold: float, match_iou: float = 0.5) -> dict:
    preds = [p for p in preds_all if float(p["score"]) >= threshold]
    rec = {
        "tp": {r: 0 for r in RELATIONS_ORDER},
        "fp": {r: 0 for r in RELATIONS_ORDER},
        "fn": {r: 0 for r in RELATIONS_ORDER},
        "matched": 0,
        "correct": 0,
        "confusion": Counter(),
    }
    for group, relset in [("head", HEAD_RELATIONS), ("torso", TORSO_RELATIONS)]:
        G = [g for g in gts if g["relation"] in relset]
        P = sorted([p for p in preds if p.get("group") == group], key=lambda x: -float(x["score"]))
        used = [False] * len(G)
        for p in P:
            best_j, best_iou = -1, -1.0
            for j, g in enumerate(G):
                if used[j]:
                    continue
                ir = iou(p["gear_box"], g["gear_box"])
                ip = iou(p["person_box"], g["person_box"])
                if ir >= match_iou and ip >= match_iou and min(ir, ip) > best_iou:
                    best_j, best_iou = j, min(ir, ip)
            if best_j >= 0:
                used[best_j] = True
                rec["matched"] += 1
                if p["relation"] == G[best_j]["relation"]:
                    rec["tp"][p["relation"]] += 1
                    rec["correct"] += 1
                else:
                    rec["fp"][p["relation"]] += 1
                    rec["fn"][G[best_j]["relation"]] += 1
                    rec["confusion"][(G[best_j]["relation"], p["relation"])] += 1
            else:
                rec["fp"][p["relation"]] += 1
        for j, u in enumerate(used):
            if not u:
                rec["fn"][G[j]["relation"]] += 1
    return rec


def metrics_from_counts(
    tp: Sequence[int],
    fp: Sequence[int],
    fn: Sequence[int],
    matched: int,
    correct: int,
) -> dict:
    per_class = {}
    for i, rel in enumerate(RELATIONS_ORDER):
        t, f, n = int(tp[i]), int(fp[i]), int(fn[i])
        prec = t / (t + f) if t + f else 0.0
        rec = t / (t + n) if t + n else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[rel] = {
            "precision": float(prec), "recall": float(rec), "f1": float(f1),
            "tp": t, "fp": f, "fn": n,
        }
    macro_f1 = float(np.mean([per_class[r]["f1"] for r in RELATIONS_ORDER]))
    mtp, mfp, mfn = int(sum(tp)), int(sum(fp)), int(sum(fn))
    mp = mtp / max(mtp + mfp, 1)
    mr = mtp / max(mtp + mfn, 1)
    mf = 2 * mp * mr / max(mp + mr, 1e-9)
    return {
        "per_class": per_class,
        "macro_f1": macro_f1,
        "micro_precision": float(mp),
        "micro_recall": float(mr),
        "micro_f1": float(mf),
        "matched_pairs": int(matched),
        "matched_relation_accuracy": float(correct / matched) if matched else 0.0,
    }


def evaluate_relation_predictions(
    candidates_by_image: Sequence[Sequence[dict]],
    gt_by_image: Sequence[Sequence[dict]],
    threshold: float = 0.25,
    match_iou: float = 0.5,
) -> dict:
    """Evaluate four-class compliance relation predictions at a score threshold."""
    if len(candidates_by_image) != len(gt_by_image):
        raise ValueError("candidates_by_image and gt_by_image must have the same length")
    n = len(candidates_by_image)
    tp = np.zeros((n, len(RELATIONS_ORDER)), dtype=np.int64)
    fp = np.zeros_like(tp)
    fn = np.zeros_like(tp)
    matched = correct = 0
    confusion: Counter = Counter()
    for i, (gts, preds_all) in enumerate(zip(gt_by_image, candidates_by_image)):
        rec = _group_records(gts, preds_all, threshold, match_iou)
        tp[i] = [rec["tp"][r] for r in RELATIONS_ORDER]
        fp[i] = [rec["fp"][r] for r in RELATIONS_ORDER]
        fn[i] = [rec["fn"][r] for r in RELATIONS_ORDER]
        matched += rec["matched"]
        correct += rec["correct"]
        confusion.update(rec["confusion"])
    out = metrics_from_counts(tp.sum(0), fp.sum(0), fn.sum(0), matched, correct)
    out["threshold"] = float(threshold)
    out["iou_threshold"] = float(match_iou)
    out["confusion"] = {f"{g}->{p}": int(v) for (g, p), v in confusion.items()}
    return out


def relation_records_as_arrays(
    candidates_by_image: Sequence[Sequence[dict]],
    gt_by_image: Sequence[Sequence[dict]],
    threshold: float = 0.25,
    match_iou: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(gt_by_image)
    tp = np.zeros((n, len(RELATIONS_ORDER)), dtype=np.int64)
    fp = np.zeros_like(tp)
    fn = np.zeros_like(tp)
    matched = np.zeros(n, dtype=np.int64)
    correct = np.zeros(n, dtype=np.int64)
    for i, (gts, preds_all) in enumerate(zip(gt_by_image, candidates_by_image)):
        rec = _group_records(gts, preds_all, threshold, match_iou)
        tp[i] = [rec["tp"][r] for r in RELATIONS_ORDER]
        fp[i] = [rec["fp"][r] for r in RELATIONS_ORDER]
        fn[i] = [rec["fn"][r] for r in RELATIONS_ORDER]
        matched[i] = rec["matched"]
        correct[i] = rec["correct"]
    return tp, fp, fn, matched, correct


def _vec_metrics(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray, matched: np.ndarray, correct: np.ndarray) -> dict:
    p = tp / np.maximum(tp + fp, 1)
    r = tp / np.maximum(tp + fn, 1)
    f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-9), 0.0)
    macro = f1.mean(axis=1)
    mtp, mfp, mfn = tp.sum(1), fp.sum(1), fn.sum(1)
    mp = mtp / np.maximum(mtp + mfp, 1)
    mr = mtp / np.maximum(mtp + mfn, 1)
    micro = np.where(mp + mr > 0, 2 * mp * mr / np.maximum(mp + mr, 1e-9), 0.0)
    acc = np.where(matched > 0, correct / np.maximum(matched, 1), 0.0)
    return {"per_class_f1": f1, "macro_f1": macro, "micro_f1": micro, "matched_relation_accuracy": acc}


def bootstrap_relation_metrics(
    candidates_by_image: Sequence[Sequence[dict]],
    gt_by_image: Sequence[Sequence[dict]],
    threshold: float = 0.25,
    n_boot: int = 2000,
    seed: int = 7,
    match_iou: float = 0.5,
) -> dict:
    """Image-level cluster bootstrap confidence intervals for relation metrics."""
    tp, fp, fn, matched, correct = relation_records_as_arrays(
        candidates_by_image, gt_by_image, threshold, match_iou
    )
    n = len(gt_by_image)
    point = _vec_metrics(tp.sum(0, keepdims=True), fp.sum(0, keepdims=True),
                         fn.sum(0, keepdims=True), np.array([matched.sum()]), np.array([correct.sum()]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = _vec_metrics(
        tp[idx].sum(1), fp[idx].sum(1), fn[idx].sum(1), matched[idx].sum(1), correct[idx].sum(1)
    )
    out = {}
    for key in ["micro_f1", "macro_f1", "matched_relation_accuracy"]:
        out[key] = {
            "point": float(point[key][0]),
            "ci95": [float(x) for x in np.percentile(boot[key], [2.5, 97.5])],
        }
    out["per_class_f1"] = {
        rel: {
            "point": float(point["per_class_f1"][0][i]),
            "ci95": [float(x) for x in np.percentile(boot["per_class_f1"][:, i], [2.5, 97.5])],
        }
        for i, rel in enumerate(RELATIONS_ORDER)
    }
    out["bootstrap"] = {"B": int(n_boot), "seed": int(seed), "unit": "image", "threshold": float(threshold)}
    return out
