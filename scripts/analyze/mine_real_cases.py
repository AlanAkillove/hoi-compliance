#!/usr/bin/env python3
"""Mine real prediction cases and candidate-level agreement from exported caches.

Reads a candidate cache (.npz), aligned ground truth (.json), and per-candidate
predictions (.npz from ``scripts/evaluate/evaluate_compliance.py --prediction-output``)
for ``detector``, ``full-lsf``, ``selective-lsf``, and ``interval-selective-lsf``.

Outputs:
1. ``case_manifest.json`` — provenance manifest covering six real-case regimes
   (detector_correct, lsf_correction, lsf_over_correction, high_conf_bypass,
   missed_equipment, occlusion_or_crowd) plus exact candidate-level agreement
   diagnostics between full, selective, and interval LSF.
2. ``anonymized_cases.png`` — anonymized coordinate-based geometric redraw from
   real predicted/GT boxes (contains no raw photographs; safe for inspection).
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hoi_compliance.datasets.schema import RELATIONS, iou  # noqa: E402
from hoi_compliance.fusion.learned_state_fusion import load_candidate_cache  # noqa: E402
from hoi_compliance.utils.io import load_json, save_json  # noqa: E402


def _load_gt(path: Path, image_paths) -> list[list[dict]]:
    raw = load_json(path)
    if isinstance(raw, list):
        if len(raw) != len(image_paths):
            raise ValueError("list ground truth must align with candidate cache image_paths")
        return raw
    if isinstance(raw, dict):
        out = []
        for p in image_paths:
            key = Path(str(p)).name
            val = raw.get(key, raw.get(str(p)))
            if not isinstance(val, list):
                raise ValueError(f"Missing or invalid ground truth for {p}")
            out.append(val)
        return out
    raise ValueError("ground truth JSON must be a list or dict")


def _load_pred(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        return {k: np.asarray(d[k]) for k in d.files}


def _best_gt_match(pbox, gbox, gt_pairs: list[dict], iou_thr: float = 0.5) -> dict | None:
    best, best_min_iou = None, 0.0
    for g in gt_pairs:
        mi = min(iou(pbox, g["person_box"]), iou(gbox, g["gear_box"]))
        if mi >= iou_thr and mi > best_min_iou:
            best, best_min_iou = g, mi
    return best


def compute_candidate_agreement(
    pred_full: dict[str, np.ndarray],
    pred_sel: dict[str, np.ndarray],
    pred_int: dict[str, np.ndarray],
    threshold: float = 0.25,
) -> dict:
    """Compare candidate-level outputs between full, selective, and interval LSF."""
    n = int(len(pred_full["rel_idx"]))
    if n == 0:
        return {"n_candidates": 0}

    def _pair_stats(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict:
        a_act = a["scores"] >= threshold
        b_act = b["scores"] >= threshold
        both_act = a_act & b_act
        same_active_mask = bool(np.array_equal(a_act, b_act))
        same_active_labels = bool(same_active_mask and np.array_equal(a["rel_idx"][a_act], b["rel_idx"][b_act]))
        same_active_scores = bool(
            same_active_mask and np.allclose(a["scores"][a_act], b["scores"][b_act], atol=1e-6)
        )
        return {
            "n_active_a": int(a_act.sum()),
            "n_active_b": int(b_act.sum()),
            "identical_all_labels": bool(np.array_equal(a["rel_idx"], b["rel_idx"])),
            "identical_all_scores": bool(np.allclose(a["scores"], b["scores"], atol=1e-6)),
            "identical_above_threshold_mask": same_active_mask,
            "identical_above_threshold_labels": same_active_labels,
            "identical_above_threshold_scores": same_active_scores,
            "n_label_diffs_above_threshold": int((a["rel_idx"][both_act] != b["rel_idx"][both_act]).sum()),
        }

    return {
        "n_candidates": n,
        "threshold": float(threshold),
        "full_vs_selective": _pair_stats(pred_full, pred_sel),
        "full_vs_interval": _pair_stats(pred_full, pred_int),
        "selective_vs_interval": _pair_stats(pred_sel, pred_int),
    }


def mine_cases(
    cache: dict,
    gt_by_image: list[list[dict]],
    pred_det: dict[str, np.ndarray],
    pred_full: dict[str, np.ndarray],
    pred_sel: dict[str, np.ndarray],
    pred_int: dict[str, np.ndarray],
    threshold: float = 0.25,
    tau: float = 0.60,
    split: str = "test",
) -> dict:
    """Mine representative real cases across six operating regimes."""
    relations = [str(r) for r in cache.get("relations", RELATIONS)]
    image_paths = [str(p) for p in cache.get("image_paths", [])]
    img_idx_arr = np.asarray(cache["image_idx"], dtype=int)
    det_conf = np.asarray(cache["det_conf"], dtype=float)
    pboxes = np.asarray(cache["person_box"], dtype=float)
    gboxes = np.asarray(cache["gear_box"], dtype=float)
    img_wh = np.asarray(cache["img_wh"], dtype=float)

    rows_by_img: dict[int, list[int]] = collections.defaultdict(list)
    for r, ii in enumerate(img_idx_arr):
        rows_by_img[int(ii)].append(r)

    def _row_record(r: int) -> dict:
        return {
            "row_idx": int(r),
            "det_conf": round(float(det_conf[r]), 4),
            "person_box": [round(float(v), 1) for v in pboxes[r]],
            "gear_box": [round(float(v), 1) for v in gboxes[r]],
            "detector": {"relation": relations[int(pred_det["rel_idx"][r])], "score": round(float(pred_det["scores"][r]), 4)},
            "full_lsf": {"relation": relations[int(pred_full["rel_idx"][r])], "score": round(float(pred_full["scores"][r]), 4)},
            "selective_lsf": {
                "relation": relations[int(pred_sel["rel_idx"][r])],
                "score": round(float(pred_sel["scores"][r]), 4),
                "verified": bool(pred_sel["selected_mask"][r]),
            },
            "interval_lsf": {
                "relation": relations[int(pred_int["rel_idx"][r])],
                "score": round(float(pred_int["scores"][r]), 4),
                "verified": bool(pred_int["selected_mask"][r]),
                "pruned": bool(pred_int["discard_mask"][r]),
            },
        }

    def _image_record(ii: int, category: str, reason: str, focus_row: int | None = None) -> dict:
        rows = rows_by_img.get(ii, [])
        wh = [float(img_wh[rows[0]][0]), float(img_wh[rows[0]][1])] if rows else [640.0, 480.0]
        return {
            "category": category,
            "reason": reason,
            "split": split,
            "image_idx": int(ii),
            "file_name": Path(image_paths[ii]).name if ii < len(image_paths) else f"image_{ii}",
            "image_path": image_paths[ii] if ii < len(image_paths) else "",
            "img_wh": wh,
            "focus_row": int(focus_row) if focus_row is not None else None,
            "ground_truth": [
                {
                    "relation": g["relation"],
                    "person_box": [round(float(v), 1) for v in g["person_box"]],
                    "gear_box": [round(float(v), 1) for v in g["gear_box"]],
                }
                for g in gt_by_image[ii]
            ],
            "candidates": [_row_record(r) for r in rows],
        }

    selected: dict[str, dict | None] = {
        "detector_correct": None,
        "lsf_correction": None,
        "lsf_over_correction": None,
        "high_conf_bypass": None,
        "missed_equipment": None,
        "occlusion_or_crowd": None,
    }

    # Pass 1: candidate-level regimes
    bypass_fallback = None
    for r in range(len(img_idx_arr)):
        ii = int(img_idx_arr[r])
        gt_match = _best_gt_match(pboxes[r], gboxes[r], gt_by_image[ii], iou_thr=0.5)
        if gt_match is None:
            continue
        gt_rel = gt_match["relation"]
        det_rel = relations[int(pred_det["rel_idx"][r])]
        full_rel = relations[int(pred_full["rel_idx"][r])]
        int_rel = relations[int(pred_int["rel_idx"][r])]
        det_ok = det_rel == gt_rel and float(pred_det["scores"][r]) >= threshold
        full_ok = full_rel == gt_rel and float(pred_full["scores"][r]) >= threshold
        int_ok = int_rel == gt_rel and float(pred_int["scores"][r]) >= threshold

        if selected["lsf_correction"] is None and (not det_ok) and int_ok and bool(pred_int["selected_mask"][r]):
            selected["lsf_correction"] = _image_record(
                ii, "lsf_correction",
                f"Uncertain candidate (c_det={det_conf[r]:.2f} in [{threshold:.2f}, {tau:.2f})) corrected from {det_rel} to {int_rel}.",
                focus_row=r,
            )
        if selected["lsf_over_correction"] is None and det_ok and (not full_ok):
            selected["lsf_over_correction"] = _image_record(
                ii, "lsf_over_correction",
                f"Detector correctly predicted {det_rel} (c_det={det_conf[r]:.2f}), but Full LSF flipped/suppressed to {full_rel} ({pred_full['scores'][r]:.2f}).",
                focus_row=r,
            )
        if det_conf[r] >= tau and det_ok and int_ok and (not bool(pred_int["selected_mask"][r])):
            if selected["high_conf_bypass"] is None and (not full_ok):
                selected["high_conf_bypass"] = _image_record(
                    ii, "high_conf_bypass",
                    f"High-confidence candidate (c_det={det_conf[r]:.2f} >= {tau:.2f}) bypassed CLIP, avoiding Full LSF over-correction.",
                    focus_row=r,
                )
            elif bypass_fallback is None:
                bypass_fallback = _image_record(
                    ii, "high_conf_bypass",
                    f"High-confidence candidate (c_det={det_conf[r]:.2f} >= {tau:.2f}) bypassed CLIP and preserved accurate {det_rel} prediction.",
                    focus_row=r,
                )
        if selected["detector_correct"] is None and det_ok and full_ok and int_ok:
            selected["detector_correct"] = _image_record(
                ii, "detector_correct",
                f"Detector accurately predicted {det_rel} (c_det={det_conf[r]:.2f}), consistent across Full and Interval LSF.",
                focus_row=r,
            )

    if selected["high_conf_bypass"] is None:
        selected["high_conf_bypass"] = bypass_fallback

    # Pass 2: missed equipment & occlusion / overlapping persons
    best_crowd_score = -1
    for ii, gt_pairs in enumerate(gt_by_image):
        rows = rows_by_img.get(ii, [])
        if selected["missed_equipment"] is None and gt_pairs:
            for g in gt_pairs:
                matched = any(
                    min(iou(pboxes[r], g["person_box"]), iou(gboxes[r], g["gear_box"])) >= 0.5
                    and float(pred_det["scores"][r]) >= threshold
                    for r in rows
                )
                if not matched:
                    selected["missed_equipment"] = _image_record(
                        ii, "missed_equipment",
                        f"GT {g['relation']} pair has no matched detector candidate above {threshold:.2f} (upstream recall ceiling).",
                    )
                    break

        unique_persons = []
        for g in gt_pairs:
            pb = g["person_box"]
            if not any(iou(pb, prev) > 0.85 for prev in unique_persons):
                unique_persons.append(pb)
        n_overlap = sum(
            1
            for i in range(len(unique_persons))
            for j in range(i + 1, len(unique_persons))
            if iou(unique_persons[i], unique_persons[j]) > 0.05
        )
        crowd_score = n_overlap * 10 + len(unique_persons)
        if len(unique_persons) >= 2 and crowd_score > best_crowd_score:
            best_crowd_score = crowd_score
            selected["occlusion_or_crowd"] = _image_record(
                ii, "occlusion_or_crowd",
                f"Multi-person scene ({len(unique_persons)} persons, {n_overlap} overlapping person-box pairs).",
            )

    return {
        "protocol": {"split": split, "threshold": float(threshold), "tau": float(tau)},
        "candidate_agreement": compute_candidate_agreement(pred_full, pred_sel, pred_int, threshold=threshold),
        "cases": {k: v for k, v in selected.items() if v is not None},
        "missing_categories": [k for k, v in selected.items() if v is None],
    }


def render_anonymized_cases(manifest: dict, out_path: Path) -> None:
    """Render an anonymized coordinate-based figure from real predicted/GT boxes."""
    import textwrap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    cases = list(manifest["cases"].values())
    if not cases:
        return
    cols = min(3, len(cases))
    rows = int(np.ceil(len(cases) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.8 * rows), dpi=200)
    axes_flat = np.atleast_1d(axes).ravel()

    titles = {
        "detector_correct": "Detector Correct",
        "lsf_correction": "LSF Correction",
        "lsf_over_correction": "LSF Over-Correction",
        "high_conf_bypass": "High-Conf. Bypass",
        "missed_equipment": "Missed Equipment",
        "occlusion_or_crowd": "Occlusion / Crowd",
    }

    for ax, case in zip(axes_flat, cases):
        w, h = case["img_wh"]
        ax.set_xlim(0, max(w, 1.0))
        ax.set_ylim(max(h, 1.0), 0)
        ax.set_facecolor("#F8FAFC")
        ax.grid(True, linestyle=":", alpha=0.35, color="#94A3B8")
        # Draw GT boxes (dashed slate/emerald)
        for g in case["ground_truth"]:
            px1, py1, px2, py2 = g["person_box"]
            ax.add_patch(Rectangle((px1, py1), px2 - px1, py2 - py1, fill=False,
                                   edgecolor="#64748B", linestyle="--", linewidth=1.1))
            gx1, gy1, gx2, gy2 = g["gear_box"]
            ax.add_patch(Rectangle((gx1, gy1), gx2 - gx1, gy2 - gy1, fill=False,
                                   edgecolor="#0F766E", linestyle="--", linewidth=1.5))
        # Draw predicted gear boxes (solid blue/coral)
        for c in case["candidates"]:
            gx1, gy1, gx2, gy2 = c["gear_box"]
            is_focus = case.get("focus_row") == c["row_idx"]
            color = "#D95D39" if "not_wear" in c["interval_lsf"]["relation"] else "#2C5978"
            lw = 2.2 if is_focus else 1.1
            ax.add_patch(Rectangle((gx1, gy1), gx2 - gx1, gy2 - gy1, fill=False,
                                   edgecolor=color, linewidth=lw))
            if is_focus:
                lbl = f"Det:{c['detector']['relation']}({c['det_conf']:.2f})\nInt:{c['interval_lsf']['relation']}({c['interval_lsf']['score']:.2f})"
                ax.text(gx1, max(12.0, gy1 - 6), lbl, fontsize=6.5, color="#0F172A",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, alpha=0.9))

        cat = case["category"]
        title = f"{titles.get(cat, cat)} · {case['file_name']}"
        title = textwrap.fill(title, width=34)
        ax.set_title(title, fontsize=8.0, fontweight="bold", color="#0F172A", pad=6)
        ax.tick_params(labelsize=6.5)

    for ax in axes_flat[len(cases):]:
        ax.axis("off")

    fig.suptitle(
        "Anonymized Geometry Redraw from Real Predictions & Ground-Truth Coordinates (No Raw Photos)",
        fontsize=10, fontweight="bold", color="#1E293B", y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95], h_pad=2.0, w_pad=1.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", required=True, type=Path, help="candidate cache .npz")
    p.add_argument("--ground-truth", required=True, type=Path, help="aligned GT JSON")
    p.add_argument("--pred-detector", required=True, type=Path, help="detector prediction .npz")
    p.add_argument("--pred-full-lsf", required=True, type=Path, help="full-lsf prediction .npz")
    p.add_argument("--pred-selective-lsf", required=True, type=Path, help="selective-lsf prediction .npz")
    p.add_argument("--pred-interval-lsf", required=True, type=Path, help="interval-selective-lsf prediction .npz")
    p.add_argument("--threshold", type=float, default=0.25)
    p.add_argument("--tau", type=float, default=0.60)
    p.add_argument("--split", default="test")
    p.add_argument("--output-dir", required=True, type=Path)
    args = p.parse_args()

    cache = load_candidate_cache(args.candidates)
    gt = _load_gt(args.ground_truth, cache.get("image_paths", []))
    manifest = mine_cases(
        cache=cache,
        gt_by_image=gt,
        pred_det=_load_pred(args.pred_detector),
        pred_full=_load_pred(args.pred_full_lsf),
        pred_sel=_load_pred(args.pred_selective_lsf),
        pred_int=_load_pred(args.pred_interval_lsf),
        threshold=args.threshold,
        tau=args.tau,
        split=args.split,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_json(manifest, args.output_dir / "case_manifest.json")
    render_anonymized_cases(manifest, args.output_dir / "anonymized_cases.png")
    print(json.dumps({
        "manifest": str(args.output_dir / "case_manifest.json"),
        "figure": str(args.output_dir / "anonymized_cases.png"),
        "found_categories": sorted(manifest["cases"].keys()),
        "missing_categories": manifest["missing_categories"],
        "candidate_agreement": manifest["candidate_agreement"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
