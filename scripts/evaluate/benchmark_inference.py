#!/usr/bin/env python3
"""End-to-end latency benchmark for detector, full LSF, and selective LSF.

Measures real wall-clock per-image latency including image decode, YOLO
preprocessing/inference/NMS, candidate parsing and geometry, cropping, CLIP
preprocessing/H2D/forward/CPU transfer, probe/fusion computation, and relation
post-processing. Requires local YOLO/CLIP weights and a fusion artifact.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hoi_compliance.datasets.construction import load_pair_ground_truth  # noqa: E402
from hoi_compliance.datasets.schema import RELATIONS  # noqa: E402
from hoi_compliance.detection.yolo import parse_yolo_result  # noqa: E402
from hoi_compliance.evaluation.relation_metrics import evaluate_relation_predictions  # noqa: E402
from hoi_compliance.fusion.learned_state_fusion import (  # noqa: E402
    GROUP_NAMES, artifact_probe_probability, fusion_feature_matrix,
    load_fusion_artifact, REL_IDX,
)
from hoi_compliance.relations.clip_encoder import ClipEncoder, clip_crop  # noqa: E402
from hoi_compliance.relations.probes import geometry_features_7  # noqa: E402
from hoi_compliance.utils.io import save_json  # noqa: E402


def _parse_result_as_rows(result) -> list[dict]:
    cands = parse_yolo_result(result)
    rows = []
    for c in cands:
        rel = c["relation"]
        rows.append({
            **c,
            "direct_rel": int(REL_IDX[rel]),
            "group_id": 0 if c["group"] == "head" else 1,
        })
    return rows


def _apply_lsf(raw: list[dict], active: list[int], image, encoder, artifact) -> list[dict]:
    out = [dict(c) for c in raw]
    if not active:
        return out
    crops, valid_pos = [], []
    for pos in active:
        cr = clip_crop(image, raw[pos]["gear_box"], pad=0.05)
        if cr is not None:
            crops.append(cr)
            valid_pos.append(pos)
    feats = encoder.encode(crops) if crops else np.zeros((0, 512), dtype=np.float32)
    n = len(active)
    p_gt = np.full(n, np.nan, dtype=np.float64)
    p_det = np.full(n, np.nan, dtype=np.float64)
    valid_map = {pos: k for k, pos in enumerate(valid_pos)}
    for k, pos in enumerate(active):
        if pos in valid_map:
            gname = raw[pos]["group"]
            emb = feats[valid_map[pos]]
            p_gt[k] = artifact_probe_probability(artifact["probes"]["gt"], gname, emb)
            p_det[k] = artifact_probe_probability(artifact["probes"]["detected"], gname, emb)
    mini_cache = {
        "group": np.asarray([raw[pos]["group_id"] for pos in active], dtype=np.int8),
        "direct_rel": np.asarray([raw[pos]["direct_rel"] for pos in active], dtype=np.int8),
        "det_conf": np.asarray([raw[pos]["det_conf"] for pos in active], dtype=np.float32),
        "geom": np.asarray([
            geometry_features_7(raw[pos]["person_box"], raw[pos]["gear_box"]) for pos in active
        ], dtype=np.float32),
    }
    rows = np.arange(n, dtype=np.int64)
    X = fusion_feature_matrix(mini_cache, rows, p_gt, p_det, mode=artifact.get("feature_mode", "dual"))
    for k, pos in enumerate(active):
        gid = int(mini_cache["group"][k])
        gname = GROUP_NAMES[gid]
        model = artifact["fusion"].get(gname)
        if model is None:
            continue
        p_pos = float(model.positive_probability(X[k])[0])
        rel_name = ("wear_helmet", "not_wear_helmet")[int(p_pos < 0.5)] if gid == 0 else (
            "wear_vest", "not_wear_vest")[int(p_pos < 0.5)]
        prob = p_pos if p_pos >= 0.5 else 1.0 - p_pos
        out[pos]["relation"] = rel_name
        out[pos]["score"] = float(raw[pos]["det_conf"] * prob)
    return out


def _metrics(cands_by_img, gt, threshold: float = 0.25) -> dict:
    m = evaluate_relation_predictions(cands_by_img, gt, threshold=threshold)
    return {
        "macro_f1": m["macro_f1"], "micro_f1": m["micro_f1"],
        "nwh_f1": m["per_class"]["not_wear_helmet"]["f1"],
        "matched_pairs": m["matched_pairs"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed-dir", type=Path, default=None,
                   help="processed construction dataset (pairs_<split>.jsonl + stats.json)")
    p.add_argument("--split", default="test")
    p.add_argument("--image-list", type=Path, default=None,
                   help="optional newline-separated image paths instead of a processed dataset")
    p.add_argument("--yolo-model", required=True, type=Path)
    p.add_argument("--fusion-model", required=True, type=Path)
    p.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    p.add_argument("--allow-download", action="store_true")
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--tau", type=float, default=0.6)
    p.add_argument("--interval-lower", type=float, default=None,
                   help="score/confidence lower bound for interval discarding (valid when <= relation threshold)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf-min", type=float, default=0.05)
    p.add_argument("--relation-threshold", type=float, default=0.25)
    p.add_argument("--device", default="0")
    p.add_argument("--half", action="store_true",
                   help="run YOLO and CLIP in FP16 half precision on CUDA (default: FP32)")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    if args.interval_lower is None:
        args.interval_lower = args.relation_threshold
    if not (0 <= args.interval_lower <= args.relation_threshold <= 1
            and args.interval_lower < args.tau <= 1):
        p.error("require 0 <= interval lower <= relation threshold <= 1 and lower < tau <= 1")
    if args.repeats < 1 or args.warmup < 0:
        p.error("require repeats >= 1 and warmup >= 0")
    if args.processed_dir is None and args.image_list is None:
        p.error("provide --processed-dir or --image-list")
    if args.processed_dir is not None:
        paths, gt = load_pair_ground_truth(args.processed_dir, args.split)
    else:
        paths = [line.strip() for line in args.image_list.read_text(encoding="utf-8").splitlines() if line.strip()]
        gt = None

    import torch
    from PIL import Image
    from ultralytics import YOLO

    artifact = load_fusion_artifact(args.fusion_model)
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    yolo = YOLO(str(args.yolo_model))

    def run_detector(path):
        img = Image.open(path).convert("RGB")
        res = yolo.predict(img, conf=args.conf_min, imgsz=args.imgsz, device=args.device,
                           half=args.half, verbose=False)[0]
        return _parse_result_as_rows(res)

    def timed(fn, collect=False):
        for _ in range(args.warmup):
            for path in paths:
                fn(path)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        lat = []
        collected = [] if collect else None
        for rep in range(args.repeats):
            for path in paths:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = fn(path)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                lat.append((time.perf_counter() - t0) * 1000.0)
                if collect and rep == 0:
                    collected.append(out)
        lat = np.asarray(lat)
        return {
            "mean_ms": float(lat.mean()),
            "median_ms": float(np.median(lat)),
            "p95_ms": float(np.percentile(lat, 95)),
            "p99_ms": float(np.percentile(lat, 99)),
            "min_ms": float(lat.min()),
            "max_ms": float(lat.max()),
            "fps_from_mean": float(1000.0 / lat.mean()),
            "n_samples": int(len(lat)),
            "peak_allocated_mb": float(torch.cuda.max_memory_allocated() / 1024 ** 2) if torch.cuda.is_available() else 0.0,
            "peak_reserved_mb": float(torch.cuda.max_memory_reserved() / 1024 ** 2) if torch.cuda.is_available() else 0.0,
        }, collected

    # detector only (CLIP model not loaded yet)
    m_det, outs_det = timed(run_detector, collect=True)
    det_metrics = _metrics(outs_det, gt, args.relation_threshold) if gt is not None else None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    encoder = ClipEncoder(
        args.clip_model, device=None, local_files_only=not args.allow_download, use_fp16=args.half
    )

    def run_lsf(path, strategy: str):
        img = Image.open(path).convert("RGB")
        res = yolo.predict(img, conf=args.conf_min, imgsz=args.imgsz, device=args.device,
                           half=args.half, verbose=False)[0]
        raw = _parse_result_as_rows(res)
        if strategy == "full":
            active = list(range(len(raw)))
        elif strategy == "selective":
            active = [i for i, c in enumerate(raw) if c["det_conf"] < args.tau]
        elif strategy == "interval":
            active = [i for i, c in enumerate(raw)
                      if args.interval_lower <= c["det_conf"] < args.tau]
        else:
            raise ValueError(strategy)
        out = _apply_lsf(raw, active, img, encoder, artifact)
        if strategy == "interval":
            for i, c in enumerate(out):
                if raw[i]["det_conf"] < args.interval_lower:
                    c["score"] = 0.0
        return out, raw, active

    m_full, outs_full = timed(lambda path: run_lsf(path, "full")[0], collect=True)
    full_metrics = _metrics(outs_full, gt, args.relation_threshold) if gt is not None else None

    m_sel, outs_sel = timed(lambda path: run_lsf(path, "selective")[0], collect=True)
    sel_metrics = _metrics(outs_sel, gt, args.relation_threshold) if gt is not None else None

    m_int, outs_int = timed(lambda path: run_lsf(path, "interval")[0], collect=True)
    int_metrics = _metrics(outs_int, gt, args.relation_threshold) if gt is not None else None

    n_total = n_sel = n_valid_sel = n_int = n_valid_int = n_discard = 0
    for path in paths:
        img = Image.open(path).convert("RGB")
        res = yolo.predict(img, conf=args.conf_min, imgsz=args.imgsz, device=args.device,
                           half=args.half, verbose=False)[0]
        raw = _parse_result_as_rows(res)
        sel_active = [i for i, c in enumerate(raw) if c["det_conf"] < args.tau]
        int_active = [i for i, c in enumerate(raw)
                      if args.interval_lower <= c["det_conf"] < args.tau]
        n_total += len(raw)
        n_sel += len(sel_active)
        n_int += len(int_active)
        n_discard += sum(1 for c in raw if c["det_conf"] < args.interval_lower)
        n_valid_sel += sum(1 for i in sel_active
                           if clip_crop(img, raw[i]["gear_box"], 0.05) is not None)
        n_valid_int += sum(1 for i in int_active
                           if clip_crop(img, raw[i]["gear_box"], 0.05) is not None)

    result = {
        "config": {
            "images": len(paths), "batch": 1, "imgsz": args.imgsz, "tau": args.tau,
            "interval_lower": args.interval_lower,
            "conf_min": args.conf_min, "relation_threshold": args.relation_threshold,
            "repeats": args.repeats, "warmup": args.warmup,
            "precision": "fp16" if (args.half and torch.cuda.is_available()) else "fp32",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "timing_scope": "per-image wall clock with CUDA synchronization; decode, YOLO, parsing, "
                            "geometry, crop, CLIP preprocessing/H2D/forward/transfer, probes/fusion, postprocess",
        },
        "methods": {
            "detector": {**m_det, "metrics": det_metrics},
            "full_lsf": {**m_full, "metrics": full_metrics},
            "selective_lsf": {
                **m_sel, "metrics": sel_metrics,
                "clip_calls": {
                    "total_candidates": n_total, "selected_candidates": n_sel,
                    "encoded_valid_crops": n_valid_sel,
                    "call_fraction": n_sel / max(n_total, 1),
                },
            },
            "interval_selective_lsf": {
                **m_int, "metrics": int_metrics,
                "clip_calls": {
                    "total_candidates": n_total, "selected_candidates": n_int,
                    "discarded_candidates": n_discard,
                    "encoded_valid_crops": n_valid_int,
                    "call_fraction": n_int / max(n_total, 1),
                },
            },
        },
        "derived": {
            "latency_reduction_selective_vs_full_mean_pct": float(
                (m_full["mean_ms"] - m_sel["mean_ms"]) / max(m_full["mean_ms"], 1e-9) * 100.0),
            "latency_reduction_selective_vs_full_p95_pct": float(
                (m_full["p95_ms"] - m_sel["p95_ms"]) / max(m_full["p95_ms"], 1e-9) * 100.0),
            "latency_reduction_selective_vs_full_p99_pct": float(
                (m_full["p99_ms"] - m_sel["p99_ms"]) / max(m_full["p99_ms"], 1e-9) * 100.0),
            "speedup_selective_vs_full": float(m_full["mean_ms"] / max(m_sel["mean_ms"], 1e-9)),
            "latency_reduction_interval_vs_full_mean_pct": float(
                (m_full["mean_ms"] - m_int["mean_ms"]) / max(m_full["mean_ms"], 1e-9) * 100.0),
            "latency_reduction_interval_vs_full_p95_pct": float(
                (m_full["p95_ms"] - m_int["p95_ms"]) / max(m_full["p95_ms"], 1e-9) * 100.0),
            "latency_reduction_interval_vs_full_p99_pct": float(
                (m_full["p99_ms"] - m_int["p99_ms"]) / max(m_full["p99_ms"], 1e-9) * 100.0),
            "latency_reduction_interval_vs_selective_mean_pct": float(
                (m_sel["mean_ms"] - m_int["mean_ms"]) / max(m_sel["mean_ms"], 1e-9) * 100.0),
            "speedup_interval_vs_full": float(m_full["mean_ms"] / max(m_int["mean_ms"], 1e-9)),
        },
    }
    save_json(result, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    gc.collect()


if __name__ == "__main__":
    main()
