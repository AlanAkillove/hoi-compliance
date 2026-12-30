#!/usr/bin/env python3
"""Minimal CPU-only synthetic demo for HOI-Compliance.

Creates synthetic boxes, embeddings, and a mock CLIP-like signal to exercise
association, Learned State Fusion training/inference, selective/interval
verification, bootstrap metrics, and JSON artifacts. It also writes an offline
HTML report to ``demo_output/`` (or ``--output-dir``). Everything here is
synthetic/mock and is not a real model or dataset evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hoi_compliance.datasets.schema import RELATIONS, assign_person, iou  # noqa: E402
from hoi_compliance.evaluation.relation_metrics import (  # noqa: E402
    bootstrap_relation_metrics, evaluate_relation_predictions,
)
from hoi_compliance.fusion.learned_state_fusion import (  # noqa: E402
    detector_only_predictions, evaluate_cache_predictions, fit_lsf_pipeline,
    predict_lsf, predictions_to_candidates, save_fusion_artifact,
)
from hoi_compliance.fusion.selective import selection_summary  # noqa: E402
from hoi_compliance.relations.probes import geometry_features_7  # noqa: E402
from hoi_compliance.selection.target_selection import (  # noqa: E402
    compute_image_selection_features, select_k_center,
)

REL_IDX = {r: i for i, r in enumerate(RELATIONS)}


def build_synthetic_data(n_images: int = 120, seed: int = 7) -> tuple[dict, dict, list]:
    rng = np.random.default_rng(seed)
    rows, gt_probe_rows, gt_by_image = [], [], []
    for i in range(n_images):
        image_gt = []
        for gid, (pos_rel, neg_rel, sl) in enumerate([
            ("wear_helmet", "not_wear_helmet", slice(0, 16)),
            ("wear_vest", "not_wear_vest", slice(16, 32)),
        ]):
            true_pos = bool((i + gid) % 2 == 0)
            true_rel = pos_rel if true_pos else neg_rel
            det_pos = true_pos if rng.random() > 0.25 else (not true_pos)
            direct_rel = pos_rel if det_pos else neg_rel
            conf = float(rng.uniform(0.15, 0.95))
            pb = [10.0 + gid, 20.0, 110.0, 220.0]
            gb = [40.0, 25.0 + 100.0 * gid, 80.0, 60.0 + 100.0 * gid]
            emb = rng.normal(0, 0.05, size=512).astype(np.float32)
            emb[sl] = 0.0
            emb[sl.start] = 2.0 if true_pos else -2.0
            emb += rng.normal(0, 0.15, size=512).astype(np.float32)
            emb /= max(float(np.linalg.norm(emb)), 1e-9)
            rows.append({
                "image_idx": i, "group": gid, "direct_rel": REL_IDX[direct_rel],
                "gt_rel": REL_IDX[true_rel], "det_conf": conf, "valid_crop": True,
                "clip_emb": emb, "person_box": np.asarray(pb, np.float32),
                "gear_box": np.asarray(gb, np.float32),
                "geom": geometry_features_7(pb, gb), "file_name": f"synthetic_{i:03d}.jpg",
            })
            for label_rel, sign in [(pos_rel, 1.0), (neg_rel, -1.0)]:
                ge = rng.normal(0, 0.05, size=512).astype(np.float32)
                ge[sl] = 0.0
                ge[sl.start] = 2.0 * sign
                ge += rng.normal(0, 0.15, size=512).astype(np.float32)
                ge /= max(float(np.linalg.norm(ge)), 1e-9)
                gt_probe_rows.append((f"synthetic_{i:03d}.jpg", label_rel, ge))
            image_gt.append({
                "person_box": pb, "gear_box": gb, "relation": true_rel,
                "group": "head" if gid == 0 else "torso",
            })
        gt_by_image.append(image_gt)

    paths = [f"synthetic_{i:03d}.jpg" for i in range(n_images)]
    cache = {
        "clip_emb": np.stack([r["clip_emb"] for r in rows]).astype(np.float32),
        "valid_crop": np.asarray([r["valid_crop"] for r in rows], dtype=bool),
        "image_idx": np.asarray([r["image_idx"] for r in rows], dtype=np.int32),
        "group": np.asarray([r["group"] for r in rows], dtype=np.int8),
        "direct_rel": np.asarray([r["direct_rel"] for r in rows], dtype=np.int8),
        "gt_rel": np.asarray([r["gt_rel"] for r in rows], dtype=np.int8),
        "det_conf": np.asarray([r["det_conf"] for r in rows], dtype=np.float32),
        "person_box": np.stack([r["person_box"] for r in rows]).astype(np.float32),
        "gear_box": np.stack([r["gear_box"] for r in rows]).astype(np.float32),
        "geom": np.stack([r["geom"] for r in rows]).astype(np.float32),
        "file_name": np.asarray([r["file_name"] for r in rows]),
        "image_paths": np.asarray(paths),
        "relations": np.asarray(RELATIONS),
    }
    gt_cache = {
        "split": np.asarray(["train"] * len(gt_probe_rows)),
        "relation": np.asarray([x[1] for x in gt_probe_rows]),
        "gear_emb": np.stack([x[2] for x in gt_probe_rows]).astype(np.float32),
        "file_name": np.asarray([x[0] for x in gt_probe_rows]),
    }
    return cache, gt_cache, gt_by_image


def _write_svg(path: Path, body: str, width: int = 760, height: int = 260) -> None:
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n'
        '<style>text{font-family:Arial,Helvetica,sans-serif;font-size:12px;fill:#1b263b}'
        '.box{fill:#eef4f8;stroke:#1f3a5f;stroke-width:1.4;rx:6}'
        '.arrow{stroke:#1f3a5f;stroke-width:1.6;fill:none;marker-end:url(#arr)}</style>\n'
        '<defs><marker id="arr" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">'
        '<path d="M0,0 L7,3 L0,6 z" fill="#1f3a5f"/></marker></defs>\n'
        + body + "\n</svg>\n",
        encoding="utf-8",
    )


def write_figures(fig_dir: Path, metrics: dict) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    # Pipeline schematic
    boxes = [
        (20, 90, 130, 60, "Synthetic\\ndetector candidates"),
        (190, 90, 150, 60, "Confidence policy\\ndiscard / verify / direct"),
        (380, 40, 150, 55, "Frozen CLIP +\\ndual probes"),
        (380, 140, 150, 55, "Group logistic\\nfusion"),
        (590, 90, 150, 60, "Relation scores\\n+ evaluation"),
    ]
    body = []
    for x, y, w, h, label in boxes:
        body.append(f'<rect class="box" x="{x}" y="{y}" width="{w}" height="{h}"/>')
        parts = label.split("\\n")
        for j, part in enumerate(parts):
            body.append(f'<text x="{x + w/2}" y="{y + h/2 - 4 + j*14}" text-anchor="middle">{part}</text>')
    arrows = [(150, 120, 190, 120), (340, 120, 380, 70), (530, 70, 590, 110),
              (530, 165, 590, 135), (265, 150, 265, 225), (265, 225, 455, 225), (455, 225, 455, 195),
              (455, 225, 665, 225), (665, 225, 665, 150)]
    for x1, y1, x2, y2 in arrows:
        body.append(f'<line class="arrow" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"/>')
    body.append('<text x="270" y="243" text-anchor="middle">discard c &lt; 0.25 (never passes threshold)</text>')
    body.append('<text x="20" y="25" font-weight="bold">SYNTHETIC / MOCK pipeline (no real data or weights)</text>')
    _write_svg(fig_dir / "pipeline.svg", "\n".join(body), 760, 260)

    # Metrics + CLIP call count bars
    methods = ["detector", "full_lsf", "selective_lsf", "interval_selective_lsf"]
    labels = ["Detector", "Full LSF", "Selective", "Interval"]
    colors = ["#1f3a5f", "#2a9d8f", "#e76f51", "#8a5cf6"]
    body = ['<text x="20" y="25" font-weight="bold">SYNTHETIC metrics and CLIP candidate calls</text>']
    max_bar_h = 120
    for i, (m, lab, col) in enumerate(zip(methods, labels, colors)):
        val = metrics["methods"][m]["macro_f1"]
        h = int(val * max_bar_h)
        x = 60 + i * 160
        body.append(f'<rect x="{x}" y="{190 - h}" width="70" height="{h}" fill="{col}"/>')
        body.append(f'<text x="{x + 35}" y="{183 - h}" text-anchor="middle">{val:.3f}</text>')
        body.append(f'<text x="{x + 35}" y="210" text-anchor="middle">{lab}</text>')
        calls = metrics["methods"][m]["clip_calls"]
        body.append(f'<text x="{x + 35}" y="228" text-anchor="middle">CLIP calls: {calls}</text>')
    body.append('<text x="380" y="252" text-anchor="middle">Macro F1 on synthetic mock labels (not real performance)</text>')
    _write_svg(fig_dir / "metrics.svg", "\n".join(body), 720, 270)


def _write_report(out_dir: Path, metrics: dict, predictions: list[dict], example_features: dict) -> None:
    rows = []
    for m in ["detector", "full_lsf", "selective_lsf", "interval_selective_lsf"]:
        v = metrics["methods"][m]
        rows.append(
            "<tr><td>{}</td><td>{:.4f}</td><td>{:.4f}</td><td>{:.4f}</td><td>{}</td><td>{}</td></tr>".format(
                m, v["macro_f1"], v["micro_f1"], v["nwh_f1"],
                v["clip_calls"], v.get("call_fraction", ""),
            )
        )
    pred_rows = []
    for p in predictions[:8]:
        pred_rows.append(
            "<tr><td>{}</td><td>{}</td><td>{:.3f}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                p["image"], p["direct_relation"], p["det_conf"],
                p["gt_relation"], p["lsf_relation"], p["selective_called"], p["interval_action"],
            )
        )
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>HOI-Compliance Synthetic Demo</title>
<style>
body{{font-family:Arial,Helvetica,sans-serif;max-width:980px;margin:32px auto;padding:0 18px;color:#1b263b;line-height:1.5}}
h1,h2{{color:#1f3a5f}} .warn{{background:#fff1eb;border-left:5px solid #e76f51;padding:12px 16px;margin:18px 0}}
table{{border-collapse:collapse;width:100%;margin:12px 0}} th,td{{border:1px solid #cfd8e3;padding:6px 8px;text-align:left}}
th{{background:#eef4f8}} code{{background:#eef4f8;padding:1px 4px}} img{{max-width:100%;border:1px solid #dde5ee;border-radius:6px}}
</style></head><body>
<h1>HOI-Compliance — Synthetic / Mock CPU Demo</h1>
<div class="warn"><b>SYNTHETIC / MOCK OUTPUT:</b> boxes, embeddings, labels, and scores are generated in memory.
This report demonstrates software interfaces and does not represent real model inference or dataset performance.</div>
<h2>What this demo exercises</h2>
<ul>
<li>Person–equipment geometric association and four-class compliance relations.</li>
<li>Dual-probe cross-fitting, group-wise Learned State Fusion, and JSON artifact round-trip (no pickle).</li>
<li>Detector / full LSF / selective (τ=0.6) / interval (discard c&lt;0.25; verify 0.25≤c&lt;0.6) policies.</li>
<li>Relation-level macro/micro F1, image-level bootstrap, and target-selection features.</li>
</ul>
<h2>Pipeline</h2><img src="figures/pipeline.svg" alt="Synthetic pipeline">
<h2>Synthetic metrics and CLIP call counts</h2>
<img src="figures/metrics.svg" alt="Synthetic metrics">
<table><tr><th>Mode</th><th>Macro F1</th><th>Micro F1</th><th>NWH F1</th><th>CLIP calls</th><th>Call fraction</th></tr>
{''.join(rows)}</table>
<h2>Example synthetic candidates</h2>
<table><tr><th>Image</th><th>Detector relation</th><th>Detector conf.</th><th>GT relation</th>
<th>Full LSF relation</th><th>Selective called</th><th>Interval action</th></tr>
{''.join(pred_rows)}</table>
<h2>Example selection features (synthetic)</h2>
<pre>{json.dumps(example_features, indent=2)}</pre>
<h2>Files in this output</h2>
<ul><li><code>report.html</code></li><li><code>predictions.json</code></li><li><code>metrics.json</code></li>
<li><code>figures/pipeline.svg</code>, <code>figures/metrics.svg</code></li></ul>
<p>Artifact note: synthetic fusion model serialized to a temporary JSON file during the demo; no pickle is used.</p>
</body></html>"""
    (out_dir / "report.html").write_text(html, encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("demo_output"))
    args = p.parse_args()

    print("=== SYNTHETIC / MOCK EXAMPLE (not a real dataset or model evaluation) ===")
    pb, gb = [10.0, 20.0, 110.0, 220.0], [40.0, 25.0, 80.0, 85.0]
    print(f"person-gear association index: {assign_person(gb, [pb, [200, 200, 300, 400]])}")
    print(f"box IoU: {iou(pb, gb):.4f}")
    cache, gt_cache, gt_by_image = build_synthetic_data()
    artifact = fit_lsf_pipeline(cache, gt_cache, n_folds=5, fold_seed=0)
    print("cross-fitting metadata:", artifact["metadata"]["probe_train_seen_vs_oof"])

    det = detector_only_predictions(cache)
    full = predict_lsf(cache, artifact, selective_threshold=None)
    selective = predict_lsf(cache, artifact, selective_threshold=0.6)
    interval = predict_lsf(cache, artifact, selective_threshold=0.6, min_verify_confidence=0.25)

    def metrics_for(pred):
        m = evaluate_cache_predictions(cache, gt_by_image, pred["rel_idx"], pred["scores"], threshold=0.25)
        return {
            "macro_f1": float(m["macro_f1"]), "micro_f1": float(m["micro_f1"]),
            "nwh_f1": float(m["per_class"]["not_wear_helmet"]["f1"]),
            "clip_calls": int(pred["selected_mask"].sum()),
            "call_fraction": float(pred["selected_mask"].mean()),
            "discarded": int(pred.get("discard_mask", np.zeros_like(pred["selected_mask"])).sum()),
        }

    methods = {
        "detector": metrics_for(det),
        "full_lsf": metrics_for(full),
        "selective_lsf": metrics_for(selective),
        "interval_selective_lsf": metrics_for(interval),
    }
    for name, m in methods.items():
        extra = ""
        if name == "selective_lsf":
            extra = f" clip_calls={m['clip_calls']}/{len(cache['group'])} ({m['call_fraction']:.1%})"
        elif name == "interval_selective_lsf":
            extra = (f" clip_calls={m['clip_calls']}/{len(cache['group'])} ({m['call_fraction']:.1%}), "
                     f"discarded={m['discarded']}")
        print(f"{name:22s}: macro_f1={m['macro_f1']:.4f} micro_f1={m['micro_f1']:.4f}{extra}")

    ci = bootstrap_relation_metrics(
        predictions_to_candidates(cache, full["rel_idx"], full["scores"], len(gt_by_image)),
        gt_by_image, threshold=0.25, n_boot=150,
    )
    print(f"full LSF macro F1 95% synthetic bootstrap CI: {ci['macro_f1']['ci95']}")

    dets = [
        {"class_name": "person", "box": [0, 0, 100, 200], "confidence": 0.9},
        {"class_name": "helmet", "box": [10, 5, 50, 45], "confidence": 0.38},
        {"class_name": "no_helmet", "box": [12, 6, 48, 44], "confidence": 0.25},
    ]
    example_features = {
        k: round(float(v), 3) if isinstance(v, (int, float, np.floating)) else v
        for k, v in compute_image_selection_features(dets, probe_pos_probabilities=[(0.7, True)]).items()
    }
    print("synthetic selection features:", example_features)
    selected = select_k_center(cache["clip_emb"][::2], k=5)
    print("k-center selected (synthetic):", selected)

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "demo_fusion.json"
        save_fusion_artifact(artifact, tmp)
        print(f"JSON fusion artifact round-trip: {tmp.stat().st_size} bytes (temporary)")

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    metric_payload = {
        "synthetic": True,
        "n_images": len(gt_by_image),
        "n_gt_pairs": int(sum(len(g) for g in gt_by_image)),
        "methods": methods,
        "bootstrap_full_lsf_macro_f1_ci95": ci["macro_f1"]["ci95"],
        "selection_features_example": example_features,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metric_payload, indent=2), encoding="utf-8")
    predictions = []
    rel_names = list(RELATIONS)
    low = cache["det_conf"] < 0.25
    for r in range(min(24, len(cache["group"]))):
        conf = float(cache["det_conf"][r])
        action = "discard" if conf < 0.25 else ("verify" if conf < 0.6 else "direct")
        predictions.append({
            "image": str(cache["file_name"][r]),
            "group": "head" if int(cache["group"][r]) == 0 else "torso",
            "direct_relation": rel_names[int(cache["direct_rel"][r])],
            "det_conf": conf,
            "gt_relation": rel_names[int(cache["gt_rel"][r])],
            "lsf_relation": rel_names[int(full["rel_idx"][r])],
            "selective_called": bool(selective["selected_mask"][r]),
            "interval_action": action,
        })
    (out_dir / "predictions.json").write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    write_figures(out_dir / "figures", metric_payload)
    _write_report(out_dir, metric_payload, predictions, example_features)
    print(f"wrote offline demo report: {out_dir / 'report.html'}")


if __name__ == "__main__":
    main()
