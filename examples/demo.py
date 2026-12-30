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


def _write_svg(path: Path, body: str, width: int = 860, height: int = 290) -> None:
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n'
        "<style>"
        "text{font-family:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif;fill:#1A2332}"
        ".card{fill:#FFFFFF;stroke:#D4DCE6;stroke-width:1.1}"
        ".hdr{font-size:11px;font-weight:700;fill:#FFFFFF;letter-spacing:0.4px}"
        ".t{font-size:12.5px;font-weight:700;fill:#1A2332}"
        ".m{font-size:10.5px;fill:#5A6678}"
        "</style>\n"
        '<defs>'
        '<marker id="arrDark" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">'
        '<path d="M1 1.5 L8.5 5 L1 8.5 z" fill="#334155"/></marker>'
        '<marker id="arrJade" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">'
        '<path d="M1 1.5 L8.5 5 L1 8.5 z" fill="#2A9D8F"/></marker>'
        '<marker id="arrBlue" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">'
        '<path d="M1 1.5 L8.5 5 L1 8.5 z" fill="#457B9D"/></marker>'
        '<marker id="arrGray" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">'
        '<path d="M1 1.5 L8.5 5 L1 8.5 z" fill="#8D99AE"/></marker>'
        '</defs>\n'
        '<rect width="100%" height="100%" rx="10" fill="#FAFBFD"/>\n'
        + body + "\n</svg>\n",
        encoding="utf-8",
    )


def write_figures(fig_dir: Path, metrics: dict) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    # 1. Editorial Interval-Verification Pipeline Schematic
    body = [
        '<text x="22" y="28" font-size="12" font-weight="700" fill="#2C5978">SYNTHETIC / MOCK PIPELINE · PRE-CLIP INTERVAL VERIFICATION</text>',
        # Stage 1: Detector
        '<rect x="22" y="96" width="144" height="84" rx="8" fill="#EDF4F8" stroke="#457B9D" stroke-width="1.2"/>',
        '<rect x="22" y="96" width="144" height="22" rx="8" fill="#457B9D"/>',
        '<rect x="22" y="110" width="144" height="8" fill="#457B9D"/>',
        '<text x="94" y="111" text-anchor="middle" class="hdr">1. DETECTOR</text>',
        '<text x="94" y="140" text-anchor="middle" class="t">Mock Candidates</text>',
        '<text x="94" y="158" text-anchor="middle" class="m">c_det, boxes, 7-d geom</text>',
        # Arrow 1->2
        '<path d="M166 138 L194 138" stroke="#334155" stroke-width="1.6" fill="none" marker-end="url(#arrDark)"/>',
        # Stage 2: Pre-CLIP Router
        '<rect x="200" y="92" width="148" height="92" rx="8" fill="#FEF8EC" stroke="#E6A94C" stroke-width="1.3"/>',
        '<rect x="200" y="92" width="148" height="22" rx="8" fill="#E6A94C"/>',
        '<rect x="200" y="106" width="148" height="8" fill="#E6A94C"/>',
        '<text x="274" y="107" text-anchor="middle" class="hdr">2. INTERVAL GATE</text>',
        '<text x="274" y="135" text-anchor="middle" class="t">Pre-CLIP Routing</text>',
        '<text x="274" y="153" text-anchor="middle" class="m">&lt;0.25 prune | ≥0.60 skip</text>',
        '<text x="274" y="170" text-anchor="middle" font-size="10" font-weight="700" fill="#1D756A">[0.25, 0.60) → verify</text>',
        # Verify lane
        '<path d="M348 138 L382 138" stroke="#2A9D8F" stroke-width="1.8" fill="none" marker-end="url(#arrJade)"/>',
        '<rect x="388" y="96" width="136" height="84" rx="8" fill="#ECF8F6" stroke="#2A9D8F" stroke-width="1.2"/>',
        '<text x="456" y="128" text-anchor="middle" class="t">Mock CLIP +</text>',
        '<text x="456" y="145" text-anchor="middle" class="t">Dual Probes</text>',
        '<text x="456" y="164" text-anchor="middle" class="m">5-fold OOF cross-fit</text>',
        '<path d="M524 138 L548 138" stroke="#2A9D8F" stroke-width="1.6" fill="none" marker-end="url(#arrJade)"/>',
        '<rect x="554" y="96" width="132" height="84" rx="8" fill="#FDF2EF" stroke="#E07A5F" stroke-width="1.2"/>',
        '<text x="620" y="128" text-anchor="middle" class="t">Group Logistic</text>',
        '<text x="620" y="145" text-anchor="middle" class="t">Fusion (13-d)</text>',
        '<text x="620" y="164" text-anchor="middle" font-size="10" font-weight="700" fill="#BC553A">s = c_det·max(p,1−p)</text>',
        '<path d="M686 138 L712 138" stroke="#334155" stroke-width="1.6" fill="none" marker-end="url(#arrDark)"/>',
        # Output
        '<rect x="718" y="96" width="122" height="84" rx="8" fill="#FFFFFF" stroke="#1A2332" stroke-width="1.3"/>',
        '<rect x="718" y="96" width="122" height="22" rx="8" fill="#1A2332"/>',
        '<rect x="718" y="110" width="122" height="8" fill="#1A2332"/>',
        '<text x="779" y="111" text-anchor="middle" class="hdr">3. EVAL</text>',
        '<text x="779" y="140" text-anchor="middle" class="t">4 Relations</text>',
        '<text x="779" y="158" text-anchor="middle" class="m">IoU ≥ 0.5 · δ=0.25</text>',
        # Discard lane (left bottom)
        '<path d="M244 184 L244 214" stroke="#8D99AE" stroke-width="1.5" stroke-dasharray="4,3" fill="none" marker-end="url(#arrGray)"/>',
        '<rect x="132" y="220" width="212" height="44" rx="7" fill="#F2F4F7" stroke="#8D99AE" stroke-width="1.1" stroke-dasharray="4,3"/>',
        '<text x="238" y="239" text-anchor="middle" font-size="11" font-weight="700" fill="#1A2332">Lossless Prune (c_det &lt; 0.25)</text>',
        '<text x="238" y="255" text-anchor="middle" class="m">Score = 0 · Provably below δ</text>',
        # Direct bypass lane (right bottom)
        '<path d="M312 184 L312 204 L368 204 L368 242 L384 242" stroke="#457B9D" stroke-width="1.6" fill="none" marker-end="url(#arrBlue)"/>',
        '<rect x="388" y="220" width="298" height="44" rx="7" fill="#EDF4F8" stroke="#457B9D" stroke-width="1.1"/>',
        '<text x="537" y="239" text-anchor="middle" font-size="11" font-weight="700" fill="#2C5978">Direct Detector Bypass (c_det ≥ 0.60)</text>',
        '<text x="537" y="255" text-anchor="middle" class="m">Skip CLIP encoding · Keep detector prediction</text>',
        '<path d="M686 242 L779 242 L779 184" stroke="#457B9D" stroke-width="1.6" fill="none" marker-end="url(#arrBlue)"/>',
        # Footnote
        '<text x="430" y="282" text-anchor="middle" font-size="10" fill="#5A6678">Synthetic demonstration of software interfaces (no real dataset images or model checkpoints).</text>',
    ]
    _write_svg(fig_dir / "pipeline.svg", "\n".join(body), 860, 294)

    # 2. Dual-Panel Horizontal Editorial Metrics + Call Budget SVG
    methods = [
        ("detector", "Detector Only", "#8D99AE"),
        ("full_lsf", "Full LSF (all)", "#E07A5F"),
        ("selective_lsf", "Selective (c &lt; 0.6)", "#E6A94C"),
        ("interval_selective_lsf", "Interval [0.25, 0.6)", "#2A9D8F"),
    ]
    max_calls = max(max(metrics["methods"][k]["clip_calls"] for k, _, _ in methods), 1)
    body = [
        '<text x="24" y="28" font-size="12" font-weight="700" fill="#2C5978">SYNTHETIC METRICS &amp; CLIP VERIFICATION BUDGET (MOCK DATA)</text>',
        '<text x="195" y="54" font-size="11" font-weight="700" fill="#1A2332">Synthetic Macro F1</text>',
        '<text x="535" y="54" font-size="11" font-weight="700" fill="#1A2332">Mock CLIP-Encoded Crops</text>',
        '<line x1="195" y1="64" x2="195" y2="232" stroke="#D4DCE6" stroke-width="1"/>',
        '<line x1="535" y1="64" x2="535" y2="232" stroke="#D4DCE6" stroke-width="1"/>',
    ]
    for i, (key, label, col) in enumerate(methods):
        y = 78 + i * 40
        v = metrics["methods"][key]
        f1 = v["macro_f1"]
        calls = v["clip_calls"]
        frac = v["call_fraction"] * 100.0
        w_f1 = max(int(f1 * 240), 4)
        w_call = int((calls / max_calls) * 205)
        fw = "700" if key == "interval_selective_lsf" else "500"
        body.append(f'<text x="184" y="{y + 16}" text-anchor="end" font-size="11" font-weight="{fw}" fill="#1A2332">{label}</text>')
        body.append(f'<rect x="195" y="{y + 2}" width="{w_f1}" height="22" rx="4" fill="{col}" opacity="0.9"/>')
        body.append(f'<text x="{195 + w_f1 + 8}" y="{y + 17}" font-size="11" font-weight="700" fill="#1A2332">{f1:.4f}</text>')
        if w_call > 0:
            body.append(f'<rect x="535" y="{y + 2}" width="{w_call}" height="22" rx="4" fill="{col}" opacity="0.82"/>')
        body.append(f'<text x="{535 + w_call + 8}" y="{y + 17}" font-size="11" font-weight="600" fill="#1A2332">{calls} ({frac:.1f}%)</text>')
    body.append('<text x="430" y="256" text-anchor="middle" font-size="10" fill="#5A6678">Generated on synthetic in-memory vectors; see paper/HOI-Compliance.pdf for real dataset benchmarks.</text>')
    _write_svg(fig_dir / "metrics.svg", "\n".join(body), 860, 272)


def _write_report(out_dir: Path, metrics: dict, predictions: list[dict], example_features: dict) -> None:
    mode_labels = {
        "detector": "Detector Only",
        "full_lsf": "Full LSF (verify all)",
        "selective_lsf": "Selective LSF (c &lt; 0.60)",
        "interval_selective_lsf": "Interval LSF ([0.25, 0.60))",
    }
    rows = []
    for m in ["detector", "full_lsf", "selective_lsf", "interval_selective_lsf"]:
        v = metrics["methods"][m]
        cls = ' class="hl"' if m == "interval_selective_lsf" else ""
        rows.append(
            f"<tr{cls}><td><strong>{mode_labels[m]}</strong></td>"
            f"<td>{v['macro_f1']:.4f}</td><td>{v['micro_f1']:.4f}</td><td>{v['nwh_f1']:.4f}</td>"
            f"<td>{v['clip_calls']}</td><td>{v.get('call_fraction', 0.0) * 100:.1f}%</td>"
            f"<td>{v.get('discarded', 0)}</td></tr>"
        )
    action_pill = {
        "discard": '<span class="pill pill-gray">prune (&lt;0.25)</span>',
        "verify": '<span class="pill pill-jade">verify [0.25, 0.6)</span>',
        "direct": '<span class="pill pill-blue">direct bypass</span>',
    }
    pred_rows = []
    for p in predictions[:10]:
        pred_rows.append(
            "<tr><td><code>{}</code></td><td>{}</td><td>{:.3f}</td><td>{}</td>"
            "<td><strong>{}</strong></td><td>{}</td><td>{}</td></tr>".format(
                p["image"], p["direct_relation"], p["det_conf"],
                p["gt_relation"], p["lsf_relation"],
                "Yes" if p["selective_called"] else "No",
                action_pill.get(p["interval_action"], p["interval_action"]),
            )
        )
    iv = metrics["methods"]["interval_selective_lsf"]
    full = metrics["methods"]["full_lsf"]
    call_red = (1.0 - iv["clip_calls"] / max(full["clip_calls"], 1)) * 100.0
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HOI-Compliance · Synthetic Offline Demo Report</title>
<style>
:root{{--ink:#1A2332;--muted:#5A6678;--blue:#2C5978;--jade:#1D756A;--coral:#BC553A;--border:#D4DCE6;--surf:#F8F9FB}}
*{{box-sizing:border-box}}
body{{font-family:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif;max-width:1040px;margin:0 auto;padding:28px 20px 56px;color:var(--ink);background:#FFFFFF;line-height:1.6}}
header{{border-top:4px solid var(--blue);padding-top:16px;margin-bottom:22px}}
.kicker{{font-size:11px;font-weight:700;letter-spacing:0.8px;color:var(--blue);text-transform:uppercase}}
h1{{margin:6px 0 6px;font-size:28px;letter-spacing:-0.4px;color:var(--ink)}}
h2{{margin:28px 0 10px;font-size:17px;color:var(--blue);border-bottom:1px solid var(--border);padding-bottom:6px}}
.warn{{background:#FEF8EC;border-left:4px solid #E6A94C;border-radius:6px;padding:12px 16px;margin:16px 0;font-size:13.5px;color:#5A4315}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px;margin:18px 0 24px}}
.kpi{{background:var(--surf);border:1px solid var(--border);border-top:3px solid var(--blue);border-radius:8px;padding:14px 16px}}
.kpi.jade{{border-top-color:#2A9D8F}} .kpi.coral{{border-top-color:#E07A5F}}
.kpi-label{{font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:0.5px}}
.kpi-val{{font-size:24px;font-weight:700;margin:4px 0 2px;color:var(--ink)}}
.kpi-sub{{font-size:12px;color:var(--muted)}}
.fig-card{{background:#FFFFFF;border:1px solid var(--border);border-radius:10px;padding:12px;margin:12px 0}}
.fig-card img{{width:100%;height:auto;display:block}}
table{{border-collapse:collapse;width:100%;margin:12px 0;font-size:13px}}
th,td{{border-bottom:1px solid var(--border);padding:8px 10px;text-align:left}}
th{{background:var(--surf);color:var(--blue);font-weight:700;font-size:12px;text-transform:uppercase;letter-spacing:0.3px}}
tr.hl td{{background:#ECF8F6}}
code{{background:#EDF4F8;color:var(--blue);padding:2px 5px;border-radius:4px;font-size:12px}}
pre{{background:var(--surf);border:1px solid var(--border);border-radius:8px;padding:12px 14px;font-size:12.5px;overflow-x:auto}}
.pill{{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11.5px;font-weight:600}}
.pill-jade{{background:#ECF8F6;color:var(--jade);border:1px solid #8ED1C8}}
.pill-blue{{background:#EDF4F8;color:var(--blue);border:1px solid #9EC1DC}}
.pill-gray{{background:#F2F4F7;color:#5A6678;border:1px solid #D4DCE6}}
</style></head><body>
<header>
  <div class="kicker">HOI-Compliance · Offline CPU Verification Report</div>
  <h1>Synthetic End-to-End Pipeline Demonstration</h1>
  <div style="color:var(--muted);font-size:14px">Exercises geometric association, 5-fold cross-fitted LSF, interval visual verification, bootstrap uncertainty, and target selection features.</div>
</header>
<div class="warn"><strong>SYNTHETIC / MOCK OUTPUT:</strong> All boxes, embeddings, labels, and scores are generated in memory for offline software verification. This report demonstrates pipeline interfaces and does not represent real dataset performance.</div>
<div class="kpis">
  <div class="kpi"><div class="kpi-label">Synthetic Pairs</div><div class="kpi-val">{metrics['n_gt_pairs']}</div><div class="kpi-sub">{metrics['n_images']} synthetic images</div></div>
  <div class="kpi jade"><div class="kpi-label">Interval Macro F1</div><div class="kpi-val">{iv['macro_f1']:.4f}</div><div class="kpi-sub">Matches Full LSF ({full['macro_f1']:.4f})</div></div>
  <div class="kpi coral"><div class="kpi-label">Mock CLIP Savings</div><div class="kpi-val">−{call_red:.1f}%</div><div class="kpi-sub">{iv['clip_calls']}/{full['clip_calls']} crops · {iv['discarded']} pruned</div></div>
</div>
<h2>1. Interval Verification Pipeline</h2>
<div class="fig-card"><img src="figures/pipeline.svg" alt="Synthetic pipeline"></div>
<h2>2. Synthetic Mode Comparison</h2>
<div class="fig-card"><img src="figures/metrics.svg" alt="Synthetic metrics"></div>
<table>
  <thead><tr><th>Mode</th><th>Macro F1</th><th>Micro F1</th><th>NWH F1</th><th>Encoded Crops</th><th>Crop Share</th><th>Pruned</th></tr></thead>
  <tbody>{''.join(rows)}</tbody>
</table>
<h2>3. Sample Candidate Routing Decisions</h2>
<table>
  <thead><tr><th>Image</th><th>Detector</th><th>Conf.</th><th>GT Relation</th><th>Full LSF</th><th>Sel. Call</th><th>Interval Action</th></tr></thead>
  <tbody>{''.join(pred_rows)}</tbody>
</table>
<h2>4. Unlabeled Target-Selection Feature Example (Synthetic)</h2>
<pre>{json.dumps(example_features, indent=2)}</pre>
<p style="font-size:12.5px;color:var(--muted);margin-top:24px">Artifacts written: <code>report.html</code>, <code>metrics.json</code>, <code>predictions.json</code>, <code>figures/pipeline.svg</code>, <code>figures/metrics.svg</code>. Fusion parameters round-tripped via JSON (no pickle).</p>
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
