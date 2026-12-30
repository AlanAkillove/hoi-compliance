<div align="center">

<img src="assets/figures/hero_banner.png" alt="HOI-Compliance Hero Banner" width="100%"/>

<br/><br/>

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-2C5978?style=flat-square&logo=adobeacrobatreader&logoColor=white)](paper/HOI-Compliance.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-457B9D?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Tests](https://img.shields.io/badge/Unit%20Tests-35%20Passing-2A9D8F?style=flat-square&logo=pytest&logoColor=white)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-6C7AC9?style=flat-square)](LICENSE)
[![中文文档](https://img.shields.io/badge/语言-简体中文-E07A5F?style=flat-square)](README.zh-CN.md)

<p align="center">
  <a href="#research-questions--core-findings">Core Findings</a> ·
  <a href="#system-architecture">Architecture</a> ·
  <a href="#from-general-hoi-to-ppe-compliance">HICO-DET Diagnostics</a> ·
  <a href="#main-experimental-results">Results</a> ·
  <a href="#quick-start-cpu-only-no-data-or-weights">Quick Start</a> ·
  <a href="#documentation--reproduction">Reproduction</a> ·
  <a href="README.zh-CN.md">简体中文</a>
</p>

</div>

---

**HOI-Compliance** is a reproducible empirical research framework bridging **general human–object interaction (HOI) detection** and **industrial safety PPE compliance recognition**. Starting from stratified SOTA diagnostics on HICO-DET (`UPT-R50` and `PViC-R50`), it builds a duplicate-audited four-relation compliance benchmark, investigates cross-domain detector adaptation under severe violation-class shift, and rigorously evaluates **when post-detection CLIP visual verification justifies its runtime cost**.

> **Research Release Scope:** Raw datasets, photographs, pretrained model checkpoints, and upstream third-party repositories are not redistributed. Preparation scripts and evaluation adapters operate on locally obtained public resources; an offline CPU demo (`examples/demo.py`) verifies the full software stack in seconds with zero external assets.

---

## Research Questions & Core Findings

We organize the empirical study around three deployment-driven questions:

| Research Question | Key Quantitative Finding | Practical Takeaway |
| :--- | :--- | :--- |
| **RQ1 · Bottlenecks under domain shift**<br/>*What drives errors across sites?* | Source YOLOv8n drops modestly in overall mAP50 (`0.790 → 0.778`) on target PPE data, yet violation **`no_helmet` AP50 plunges −52.1% (`0.629 → 0.301`)**. Freezing the first 10 layers with just **10% target labels** recovers `no_helmet` AP50 to **`0.634`** (`0.808` mAP50), outperforming 10% full FT (`0.528`) and 25% frozen-10 (`0.556`). Equipment misses (`6.8%`) and state confusion (`3.2%`) dominate over pairing errors (`0.8%`). | Prioritize target-domain detector adaptation (partial backbone freezing) over complex pairing heads; candidate coverage bounds end-to-end recall. |
| **RQ2 · Value of frozen VLM verification**<br/>*Does CLIP beat a tuned detector?* | Frozen CLIP ViT-B/32 crop probes achieve **`0.932` GT-crop Oracle macro F1**. A 5-fold duplicate-grouped cross-fitted dual-probe **Learned State Fusion (LSF)** lifts validation macro F1 by **`+3.59 pt`** (`0.8190 → 0.8549`), but test macro F1 rises only **`+0.33 pt`** (`0.7358 → 0.7390`, paired bootstrap 95% CI `[−2.15, +2.66] pt`, crossing zero)—close to a test-swept detector threshold of `0.20` (`0.7384`). | Generic frozen VLM probes encode strong crop semantics, yet unconditional post-hoc verification offers limited marginal accuracy gain over a calibrated detector. |
| **RQ3 · Cost-aware visual verification**<br/>*How to eliminate wasted CLIP calls?* | Because fused confidence obeys $s = c_{\mathrm{det}}\cdot\max(h_g, 1 - h_g) \le c_{\mathrm{det}}$, candidates with $c_{\mathrm{det}} < 0.25$ are **provably unable** to cross the `0.25` relation threshold. Our **interval policy** (`prune < 0.25`, `verify [0.25, 0.60)`, `bypass ≥ 0.60`) cuts test CLIP calls from **`474 → 129` (−72.8%)** with identical `0.7390` macro F1, cutting RTX 3090 mean latency **−41.8%** (`36.13 → 21.03 ms`) and P99 tail latency **−54.2%** (`122.4 → 56.1 ms`). | Whenever visual verification is retained for borderline cases or auditability, pre-CLIP interval routing recovers identical accuracy at a fraction of the compute and tail latency. |

---

## System Architecture

<p align="center">
  <img src="assets/figures/framework.png" alt="HOI-Compliance End-to-End Framework" width="100%"/>
</p>

1. **Deterministic Geometric Pairing & Four-Relation Schema:** A five-class YOLOv8n detector predicts `person` boxes plus equipment states (`helmet`, `no_helmet`, `vest`, `no_vest`). Equipment boxes attach to the person maximizing lexicographic `(center_inside, overlap_fraction)` (requiring center-inside or overlap `≥ 0.3`), forming disjoint head (`wear_helmet` / `not_wear_helmet`) and torso (`wear_vest` / `not_wear_vest`) relations. In source PPE datasets, negative classes denote **visibly uncovered regions**—missing detections are never treated as violations.
2. **Duplicate-Grouped Cross-Fitted LSF:** Dual L2-regularized CLIP ViT-B/32 crop probes (GT-crop and detected-crop) are cross-fitted over 5 image/near-duplicate-isolated folds (`64-bit dHash` + thumbnail correlation) so group-wise logistic fusion trains strictly on out-of-fold probabilities, removing probe optimism (`99.3% → 97.1%` OOF) and serializing cleanly to JSON (no pickle).
3. **Score-Bound Pre-CLIP Interval Routing:** Routing runs **before** cropping or CLIP encoding—provably pruning `c_det < 0.25` (`s ≤ c_det`), verifying uncertain candidates in `[0.25, 0.60)`, and bypassing high-confidence detections (`≥ 0.60`).

<p align="center">
  <img src="assets/figures/lsf_pipeline.png" alt="Learned State Fusion, 5-Fold Cross-Fitting Matrix, and Score-Bound Proof" width="100%"/>
</p>

---

## From General HOI to PPE Compliance

Before designing industrial compliance modules, we reproduced official two-stage HOI detectors (**UPT-R50** and **PViC-R50**) on **HICO-DET `test2015`** (9,546 images, 33,405 GT pairs, 600 classes, 11-point AP) and conducted stratified stress diagnostics across object scale, person occlusion, crowd density, false-positive causes, and detection score priors:

<p align="center">
  <img src="assets/figures/hicodet_diagnostics.png" alt="HICO-DET SOTA Reproduction and Stratified Stress Diagnostics" width="100%"/>
</p>

| Model | Full mAP (%) | Rare mAP (%) | Non-Rare mAP (%) | Ref. Paper (Full / Rare / Non-Rare) | High-Conf. FP: Class Confusion | Classes AP < 0.1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **UPT-R50** (reproduced) | 31.78 | 26.24 | 33.44 | 31.66 / 25.94 / 33.36 | 56.7% | 98 / 600 |
| **PViC-R50** (reproduced) | **34.84** | **32.63** | **35.50** | 34.69 / 32.14 / 35.45 | 54.1% | 85 / 600 |

- **Small-object & occlusion fragility:** GT-pair recall@0.5 collapses nearly 9× from large objects (`0.343 / 0.384`) to small objects (`0.043 / 0.047`)—the scale regime of distant hard hats—and drops sharply under person occlusion (`0.316 → 0.220` on UPT) and multi-person crowds (`mAP50 0.385 → 0.293`).
- **Detector prior coupling:** Removing UPT's detection confidence prior (`p = 0`) collapses mAP from `31.78` to `6.78`, motivating our focus on compact domain-adapted detection plus selective verification.

---

## Main Experimental Results

### 1. Cross-Domain Adaptation & RQ1 Error Decomposition (Francesco → Vincent)

<p align="center">
  <img src="assets/figures/cross_domain_adaptation.png" alt="Cross-Domain Detection Shift and RQ1 Error Decomposition" width="100%"/>
</p>

| Adaptation Setting (Vincent Test, YOLOv8n `640×640`) | mAP50 | mAP50–95 | `no_helmet` AP50 | Clean-Test mAP50 |
| :--- | :---: | :---: | :---: | :---: |
| Francesco source baseline (in-domain ref.) | 0.790 | 0.426 | 0.629 | 0.789 |
| Vincent zero-shot transfer | 0.778 | 0.471 | **0.301** | 0.814 |
| +10% target, COCO-initialized FT | 0.722 | 0.345 | 0.650 | 0.751 |
| +10% target, full fine-tuning | 0.786 | 0.393 | 0.528 | 0.821 |
| **+10% target, frozen first 10 layers** | **0.808** | 0.413 | **0.634** | **0.842** |
| +25% target, frozen first 10 layers | 0.800 | 0.413 | 0.556 | 0.819 |
| Full target, frozen first 10 layers | 0.879 | **0.494** | 0.856 | 0.878 |
| **Full target, full fine-tuning** | **0.887** | 0.490 | **0.886** | **0.880** |

### 2. Selective Verification Curves & Random-Selection Controls

<p align="center">
  <img src="assets/figures/selective_threshold_sweep.png" alt="Selective Threshold Sweep and 20-Seed Random Controls" width="100%"/>
</p>

- **Threshold sensitivity:** Validation preserves full-LSF macro F1 (`0.8549`) down to `τ = 0.40` (`18.4%` calls), whereas test dips at `0.40/0.50` before recovering at `τ = 0.60`. Deployment to a new site should therefore calibrate the upper cutoff on local validation frames.
- **Cross-domain retention (Vincent test):** Source-domain full, selective (`c < 0.60`), and interval (`[0.25, 0.60)`) LSF produce identical outputs (`0.7159` macro / `0.8076` micro / `0.3810` NWH F1) while reducing CLIP calls from `492 → 241 (49.0%) → 163 (33.1%)` with `78` pruned.

### 3. End-to-End RTX 3090 Latency, Memory & Uncertainty

Measured on one NVIDIA RTX 3090 (FP32, batch size 1, 84 Francesco test images, 1 warm-up + 8 repeats = 672 samples, per-image CUDA synchronization covering decode through post-processing):

| Inference Mode | Macro F1 | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) | FPS | Peak VRAM | CLIP Calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Detector only (YOLOv8n) | 0.7358 | 8.65 | 8.59 | 9.24 | 10.38 | 115.6 | 33.7 MB | 0 / 474 (0.0%) |
| Full LSF (verify all) | 0.7390 | 36.13 | 32.30 | 55.42 | 122.37 | 27.7 | 720.1 MB | 474 / 474 (100.0%) |
| Selective LSF (`c < 0.60`) | 0.7390 | 24.42 | 24.76 | 43.22 | 87.66 | 41.0 | 687.6 MB | 202 / 474 (42.6%) |
| **Interval LSF (`[0.25, 0.60)`)** | **0.7390** | **21.03** | **24.05** | **38.71** | **56.07** | **47.5** | **657.8 MB** | **129 / 474 (27.2%)** |

> Relative to **full LSF**, interval verification cuts mean latency **−41.8%**, P95 **−30.1%**, P99 **−54.2%**, and CLIP calls **−72.8%** (`1.72×` throughput). Relative to **detector-only** (`8.65 ms`), full / selective / interval LSF add `+317.7% / +182.2% / +143.1%` mean latency.

<p align="center">
  <img src="assets/figures/accuracy_latency.png" alt="Bootstrap Accuracy Uncertainty and End-to-End GPU Latency" width="100%"/>
</p>

### 4. Operating Regimes & Boundary Results

<p align="center">
  <img src="assets/figures/qualitative_cases.png" alt="Illustrative Operating Regimes of Detector, Full LSF, and Interval LSF" width="100%"/>
</p>

- **Test accuracy margin:** Paired bootstrap 95% CIs span zero for macro F1 (`+0.33 pt`, `[−2.15, +2.66]`), micro F1 (`+0.05 pt`, `[−1.14, +1.17]`), and `not_wear_helmet` F1 (`+1.88 pt`, `[−6.41, +9.89]`).
- **Target calibration limits:** 10% target calibration lifts Vincent test macro F1 slightly (`0.7156 → 0.7220 ± 0.0022`) without recovering `not_wear_helmet` F1 (`0.398` vs. detector `0.407`).
- **Low-label sample selection:** Unlabeled uncertainty, relation anomaly, and YOLO–CLIP disagreement enrich source-model errors (`23.5% / 13.3% / 14.7%` at top 10%), yet no deterministic strategy consistently beats 5-seed random sampling on overall mAP50 and macro F1 under 10% image or equal-box budgets.
- **Additional ablations:** Context refinement on frozen UPT-R50, local person-crop re-detection / tiling, and quality-aware dynamic probe gating are documented in [`docs/research_notes.md`](docs/research_notes.md).

---

## Quick Start (CPU Only, No Data or Weights)

Verify the core library, 35 unit/regression tests, and generate a self-contained offline synthetic HTML report on CPU in under 10 seconds:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
python -m unittest discover -s tests -v
python examples/demo.py
```

`examples/demo.py` runs on synthetic in-memory data and writes an offline report under `demo_output/` (`report.html`, `metrics.json`, `predictions.json`, `figures/{pipeline.svg, metrics.svg}`).

To run YOLO/CLIP training & evaluation scripts or regenerate all paper figures:

```bash
pip install -e ".[vision,analysis]"
python scripts/figures/generate_all.py   # regenerates all paper PDFs + README PNGs from results/*.json
```

> **Tested environment:** Python 3.10, PyTorch 2.6.0+cu124, torchvision 0.21.0, `ultralytics` 8.4.264, `transformers` 4.57.1. Ultralytics is an optional external AGPL-3.0 dependency and is not redistributed here (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).

---

## Documentation & Reproduction

| Resource | Description |
| :--- | :--- |
| **[Paper PDF](paper/HOI-Compliance.pdf)** ([LaTeX source](paper/main.tex)) | Full 17-page paper with HICO-DET diagnostics, cross-domain studies, ablations, and appendix |
| **[Methodology](docs/methodology.md)** | Geometric pairing rules, 13-d LSF features, 5-fold cross-fitting, and interval proof |
| **[Experiments](docs/experiments.md)** & **[Results](results/)** | Machine-readable JSON/CSV tables across all benchmarks and ablations |
| **[Datasets](docs/datasets.md)** & **[Reproduction](docs/reproduction.md)** | Public dataset schemas, duplicate audit protocol, and CLI commands |
| **[Limitations](docs/limitations.md)** & **[Research Notes](docs/research_notes.md)** | Scope boundaries and archive of exploratory studies |

<details>
<summary><strong>Full Data Preparation, Training & Evaluation Pipeline Commands</strong></summary>

Obtain public PPE datasets from their upstream providers and review their licenses (see [`docs/datasets.md`](docs/datasets.md)).

```bash
# 1) Canonical annotations & derived 4-relation pairs
python scripts/prepare/prepare_construction_data.py \
  --source francesco --raw-dir data/raw/construction/francesco \
  --output-dir data/processed/construction

# 2) Export YOLO 5-class dataset
python scripts/prepare/export_yolo_dataset.py \
  --processed-dir data/processed/construction/francesco \
  --variant five_class --out-dir data/processed/yolo/francesco_five_class

# 3) Near-duplicate audit pairs (required for duplicate-grouped cross-fitting)
python scripts/prepare/build_duplicate_pairs.py \
  --image-dirs data/raw/construction/francesco \
  --output data/audit/duplicate_pairs.json

# 4) Ground-truth JSON aligned to evaluation image order
python scripts/prepare/export_ground_truth.py \
  --processed-dir data/processed/construction/francesco --split test \
  --output data/processed/construction/francesco/gt_test.json

# 5) Frozen CLIP ViT-B/32 crop embeddings
python scripts/prepare/extract_clip_features.py \
  --processed-dir data/processed/construction/francesco --splits train valid test \
  --output data/cache/francesco_clip_features.npz

# 6) Chunked candidate caches (train & test)
python scripts/prepare/build_candidate_cache.py \
  --processed-dir data/processed/construction/francesco --split train \
  --yolo-model results/detection_runs/francesco_five_class/weights/last.pt \
  --output data/cache/francesco_train_candidates.npz
python scripts/prepare/build_candidate_cache.py \
  --processed-dir data/processed/construction/francesco --split test \
  --yolo-model results/detection_runs/francesco_five_class/weights/last.pt \
  --output data/cache/francesco_test_candidates.npz

# 7) Fit 5-fold cross-fitted LSF model (JSON)
python scripts/train/fit_fusion_model.py \
  --candidate-cache data/cache/francesco_train_candidates.npz \
  --gt-probe-cache data/cache/francesco_clip_features.npz \
  --duplicate-pairs data/audit/duplicate_pairs.json \
  --output results/fusion/francesco_lsf.json

# 8) Evaluate detector / full-lsf / selective-lsf / interval-selective-lsf
python scripts/evaluate/evaluate_compliance.py --mode interval-selective-lsf \
  --candidates data/cache/francesco_test_candidates.npz \
  --ground-truth data/processed/construction/francesco/gt_test.json \
  --fusion-model results/fusion/francesco_lsf.json
```

HICO-DET `UPT-R50` and `PViC-R50` adapters (`scripts/evaluate/evaluate_upt.py`, `evaluate_pvic.py`) expect local upstream clones and official checkpoints (see [`docs/reproduction.md`](docs/reproduction.md) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).

</details>

<details>
<summary><strong>Repository Layout</strong></summary>

```text
src/hoi_compliance/       Core library (datasets, detection, relations, fusion, evaluation, selection)
configs/                  YAML configs for datasets, YOLOv8n detection, LSF fusion, and evaluation
scripts/prepare/          Dataset harmonization, YOLO export, duplicate auditing, CLIP & candidate caches
scripts/train/            YOLOv8n training, 5-fold cross-fitted LSF, and CLIP linear probes
scripts/evaluate/         Compliance relation metrics, RTX 3090 latency benchmark, HICO-DET adapters
scripts/analyze/          Low-label target selection and HICO-DET stratified summaries
scripts/figures/          Reproducible figure generator (all 7 paper PDFs + README PNGs)
examples/                 Offline synthetic CPU demo writing a standalone HTML report
tests/                    Unit and synthetic integration tests (35 passing tests)
docs/                     Installation, datasets, methodology, experiments, reproduction, limitations, notes
results/                  Machine-readable JSON & CSV benchmark summaries
paper/                    LaTeX source, vector figures, bibliography, and compiled 17-page paper PDF
assets/                   Editorial illustrations and high-resolution figures for documentation
```

</details>

---

## Limitations

- Public proxy PPE datasets with geometrically derived relation labels are used; results do not establish performance on private operational construction streams or manually verified native HOI annotations.
- LSF's test accuracy gain (`+0.33 pt`) is small with bootstrap CIs crossing zero, and the upper selective cutoff `τ = 0.60` is an exploratory operating point requiring independent validation.
- End-to-end timing covers single-GPU RTX 3090 FP32 batch-1 inference over 84 test images; FP16/TensorRT/batched serving remain untested. Lossless pruning below `0.25` depends on the fixed scoring rule `s ≤ c_det` and `0.25` evaluation threshold.
- Full scope analysis is documented in [`docs/limitations.md`](docs/limitations.md).

## Citation

```bibtex
@techreport{zheng2026hoicompliance,
  title  = {When Is Visual Verification Worth Its Cost? An Empirical Study of PPE Compliance Recognition},
  author = {Zheng, Jianqiu},
  year   = {2026},
  note   = {Technical report / research preprint}
}
```

## Acknowledgements & License

Built upon public research resources including HICO-DET, UPT, PViC, Pocket, DETR, CLIP, YOLOv8 / Ultralytics, and public PPE datasets; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`paper/references.bib`](paper/references.bib). Original code in this repository is released under the **MIT License** ([`LICENSE`](LICENSE)); third-party datasets, pretrained weights, and external libraries retain their respective licenses and are not redistributed.
