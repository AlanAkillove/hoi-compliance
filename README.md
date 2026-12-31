<div align="center">

<img src="assets/figures/hero_banner.png" alt="HOI-Compliance Hero Banner" width="100%"/>

<br/><br/>

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-2C5978?style=flat-square&logo=adobeacrobatreader&logoColor=white)](paper/HOI-Compliance.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-457B9D?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Core Tests](https://github.com/AlanAkillove/hoi-compliance/actions/workflows/tests.yml/badge.svg)](https://github.com/AlanAkillove/hoi-compliance/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-6C7AC9?style=flat-square)](LICENSE)
[![中文文档](https://img.shields.io/badge/语言-简体中文-E07A5F?style=flat-square)](README.zh-CN.md)

<p align="center">
  <a href="#research-questions--core-findings">Core Findings</a> ·
  <a href="#system-architecture">Architecture</a> ·
  <a href="#from-general-hoi-to-ppe-compliance">HICO-DET Diagnostics</a> ·
  <a href="#main-experimental-results">Results</a> ·
  <a href="#deployment-recommendations">Deployment</a> ·
  <a href="#quick-start-cpu-only-no-data-or-weights">Quick Start</a> ·
  <a href="#documentation--reproduction">Reproduction</a> ·
  <a href="README.zh-CN.md">简体中文</a>
</p>

</div>

---

**HOI-Compliance** is a reproducible empirical study connecting **general human–object interaction (HOI) detection** to **industrial personal protective equipment (PPE) compliance recognition**. Starting from official-checkpoint evaluations of two established two-stage HOI baselines (`UPT-R50` and `PViC-R50`) on HICO-DET `test2015`, it constructs a duplicate-audited four-relation PPE benchmark, examines cross-domain detector adaptation under severe violation-class shift, and evaluates **when post-detection CLIP visual verification justifies its runtime cost**.

> **Research Release Scope:** Raw datasets, images, pretrained checkpoints, and upstream third-party repositories are not redistributed. Data preparation and evaluation adapters operate on locally obtained public resources; an offline CPU demo (`examples/demo.py`) exercises core pipeline logic on synthetic in-memory data with zero external assets (no real model inference or dataset evaluation).

---

## Research Questions & Core Findings

| Research Question | Primary Quantitative Finding | Practical Takeaway |
| :--- | :--- | :--- |
| **RQ1 · Bottlenecks under domain shift**<br/>*What drives errors across sites?* | Zero-shot `no_helmet` AP50 drops **−52.1%** (`0.629 → 0.301`) despite stable overall mAP50 (`0.790 → 0.778`); 10% target fine-tuning with 10 frozen layers restores `0.808` mAP50 / `0.634` `no_helmet` AP50. | Prioritize target-domain detector adaptation over heavier pairing heads; upstream box coverage bounds recall. |
| **RQ2 · Marginal value of frozen CLIP**<br/>*Does CLIP beat a tuned detector?* | Cross-fitted dual-probe LSF lifts validation macro F1 by **`+3.59 pt`** (`0.8190 → 0.8549`), but test gain narrows to **`+0.33 pt`** (`0.7358 → 0.7390`, 95% CI spans zero). | Frozen CLIP probes carry strong crop semantics (`0.932` GT Oracle F1), yet unconditional post-hoc verification yields limited test accuracy gain. |
| **RQ3 · Cost-aware visual verification**<br/>*How to cut wasted CLIP encoding?* | Pre-CLIP interval routing (`[0.25, 0.60)`) cuts CLIP-encoded test crops **`474 → 129` (−72.8%)** and RTX 3090 latency vs. Full LSF by **−41.8% mean / −54.2% P99** with no observed macro-F1 loss (`0.7390`). | When visual verification is retained, lower-bound pruning (`c_det < 0.25`) plus empirical bypass (`≥ 0.60`) removes most verification overhead. |

---

## System Architecture

<p align="center">
  <img src="assets/figures/framework.png" alt="HOI-Compliance End-to-End Framework" width="100%"/>
</p>

1. **Geometric Association & Four-Relation Schema:** A five-class YOLOv8n detector predicts `person` boxes and equipment states (`helmet`, `no_helmet`, `vest`, `no_vest`). Equipment boxes attach to the person maximizing lexicographic `(center_inside, overlap_fraction)` (requiring center-inside or overlap `≥ 0.3`), forming head (`wear_helmet` / `not_wear_helmet`) and torso (`wear_vest` / `not_wear_vest`) relations. Negative classes mark **visibly uncovered regions**; missing detections are never auto-labeled as violations.
2. **Duplicate-Grouped Cross-Fitted LSF:** Dual L2-regularized CLIP ViT-B/32 crop probes (GT-crop and detected-crop) are cross-fitted over 5 image/near-duplicate-isolated folds (`64-bit dHash` + thumbnail correlation) so group-wise logistic fusion trains strictly on out-of-fold probabilities, removing probe optimism (`99.3% → 97.1%` OOF) and serializing cleanly to JSON (no pickle).
3. **Score-Bound Pre-CLIP Interval Routing:** Routing runs **before** cropping or CLIP encoding. Under $s = c_{\mathrm{det}}\cdot\max(h_g, 1 - h_g) \le c_{\mathrm{det}}$ and relation threshold $\delta = 0.25$, pruning $c_{\mathrm{det}} < 0.25$ is **provably safe**; candidates in $[0.25, 0.60)$ undergo visual verification, while high-confidence bypass ($c_{\mathrm{det}} \ge 0.60$) is an **empirical** choice without a universal lossless guarantee.

<p align="center">
  <img src="assets/figures/lsf_pipeline.png" alt="Learned State Fusion, 5-Fold Cross-Fitting Matrix, and Score-Bound Routing" width="100%"/>
</p>

---

## From General HOI to PPE Compliance

Before designing industrial compliance modules, we evaluated official checkpoints of two representative two-stage HOI detectors (**UPT-R50** and **PViC-R50**) on **HICO-DET `test2015`** (9,546 valid images, 33,405 GT pairs, 600 classes, 11-point AP; evaluation reproduction, not training from scratch) and ran stratified diagnostics across object scale, person occlusion, crowd density, false-positive causes, and detection score priors:

<p align="center">
  <img src="assets/figures/hicodet_diagnostics.png" alt="HICO-DET Benchmark Reproduction and Stratified Stress Diagnostics" width="100%"/>
</p>

| Model | Full mAP (%) | Rare mAP (%) | Non-Rare mAP (%) | Ref. Paper (Full / Rare / Non-Rare) | High-Conf. FP: Class Confusion | Classes AP < 0.1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **UPT-R50** (official ckpt) | 31.78 | 26.24 | 33.44 | 31.66 / 25.94 / 33.36 | 56.7% | 98 / 600 |
| **PViC-R50** (official ckpt) | **34.84** | **32.63** | **35.50** | 34.69 / 32.14 / 35.45 | 54.1% | 85 / 600 |

- **Small-object & occlusion fragility:** GT-pair recall@0.5 drops nearly 9× from large objects (`0.343 / 0.384`) to small objects (`0.043 / 0.047`)—the scale regime of distant hard hats—and declines under person occlusion (`0.316 → 0.220` on UPT) and multi-person crowds (`mAP50 0.385 → 0.293`).
- **Detector prior coupling:** Removing UPT's detection confidence prior (`p = 0`) collapses mAP from `31.78` to `6.78`, motivating our focus on domain-adapted detection plus selective verification rather than relying on off-the-shelf general HOI models without direct industrial re-training.

---

## Main Experimental Results

### 1. Cross-Domain Adaptation & Error Decomposition (Francesco → Vincent)

<p align="center">
  <img src="assets/figures/cross_domain_adaptation.png" alt="Cross-Domain Detection Shift and RQ1 Error Decomposition" width="100%"/>
</p>

| Adaptation Setting (Vincent Test, YOLOv8n `640×640`) | mAP50 | mAP50–95 | `no_helmet` AP50 | Clean-Test mAP50 |
| :--- | :---: | :---: | :---: | :---: |
| Francesco source baseline (in-domain ref.) | 0.790 | 0.426 | 0.629 | 0.789 |
| Vincent zero-shot transfer | 0.778 | 0.471 | **0.301** | 0.814 |
| +10% target, COCO-initialized FT | 0.722 | 0.345 | **0.650** | 0.751 |
| +10% target, full fine-tuning | 0.786 | 0.393 | 0.528 | 0.821 |
| **+10% target, frozen first 10 layers** | **0.808** | 0.413 | 0.634 | **0.842** |
| +25% target, frozen first 10 layers | 0.800 | 0.413 | 0.556 | 0.819 |
| Full target, frozen first 10 layers | 0.879 | **0.494** | 0.856 | 0.878 |
| **Full target, full fine-tuning** | **0.887** | 0.490 | **0.886** | **0.880** |

- **10% budget trade-off:** Freezing the first 10 layers achieves the highest 10% overall `mAP50` (`0.808`, clean `0.842`) with strong `no_helmet` recovery (`0.634`), whereas COCO-initialized 10% fine-tuning reaches slightly higher `no_helmet AP50` (`0.650`) at substantially lower overall `mAP50` (`0.722`).
- **Error decomposition:** On Francesco test, equipment misses (`6.8%`) and state confusion (`3.2%`) exceed pairing errors (`0.8%`). Because ground-truth relation pairs in the PPE datasets are derived from boxes using the same geometric rule as inference, low observed pairing error reflects this protocol rather than proving real-world crowd association is solved.

### 2. Selective Verification Curves & Threshold Provenance

<p align="center">
  <img src="assets/figures/selective_threshold_sweep.png" alt="Selective Threshold Sweep and 20-Seed Random Controls" width="100%"/>
</p>

| Operating Point | Selection Provenance | Valid Macro F1 | Test Macro F1 | Test Encoded Crops |
| :--- | :--- | :---: | :---: | :---: |
| Detector (`δ = 0.25`) | Default threshold | 0.8190 | 0.7358 | 0.0% (0/474) |
| Detector (`δ = 0.30`) | Validation-selected | 0.8280 | 0.7202 | 0.0% (0/474) |
| Detector (`δ = 0.20`) | Test-swept control (non-deployable baseline) | 0.8161 | 0.7384 | 0.0% (0/474) |
| Selective (`c_det < 0.40`) | Validation-selected min. τ | 0.8549 | 0.7299 | 24.5% (116/474) |
| Selective (`c_det < 0.60`) | Exploratory (test-informed) | 0.8549 | 0.7390 | 42.6% (202/474) |
| **Interval (`[0.25, 0.60)`)** | **Provable lower + exploratory τ** | **0.8549** | **0.7390** | **27.2% (129/474)** |

- **Threshold sensitivity:** Validation preserves full-LSF macro F1 (`0.8549`) down to `τ = 0.40` (`18.4%` encoded crops), whereas test dips at `0.40/0.50` before recovering at `τ = 0.60`. Because `τ = 0.60` was informed by test sweeps, independent validation is required before site deployment.
- **Cross-domain retention (Vincent test):** Source-domain full, selective (`c < 0.60`), and interval (`[0.25, 0.60)`) LSF preserve the same measured aggregate metrics (`0.7159` macro / `0.8076` micro / `0.3810` NWH F1) while reducing CLIP-encoded candidate crops from `492 → 241 (49.0%) → 163 (33.1%)` (`78` pruned).

### 3. End-to-End RTX 3090 Latency, Memory & Uncertainty

Measured on one NVIDIA RTX 3090 (FP32, batch size 1, 84 Francesco test images, 1 warm-up + 8 repeats = 672 samples, per-image CUDA synchronization covering decode through post-processing; all selected valid crops per image are batched into one per-image CLIP forward pass):

| Inference Mode | Macro F1 | Mean (ms) | Median (ms) | P95 (ms) | P99 Tail (ms) | FPS | Peak VRAM | CLIP-Encoded Crops |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Detector only (YOLOv8n) | 0.7358 | 8.65 | 8.59 | 9.24 | 10.38 | 115.6 | 33.7 MB | 0 / 474 (0.0%) |
| Full LSF (verify all) | 0.7390 | 36.13 | 32.30 | 55.42 | 122.37 | 27.7 | 720.1 MB | 474 / 474 (100.0%) |
| Selective LSF (`c < 0.60`) | 0.7390 | 24.42 | 24.76 | 43.22 | 87.66 | 41.0 | 687.6 MB | 202 / 474 (42.6%) |
| **Interval LSF (`[0.25, 0.60)`)** | **0.7390** | **21.03** | **24.05** | **38.71** | **56.07** | **47.5** | **657.8 MB** | **129 / 474 (27.2%)** |

> Relative to **Full LSF**, interval verification reduces mean latency by **−41.8%**, P95 by **−30.1%**, 99th-percentile (P99) tail latency by **−54.2%**, and CLIP-encoded candidate crops by **−72.8%** (`1.72×` throughput) with no observed macro-F1 degradation (candidate-level audit confirms **0 label differences** across all 393 active test predictions above `δ = 0.25`). Relative to **Detector Only** (`8.65 ms`), full / selective / interval LSF add `+317.7% / +182.2% / +143.1%` mean latency. In a supplementary FP16 run ([`docs/gpu_supplement_results.md`](docs/gpu_supplement_results.md)), half precision halves peak VRAM (`657.8 → 354.9 MB` for Interval LSF) with identical accuracy and near-parity batch-1 latency.

<p align="center">
  <img src="assets/figures/accuracy_latency.png" alt="Bootstrap Accuracy Uncertainty and End-to-End GPU Latency" width="100%"/>
</p>

### 4. Illustrative Operating Regimes & Boundary Results

<p align="center">
  <img src="assets/figures/qualitative_cases.png" alt="Illustrative Synthesized Operating Regimes of Detector, Full LSF, and Interval LSF" width="100%"/>
</p>

*Figure above shows synthesized explanatory examples illustrating the three aggregate regimes (not raw dataset photographs or real model outputs).*

- **Test accuracy uncertainty:** Paired image-cluster bootstrap 95% CIs for LSF minus detector span zero for macro F1 (`+0.33 pt`, `[−2.15, +2.66]`), micro F1 (`+0.05 pt`, `[−1.14, +1.17]`), and `not_wear_helmet` F1 (`+1.88 pt`, `[−6.41, +9.89]`). Without cross-fitting, naive dual fusion drops to `0.7318` test macro F1 (`0.8547` valid).
- **Target calibration limits:** 10% target calibration lifts Vincent test macro F1 slightly (`0.7156 → 0.7220 ± 0.0022`) without recovering `not_wear_helmet` F1 (`0.398` vs. detector `0.407`).
- **Low-label sample selection:** Unlabeled uncertainty, relation anomaly, and YOLO–CLIP disagreement enrich source-model errors (`23.5% / 13.3% / 14.7%` at top 10%), yet no deterministic strategy consistently beats 5-seed random sampling on overall mAP50 and macro F1 under 10% image or equal-box budgets.
- **Additional ablations:** Context refinement on frozen UPT-R50, local person-crop re-detection / tiling, dynamic probe gating, and historical pre-fix protocol records are documented in [`docs/research_notes.md`](docs/research_notes.md).

---

## Deployment Recommendations

Current measurements do **not** establish a universal deployment advantage for LSF across all operating conditions. Choose the configuration matching your primary bottleneck:

| Scenario / Constraint | Recommended Configuration | Evidence Basis |
| :--- | :--- | :--- |
| **Latency-critical edge / high-FPS streams** | **Detector Only** (`YOLOv8n`) | Fastest (`8.65 ms` mean, `10.38 ms` P99, `115.6 FPS`, `33.7 MB` VRAM) with test macro F1 within bootstrap noise of LSF. |
| **Cross-domain site transfer** | **Target-domain detector adaptation** (`Frozen-10` or full FT) | Directly recovers collapsed `no_helmet` AP50 (`0.301 → 0.634` at 10% labels; `0.886` at full labels), which post-hoc CLIP cannot recover. |
| **Visual verification retained (borderline review / auditability)** | **Interval LSF** (`[0.25, 0.60)`) | Preserves Full LSF's `0.7390` test macro F1 while cutting mean latency **−41.8%** (`21.03 ms`), P99 **−54.2%**, and encoded crops **−72.8%**. |
| **Missed or occluded equipment boxes** | **Improve upstream detector coverage** | Post-detection verification cannot recover candidates that never enter the proposal set (`6.8%` missed-box recall ceiling). |
| **Benchmarking / upper-bound verification study** | **Full LSF** (`36.13 ms`, `100%` crops) | Reference configuration for evaluating probe quality and routing savings. |

---

## Quick Start (CPU Only, No Data or Weights)

Verify the core library, run the CPU unit test suite, and generate a self-contained offline synthetic HTML report (no external datasets, no pretrained weights, no GPU):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
python -m unittest discover -s tests -v
python examples/demo.py
```

`examples/demo.py` runs an explicitly synthetic offline demonstration on in-memory mock data and writes `demo_output/` (`report.html`, `metrics.json`, `predictions.json`, `figures/{pipeline.svg, metrics.svg}`). It exercises core pipeline logic and serialization but does **not** perform real model inference or real-dataset evaluation.

To install optional vision/analysis dependencies or regenerate all paper/README figures from `results/*.json`:

```bash
pip install -e ".[vision,analysis]"
python scripts/figures/generate_all.py   # [CPU] regenerates all paper PDFs + README PNGs
```

> **Tested environment:** Python 3.10–3.12 (core CPU suite); GPU experiments used Python 3.10, PyTorch 2.6.0+cu124, torchvision 0.21.0, `ultralytics` 8.4.264, `transformers` 4.57.1. Ultralytics is an optional external AGPL-3.0 dependency and is not redistributed here (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).

---

## Documentation & Reproduction

| Resource | Description |
| :--- | :--- |
| **[Paper PDF](paper/HOI-Compliance.pdf)** ([LaTeX source](paper/main.tex)) | Full 19-page paper with HICO-DET diagnostics, cross-domain studies, threshold analysis, and appendix |
| **[Methodology](docs/methodology.md)** | Geometric pairing rules, 13-d LSF features, 5-fold cross-fitting, and interval score-bound derivation |
| **[Experiments](docs/experiments.md)** & **[Results](results/)** | Machine-readable JSON/CSV tables across all benchmarks and ablations |
| **[GPU Supplementary Results](docs/gpu_supplement_results.md)** | Candidate-level agreement, FP32 vs. FP16 latency/VRAM, threshold sweeps, and anonymized real-case geometry |
| **[Datasets](docs/datasets.md)** & **[Reproduction](docs/reproduction.md)** | Public dataset schemas, duplicate audit protocol, and full CLI commands |
| **[Limitations](docs/limitations.md)** & **[Research Notes](docs/research_notes.md)** | Scope boundaries and archive of exploratory studies |

<details>
<summary><strong>Full Data Preparation, Training & Evaluation Pipeline Commands</strong></summary>

Obtain public PPE datasets from their upstream providers and review their licenses (see [`docs/datasets.md`](docs/datasets.md)). Steps tagged `[GPU / Vision]` require `pip install -e ".[vision,analysis]"`, locally obtained datasets, and pretrained weights.

```bash
# 1) [CPU + local raw data] Canonical annotations & derived 4-relation pairs
python scripts/prepare/prepare_construction_data.py \
  --source francesco --raw-dir data/raw/construction/francesco \
  --output-dir data/processed/construction

# 2) [CPU + processed data] Export YOLO 5-class dataset
python scripts/prepare/export_yolo_dataset.py \
  --processed-dir data/processed/construction/francesco \
  --variant five_class --out-dir data/processed/yolo/francesco_five_class

# 3) [CPU + local raw data] Near-duplicate audit pairs (required for duplicate-grouped cross-fitting)
python scripts/prepare/build_duplicate_pairs.py \
  --image-dirs data/raw/construction/francesco \
  --output data/audit/duplicate_pairs.json

# 4) [GPU / Vision] Train five-class YOLOv8n detector (produces weights/last.pt)
python scripts/train/train_yolo.py \
  --data data/processed/yolo/francesco_five_class/data.yaml \
  --output-dir results/detection_runs --name francesco_five_class \
  --epochs 40 --imgsz 640 --batch 16 --seed 0 --eval-split test

# 5) [CPU + processed data] Ground-truth JSON aligned to evaluation image order
python scripts/prepare/export_ground_truth.py \
  --processed-dir data/processed/construction/francesco --split test \
  --output data/processed/construction/francesco/gt_test.json

# 6) [GPU / Vision] Frozen CLIP ViT-B/32 crop embeddings
python scripts/prepare/extract_clip_features.py \
  --processed-dir data/processed/construction/francesco --splits train valid test \
  --output data/cache/francesco_clip_features.npz

# 7) [GPU / Vision] Chunked candidate caches (train, valid & test)
for SPLIT in train valid test; do
  python scripts/prepare/build_candidate_cache.py \
    --processed-dir data/processed/construction/francesco --split "$SPLIT" \
    --yolo-model results/detection_runs/francesco_five_class/weights/last.pt \
    --output "data/cache/francesco_${SPLIT}_candidates.npz"
done

# 8) [CPU + caches] Fit 5-fold cross-fitted LSF model (JSON)
python scripts/train/fit_fusion_model.py \
  --candidate-cache data/cache/francesco_train_candidates.npz \
  --gt-probe-cache data/cache/francesco_clip_features.npz \
  --duplicate-pairs data/audit/duplicate_pairs.json \
  --output results/fusion/francesco_lsf.json

# 9) [CPU + caches] Evaluate & optionally export per-image predictions (--prediction-output)
python scripts/evaluate/evaluate_compliance.py --mode interval-selective-lsf \
  --candidates data/cache/francesco_test_candidates.npz \
  --ground-truth data/processed/construction/francesco/gt_test.json \
  --fusion-model results/fusion/francesco_lsf.json \
  --prediction-output results/eval/interval_predictions.json
```

See [`docs/reproduction.md`](docs/reproduction.md) for RTX 3090 latency benchmarking (`scripts/evaluate/benchmark_inference.py`), target-domain fine-tuning (`--freeze 10`), and HICO-DET `UPT-R50` / `PViC-R50` official-checkpoint evaluation adapters (`scripts/evaluate/evaluate_upt.py`, `evaluate_pvic.py`).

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
tests/                    CPU unit, boundary-condition, and synthetic integration tests
docs/                     Installation, datasets, methodology, experiments, reproduction, limitations, notes
results/                  Machine-readable JSON & CSV benchmark summaries
paper/                    LaTeX source, vector figures, bibliography, and compiled 19-page paper PDF
assets/                   Editorial illustrations and high-resolution figures for documentation
```

</details>

---

## Limitations

- Public proxy PPE datasets with geometrically derived relation labels are used; label generation and inference share the same geometric association rule, and results do not establish performance on private operational construction streams or manually verified native HOI annotations.
- LSF's test accuracy gain (`+0.33 pt`) is small with bootstrap CIs crossing zero, and the upper selective cutoff `τ = 0.60` is an exploratory operating point informed by test sweeps that requires independent validation.
- End-to-end timing covers single-GPU RTX 3090 batch-1 inference over 84 test images (FP32 primary benchmark; supplementary FP16 halves peak VRAM at near-parity batch-1 latency); TensorRT/ONNX and multi-image batching remain untested. Provably safe pruning below `0.25` depends on the fixed scoring rule `s ≤ c_det` and `0.25` evaluation threshold, whereas high-confidence bypass (`≥ 0.60`) is empirical.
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
