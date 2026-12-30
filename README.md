# HOI-Compliance

**When Is Visual Verification Worth Its Cost? An Empirical Study of PPE Compliance Recognition**

[中文说明](README.zh-CN.md) · [Paper PDF](paper/HOI-Compliance.pdf) · [Documentation](docs/) · [License](LICENSE)

Efficient recognition of human–equipment compliance relations in construction environments.
A research framework for PPE compliance detection, cross-domain adaptation, relation-level evaluation,
and cost-aware selective visual verification.

| 4 | 72.8% | 41.8% |
|---|---|---|
| Compliance relations | Fewer CLIP candidate encodings than full LSF (129/474) | Lower mean end-to-end latency than full LSF (interval policy) |

![Learned State Fusion and selective verification](assets/figures/lsf_pipeline.png)

This repository is a research release. Datasets, images, pretrained weights, and third-party source
trees are not redistributed; preparation scripts and adapters expect locally obtained public resources.

## Three core findings

1. **Cross-domain PPE compliance detection is bottlenecked by state/box errors and target-domain
   violation classes.** A five-class YOLOv8n source detector reaches 0.778 mAP50 on the target PPE
   dataset but only 0.301 `no_helmet` AP50; frozen-10 fine-tuning with 10% target data raises
   `no_helmet` AP50 to 0.634 and mAP50 to 0.808, while full target fine-tuning reaches 0.887 / 0.886.
2. **Frozen CLIP crop probes carry useful state information, but gains over a detector threshold
   baseline are small.** A cross-fitted dual-probe Learned State Fusion (LSF) post-processor improves
   Francesco validation relation macro F1 from 0.8190 to 0.8549 and test from 0.7358 to 0.7390
   (+0.32 pt; paired bootstrap 95% CI [−0.0215, 0.0266], not statistically conclusive). A detector
   threshold of 0.20 reaches 0.7384 on test, close to full LSF.
3. **Selective visual verification is the clearest cost benefit.** Verifying only candidates with
   detector confidence in `[0.25, 0.6)` and discarding candidates below 0.25 (which can never pass the
   0.25 relation threshold because fused scores satisfy `s <= c_det`) reduces CLIP candidate calls
   from 474 to 129 (27.2%) while preserving full-LSF macro F1 0.7390; measured mean end-to-end latency
   drops from 36.13 ms (full LSF) to 21.03 ms (41.8%) on one RTX 3090.

## Quick start (CPU, no data or weights)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
python -m unittest discover -s tests -v
python examples/demo.py
```

`examples/demo.py` is an explicitly **synthetic/mock** demonstration. It runs in a few seconds on CPU
and writes an offline report under `demo_output/`:

```text
demo_output/
├── report.html
├── predictions.json
├── metrics.json
└── figures/{pipeline.svg, metrics.svg}
```

No dataset, checkpoint, or GPU is required for the demo and core tests. Install the optional vision
stack for YOLO/CLIP scripts:

```bash
pip install -e ".[vision,analysis]"
```

Verified environment for reported experiments: Python 3.10, PyTorch 2.6.0+cu124, torchvision 0.21.0,
ultralytics 8.4.264, transformers 4.57.1. Ultralytics is an optional external dependency under
AGPL-3.0 and is not redistributed here; see `THIRD_PARTY_NOTICES.md`.

## Method at a glance

### Compliance relation benchmark

Each equipment box is associated with the person whose box contains its center, otherwise the person
with the largest equipment-box overlap fraction (at least 0.3). Four compliance relations are grouped
into head (`wear_helmet`, `not_wear_helmet`) and torso (`wear_vest`, `not_wear_vest`) states.
`no_helmet`/`no_vest` annotate visibly uncovered head/torso regions in the source datasets; absence of
a detection is **not** treated as a violation. Relation labels are derived from existing region
annotations and geometry rather than manually verified native HOI annotations.

Predictions match ground-truth pairs when person and equipment IoU are both at least 0.5; matching is
greedy by score within each state group. Clean-test subsets remove near-duplicate test images, and
confidence intervals use image-level cluster bootstrap.

### Learned State Fusion (LSF)

A frozen five-class YOLOv8n detector produces candidates; a frozen CLIP ViT-B/32 encoder embeds padded
equipment crops. Each candidate has a 13-d feature vector: signed detector confidence, confidence
magnitude, two binary probe probabilities and margins (GT-crop probe and detected-crop probe), and
seven relative geometry features. Separate logistic fusion models are fitted for head and torso.
Probes are cross-fitted over five image/near-duplicate-grouped folds; the fusion model trains on
out-of-fold probe probabilities, while deployed probes are refit on all training folds. Missing or
invalid crops fall back to probability 0.5. Models serialize to JSON (no pickle).

### Selective and interval visual verification

Full LSF verifies every candidate. The empirical selective policy verifies candidates with detector
confidence below `0.6` and keeps confident detector predictions. Because the fused score is
`s = c_det * max(p, 1-p) <= c_det`, candidates with `c_det < 0.25` can never pass the 0.25 relation
threshold regardless of CLIP output. The **interval policy** therefore discards `c_det < 0.25`,
verifies `0.25 <= c_det < 0.6`, and keeps direct predictions for `c_det >= 0.6`.

The upper threshold `0.6` is an exploratory operating point, not selected solely on validation:
validation preserves accuracy down to `0.4` (18.4% calls), whereas test retained accuracy only from
`0.6`; test was consulted during method exploration, so independent validation is required.

## Main results

### End-to-end performance (RTX 3090, fp32, batch size 1, 84 test images)

| Mode | Macro F1 | Mean latency | P95 latency | FPS | Peak GPU memory (allocated) |
|---|---:|---:|---:|---:|---:|
| Detector only | 0.7358 | 8.65 ms | 9.24 ms | 115.6 | 33.7 MB |
| Full LSF | 0.7390 | 36.13 ms | 55.42 ms | 27.7 | 720.1 MB |
| Selective LSF (c < 0.6) | 0.7390 | 24.42 ms | 43.22 ms | 41.0 | 687.6 MB |
| Interval selective LSF ([0.25, 0.6)) | 0.7390 | 21.03 ms | 38.71 ms | 47.5 | 657.8 MB |

- Selective LSF calls CLIP for 202/474 candidates (42.6%; 57.4% fewer than full LSF) and reduces mean
  latency by 32.4% relative to full LSF (P95 −22.0%).
- Interval selective LSF calls CLIP for 129/474 candidates (27.2%; 72.8% fewer than full LSF, 36.1%
  fewer than selective), discards 73 candidates below the score threshold, preserves macro F1 0.7390,
  and reduces mean latency by 41.8% relative to full LSF (P95 −30.1%; 13.9% below selective LSF).
- Latency reductions are relative to **full LSF**, not to the detector-only model. Relative to the
  detector (8.65 ms), full/selective/interval LSF add 317.7% / 182.2% / 143.1% mean latency.
- Benchmark scope includes image decoding, YOLO preprocessing/inference/NMS, parsing, geometry,
  cropping, CLIP preprocessing/H2D/forward/CPU transfer, probe/fusion computation, and post-processing
  (`scripts/evaluate/benchmark_inference.py`).

![Accuracy and latency comparison](assets/figures/accuracy_latency.png)

### Cross-domain detection and relation recognition

![Cross-domain adaptation](assets/figures/cross_domain_adaptation.png)

| Setting (Vincent test) | mAP50 | `no_helmet` AP50 |
|---|---:|---:|
| Source model zero-shot | 0.778 | 0.301 |
| +10% target, full fine-tuning | 0.786 | 0.528 |
| +10% target, frozen first 10 layers | 0.808 | 0.634 |
| +25% target, frozen first 10 layers | 0.800 | 0.556 |
| Full target fine-tuning | 0.887 | 0.886 |
| Full target, frozen first 10 layers | 0.879 | 0.856 |

Relation-level results (threshold 0.25): Francesco test direct detector macro/micro/`not_wear_helmet`
F1 = 0.736 / 0.802 / 0.615; full target fine-tuned direct detector on Vincent = 0.826 / 0.842 / 0.811.
LSF test macro F1 = 0.7390 (detector 0.7358); clean test 0.7405 vs 0.7372. On Vincent test the
source-domain LSF policy preserves full-LSF macro F1 0.7159 at 241/492 call (selective) and 163/492
call (interval) budgets. Random verification at the same call budget performs worse on validation and
slightly worse on test (see `docs/experiments.md`).

### Negative / boundary results

- LSF test accuracy gain is small and not statistically conclusive; class-only correction gives test
  macro F1 0.7371 while full fusion gives 0.7390, and a direct threshold of 0.20 gives 0.7384.
- Cross-domain target calibration improves Vincent test macro F1 from 0.7156 to 0.7220 but does not
  recover `not_wear_helmet` F1.
- Low-label target-domain sample selection enriches source-model errors (top-10% uncertainty/anomaly/
  disagreement capture 23.5%/13.3%/14.7% of errors), but no strategy consistently beats random
  sampling under 10% image or equal-box annotation budgets.
- Local re-detection, context refinement, dynamic probe gating, and other exploratory studies are
  summarized in `docs/research_notes.md`.

## Repository structure

```text
src/hoi_compliance/       Core library (datasets, detection, relations, fusion, evaluation, selection)
configs/                  Dataset, detection, fusion, and evaluation config examples
scripts/prepare/          Dataset conversion, YOLO export, CLIP features, candidate cache, duplicate list, GT export
scripts/train/            YOLO training, LSF fitting, crop-probe training
scripts/evaluate/         Compliance evaluation, latency benchmark, relation probe, HICO-DET adapters
scripts/analyze/          Target selection and HICO-DET summary utilities
examples/                 Synthetic CPU demo (writes offline HTML report) and schema examples
tests/                    Unit and synthetic integration tests (32 tests)
docs/                     Installation, datasets, methodology, experiments, reproduction, limitations, research notes
results/                  Clean machine-readable result summaries and tables
paper/                    LaTeX source, figures, and compiled technical paper PDF
assets/                   Generated figures used by README/paper
```

## Setup and data preparation

Datasets, images, annotations, and weights are not included; obtain them from their original providers
and review their licenses. See `docs/datasets.md` for sources and schema. Typical commands:

```bash
# 1) canonical annotations and relation pairs
python scripts/prepare/prepare_construction_data.py \
  --source francesco --raw-dir data/raw/construction/francesco \
  --output-dir data/processed/construction

# 2) YOLO export
python scripts/prepare/export_yolo_dataset.py \
  --processed-dir data/processed/construction/francesco \
  --variant five_class --out-dir data/processed/yolo/francesco_five_class

# 3) near-duplicate pairs (required for group-aware cross-fitting)
python scripts/prepare/build_duplicate_pairs.py \
  --image-dirs data/raw/construction/francesco \
  --output data/audit/duplicate_pairs.json

# 4) GT JSON aligned to evaluation image order
python scripts/prepare/export_ground_truth.py \
  --processed-dir data/processed/construction/francesco --split test \
  --output data/processed/construction/francesco/gt_test.json

# 5) CLIP crop features
python scripts/prepare/extract_clip_features.py \
  --processed-dir data/processed/construction/francesco --splits train valid test \
  --output data/cache/francesco_clip_features.npz

# 6) candidate cache (chunked image reading)
python scripts/prepare/build_candidate_cache.py \
  --processed-dir data/processed/construction/francesco --split train \
  --yolo-model results/detection_runs/francesco_five_class/weights/last.pt \
  --output data/cache/francesco_train_candidates.npz
python scripts/prepare/build_candidate_cache.py \
  --processed-dir data/processed/construction/francesco --split test \
  --yolo-model results/detection_runs/francesco_five_class/weights/last.pt \
  --output data/cache/francesco_test_candidates.npz

# 7) cross-fitted LSF artifact (--duplicate-pairs required)
python scripts/train/fit_fusion_model.py \
  --candidate-cache data/cache/francesco_train_candidates.npz \
  --gt-probe-cache data/cache/francesco_clip_features.npz \
  --duplicate-pairs data/audit/duplicate_pairs.json \
  --output results/fusion/francesco_lsf.json

# 8) evaluate any of the four inference modes
python scripts/evaluate/evaluate_compliance.py --mode interval-selective-lsf \
  --candidates data/cache/francesco_test_candidates.npz \
  --ground-truth data/processed/construction/francesco/gt_test.json \
  --fusion-model results/fusion/francesco_lsf.json
```

Exact commands, input formats, and verification details are in `docs/reproduction.md`. HICO-DET
UPT-R50/PViC-R50 adapters require local upstream clones and checkpoints (see `THIRD_PARTY_NOTICES.md`).

## Paper and documentation

- Paper: [paper/HOI-Compliance.pdf](paper/HOI-Compliance.pdf), LaTeX source `paper/main.tex`,
  bibliography `paper/references.bib`.
- Documentation: [installation](docs/installation.md), [datasets](docs/datasets.md),
  [methodology](docs/methodology.md), [experiments](docs/experiments.md),
  [reproduction](docs/reproduction.md), [limitations](docs/limitations.md),
  [research notes](docs/research_notes.md).
- Machine-readable verified results: `results/benchmarks/`, `results/ablations/`,
  `results/efficiency/`, `results/tables/main_results.csv`.

## Limitations

- Results use public proxy datasets; they do not establish performance on real construction sites or
  private operational data. Relation labels are derived from box annotations and geometry.
- LSF accuracy gain is modest and not statistically conclusive; threshold 0.6 was chosen during
  exploratory analysis with test inspection and needs independent validation.
- Latency was measured on one RTX 3090, fp32, batch 1, 84 images; batched/other hardware behavior is
  untested. Interval discarding is valid for the fixed scoring rule and 0.25 relation threshold.
- Cross-domain calibration does not recover `not_wear_helmet`; low-label sample selection did not beat
  random overall. Open-vocabulary experiments are crop-level only.
- Full details in `docs/limitations.md`.

## Citation

```bibtex
@techreport{zheng2026hoicompliance,
  title  = {When Is Visual Verification Worth Its Cost? An Empirical Study of PPE Compliance Recognition},
  author = {Zheng, Jianqiu},
  year   = {2026},
  note   = {Technical report / research preprint}
}
```

## Acknowledgements and license

Built on public resources including HICO-DET, UPT, PViC, Pocket, DETR, CLIP, YOLO / Ultralytics, and
public PPE datasets; see `THIRD_PARTY_NOTICES.md` and `paper/references.bib`. Original code is released
under the MIT License (`LICENSE`); third-party datasets, weights, and libraries retain their own terms
and are not redistributed.
