# Experiments and Verified Results

All numbers in this document and in `results/` were checked against the original experiment JSON
files and updated post-fix runs (see `docs/reproduction.md`). Machine-readable summaries live in
`results/benchmarks/`, `results/ablations/`, and `results/efficiency/`.

## 1. Experimental setup

- **HICO-DET**: test2015 (9,546 valid images; 33,405 ground-truth relation pairs; 600 interaction
  classes; 138 rare classes). Official UPT-R50 and PViC-R50 checkpoints evaluated with upstream code
  and 11-point AP matching (`BoxPairAssociation(min_iou=0.5)`).
- **Construction compliance data**: Francesco (1,206 images) as source, Vincent (3,712 images) as
  cross-domain target, and Hiennguyen (9,004/2,217 images) for crop-level open-vocabulary PPE.
  Relation metrics use images with derived pairs (84 Francesco test images / 370 pairs; 97 Vincent
  test images / 381 pairs).
- **Detector**: YOLOv8n, input 640×640. Francesco baseline: 40 epochs, batch 16, seed 0. Target
  fine-tuning varies target fraction (10%/25%/100%), freeze (none vs first 10 layers), and epochs
  (10 vs 20), initialized from the Francesco detector.
- **Relation evaluation**: four relations, person and equipment IoU ≥ 0.5, score threshold 0.25,
  greedy matching by score within head/torso groups. Pair-level macro/micro F1 and paired image-level
  bootstrap 95% CIs (B=2,000, seed 7).

## 2. HICO-DET reproduction and diagnostics

### 2.1 Reproduction

| Model | Full mAP | Rare mAP | Non-Rare mAP | Reference (paper) |
|---|---:|---:|---:|---|
| UPT-R50 | 31.78 | 26.24 | 33.44 | 31.66 / 25.94 / 33.36 |
| PViC-R50 | 34.84 | 32.63 | 35.50 | 34.69 / 32.14 / 35.45 |

### 2.2 High-confidence error breakdown and class statistics

| Model | Predictions | TP @0.5 | FP @0.5 | FP class confusion | FP localization/pairing | Median class AP | Classes AP<0.1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| UPT-R50 | 4,444,070 | 9,522 | 3,773 | 2,138 (56.7%) | 1,635 (43.3%) | 0.295 | 98 |
| PViC-R50 | 8,067,271 | 10,641 | 4,589 | 2,482 (54.1%) | 2,107 (45.9%) | 0.332 | 85 |

PViC improves 388 classes and degrades 210, with mean AP gain +0.031 overall, +0.064 rare, +0.021
non-rare. GT-pair recall@0.5 (UPT / PViC): small object 0.043 / 0.047 vs large object 0.343 / 0.384;
person occluded 0.220 / 0.249 vs not occluded 0.316 / 0.352; crowd-image mAP50 0.293 / 0.306 vs
single-person 0.385 / 0.415. Score-prior exponent sweep (UPT): mAP 0.068, 0.273, 0.306, 0.313, 0.317,
0.318, 0.317 for p = 0, 0.5, 1, 1.5, 2, 2.8, 3.5.

## 3. Construction detection and cross-domain transfer

### 3.1 Five-class detector

| Setting | mAP50 | mAP50–95 | `no_helmet` AP50 |
|---|---:|---:|---:|
| Francesco baseline | 0.790 | 0.426 | 0.629 |
| Vincent zero-shot | 0.778 | 0.471 | 0.301 |
| +10% target, full fine-tune | 0.786 | 0.393 | 0.528 |
| +10% target, frozen first 10 layers | 0.808 | 0.413 | 0.634 |
| +25% target, full fine-tune | 0.792 | 0.431 | 0.548 |
| +25% target, frozen first 10 layers | 0.800 | 0.413 | 0.556 |
| Vincent full target, full fine-tune | 0.887 | 0.490 | 0.886 |
| Vincent full target, frozen first 10 layers | 0.879 | 0.494 | 0.856 |
| Vincent +10% target, COCO-initialized | 0.722 | 0.345 | 0.650 |

Clean-test snapshot (85 Francesco / 83 Vincent images) mAP50: 0.789 Francesco baseline; 0.814
zero-shot; 0.821/0.842 for 10% full/frozen; 0.880/0.878 for full/frozen. Paired clean bootstrap
(approximate mAP): full − zero-shot +0.065 [0.009, 0.102]; frozen-10 − zero-shot +0.055
[−0.009, 0.093]; frozen-10 − full −0.009 [−0.045, 0.008].

### 3.2 Three-region detector

Clean-test mAP50: Francesco three-region baseline 0.851 (five-class 0.789); Vincent three-region
zero-shot 0.921 / full fine-tuning 0.919. Three-region detection improves person/head/torso boxes but
does not encode wearing state; end-to-end relation performance is evaluated in Section 4.

## 4. Relation recognition and CLIP crop probes

### 4.1 End-to-end relation evaluation (threshold 0.25)

Format: macro F1 / micro F1 / `not_wear_helmet` F1.

| Dataset (split) | Direct five-class | Three-region + CLIP head |
|---|---|---|
| Francesco test | **0.736 / 0.802 / 0.615** | 0.679 / 0.776 / 0.462 |
| Vincent test (zero-shot detector) | **0.716 / 0.803 / 0.407** | 0.696 / 0.795 / 0.339 |
| Vincent test (full fine-tuned detector) | **0.826 / 0.842 / 0.811** | 0.762 / 0.803 / 0.647 |
| Vincent test (full FT detector, frozen-10 CLIP head) | **0.826 / 0.842 / 0.811** | 0.789 / 0.814 / 0.757 |

Oracle analysis on Francesco test: GT-crop classification accuracy 0.951, macro F1 0.932; end-to-end
region pipeline loses mainly from unmatched relation pairs (54/370, including 14/24
`not_wear_helmet` pairs).

### 4.2 CLIP crop probes (GT equipment crops)

| Probe / setting | Accuracy | Macro F1 | 95% CI for macro F1 |
|---|---:|---:|---|
| Zero-shot head / torso (Francesco) | 0.904 / 0.855 | 0.821 / 0.845 | — |
| Linear probe, gear crop | 0.938 | 0.910 | — |
| Gear + person + geometry | 0.935 | 0.901 | — |
| Source probe on Vincent gear crop | 0.919 | 0.895 | [0.836, 0.942] |
| Source probe on Vincent gear+person+geom | 0.948 | 0.927 | [0.876, 0.968] |
| + 5% target pairs (pair+geom) | 0.963 | 0.954 | [0.913, 0.989] |
| + 10% target pairs (pair+geom) | 0.974 | 0.970 | [0.933, 0.997] |

### 4.3 Crop-level open-vocabulary PPE (Hiennguyen)

- Zero-shot CLIP six classes: accuracy 0.604, macro F1 0.589; unseen four classes recall 0.518.
- Few-shot balanced linear head (six-class accuracy / unseen recall): k=1 0.344/0.046;
  k=5 0.498/0.276; k=20 0.742/0.651; k=100 0.813/0.771; k=500 0.843/0.814; full probe 0.868/0.844.
- Clean-subset bootstrap macro F1: zero-shot 0.590 [0.574, 0.603]; k=20 0.729 [0.715, 0.742];
  k=100 0.799 [0.786, 0.812]; full 0.855 [0.843, 0.867].
- Crop-level classification only; no person detection, pairing, or localization of new equipment.

## 5. Learned State Fusion (LSF)

### 5.1 Main results and cross-fitting

Format: macro F1 / micro F1 / `not_wear_helmet` F1 (threshold 0.25).

| Split | Detector only | LSF (cross-fitted) |
|---|---|---|
| Francesco valid (510 candidates, 457 pairs) | 0.8190 / 0.8801 / 0.667 | **0.8549 / 0.8850 / 0.800** |
| Francesco test (474 candidates, 370 pairs) | 0.7358 / 0.8016 / 0.615 | **0.7390 / 0.8021 / 0.634** |
| Francesco clean test | 0.7372 / 0.8011 / 0.615 | **0.7405 / 0.8016 / 0.634** |

Paired test bootstrap (LSF − detector): macro F1 +0.0033 [−0.0215, 0.0266]; micro F1 +0.0005
[−0.0114, 0.0117]; `not_wear_helmet` F1 +0.0188 [−0.0641, 0.0989]. All CIs cross zero. Test images
were inspected during method exploration, creating a risk of test-set observation bias.

Probe optimism diagnostic on 3,929 matched training rows: GT-crop probe 0.9829 in-sample vs 0.9669
out-of-fold; detected-crop probe 0.9926 vs 0.9707. Without cross-fitting, fusion trained on in-sample
probe probabilities gives valid 0.8547 / test 0.7318; cross-fitted fusion gives valid 0.8549 / test
0.7390. Cross-fitting covers the two CLIP probes, not the detector and all downstream components
end-to-end; several protocol elements were changed together and individual contributions were not
isolated.

### 5.2 Feature and mechanism ablations

Feature ablation (unified candidates, cross-fitted protocol):

| Features | Valid macro F1 | Test macro F1 | Test `nwh` F1 |
|---|---:|---:|---:|
| Detector confidence + geometry only | 0.8204 | 0.7293 | 0.615 |
| + GT-crop probe only | 0.8391 | 0.7353 | 0.619 |
| + detected-crop probe only | 0.8555 | 0.7340 | 0.619 |
| + dual probes (LSF) | 0.8549 | 0.7390 | 0.634 |

Mechanism decomposition on test: detector only 0.7358; class-correction only (keep detector scores)
0.7371; score-rescoring only (keep detector labels) 0.7344; no-CLIP learned score calibration 0.7293;
full LSF 0.7390. On test, LSF changes 20 candidate labels (9 wrong→correct, 3 correct→wrong) and
filters 8 predictions (3 previously correct, 5 previously wrong). Class-only correction contributes
about +0.13 pt while full fusion contributes +0.33 pt; this indicates a positive role for class
correction plus possible interaction effects with score adjustment, rather than class correction
alone explaining the full gain.

**Two count definitions.** Candidate-level correctness counts (310 direct / 307 LSF above threshold
on test) check a candidate against any GT pair with the same relation and person/gear IoU ≥ 0.5
without one-to-one assignment. Formal relation TP under greedy evaluation is 309 (direct) / 306 (LSF)
because matching is one-to-one. The two numbers are stored under distinct keys in
`results/ablations/learned_state_fusion.json` and should not be mixed.

Direct detector threshold sweep on test: 0.15 → 0.7329; 0.20 → 0.7384; 0.25 → 0.7358; 0.30 → 0.7202;
0.35 → 0.7133. The 0.20 threshold is close to full LSF (0.7390), so the practical accuracy advantage
over a simple threshold adjustment is limited. Note that 0.20 comes from a test threshold sweep and
is not a fair independently selected baseline; it illustrates the small effect size, not a deployable
alternative chosen without test inspection.

### 5.3 Selective and interval CLIP inference

| Threshold τ | Valid encoded-crop share / macro F1 | Test encoded-crop share / macro F1 |
|---:|---|---|
| Full (all) | 1.000 / 0.8549 | 1.000 / 0.7390 |
| 0.2 | 0.104 / 0.8190 | 0.122 / 0.7358 |
| 0.3 | 0.139 / 0.8392 | 0.179 / 0.7346 |
| 0.4 | 0.184 / 0.8549 | 0.245 / 0.7299 |
| 0.5 | 0.255 / 0.8549 | 0.325 / 0.7299 |
| **0.6** | **0.376 / 0.8549** | **0.426 / 0.7390** |
| 0.7 | 0.522 / 0.8549 | 0.597 / 0.7390 |
| 0.8 | 0.751 / 0.8549 | 0.789 / 0.7390 |

**Threshold 0.6 is an exploratory operating point, not selected solely on validation.** Validation
preserves macro F1 down to τ=0.4 (18.4% encoded crops), which would be the natural validation-only
minimum; test accuracy degraded at 0.4/0.5 and was preserved from 0.6. Because the test sweep was
consulted during method exploration, 0.6 requires independent validation. Other learned benefit
predictors did not outperform the simple threshold; a dynamic quality-aware probe gate gave valid
0.8555 / test 0.7309 and was not adopted.

**Interval policy.** Because the fused score satisfies `s = c_det * max(p, 1-p) <= c_det`, any
candidate with `c_det < 0.25` cannot pass the 0.25 relation threshold regardless of CLIP output.
Pruning it before cropping and CLIP encoding is provably safe under the fixed scoring rule and
compatible threshold. By contrast, high-confidence bypass (`c_det >= 0.60`) is an empirical routing
choice without a universal lossless guarantee. On test, 73/474 candidates have `c_det < 0.25`;
verifying only `[0.25, 0.60)` encodes 129/474 candidate crops with CLIP (27.2%; 72.8% fewer than
full LSF, 36.1% fewer than selective-only). Measured macro F1 is preserved relative to full LSF on
valid (0.8549; 134/510 crops, 58 pruned) and test (0.7390; 129/474 crops, 73 pruned).

**Random-verification controls (20 seeds).** At the same CLIP-encoded crop budget, uniform random
candidate selection is worse:
- Valid: selective (192 crops) 0.8549 vs random 0.8357±0.0122 (nwh 0.800 vs 0.7284±0.0469);
  interval (134 crops with lower-bound pruning) 0.8549 vs random 0.8318±0.0133 (nwh 0.800 vs 0.7144±0.0525).
- Test: selective (202 crops) 0.7390 vs random 0.7369±0.0051 (nwh 0.6341 vs 0.6224±0.0201);
  interval (129 crops with lower-bound pruning) 0.7390 vs random 0.7384±0.0049 (nwh 0.6341 vs 0.6278±0.0164).
  The test-set gap is small, consistent with the small overall LSF effect size.

**Cross-domain verification on Vincent test.** Source-domain LSF and its selective/interval policies
preserve the same measured aggregate metrics: detector macro/micro/nwh F1 = 0.7156/0.8025/0.4068;
full, selective, and interval LSF = 0.7159/0.8076/0.3810. Selective encodes 241/492 candidate crops
(49.0%); interval encodes 163/492 (33.1%) and prunes 78.

### 5.4 Cross-domain target calibration (Vincent test)

| Method | Macro F1 | Micro F1 | `nwh` F1 | Clean macro F1 |
|---|---:|---:|---:|---:|
| Direct detector | 0.7156 | 0.8025 | 0.407 | 0.7450 |
| Source-domain LSF zero-shot | 0.7159 | 0.8076 | 0.381 | 0.7461 |
| + 1% target calibration | 0.7191±0.0028 | — | 0.388 | — |
| + 5% target calibration | 0.7195±0.0022 | — | 0.398 | — |
| + 10% target calibration (3 seeds) | **0.7220±0.0022** | 0.8112 | 0.398 | **0.7499±0.0013** |
| + 10% full refit fusion | 0.7125±0.0022 | 0.8047 | 0.371 | — |

## 6. End-to-end latency benchmark

Conditions: one NVIDIA RTX 3090, fp32, batch size 1, YOLOv8n input 640, 84 Francesco test images,
1 warm-up pass + 8 timed repeats (672 per-image samples), CUDA synchronization per image. Selected
valid crops within each image are batched into one per-image CLIP forward pass. Scope includes
decode, preprocessing, detection, parsing, geometry, crop, CLIP preprocessing/H2D/forward/CPU
transfer, probe/fusion, post-processing. Re-run after fixing the detector-candidate indexing bug and
adding the interval policy:

| Mode | Macro F1 | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) | FPS | Peak allocated / reserved GPU memory | CLIP-encoded crops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Detector only | 0.7358 | 8.65 | 8.59 | 9.24 | 10.38 | 115.6 | 33.7 / 60.0 MB (YOLO only) | 0 (0.0%) |
| Full LSF | 0.7390 | 36.13 | 32.30 | 55.42 | 122.37 | 27.7 | 720.1 / 806.0 MB (YOLO+CLIP) | 474 (100.0%) |
| Selective LSF (c<0.6) | 0.7390 | 24.42 | 24.76 | 43.22 | 87.66 | 41.0 | 687.6 / 806.0 MB | 202 (42.6%) |
| Interval selective LSF ([0.25,0.6)) | 0.7390 | 21.03 | 24.05 | 38.71 | 56.07 | 47.5 | 657.8 / 806.0 MB | 129 (27.2%) |

- Selective (relative to full LSF): 202/474 CLIP-encoded crops (42.6%); mean latency −32.4% (P95 −22.0%, P99 tail latency −28.4%; 1.48× throughput).
- Interval (relative to full LSF): 129/474 CLIP-encoded crops (27.2%; 73 pruned); mean latency −41.8% (P95 −30.1%, P99 tail latency −54.2%; 1.72× throughput), and −13.9% mean latency vs. selective-only.
- Relative to detector-only, full/selective/interval add +317.7% / +182.2% / +143.1% mean latency.
- The two latency runs (pre-fix and post-fix) differ by several ms due to run-to-run system/GPU
  variation; reported numbers use the post-fix run with the same script and protocol.

## 7. Low-label target-domain selection

Internal Vincent train split by near-duplicate/source groups: dev 664 images / 2,537 pairs
(`not_wear_helmet` 246 pairs), unlabeled pool 2,646 images / 10,402 pairs (`nwh` 884 pairs); budget
265 images (10%). Models start from Francesco YOLOv8n, freeze first 10 layers, train 20 epochs,
imgsz 640, batch 16, seed 0, evaluate final epoch on dev.

Source-model error enrichment at top 10% of images:

| Feature | All-error capture | `nwh`-error capture |
|---|---:|---:|
| Uncertainty | 23.5% | 22.3% |
| Relation anomaly | 13.3% | 14.5% |
| YOLO–CLIP disagreement | 14.7% | 31.1% |

10% image budget results (random is 5-seed mean±std):

| Strategy | mAP50 | `no_helmet` AP50 | Relation macro F1 | `nwh` F1 |
|---|---:|---:|---:|---:|
| Source zero-shot (dev) | 0.7657 | 0.3203 | 0.6623 | 0.2550 |
| Random | **0.8373±0.0069** | 0.6287±0.0431 | **0.7595±0.0052** | 0.6216±0.0259 |
| Uncertainty | 0.7738 | 0.6840 | 0.7052 | 0.6667 |
| CLIP k-center | 0.8422 | 0.6431 | 0.7539 | 0.5752 |
| YOLO–CLIP disagreement | 0.8295 | **0.7105** | 0.7386 | 0.6430 |
| Relation anomaly | 0.8198 | 0.6744 | 0.7544 | 0.6723 |
| Uncertainty + diversity | 0.8163 | 0.7037 | 0.7473 | **0.6996** |
| Uncertainty + diversity + anomaly | 0.8178 | 0.6518 | 0.7546 | 0.6734 |

Equal box cost (target 1,606 boxes): random **mAP50 0.8325±0.0085, macro F1 0.7592±0.0097**;
k-center 0.8321/0.7571; disagreement 0.8215/0.7569; anomaly 0.8189/0.7518; uncertainty+diversity
0.8111/0.7511 (`nwh` F1 0.7016); combined 0.8274/0.7567. No strategy consistently outperforms random
on overall mAP50 and macro F1; some improve `not_wear_helmet` at the cost of normal-class recall.
Budget extension to 5%/25% was not run after this boundary result.
