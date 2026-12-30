# Research Notes: Exploratory Studies and Negative Results

This document records exploratory studies that informed the final benchmark and method. Each study is
summarized as Motivation → Experimental Setup → Results → Interpretation. The main verified results
are in `docs/experiments.md`.

## 1. Context-aware relation refinement on HICO-DET

**Motivation.** General HOI detectors such as UPT rely on decoded query unary tokens, leaving room
for localized human/object context refinement, especially for small objects and occlusion.

**Experimental setup.** We froze UPT-R50 (official checkpoint) and added a lightweight residual
refinement module to the interaction head. Features came from human, object, and union regions with
multi-scale backbone maps; a learned softmax gate conditioned on relation/unary/geometric/score
signals controlled context weighting. Output projections were zero-initialized so the initial model
matched the baseline (maximum score difference 0.0). Variants included fixed concatenation and
adaptive gating, trained for 1, 5, and 10 epochs on HICO-DET train2015; evaluation used official
11-point mAP and GT-subset AP.

**Results.** Under a fixed batch-4 evaluation setting, the baseline was 31.757 / 26.045 / 33.463
(Full / Rare / Non-Rare). One-epoch fixed concatenation gave 31.750, one-epoch adaptive gating 31.777;
after 10 epochs, adaptive gating remained 31.771 (seed 66) and 31.779 at 5 epochs (seed 67), while
fixed concatenation reached 31.820. Differences on 15 GT-subset AP diagnostics stayed within about
±0.001. The learned gate showed interpretable patterns (small-object contexts weighted toward human
regions, larger objects toward union context), but did not improve mAP.

**Interpretation.** Adding localized context to a frozen detector/head did not produce a reliable
gain within this training budget. The result motivated shifting from architecture-level modifications
to diagnosing errors and data/training-side adaptation in the construction setting.

## 2. Local region re-detection for construction compliance

**Motivation.** On Francesco validation/test, direct five-class detection errors were dominated by
equipment box misses/localization (4.6% valid, 6.8% test) and state confusion (2.8% / 3.2%), with
person misses and pairing errors rare. Cropping detected persons and re-running detection at higher
effective resolution could recover missed equipment.

**Experimental setup.** Evaluated on Francesco validation (115 images / 457 pairs): higher input
resolution (960/1280 vs 640), 2×2 and 3×3 tiling plus global image, person-crop re-detection with
existing and crop-specialized YOLOv8n models, and fixed budgets of crops (all, missing-triggered, or
adaptive top-1/top-2). All methods were converted to the same four-relation macro/micro F1 protocol.

**Results.** Baseline 640 macro F1 was 0.8190. Higher-resolution inference gave 0.8039 (960) and
0.6480 (1280); 2×2 tiling + global gave 0.4736; 3×3 + global 0.4558; person-crop re-detection variants
were 0.8162–0.8182 (a crop-specialized detector reached 427/457 class-correct GT-person crops vs 421
for global detection, but did not translate into relation F1). GT-box crop probing only recovered
12 of 36 global misses while losing some global correct detections.

**Interpretation.** Local crops shift the distribution away from full-scene training images, introduce
context/person-pairing errors, and do not reliably recover state boxes. Local re-detection was not
adopted as a core method; the error analysis instead motivated a lightweight post-processing fusion
over existing candidates.

## 3. Person–equipment pairing optimization

**Motivation.** A two-stage region pipeline separates person/head/torso detection from relation
classification. Pairing errors could limit end-to-end relation recall.

**Experimental setup.** We computed pairing and classification Oracle bounds on Francesco validation
and test using fixed detected boxes, replacing predicted gear-to-person assignments with GT pairs or
replacing state labels with GT states.

**Results.** Pairing Oracle changed valid macro F1 from 0.8190 to 0.8212 (+0.23 pt) and test from
0.7358 to 0.7527 (+1.69 pt; GT based on derived geometric labels). Classification Oracle gave +5.9 pt
(valid) and +4.0 pt (test). Direct and region pipelines were partially complementary: union correct
pairs were 415/457 valid and 323/370 test, while both were wrong on 42/457 and 47/370.

**Interpretation.** The valid pairing headroom was very small and Oracle test gains rely on
geometry-derived GT relations; improving pairing alone is low priority relative to state recognition
and candidate coverage. This motivated focusing on state classification calibration/fusion.

## 4. Dynamic probe gating inside Learned State Fusion

**Motivation.** GT-crop and detected-crop probes may be reliable under different candidate quality
conditions; a quality-aware gate could weight them per candidate.

**Experimental setup.** We trained a gate over candidate quality features (detector confidence,
relative box size, truncation, position, and probe agreement) to combine the two probe probabilities,
followed by the final state fusion model. Results were compared against static dual-probe LSF under
the same cross-fitted protocol.

**Results.** The dynamic gate achieved valid macro F1 0.8555 (static 0.8549) but test 0.7309 (static
0.7390); mean gate values were 0.223 (valid) / 0.275 (test). Adding extra quality features to the
fusion model also raised validation while lowering test performance. The gate was not selected.

**Interpretation.** With a small training set and only modest probe complementary value, additional
gate parameters overfit validation. The static dual-probe fusion remains the default.

## 5. Low-label target-domain sample selection

**Motivation.** Deploying to a new construction site often allows annotating only a small fraction of
collected images. Source-model predictions and unlabeled images could guide which images to annotate.

**Experimental setup.** Vincent train was split by near-duplicate/source groups into an internal dev
set (664 images / 2,537 pairs) and an unlabeled pool (2,646 images / 10,402 pairs); Vincent test was
not used for selection. Using only unlabeled images and source-model outputs, we computed state
uncertainty, relation anomaly, YOLO–CLIP state disagreement, and CLIP image diversity, then compared
random, uncertainty, k-center, disagreement, anomaly, and combined greedy strategies under a 10% image
budget (265 images) and an equal-box annotation-cost budget (1,606 boxes). Fine-tuning started from
the Francesco detector, froze the first 10 layers, and trained 20 epochs.

**Results.** Top-10% images by uncertainty, anomaly, and disagreement captured 23.5%, 13.3%, and
14.7% of source-model relation errors (22.3%, 14.5%, and 31.1% of `not_wear_helmet` errors; random
expectation ~10%). At 10% image budget, random sampling achieved mAP50 0.8373±0.0069 and relation
macro F1 0.7595±0.0052 (5 seeds); no deterministic strategy exceeded both overall means (k-center
mAP50 0.8422 but macro F1 0.7539; relation anomaly macro 0.7544; combined uncertainty+diversity+
anomaly macro 0.7546). Some strategies improved `not_wear_helmet` F1 or recall at the expense of other
classes (e.g., uncertainty+diversity `nwh` F1 0.6996 but macro 0.7473). Equal-box results showed the
same pattern: random was highest on overall mAP50 (0.8325) and macro F1 (0.7592). Budget expansion to
5%/25% was therefore not pursued.

**Interpretation.** Unlabeled-feature signals can enrich hard/error-prone images, but converting that
enrichment into better overall fine-tuning under a small budget is not automatic; class balance,
outlier/noise composition, and large random-sampling variance dominate. Selection remains an open
direction with category-weighted costs and multi-seed training verification.

## 6. Initial fusion training protocol correction

**Motivation.** The first implementation of Learned State Fusion trained the fusion model using probe
probabilities generated by probes that had already seen the same training folds. This could make the
fusion inputs optimistic and inflate reported gains.

**Experimental setup and correction.** We diagnosed probe optimism by comparing in-sample and
out-of-fold probe accuracy on matched training candidates: GT-crop probe 0.9829 → 0.9669 and
detected-crop probe 0.9926 → 0.9707. We then unified the candidate sets across ablations, generated
probe probabilities by 5-fold cross-fitting over images and near-duplicate groups, and adjusted probe
regularization to C=0.03 (selected via out-of-fold/validation behavior). Several protocol elements
were changed together; individual factor contributions were not isolated.

**Results.** The initially observed Francesco test macro F1 gain of +1.57 pt (0.7358 → 0.7515)
reduced to +0.32 pt (0.7358 → 0.7390); valid macro F1 was 0.8190 → 0.8549. With cross-fitting, naive
same-fold probe training on test would have given 0.7318, below the detector baseline; the corrected
fusion gives 0.7390. Bootstrap 95% CIs for the test gain cross zero. Cross-fitting here covers the two
CLIP probes, not the detector and all downstream components end-to-end.

**Interpretation.** The corrected result is the only valid result. It shows that the LSF accuracy
gain is small and not statistically conclusive; the reliable engineering contribution is selective
visual verification, which preserves the corrected LSF accuracy while reducing end-to-end latency.

## 7. Follow-up: threshold provenance and interval selection

A reviewer-style audit of the final results identified two issues, both corrected in the current
release. First, the upper selective threshold 0.6 was treated as validation-selected, but validation
accuracy is already preserved at 0.4; test accuracy was consulted during exploration and only held
from 0.6. The documentation now labels 0.6 as an exploratory operating point requiring independent
validation. Second, candidate-level correctness counts (310/307 above threshold on test) differ from
formal greedy relation TP (309/306); they are now reported under distinct definitions. Finally, since
the fused confidence satisfies `s <= c_det`, a lower bound at the relation threshold (0.25) was added:
candidates below 0.25 are discarded before CLIP verification, reducing test CLIP calls from 202 to
129 with identical relation metrics. Random-verification controls confirm that confidence-based
selection is better than uniform selection at matched call budgets (especially on validation).
