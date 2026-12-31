# Limitations and Scope

1. **Public proxy datasets only.** All construction results use public proxy datasets. They do not
   establish behavior on real construction-site operations or private organizational data; domain,
   camera geometry, equipment types, clothing, and annotation conventions may differ.
2. **Derived relation labels and rule coupling.** Relation pairs are generated from box annotations
   via the same geometric association rule used at inference time rather than independent manual
   pair-level annotations. Because label generation and inference association are coupled, low
   observed pairing error under this protocol does not prove that crowded real-world person–equipment
   association is solved. `no_helmet` and `no_vest` mark uncovered head/torso regions in the source
   datasets; a missing detection is not treated as a violation. Occlusion, crop truncation, and
   annotation omissions can create label noise.
3. **Small relation test support.** Francesco test has 370 relation pairs, including only 24
   `not_wear_helmet` pairs and 53 `not_wear_vest` pairs. Bootstrap confidence intervals are wide.
4. **Modest, inconclusive LSF accuracy gain.** LSF improves Francesco valid macro F1 substantially
   (0.8190 → 0.8549) but test/clean-test only by about 0.3 pt with confidence intervals crossing zero.
   Some test configurations were inspected during method exploration, creating possible test-set
   observation bias. A direct detector threshold of 0.20 reaches 0.7384 test macro F1, close to LSF
   (0.7390), so LSF's practical accuracy advantage over simple threshold adjustment is limited.
   Class-only correction contributes about +0.13 pt on test versus +0.33 pt for full fusion, so the
   mechanism reflects class correction plus possible interaction with score adjustment rather than one
   isolated factor.
5. **Scope of cross-fitting.** Cross-fitting covers the two CLIP crop probes and the fusion training
   inputs; it is not an end-to-end out-of-fold training protocol for the detector and all downstream
   components. The initial protocol without cross-fitting overestimated the test gain (+1.57 pt vs
   corrected +0.32 pt); the reported results use the corrected protocol, but several protocol changes
   were made together and individual factor contributions were not isolated.
6. **Efficiency and threshold scope.** The latency result covers one NVIDIA RTX 3090, fp32, batch size
   1, 84 images, and 8 repeats (672 per-image samples), with all selected valid crops per image
   encoded in one per-image CLIP batch. It includes full end-to-end timing with CUDA synchronization,
   but does not characterize multi-image batched throughput, other GPUs, TensorRT/ONNX runtimes, or
   concurrent requests (a supplementary FP16 batch-1 benchmark in `docs/gpu_supplement_results.md`
   halves peak allocated GPU memory with identical accuracy and near-parity latency). Relative to full LSF, selective LSF (c < 0.6)
   reduces mean latency by 32.4% (P95 −22.0%, P99 tail latency −28.4%); interval selective LSF
   ([0.25, 0.6)) reduces mean latency by 41.8% (P95 −30.1%, P99 tail latency −54.2%) and CLIP-encoded
   candidate crops by 72.8% (474 → 129) with no observed macro-F1 degradation. Threshold 0.6 is an
   exploratory operating point (validation alone favors 0.4; test was inspected during exploration),
   so independent validation is needed. All variants remain slower than detector-only (8.65 ms).
   Lower-bound pruning (`c_det < 0.25`) is provably safe only for the fixed scoring rule (s ≤ c_det)
   and compatible threshold, whereas high-confidence bypass (`c_det >= 0.60`) is empirical.
7. **Cross-domain calibration.** Ten-percent target calibration improves Vincent test macro F1 from
   0.7156 to about 0.7220, but `not_wear_helmet` F1 remains below the direct detector; full fusion
   refitting on the small target subset degrades performance.
8. **Open-vocabulary scope.** Open-vocabulary experiments classify already-cropped PPE regions into
   six equipment classes; they are not end-to-end open-vocabulary detection or person–equipment
   relation recognition for unseen equipment.
9. **Low-label selection negative result.** Unlabeled difficulty signals enrich source-model errors,
   but under 10% image budget or equal-box cost no strategy consistently improved overall mAP50 and
   relation macro F1 over random sampling. Only single deterministic runs were used for most
   strategies; the analysis should be viewed as exploratory. Cross-domain selective verification
   preserves full-LSF output on Vincent test at lower call counts, but full LSF itself barely changes
   macro F1 there and lowers `not_wear_helmet` F1 relative to the detector.
10. **Reproduction environment.** The reported results were produced on a specific Python/PyTorch/CUDA
    environment with non-deterministic GPU kernels potentially contributing small fluctuations.
    HICO-DET upstream code and checkpoints require separate installation and download. Detection
    bootstrap on clean subsets uses an approximate mAP implementation; treat its intervals as
    approximate.
11. **Licensing and redistribution.** Datasets, images, pretrained weights, and upstream repositories
    are not redistributed. Review all third-party licenses (including Ultralytics AGPL-3.0) before
    commercial or public deployment; the MIT license covers only original repository code.
