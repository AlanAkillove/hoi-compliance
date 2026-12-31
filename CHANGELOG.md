# Changelog

## v0.1.1 (2026-12)

- Refined scientific terminology across paper, figures, docs, and bilingual READMEs: clarified
  `CLIP-encoded candidate crops` vs. per-image batched encoder forward passes, anchored all latency
  reductions explicitly to Full LSF, and separated provable lower-bound pruning (`c_det < 0.25`)
  from empirical high-confidence bypass (`c_det >= 0.60`).
- Added threshold-selection provenance table (validation-selected vs. exploratory vs. test-swept
  controls) to the paper and READMEs, clarified geometric label-derivation coupling, and refined
  cross-domain 10% trade-off reporting (`Frozen-10` vs. `COCO-init`).
- Switched matplotlib PDF font family from OpenType CFF (`Inter`) to TrueType (`Liberation Sans`),
  eliminating all Poppler font-embedding warnings in `paper/figures/*.pdf` and `paper/HOI-Compliance.pdf`.
- Streamlined bilingual README information architecture with a compact RQ table, Deployment
  Recommendations section, complete YOLOv8n training + evaluation reproduction commands, and live
  GitHub Actions workflow badge.
- Upgraded `.github/workflows/tests.yml` (Python 3.10–3.12 matrix, pip cache, minimal permissions,
  demo output verification, consistency checks), added `tests/test_edge_cases.py`, and added
  `scripts/check_release_consistency.py`.
- Added GPU supplementary experiment suite (`scripts/experiments/run_gpu_supplements.sh`,
  `scripts/analyze/mine_real_cases.py`, `scripts/analyze/sweep_thresholds.py`, optional `--half`
  FP16 support in `benchmark_inference.py` and `ClipEncoder`), executed on RTX 3090 with verified
  candidate-level agreement, cross-domain threshold sweeps, FP32 vs. FP16 latency/VRAM results, and
  anonymized real-case geometry visualization (`docs/gpu_supplement_results.md`,
  `results/supplementary/gpu_supplement_results.json`).

## v0.1.0 (2026-12)

- Initial public research release.
- Added construction compliance relation benchmark utilities, geometric person-equipment association,
  evaluation metrics, duplicate-aware auditing helpers, and YOLO/CLIP adapters.
- Added Learned State Fusion (LSF) implementation with dual crop probes, group-wise logistic fusion,
  duplicate-group cross-fitting, and selective CLIP inference (threshold 0.6).
- Added low-label target-domain sample selection utilities and diagnostics.
- Added verified result summaries, technical documentation, and accompanying research paper source.
- Added interval selective verification (discard c_det < 0.25, verify [0.25, 0.6), keep direct >= 0.6)
  with mathematical justification (s <= c_det), verified on valid/test and cross-domain Vincent data.
- Added random-verification controls, explicit duplicate-pair and ground-truth export scripts,
  chunked candidate-cache loading, and an offline HTML report in the synthetic CPU demo.
- Fixed `.gitignore` so source/config files under `datasets/` paths are tracked; fixed detector-only
  candidate collection and threshold handling in the latency benchmark; made missing duplicate-pair
  files raise an error; added regression tests (32 total).
- Rewrote the paper around three focused research questions, corrected threshold-provenance and
  mechanism-count claims, updated references, and redesigned all figures.
