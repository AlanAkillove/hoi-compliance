# Changelog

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
