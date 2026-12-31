# GPU Supplementary Experiments Runbook

> Executed results (2026-12-31, RTX 3090), including FP32 vs FP16 latency and Francesco/Vincent
> threshold sweeps: see [`docs/gpu_supplement_results.md`](gpu_supplement_results.md).

This runbook documents the supplementary experiments that require local datasets, pretrained
checkpoints, or a CUDA GPU (and therefore cannot be executed in CPU-only CI). All outputs are
written under `runs/gpu_supplements/` and never overwrite frozen benchmark files in `results/`.

## 1. What This Suite Produces

1. **Per-candidate prediction exports** (`runs/gpu_supplements/predictions/*.npz`) for `detector`,
   `full-lsf`, `selective-lsf`, and `interval-selective-lsf`.
2. **Candidate-level equivalence & real-case manifest** (`runs/gpu_supplements/cases/case_manifest.json`):
   - Exact candidate-level agreement checks (identical above-threshold masks, labels, and scores)
     comparing Full LSF, Selective LSF, and Interval LSF.
   - Representative real cases mined across six operating regimes:
     `detector_correct`, `lsf_correction`, `lsf_over_correction`, `high_conf_bypass`,
     `missed_equipment`, and `occlusion_or_crowd`.
3. **Anonymized coordinate-based visualization** (`runs/gpu_supplements/cases/anonymized_cases.png`):
   - Drawn strictly from real predicted and ground-truth bounding-box coordinates with no raw
     dataset photographs, making it safe for inspection and public sharing even when source image
     redistribution licenses are restrictive.
4. **Independent threshold calibration sweeps** (`runs/gpu_supplements/sweeps/*.json`) across
   `τ ∈ {0.30, 0.40, 0.50, 0.60, 0.70, 0.80}` on Francesco test (and optionally Vincent test).
5. **FP32 vs. FP16 end-to-end GPU latency comparison** (`runs/gpu_supplements/latency/francesco_fp32.json`
   and `francesco_fp16.json`) using `scripts/evaluate/benchmark_inference.py [--half]`.

## 2. Quick Execution on Your GPU Server

Pull the branch and run with your local paths:

```bash
git fetch origin
git checkout feat/gpu-supplementary-experiments

# Optional: override default paths via environment variables
FRANCESCO_DIR=data/processed/construction/francesco \
CANDIDATES_TEST=data/cache/francesco_test_candidates.npz \
GT_TEST=data/processed/construction/francesco/gt_test.json \
LSF_MODEL=results/fusion/francesco_lsf.json \
YOLO_MODEL=results/detection_runs/francesco_five_class/weights/last.pt \
DEVICE=0 \
bash scripts/experiments/run_gpu_supplements.sh
```

To skip latency benchmarking (e.g., if running only cache-based real-case mining and threshold
sweeps):

```bash
RUN_LATENCY=0 bash scripts/experiments/run_gpu_supplements.sh
```

To enable the cross-domain Vincent threshold sweep in the same run, also set:

```bash
CANDIDATES_VINCENT=data/cache/vincent_test_candidates.npz \
GT_VINCENT=data/processed/construction/vincent/gt_test.json \
bash scripts/experiments/run_gpu_supplements.sh
```

## 3. Redistribution Checklist Before Publishing Real Cases

- Do **not** commit raw dataset photographs to `assets/` unless the upstream dataset license
  explicitly permits redistribution.
- `runs/gpu_supplements/cases/anonymized_cases.png` uses only bounding-box coordinates and is safe
  to share once you verify the mined cases in `case_manifest.json`.
- Keep raw model checkpoints (`.pt`, `.pth`) and `.npz` caches outside tracked git paths.
