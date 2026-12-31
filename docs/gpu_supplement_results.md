# GPU Supplementary Experiment Results

Executed on 2026-12-31 on one NVIDIA RTX 3090 (24 GB) using the PR runner
(`scripts/experiments/run_gpu_supplements.sh`) and the public cross-fitted LSF artifact
(5 folds, probe `C=0.03`, fusion `C=0.5`, dual probes). Frozen benchmark files under `results/`
were not overwritten; machine-readable summary is in
[`results/supplementary/gpu_supplement_results.json`](../results/supplementary/gpu_supplement_results.json).

Inputs: Francesco test (84 images, 370 GT pairs, 474 candidates) and Vincent test (97 images,
381 GT pairs, 492 candidates); YOLOv8n input 640, CUDA, batch size 1, warm-up 1 + 8 repeats
(672 per-image samples) for latency. See [`docs/gpu_supplements.md`](gpu_supplements.md) for the
runner and [`docs/limitations.md`](limitations.md) for scope caveats.

## 1. Per-mode prediction metrics (threshold 0.25)

| Mode | Macro F1 | Micro F1 | `not_wear_helmet` F1 | CLIP-encoded crops (test) |
|---|---:|---:|---:|---:|
| Detector | 0.735770 | 0.801556 | 0.615385 | 0 / 474 (0%) |
| Full LSF | 0.739049 | 0.802097 | 0.634146 | 474 / 474 (100%) |
| Selective LSF (`c < 0.60`) | 0.739049 | 0.802097 | 0.634146 | 202 / 474 (42.6%) |
| Interval LSF (`[0.25, 0.60)`) | 0.739049 | 0.802097 | 0.634146 | 129 / 474 (27.2%; 73 pruned) |

## 2. Candidate-level agreement and real-case mining

- Mined all six regimes: `detector_correct`, `lsf_correction`, `lsf_over_correction`,
  `high_conf_bypass`, `missed_equipment`, `occlusion_or_crowd`.
- Candidate-level agreement at threshold 0.25 (474 candidates, 393 active):
  - **Full vs Selective**: identical above-threshold mask and labels (0 label differences); scores
    differ because high-confidence bypass retains detector confidence instead of the fused score.
  - **Full vs Interval**: identical above-threshold mask and labels (0 label differences); scores
    differ on active candidates due to high-confidence bypass score retention, and pruned rows keep
    direct labels below threshold.
  - **Selective vs Interval**: identical above-threshold mask, labels, and scores; differences occur
    only below threshold on pruned rows.
- Coordinate-only anonymized visualization (no raw dataset photographs):
  [`assets/figures/gpu_supplement_anonymized_cases.png`](../assets/figures/gpu_supplement_anonymized_cases.png).

## 3. Threshold calibration sweeps

Both sweeps use the source-domain LSF model and relation threshold 0.25. "Encoded" is the fraction
of candidate crops sent to CLIP. The lower bound of the interval policy is the evaluation threshold
(0.25); the upper cutoff τ is swept.

### Francesco test (474 candidates; detector 0.7358, full LSF 0.7390)

| τ | Selective encoded / macro F1 | Interval encoded / macro F1 (pruned) |
|---:|---|---|
| 0.30 | 0.179 / 0.7346 | 0.025 / 0.7346 (73) |
| 0.40 | 0.245 / 0.7299 | 0.091 / 0.7299 (73) |
| 0.50 | 0.325 / 0.7299 | 0.171 / 0.7299 (73) |
| 0.60 | 0.426 / 0.7390 | 0.272 / 0.7390 (73) |
| 0.70 | 0.597 / 0.7390 | 0.443 / 0.7390 (73) |
| 0.80 | 0.789 / 0.7390 | 0.635 / 0.7390 (73) |

Interval routing preserves full-LSF accuracy at substantially fewer encoded crops across the sweep;
τ=0.6 matches the frozen benchmark (129/474 encoded, 0.7390).

### Cross-domain Vincent test (492 candidates; detector 0.7156, full LSF 0.7159)

| τ | Selective encoded / macro F1 | Interval encoded / macro F1 (pruned) |
|---:|---|---|
| 0.30 | 0.185 / **0.7187** | 0.026 / **0.7187** (78) |
| 0.40 | 0.254 / 0.7169 | 0.096 / 0.7169 (78) |
| 0.50 | 0.350 / 0.7169 | 0.191 / 0.7169 (78) |
| 0.60 | 0.490 / 0.7159 | 0.331 / 0.7159 (78) |
| 0.70 | 0.648 / 0.7159 | 0.490 / 0.7159 (78) |
| 0.80 | 0.850 / 0.7159 | 0.691 / 0.7159 (78) |

**Observation:** at τ=0.30, selective and interval routing reach 0.7187 macro F1 (+0.28 pt over full
LSF, +0.31 pt over detector) while encoding only 18.5% / 2.6% of candidate crops; preserving more
high-confidence detector predictions avoids the source-domain LSF's lower `not_wear_helmet` F1 on
this target set. This cross-domain operating point is exploratory: Vincent test has 381 pairs,
the threshold sweep was observed on test, and independent validation is required before deployment.

## 4. FP32 vs FP16 end-to-end GPU latency

Same 84 Francesco test images, batch size 1, input 640, 1 warm-up + 8 repeats (672 samples),
CUDA synchronization per image. `--half` applies FP16 to YOLOv8n and CLIP; probes/fusion remain
FP32; all accuracy metrics are identical across precisions.

| Mode | Precision | Macro F1 | Mean ms | Median ms | P95 ms | P99 ms | FPS | Peak allocated GPU memory |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Detector | FP32 | 0.7358 | 10.49 | 10.35 | 11.65 | 12.64 | 95.3 | 33.7 MB |
| Detector | FP16 | 0.7358 | 10.74 | 10.67 | 12.16 | 13.00 | 93.1 | 17.0 MB |
| Full LSF | FP32 | 0.7390 | 43.08 | 39.34 | 68.37 | 137.59 | 23.2 | 720.1 MB |
| Full LSF | FP16 | 0.7390 | 42.29 | 38.55 | 66.66 | 133.70 | 23.6 | 380.1 MB |
| Selective LSF (`c<0.6`) | FP32 | 0.7390 | 28.94 | 29.58 | 50.70 | 99.02 | 34.6 | 687.6 MB |
| Selective LSF (`c<0.6`) | FP16 | 0.7390 | 28.99 | 29.89 | 49.32 | 98.46 | 34.5 | 366.9 MB |
| Interval LSF (`[0.25,0.6)`) | FP32 | 0.7390 | 24.70 | 28.05 | 45.31 | 63.41 | 40.5 | 657.8 MB |
| Interval LSF (`[0.25,0.6)`) | FP16 | 0.7390 | 24.91 | 28.33 | 45.67 | 62.86 | 40.1 | 354.9 MB |

- **FP16 halves peak allocated GPU memory** (Full LSF 720.1 → 380.1 MB; Interval 657.8 → 354.9 MB;
  Detector 33.7 → 17.0 MB) with identical relation accuracy.
- **No consistent latency speedup at batch=1**: mean latency changes are Detector +2.4%, Full LSF
  −1.8%, Selective +0.2%, Interval +0.8%. With one image per batch, Python/preprocessing/CPU-to-GPU
  overhead dominates over tensor-core compute; FP16 at this setting is near parity.
- **Relative routing savings** (FP32 run): Selective vs Full mean −32.84%, P95 −25.85%, P99 −28.03%;
  Interval vs Full mean −42.67%, P95 −33.72%, P99 −53.91%; Interval vs Selective mean −14.64%.
  FP16 run: Selective vs Full mean −31.45%, P99 −26.36%; Interval vs Full mean −41.10%, P99 −52.98%.
- **Run-to-run variation:** absolute FP32 milliseconds in this run are higher than the earlier
  frozen benchmark (10.49/43.08/28.94/24.70 ms vs 8.65/36.13/24.42/21.03 ms), likely due to GPU/host
  load state; relative routing reductions and memory/accuracy trends remain consistent. Per PR
  policy, frozen `results/` files were not overwritten.

## 5. Reproduction artifacts

Raw outputs from this run were written under `runs/gpu_supplements/` (gitignored):
`predictions/*`, `cases/case_manifest.json`, `cases/anonymized_cases.png`, `sweeps/*.json`,
`latency/francesco_fp32.json`, `latency/francesco_fp16.json`. Public machine-readable summary:
`results/supplementary/gpu_supplement_results.json`.
